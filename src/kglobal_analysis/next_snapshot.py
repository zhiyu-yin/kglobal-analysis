"""Experimental reader for the audited single-rank KGlobal Next CUDA writer."""

import json
import math
from pathlib import Path
import re

import numpy as np
import xarray as xr

from .geometry import GeometryError, PeriodicNodalGeometry


# Caller attests to the writer contract. The native files have no layout magic.
PERIODIC_NODE_F64_V1 = 'kglobal-next-periodic-node-f64-v1'
DISTRIBUTED_NODE_F64_33_V1 = 'kglobal-next-distributed-node-f64-33-v1'
_EVOLVED_CENTERING = 'periodic nodes; i-fastest field-major'
_PREFLIGHT_CENTERING = 'periodic nodes, field-major i-fastest'


class SnapshotLayoutError(ValueError):
    """Snapshot is malformed or outside the audited producer layout."""


def _state(path):
    try:
        state = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError as exc:
        raise SnapshotLayoutError(
            f'The single-rank layout requires state.json in the snapshot directory: {path.parent}'
        ) from exc
    except (ValueError, UnicodeError) as exc:
        raise SnapshotLayoutError('Invalid snapshot state.json') from exc
    if not isinstance(state, dict):
        raise SnapshotLayoutError('Snapshot state.json must contain an object')
    return state


def _validate_state(state):
    ranks = state.get('mpi_ranks')
    if 'mpi_ranks' in state and (type(ranks) is not int or ranks != 1):
        raise SnapshotLayoutError('Unsupported layout: requires one rank owning the whole grid')

    if state.get('backend') != 'Cuda':
        raise SnapshotLayoutError('Unsupported layout: expected a CUDA snapshot')
    if state.get('centering') == _EVOLVED_CENTERING:
        if ranks != 1 or state.get('accepted') is not True:
            raise SnapshotLayoutError('Expected an accepted, explicitly single-rank snapshot')
        schema = 'accepted-endpoint'
    elif (state.get('grid_centering') == _PREFLIGHT_CENTERING
          and state.get('api') == 'MPI endpoint'
          and state.get('observation') == 'accepted t=0 before half stabilization'
          and state.get('products_components') == 130
          and type(state.get('steps_executed')) is int and state['steps_executed'] == 0
          and state.get('accepted', True) is True):
        # The audited CUDA preflight writer enforces mpi.size == 1 and does
        # not write mpi_ranks. This inference is scoped to its declared layout.
        schema = 'zero-time-preflight'
    else:
        raise SnapshotLayoutError('Unsupported snapshot metadata or field placement')

    shape = state.get('shape')
    lengths = state.get('lengths')
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(n) is not int for n in shape) or shape[2] != 1):
        raise SnapshotLayoutError('Unsupported layout: expected a 2-D shape [Nx, Ny, 1]')
    if not isinstance(lengths, list) or len(lengths) != 3:
        raise SnapshotLayoutError('Expected three domain lengths')
    try:
        if any(type(length) not in (int, float) or not math.isfinite(length)
               or length <= 0 for length in lengths):
            raise SnapshotLayoutError('Domain lengths must be positive and finite')
        geometry = PeriodicNodalGeometry(*shape[:2], *lengths[:2])
    except (GeometryError, OverflowError) as exc:
        raise SnapshotLayoutError('Invalid periodic nodal grid') from exc

    for key, expected in (('rank', 0), ('begin', [0, 0, 0]), ('owned_shape', shape),
                          ('global_shape', shape), ('periodic', [True, True, True])):
        if key in state and state[key] != expected:
            raise SnapshotLayoutError(f'Unsupported layout: incompatible {key}')

    time, step = state.get('time'), state.get('step')
    try:
        valid_time = type(time) in (int, float) and math.isfinite(time)
    except OverflowError:
        valid_time = False
    if not valid_time or type(step) is not int or step < 0:
        raise SnapshotLayoutError('Expected finite physical time and a nonnegative accepted step')
    if schema == 'zero-time-preflight' and (step != 0 or time != 0):
        raise SnapshotLayoutError('Preflight snapshot must be step 0 at time 0')
    return geometry, schema


def _read_lane(stream, name, lane, nx, ny):
    stream.seek(lane * nx * ny * 8)
    values = np.fromfile(stream, dtype='<f8', count=nx * ny)
    if values.size != nx * ny or not np.isfinite(values).all():
        raise SnapshotLayoutError(f'{name}: incomplete or nonfinite field at lane {lane}')
    return values.reshape((nx, ny), order='F')


def read_next_snapshot(directory: str | Path, *, layout: str,
                       arm: str | None = None, step: int | None = None,
                       source_manifest_sha256: str | None = None,
                       executable_sha256: str | None = None,
                       producer_git_revision: str | None = None) -> xr.Dataset:
    """Read Bx, By, and proton particle number density from one accepted event.

    Supply PERIODIC_NODE_F64_V1 only with evidence of the audited writer
    contract. Optional producer identities come from run receipts. They are
    independent of per-event checksums.

    For DISTRIBUTED_NODE_F64_33_V1, directory is the run results directory
    containing the manifest and arm directories. Both arm and step are required.
    The distributed reader verifies metadata checksums, payload membership,
    and file sizes. It reads only three field lanes and does not verify
    complete payload checksums.
    """
    if layout not in (PERIODIC_NODE_F64_V1, DISTRIBUTED_NODE_F64_33_V1):
        raise SnapshotLayoutError(f'Unsupported layout {layout!r}')
    producer = {}
    for key, value, pattern in (
        ('source_manifest_sha256', source_manifest_sha256, r'[\da-fA-F]{64}'),
        ('executable_sha256', executable_sha256, r'[\da-fA-F]{64}'),
        ('producer_git_revision', producer_git_revision, r'(?:[\da-fA-F]{40}|[\da-fA-F]{64})'),
    ):
        if value is not None:
            if not isinstance(value, str) or not re.fullmatch(pattern, value, flags=re.ASCII):
                raise SnapshotLayoutError(f'Invalid producer identity for {key}')
            producer[key] = value
    producer.setdefault('producer_git_revision', 'unknown')

    directory = Path(directory)
    if layout == DISTRIBUTED_NODE_F64_33_V1:
        from ._next_distributed import read_distributed

        return read_distributed(directory, arm, step, producer)
    if arm is not None or step is not None:
        raise SnapshotLayoutError('arm and step are only used for a distributed run directory')
    state = _state(directory / 'state.json')
    geometry, schema = _validate_state(state)
    nx, ny = geometry.Nx, geometry.Ny
    paths = {name: directory / name for name in ('grid.f64', 'products.f64')}
    for name, lanes in (('grid.f64', 8), ('products.f64', 130)):
        expected = lanes * nx * ny * 8
        if paths[name].stat().st_size != expected:
            raise SnapshotLayoutError(f'{name}: expected exactly {expected} bytes for {lanes} owned-field lanes')

    fields = {}
    with paths['grid.f64'].open('rb') as stream:
        for name, lane, role in (('bx', 5, 'magnetic_x'), ('by', 6, 'magnetic_y')):
            fields[name] = (('x', 'y'), _read_lane(stream, 'grid.f64', lane, nx, ny),
                            dict(source_file='grid.f64', source_lane=lane, field_placement='node',
                                 scientific_quantity=role, units_status='code_normalized'))
    with paths['products.f64'].open('rb') as stream:
        fields['proton_particle_density'] = (
            ('x', 'y'), _read_lane(stream, 'products.f64', 0, nx, ny),
            dict(source_file='products.f64', source_lane=0, field_placement='node',
                 scientific_quantity='proton_particle_number_density', species='proton',
                 population='particle', units_status='code_normalized',
                 normalization='sum(weight * CIC shape) / mesh cell volume'))

    attrs = dict(geometry._attrs(), **producer, producer='KGlobal Next CUDA',
                 producer_identity_evidence='caller supplied for optional revision and digest metadata',
                 snapshot_layout=layout, snapshot_metadata_schema=schema,
                 layout_evidence='caller declared audited writer contract', accepted=True,
                 mpi_ranks=1, ownership='whole grid at global offset (0,0,0); ghosts excluded',
                 lz=state['lengths'][2], source_axis_order='field,z,y,x',
                 source_precision='little-endian binary64', source_directory=str(directory))
    for source, target in (('case', 'run_arm'), ('revision', 'state_revision')):
        if source in state:
            attrs[target] = state[source]
    return _nodal_dataset(fields, geometry, attrs, state['time'], state['step'])


def _nodal_dataset(fields, geometry, attrs, time, step):
    return xr.Dataset(fields, coords={
        'x': ('x', geometry.x, {'units': 'code_normalized', 'location': 'node'}),
        'y': ('y', geometry.y, {'units': 'code_normalized', 'location': 'node'}),
        'time': ((), float(time), {'units': 'code_normalized'}),
        'accepted_step': step,
    }, attrs=attrs)
