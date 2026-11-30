"""Assembly for the explicit 33-lane distributed comparison writer."""

import csv
import hashlib
import io
import json
import math
import re

import numpy as np

from .geometry import GeometryError, PeriodicNodalGeometry
from .next_snapshot import DISTRIBUTED_NODE_F64_33_V1, SnapshotLayoutError, _nodal_dataset, _read_lane


FIELDS = ('Bx By Bz fluid_n fluid_vx fluid_vy fluid_vz Pi Pc nc N hot_proton_n '
          'hot_electron_n hot_proton_h hot_electron_h hot_proton_Ppar hot_proton_Pperp '
          'hot_electron_Ppar hot_electron_Pperp E_parallel M_x M_y M_z F_x F_y F_z J_x J_y '
          'J_z u_x u_y u_z Bmag').split()
ENCODING = 'float64 little-endian, field-major then z,y,x with x fastest; owned cells only; no record markers'
LENGTHS = (2 * math.pi, math.pi, 1.0)
SELECTED = (('bx', 0, 'magnetic_x'), ('by', 1, 'magnetic_y'),
            ('proton_particle_density', 11, 'proton_particle_number_density'))


def _manifest(root):
    entries = {}
    try:
        for line in (root / 'output_sha256.txt').read_text(encoding='ascii').splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.removeprefix('./')
            if name in entries or not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError('duplicate path or invalid digest')
            entries[name] = digest
    except FileNotFoundError as exc:
        raise SnapshotLayoutError(
            f'The distributed layout requires output_sha256.txt in the run results directory: {root}'
        ) from exc
    except (OSError, ValueError) as exc:
        raise SnapshotLayoutError(f'Invalid run output_sha256.txt: {exc}') from exc
    return entries


def _check_path(root, path, entries):
    key = path.relative_to(root).as_posix()
    if key not in entries or path.is_symlink() or not path.is_file():
        raise SnapshotLayoutError(f'Missing or redirected manifested file: {key}')
    return entries[key]


def _text(root, path, entries):
    digest = _check_path(root, path, entries)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SnapshotLayoutError(f'Metadata hash mismatch for {path.relative_to(root)}')
    return raw.decode('utf-8')


def _triple(values):
    if len(values) != 3 or any(type(v) is not int for v in values):
        raise ValueError('expected three integers')
    return tuple(values)


def _parse_run(root, entries, arm, step):
    try:
        config = json.loads(_text(root, root/'configuration.json', entries))
        schema = json.loads(_text(root, root/'schema.json', entries))
        if (type(schema['version']) is not int or schema['version'] != 1
                or schema['layout'] != ENCODING or schema['fields'] != FIELDS):
            raise SnapshotLayoutError('Unsupported schema.json: expected the version-1 33-lane writer')
        if arm not in config['order'] or step not in schema['observations']:
            raise SnapshotLayoutError(f'Arm {arm!r} or step {step} is absent from the run metadata')
        nx, ny, nz = _triple(config['grid'])
        px, py, pz = _triple(config['gpu']['topology'])
        nranks = config['gpu']['ranks']
        if (nz != 1 or pz != 1 or not (0 < px <= nx and 0 < py <= ny)
                or type(nranks) is not int or nranks != px*py or nranks < 2):
            raise SnapshotLayoutError('Expected a 2-D distributed grid and consistent MPI topology')
        if 'lengths' in config and tuple(config['lengths']) != LENGTHS:
            raise SnapshotLayoutError('Domain lengths conflict with the audited writer contract')
        if 'periodic' in config and config['periodic'] != [True, True, True]:
            raise SnapshotLayoutError('The 33-lane writer contract requires periodic boundaries')
        geometry = PeriodicNodalGeometry(nx, ny, *LENGTHS[:2])
    except SnapshotLayoutError:
        raise
    except (KeyError, ValueError, TypeError, GeometryError) as exc:
        raise SnapshotLayoutError(f'Invalid distributed run metadata: {exc}') from exc
    return geometry, (px, py, pz), nranks


def _rank_dirs(arm_dir):
    return [path for path in arm_dir.iterdir() if path.name.startswith('rank-')]


def _sidecar(text):
    result = {}
    for line in text.splitlines():
        key, value = line.split('=', 1)
        if key in result:
            raise ValueError(f'duplicate {key} in sidecar')
        result[key] = value
    return result


def _tile(root, path, rank, nranks, arm, step, geometry, topology, entries):
    try:
        meta = _sidecar(_text(root, path/f'state-{step}.txt', entries))
        identity = dict(line.split('=', 1) for line in
                        _text(root, path/'identity.txt', entries).splitlines() if '=' in line)
        if (identity['backend'] != 'Cuda' or int(identity['rank']) != rank
                or int(identity['ranks']) != nranks or meta.get('arm', arm) != arm):
            raise ValueError('rank, run arm, or CUDA identity disagrees')
        time = float(meta['time'])
        if int(meta['step']) != step or not math.isfinite(time):
            raise ValueError('sidecar step or physical time disagrees')
        if not meta['field_count'].startswith('33; owned; accepted authority;'):
            raise ValueError('sidecar must describe 33 owned lanes from an accepted state')
        rows = csv.DictReader(io.StringIO(_text(root, path/'accepted.csv', entries)))
        matched = [row for row in rows if int(row['step']) == step]
        if len(matched) != 1 or matched[0]['health'] != 'PASS' or float(matched[0]['time']) != time:
            raise ValueError('accepted ledger does not confirm the sidecar event')

        start = _triple(tuple(map(int, meta['begin'].split())))
        size = _triple(tuple(map(int, meta['shape'].split())))
        px, py, _ = topology
        coords = (rank % px, rank // px, 0)
        for n, p, r, begin, owned in zip((geometry.Nx, geometry.Ny, 1), topology, coords, start, size):
            if not (0 <= begin < n and 0 < owned <= n-begin):
                raise ValueError('owned tile is empty or outside the global grid')
            q, rem = divmod(n, p)
            if (begin, owned) != (r*q + min(r, rem), q + (r < rem)):
                raise ValueError('owned tile disagrees with decomposition (possible gap or overlap)')
        payload = path/f'state-{step}.bin'
        _check_path(root, payload, entries)
        expected_bytes = 33 * math.prod(size) * 8
        if payload.stat().st_size != expected_bytes:
            raise ValueError(f'{payload.name} must contain exactly {expected_bytes} bytes')
        revision = int(meta['revision']) if 'revision' in meta else None
        return time, revision, start, size, payload
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SnapshotLayoutError(f'{arm}/{path.name}: {exc}') from exc


def read_distributed(root, arm, step, producer):
    if arm not in ('baseline', 'candidate') or type(step) is not int or step < 0:
        raise SnapshotLayoutError('Distributed snapshots require arm="baseline" or "candidate" and an accepted step')
    entries = _manifest(root)
    geometry, topology, nranks = _parse_run(root, entries, arm, step)
    arm_dir = root / arm
    if arm_dir.is_symlink() or not arm_dir.is_dir():
        raise SnapshotLayoutError(f'Missing or redirected run arm: {arm}')
    expected = {f'rank-{r}': r for r in range(nranks)}
    paths = {path.name: path for path in _rank_dirs(arm_dir)}
    if set(paths) != set(expected) or any(path.is_symlink() or not path.is_dir() for path in paths.values()):
        raise SnapshotLayoutError(f'{arm}: invalid rank set; missing {sorted(set(expected)-set(paths))}, '
                                  f'unexpected {sorted(set(paths)-set(expected))}; rank directories must be real')
    tiles = [_tile(root, path, expected[name], nranks, arm, step, geometry, topology, entries)
             for name, path in paths.items()]
    events = {(time, revision) for time, revision, *_ in tiles}
    if len(events) != 1:
        raise SnapshotLayoutError(f'{arm}: mixed physical times or state revisions across rank sidecars')
    (time, revision), = events
    # A complete rank set with exact nonempty quotient/remainder boxes proves
    # one owner per node. Validate every tile before allocating or reading lanes.
    arrays = {name: np.empty((geometry.Nx, geometry.Ny), dtype=np.float64) for name, _, _ in SELECTED}
    for _, _, (i, j, _), (nx, ny, _), payload in tiles:
        with payload.open('rb') as stream:
            for name, lane, _ in SELECTED:
                arrays[name][i:i+nx, j:j+ny] = _read_lane(stream, str(payload), lane, nx, ny)
    fields = {name: (('x', 'y'), arrays[name],
                     dict(source_file=f'rank-*/state-{step}.bin', source_lane=lane,
                          field_placement='node', scientific_quantity=role, units_status='code_normalized'))
              for name, lane, role in SELECTED}
    fields['proton_particle_density'][2].update(
        species='proton', population='particle', normalization='sum(weight * CIC shape) / mesh cell volume')
    attrs = dict(geometry._attrs(), **producer, producer='KGlobal Next CUDA', snapshot_layout=DISTRIBUTED_NODE_F64_33_V1,
                 layout_evidence='caller declared audited 33-lane writer contract',
                 producer_identity_evidence='caller supplied for optional revision and digest metadata',
                 mpi_ranks=nranks, topology=topology, accepted=True, run_arm=arm,
                 ownership='exact global coverage by owned rank boxes; ghosts excluded',
                 lz=LENGTHS[2], domain_lengths_evidence='audited writer contract',
                 source_axis_order='field,z,y,x', source_precision='little-endian binary64',
                 source_directory=str(root), event_evidence='manifested rank sidecars and accepted ledgers',
                 state_revision_evidence='not recorded' if revision is None else 'rank sidecars')
    if revision is not None:
        attrs['state_revision'] = revision
    return _nodal_dataset(fields, geometry, attrs, time, step)
