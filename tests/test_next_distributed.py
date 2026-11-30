"""Exercise the public distributed reader with generated uneven ownership."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

from kglobal_analysis.flux import magnetic_flux_2d, magnetic_flux_diagnostics
from kglobal_analysis.geometry import PeriodicNodalGeometry
from kglobal_analysis.next_snapshot import (
    DISTRIBUTED_NODE_F64_33_V1, PERIODIC_NODE_F64_V1, SnapshotLayoutError, read_next_snapshot,
)

INVENTORY = ('Bx By Bz fluid_n fluid_vx fluid_vy fluid_vz Pi Pc nc N hot_proton_n '
             'hot_electron_n hot_proton_h hot_electron_h hot_proton_Ppar hot_proton_Pperp '
             'hot_electron_Ppar hot_electron_Pperp E_parallel M_x M_y M_z F_x F_y F_z '
             'J_x J_y J_z u_x u_y u_z Bmag').split()


class DistributedSnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.arm = self.root/'candidate'
        config = dict(grid=[7, 5, 1], gpu={'topology': [2, 2, 1], 'ranks': 4},
                      order=['baseline', 'candidate'])
        schema = dict(version=1, fields=INVENTORY, observations=[0, 3],
                      layout='float64 little-endian, field-major then z,y,x with x fastest; owned cells only; no record markers')
        (self.root/'configuration.json').write_text(json.dumps(config))
        (self.root/'schema.json').write_text(json.dumps(schema))
        i, j = np.indices((7, 5))
        self.psi = np.sin(2*np.pi*i/7 + 2*np.pi*j/5)
        self.bx = 2 + (np.roll(self.psi, -1, 1)-np.roll(self.psi, 1, 1))/(2*np.pi/5)
        self.by = -3 - (np.roll(self.psi, -1, 0)-np.roll(self.psi, 1, 0))/(4*np.pi/7)
        self.density = 1 + 10*i + j
        for rank in (3, 0, 2, 1):
            path = self.arm/f'rank-{rank}'
            path.mkdir(parents=True)
            x, nx = (4, 3) if rank % 2 else (0, 4)
            y, ny = (3, 2) if rank // 2 else (0, 3)
            (path/'state-3.txt').write_text(
                f'step=3\ntime=.75\nbegin={x} {y} 0\nshape={nx} {ny} 1\n'
                'field_count=33; owned; accepted authority; example\n')
            (path/'identity.txt').write_text(f'backend=Cuda\nrank={rank}\nranks=4\n')
            (path/'accepted.csv').write_text('step,time,health\n3,.75,PASS\n')
            with (path/'state-3.bin').open('wb') as f:
                for lane in range(33):
                    field = {0: self.bx, 1: self.by, 11: self.density}.get(lane, np.full((7, 5), -lane))
                    f.write(field[x:x+nx, y:y+ny].astype('<f8').tobytes(order='F'))
        self.seal()

    def seal(self):
        entries = []
        for path in sorted(self.root.rglob('*')):
            if path.is_file() and path.name != 'output_sha256.txt':
                entries.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ./{path.relative_to(self.root)}")
        (self.root/'output_sha256.txt').write_text('\n'.join(entries)+'\n')

    def read(self):
        return read_next_snapshot(self.root, layout=DISTRIBUTED_NODE_F64_33_V1, arm='candidate', step=3)

    def test_assembly_order_and_range_reads(self):
        positions = []
        original = np.fromfile
        def record(file, **kwargs):
            positions.append((file.tell(), kwargs['count']))
            return original(file, **kwargs)
        with patch('numpy.fromfile', side_effect=record):
            actual = self.read()
        self.assertCountEqual(positions, [(lane*n*8, n) for n in (12, 9, 8, 6) for lane in (0, 1, 11)])
        with patch('kglobal_analysis._next_distributed._rank_dirs',
                   return_value=list(reversed(sorted(self.arm.iterdir())))):
            xr.testing.assert_identical(actual, self.read())
        for name, expected in (('bx', self.bx), ('by', self.by), ('proton_particle_density', self.density)):
            np.testing.assert_array_equal(actual[name], expected)
        self.assertEqual(actual.time.item(), .75)
        self.assertEqual(actual.accepted_step.item(), 3)
        self.assertNotIn('state_revision', actual.attrs)
        self.assertEqual(actual.attrs['state_revision_evidence'], 'not recorded')

    def test_public_flux_across_seams(self):
        ds = self.read()
        geometry = PeriodicNodalGeometry.from_dataset(ds)
        # Exercise the attrs-dropping arithmetic used by older xarray.
        with xr.set_options(keep_attrs=False):
            result = magnetic_flux_diagnostics(ds, geometry=geometry)
            flux = magnetic_flux_2d(ds, geometry=geometry)
        for psi in (flux, result.psi):
            for axis in ('x', 'y'):
                xr.testing.assert_identical(psi[axis].variable, ds[axis].variable)
        np.testing.assert_allclose(result.residual_magnitude, 0, atol=2e-14)
        expected = self.psi + 2*(ds.y.values-ds.y.values.mean())[None, :] + 3*(ds.x.values-ds.x.values.mean())[:, None]
        np.testing.assert_allclose(result.psi, expected, atol=2e-14)
        if importlib.util.find_spec('matplotlib'):
            from matplotlib import pyplot as plt
            from kglobal_analysis.plotting import plot_scalar_map
            figure = plot_scalar_map(ds.proton_particle_density, horizontal='x',
                                     vertical='y', contours=result.psi).figure
            self.addCleanup(plt.close, figure)
            figure.canvas.draw()

    def test_wrong_coverage_and_event_rejected_before_lane_reads(self):
        path = self.arm/'rank-1/state-3.txt'
        initial = path.read_text()
        for content, error in (
            (initial.replace('begin=4', 'begin=3'), 'gap or overlap'),
            (initial.replace('begin=4', 'begin=5'), 'outside the global grid'),
            (initial.replace('step=3', 'step=4'), 'step or physical time'),
            (initial+'arm=baseline\n', 'run arm'),
            (initial+'revision=13\n', 'mixed physical times or state revisions'),
            (initial.replace('time=.75', 'time=.5'), 'accepted ledger'),
        ):
            path.write_text(content)
            self.seal()
            with self.subTest(error=error), patch('numpy.fromfile', side_effect=AssertionError('decoded invalid event')):
                with self.assertRaisesRegex(SnapshotLayoutError, error):
                    self.read()
        path.write_text(initial)
        self.seal()
        path.write_text(initial+'arm=baseline\n')
        with self.assertRaisesRegex(SnapshotLayoutError, 'Metadata hash mismatch'):
            self.read()

    def test_missing_rank_and_truncated_file(self):
        tile = self.arm/'rank-3'
        (tile/'state-3.bin').write_bytes(b'')
        with self.assertRaisesRegex(SnapshotLayoutError, 'exactly .* bytes'):
            self.read()
        tile.rename(self.root/'removed')
        with self.assertRaisesRegex(SnapshotLayoutError, 'missing .*rank-3'):
            self.read()

    def test_layout_requires_the_corresponding_directory_metadata(self):
        with self.assertRaisesRegex(SnapshotLayoutError, 'single-rank layout requires state.json'):
            read_next_snapshot(self.root, layout=PERIODIC_NODE_F64_V1)
        with self.assertRaisesRegex(SnapshotLayoutError, 'distributed layout requires output_sha256.txt'):
            read_next_snapshot(self.arm/'rank-0', layout=DISTRIBUTED_NODE_F64_33_V1,
                               arm='candidate', step=3)
