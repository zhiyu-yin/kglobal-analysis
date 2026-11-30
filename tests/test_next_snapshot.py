"""Synthetic tests for the experimental native snapshot public APIs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from kglobal_analysis.flux import magnetic_flux_2d, magnetic_flux_diagnostics
from kglobal_analysis.geometry import GeometryError, PeriodicNodalGeometry
from kglobal_analysis.next_snapshot import PERIODIC_NODE_F64_V1, SnapshotLayoutError, read_next_snapshot


class NextSnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.state = dict(case='example', accepted=True, step=7, time=.125, revision=29,
                          backend='Cuda', mpi_ranks=1, shape=[7, 5, 1], lengths=[7, 10, 1],
                          centering='periodic nodes; i-fastest field-major')
        self.write_state()
        i, j = np.indices((7, 5))
        self.psi = np.sin(2*np.pi*i/7) * np.cos(2*np.pi*j/5)
        self.bx = 2 + (np.roll(self.psi, -1, 1) - np.roll(self.psi, 1, 1)) / 4
        self.by = -3 - (np.roll(self.psi, -1, 0) - np.roll(self.psi, 1, 0)) / 2
        self.density = 10*i + j + 1
        for file, count, fields in (
            ('grid.f64', 8, {5: self.bx, 6: self.by}),
            ('products.f64', 130, {0: self.density}),
        ):
            with (self.path / file).open('wb') as stream:
                for lane in range(count):
                    data = fields.get(lane, np.full((7, 5), -lane-100))
                    stream.write(np.asarray(data, dtype='<f8').tobytes(order='F'))

    def write_state(self, **changes):
        (self.path / 'state.json').write_text(json.dumps({**self.state, **changes}))

    def read(self, **kw):
        return read_next_snapshot(self.path, layout=PERIODIC_NODE_F64_V1, **kw)

    def test_lanes_coordinates_and_provenance(self):
        result = self.read(source_manifest_sha256='a'*64, executable_sha256='b'*64)
        self.assertEqual(result.time.item(), .125)
        self.assertEqual(result.accepted_step.item(), 7)
        self.assertEqual(result.attrs['source_manifest_sha256'], 'a'*64)
        self.assertEqual(result.attrs['executable_sha256'], 'b'*64)
        self.assertEqual(result.attrs['producer_git_revision'], 'unknown')
        self.assertEqual(result.attrs['state_revision'], 29)
        self.assertNotIn('init_scheme', result.attrs)
        self.assertEqual(result.proton_particle_density.dims, ('x', 'y'))
        self.assertEqual(result.proton_particle_density.attrs['population'], 'particle')
        self.assertEqual(result.proton_particle_density.sel(x=4, y=6).item(), 44)
        np.testing.assert_array_equal(result.x, np.arange(7))
        np.testing.assert_array_equal(result.y, 2*np.arange(5))
        for name, expected in [('bx', self.bx), ('by', self.by),
                               ('proton_particle_density', self.density)]:
            np.testing.assert_array_equal(result[name], expected)

    def test_flux_mean_and_nodal_contract(self):
        result = self.read()
        geometry = PeriodicNodalGeometry.from_dataset(result)
        flux = magnetic_flux_2d(result, geometry=geometry)
        self.assertAlmostEqual(flux.mean_bx.item(), 2)
        self.assertAlmostEqual(flux.mean_by.item(), -3)
        expected = self.psi + 2*(result.y.values-4)[None, :] + 3*(result.x.values-3)[:, None]
        np.testing.assert_allclose(flux, expected, atol=1e-13)
        diagnostics = magnetic_flux_diagnostics(result, geometry=geometry)
        np.testing.assert_allclose(diagnostics.residual_magnitude, 0, atol=1e-13)
        shifted = result.assign_coords(x=result.x + .5)
        with self.assertRaisesRegex(GeometryError, 'Conflicting x coordinates'):
            PeriodicNodalGeometry.from_dataset(shifted)

    def test_reject_layouts_before_reading_lanes(self):
        with patch('numpy.fromfile', side_effect=AssertionError('decoded invalid input')):
            with self.assertRaisesRegex(SnapshotLayoutError, 'Unsupported layout'):
                read_next_snapshot(self.path, layout='unknown')
            for changes in (dict(mpi_ranks=2), dict(shape=[7, 5, 4]), dict(accepted=False),
                            dict(centering='cell centers'), dict(begin=[1, 0, 0]),
                            dict(owned_shape=[4, 5, 1]), dict(periodic=[True, False, True]),
                            dict(time=float('nan')), dict(lengths=[7, 0, 1])):
                self.write_state(**changes)
                with self.subTest(changes=changes), self.assertRaises(SnapshotLayoutError):
                    self.read()
            self.write_state()
            (self.path / 'products.f64').write_bytes(b'')
            with self.assertRaisesRegex(SnapshotLayoutError, 'expected exactly'):
                self.read()

    def test_zero_time_preflight_metadata(self):
        for key in ('mpi_ranks', 'accepted', 'centering'):
            self.state.pop(key)
        self.write_state(time=0, step=0, grid_centering='periodic nodes, field-major i-fastest',
                         api='MPI endpoint', observation='accepted t=0 before half stabilization',
                         steps_executed=0, products_components=130)
        self.assertEqual(self.read().attrs['snapshot_metadata_schema'], 'zero-time-preflight')
        self.assertEqual(self.read().accepted_step.item(), 0)
