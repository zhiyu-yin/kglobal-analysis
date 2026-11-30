"""CPU producer compatibility through the public readers and workflows."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import kglobal_analysis as kga
from kglobal_analysis.derived import DerivedSemanticsError
from kglobal_analysis.flux import magnetic_flux_diagnostics
from kglobal_analysis.geometry import GeometryError, attach_movie_geometry
from test_energy import LOG
from test_geometry_flux import PARAM, derivative


CPU = '5362eaf54d7b7c71792ca6aa96673b8e334e7bd3'
OLD_WRITER = '7c7942ae0f419e1f3fb5cabb9ccc634b7331372d'
OLD_REDUCER = 'ad7e8ecbae2d52d2928ca1352c0d608b7528900b'


class CPUCompatibilityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.param = PARAM.replace('initrecon', 'initreconuneven')
        self.param = self.param.replace('lx 4.', 'lx 8.').replace('ly 9.', 'ly 6.')
        self.param += '#define m_e .04\n#define relativistic\n'
        (self.root / 'param').write_text(self.param)
        self.psi = np.outer([0, 2, 4, 2, 0, -2, -4, -2], [0, 2, 2, 0, -2, -2])
        self.fields = dict(bx=derivative(self.psi, 1, 1.), by=-derivative(self.psi, 0, 1.),
                           nih=np.full((8, 6), 3), epar=np.arange(48).reshape(8, 6))
        for name, values in self.fields.items():
            (self.root / f'movie.{name}.005').write_bytes(values.astype('<i2').tobytes(order='F'))
        (self.root / 'movie.log.005').write_text('-32768 32767\n' * 18)
        (self.root / 'p3d.stdout.005').write_text('movie output, t= 5.05\n')

    def test_public_uneven_map_orientation_and_residual(self):
        case = kga.KGlobalCase(self.root)
        geometry = case.movie_geometry()
        self.assertEqual(geometry.init_scheme, 'initreconuneven')
        self.assertEqual(geometry.Nz, 1)
        workflow = kga.particle_map_series(case, 'number_density', species='ion')
        frame = workflow.isel(time=0).compute(scheduler='synchronous')
        self.assertEqual(frame.time.item(), 5.05)
        self.assertEqual(frame.psi.dims, ('x', 'y'))
        for obj in (frame, frame.field, frame.psi):
            self.assertEqual(obj.attrs['init_scheme'], 'initreconuneven')
        np.testing.assert_array_equal(frame.x, np.arange(8) + .5)
        np.testing.assert_array_equal(frame.y, np.arange(6) + .5)
        np.testing.assert_array_equal(frame.field, 3)
        np.testing.assert_allclose(frame.psi, self.psi, atol=1e-13)
        source = case.movie_dataset(['bx', 'by'], byteorder='little')
        attached = attach_movie_geometry(source, geometry)
        self.assertEqual(attached.bx.attrs['init_scheme'], 'initreconuneven')
        diagnostics = magnetic_flux_diagnostics(attached, geometry=geometry)
        np.testing.assert_allclose(diagnostics.residual_magnitude.compute(), 0, atol=1e-13)

    def test_uneven_keeps_geometry_and_relativistic_gates(self):
        case = kga.KGlobalCase(self.root)
        self.assertTrue(case.particle_moment_profile().relativistic)
        for key in ('parallel_pressure', 'total_temperature'):
            with self.assertRaises(DerivedSemanticsError):
                kga.particle_quantity_series(case, key, species='ion')
        with self.assertRaises(DerivedSemanticsError):
            kga.firehose_series(case)
        for change in ('#define boundary_condition gem_reconnection\n', '#define pez 2\n'):
            (self.root / 'param').write_text(self.param + change)
            with self.assertRaises(GeometryError):
                kga.KGlobalCase(self.root).movie_geometry()

    def test_epar_writer_provenance_survives_selection(self):
        for revision, definition in ((None, 'unknown'), ('unverified', 'unknown'),
                                     (CPU, 'epar'), (OLD_WRITER, 'eparmovie_with_hyperviscosity')):
            with self.subTest(revision=revision):
                case = kga.KGlobalCase(self.root, writer_revision=revision)
                ds = case.movie_dataset(['bx', 'epar'], byteorder='little')
                self.assertNotIn('epar_definition', ds.bx.attrs)
                lazy = ds.epar.isel(time=0).compute()
                eager = case.movie('epar', byteorder='little').read_frame_xarray(0)
                for data in (lazy, eager):
                    self.assertEqual(data.attrs['epar_definition'], definition)
                    self.assertEqual(data.attrs.get('writer_revision'), revision)
                    if revision is not None:
                        self.assertEqual(data.attrs['writer_revision_evidence'], 'caller supplied')
                    np.testing.assert_array_equal(data, self.fields['epar'])

    def test_energy_provenance_is_per_read_and_independent_of_writer(self):
        values = tuple(range(201))
        (self.root / 'xenergylog.016').write_text('\n'.join(map(str, values)))
        (self.root / 'vd2dgyro.016').write_text(LOG)
        case = kga.KGlobalCase(self.root, writer_revision=CPU)
        for revision, definition in (
            (None, 'unknown'), ('unverified', 'unknown'),
            (CPU, 'guiding_center_kinetic_plus_exb_drift'),
            ('9c6eb2566d9c8aedd127a3c5f9cf06fc2bc6e1fd', 'guiding_center_kinetic_plus_exb_drift'),
            (OLD_REDUCER, 'guiding_center_kinetic_without_exb_drift'),
        ):
            with self.subTest(revision=revision):
                spectrum = case.energy_spectrum('electron', checkpoint='016', reducer_revision=revision)
                self.assertEqual(spectrum.storage_values, values)
                self.assertEqual(spectrum.energy_definition, definition)
                data = spectrum.to_xarray()
                self.assertEqual(data.attrs['energy_definition'], definition)
                self.assertEqual(data.attrs.get('reducer_revision'), revision)
                if revision is not None:
                    self.assertEqual(data.attrs['reducer_revision_evidence'], 'caller supplied')
                np.testing.assert_array_equal(data, values[1:])
