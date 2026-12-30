"""The Electron Density / ESP window: settings of each kind, drawing, and refusals."""

import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gui_harness

A = gui_harness.load_isolated("density_analysis")
E = gui_harness.load_isolated("esp")
D = gui_harness.load_isolated("density")
V = gui_harness.load_isolated("esp_view")


def _data(**changes):
    """One s function on a hydrogen-like atom pair, two electrons."""
    data = {
        "atoms": ["H", "H"],
        "coords": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "atomic_numbers": [1, 1],
        "nuclear_charges": [1.0, 1.0],
        "mo_coeffs": {
            "0_alpha": {"spin": "alpha", "occ": 1.0, "coeffs": [{"coeff": 1.0}]},
            "0_beta": {"spin": "beta", "occ": 1.0, "coeffs": [{"coeff": 1.0}]},
        },
        "orbital_energies": [{"occ": 1.0}, {"occ": 1.0}],
    }
    data.update(changes)
    return data


def _engine(exponent=0.8):
    """One normalized s Gaussian at the origin."""
    return gui_harness.load_isolated("mo_engine").BasisSetEngine(
        [
            {
                "type": 0,
                "center": np.zeros(3),
                "exps": np.array([exponent]),
                "coeffs": np.array([1.0]),
                "cartesian": False,
            }
        ]
    )


class _Molecule:
    """What an RDKit molecule says about its atoms' positions."""

    def __init__(self, coords):
        self.coords = coords

    def GetNumConformers(self):
        return 1

    def GetConformer(self):
        return self

    def GetPositions(self):
        return np.array(self.coords, dtype=float)


def _grid(values):
    """A cubic grid of density *values*, x running fastest as in a structured grid."""
    values = np.asarray(values, dtype=float)
    return MagicMock(
        dimensions=values.shape[::-1], point_data={"values": values.ravel()}
    )


class _Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for name in ("CubeVisualizer", "draw_potential", "clear_potential"):
            patcher = patch.object(A, name)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        patcher = patch.object(A, "__file__", os.path.join(self.tmp, "x.py"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.CubeVisualizer.return_value.load_file.return_value = True
        self.CubeVisualizer.return_value.current_grid = _grid(np.zeros((3, 3, 3)))

    def _dialog(self, **changes):
        host = MagicMock()
        host.parser.data = _data(**changes)
        host.mw.current_mol = _Molecule(host.parser.data["coords"])
        host.mw.plotter.actors = {}
        host.parser.filename = os.path.join(self.tmp, "job.molden")
        dialog = A.DensityDialog.__new__(A.DensityDialog)
        with patch.object(A.QDialog, "__init__", lambda self, *a: None):
            A.DensityDialog.__init__(dialog, host)
        return dialog

    def _select(self, dialog, kind):
        dialog.on_kind_selected([k for k, _label in dialog.kinds].index(kind))


class TestSettings(_Case):
    def test_each_kind_has_its_own_isovalue(self):
        dialog = self._dialog()
        self.assertAlmostEqual(dialog.spin_iso.value(), 0.02)
        dialog.spin_iso.setValue(0.03)
        self._select(dialog, A.SPIN)
        self.assertAlmostEqual(dialog.spin_iso.value(), 0.005)
        self._select(dialog, A.POTENTIAL)
        self.assertAlmostEqual(dialog.spin_iso.value(), 0.002)
        self._select(dialog, A.ELECTRON)
        self.assertAlmostEqual(dialog.spin_iso.value(), 0.03)

    def test_settings_are_saved(self):
        dialog = self._dialog()
        self._select(dialog, A.SPIN)
        dialog.spin_iso.setValue(0.0012)
        dialog.closeEvent(MagicMock())
        again = self._dialog()
        self.assertAlmostEqual(again.settings[A.SPIN]["iso"], 0.0012)
        self.assertAlmostEqual(again.settings[A.ELECTRON]["iso"], 0.02)

    def test_the_default_colormap_is_red_where_negative(self):
        self.assertEqual(A.DEFAULTS[A.POTENTIAL]["cmap"], "jet_r")

    def test_spin_density_is_offered_only_with_beta_orbitals(self):
        self.assertIn(A.SPIN, dict(self._dialog().kinds))
        restricted = {"0": {"spin": "restricted", "occ": 2.0, "coeffs": []}}
        self.assertNotIn(A.SPIN, dict(self._dialog(mo_coeffs=restricted).kinds))


class TestDrawing(_Case):
    def _with_potential(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        dialog.results[A.POTENTIAL] = {
            "path": "a.cube",
            "iso": 0.002,
            "surface": "surface",
            "values": np.array([-0.05, 0.02]),
            "source": (1, 2, 3),
            "digest": "abc",
            "made": {"grid": 60, "margin": 4.0},
        }
        dialog.fit_range()
        return dialog

    def test_density_is_drawn_at_the_isovalue_shown(self):
        dialog = self._dialog()
        dialog.results[A.ELECTRON] = "a.cube"
        dialog.spin_iso.setValue(0.04)
        dialog.redraw()
        args, kwargs = self.CubeVisualizer.return_value.show_iso.call_args
        self.assertAlmostEqual(args[0], 0.04)
        self.assertEqual(kwargs["color_p"], "#2e8b8b")

    def test_potential_range_is_fitted_to_the_surface(self):
        dialog = self._with_potential()
        self.assertEqual(self.draw_potential.call_args[0][3], (-0.05, 0.02))
        self.assertIn("-0.0500 to 0.0200 a.u.", dialog.lbl_result.text())
        self.assertIn("-31.4 to 12.6 kcal/mol", dialog.lbl_result.text())
        self.assertIn("occupations: 0", dialog.lbl_result.text())

    def test_one_value_on_the_whole_surface_still_gets_a_range(self):
        """The potential around a single closed-shell atom depends on r only."""
        dialog = self._with_potential()
        dialog.results[A.POTENTIAL]["values"] = np.array([0.00255, 0.00263])
        dialog.fit_range()
        low, high = self.draw_potential.call_args[0][3]
        self.assertLess(low, 0.0026)
        self.assertGreater(high, 0.0026)

    def test_reversed_range_is_refused(self):
        dialog = self._with_potential()
        self.draw_potential.reset_mock()
        dialog.spin_vmin.setValue(1.0)
        dialog.redraw()
        self.draw_potential.assert_not_called()

    def test_another_isovalue_computes_the_potential_there(self):
        dialog = self._with_potential()
        dialog._map_potential = MagicMock()
        dialog._isovalue_entered()
        dialog._map_potential.assert_not_called()
        dialog.spin_iso.setValue(0.004)
        dialog._isovalue_entered()
        dialog._map_potential.assert_called_once_with("a.cube", (1, 2, 3), "abc")
        # Not with orbitals of before and nuclei of after a reload.
        dialog._coords[A.POTENTIAL] = np.array(dialog._data["coords"]) + 0.5
        dialog.spin_iso.setValue(0.005)
        dialog._isovalue_entered()
        dialog._map_potential.assert_called_once()

    def test_changing_the_kind_clears_the_picture(self):
        dialog = self._with_potential()
        self.clear_potential.reset_mock()
        self._select(dialog, A.ELECTRON)
        self.clear_potential.assert_called_once()


class TestReuse(_Case):
    def setUp(self):
        super().setUp()
        self.cube = os.path.join(self.tmp, "job_electron_density.cube")

    def _stamp(self, digest="abc", grid=60, margin="4.0", version="6.5.0", path=None):
        with open(path or self.cube, "w", encoding="utf-8") as fh:
            fh.write(
                f"Molden Analyzer Cube File: MO Electron density [{digest}]\n"
                f"Molden Analyzer v{version} grid={grid} margin={margin}\n"
            )

    def test_cube_is_reused_for_the_same_density_whatever_made_it(self):
        dialog = self._dialog()
        self.assertFalse(dialog._cube_reusable(self.cube, "abc"))
        self._stamp()
        self.assertTrue(dialog._cube_reusable(self.cube, "abc"))
        for changed in ({"grid": 40}, {"margin": "3.0"}, {"version": "1.0.0"}):
            with self.subTest(changed=changed):
                self._stamp(**changed)
                self.assertTrue(dialog._cube_reusable(self.cube, "abc"))
        # Another molecule, geometry or set of orbitals.
        self._stamp(digest="abd")
        self.assertFalse(dialog._cube_reusable(self.cube, "abc"))

    def test_the_grid_of_the_result_is_shown(self):
        dialog = self._dialog()
        self._stamp(grid=60)
        dialog.spin_margin.setValue(4.0)
        dialog.spin_pts.setValue(60)
        dialog.results[A.ELECTRON] = self.cube
        dialog.redraw()
        self.assertTrue(dialog.lbl_result.text().endswith("Grid: 60 pts, margin 4 Å."))
        for change in (dialog.spin_pts, dialog.spin_margin):
            before = change.value()
            change.setValue(before + 2)
            change.valueChanged.emit(before + 2)
            self.assertIn("60 pts", dialog.lbl_result.text())
            self.assertIn("Press Regenerate", dialog.lbl_result.text())
            change.setValue(before)
            change.valueChanged.emit(before)
            self.assertNotIn("Press Regenerate", dialog.lbl_result.text())

    def _calculate(self, dialog, button, finish=True):
        """Click *button* with the numerics replaced; the texts of the runs started."""
        texts = []

        def run(worker, text, done, part=None):
            texts.append(text)
            if part is not None:
                self._stamp(path=part, grid=dialog.spin_pts.value())
            if finish:
                done()

        surface = MagicMock(points=np.zeros((2, 3)))
        with (
            patch.object(A.DensityDialog, "get_engine", return_value=_engine()),
            patch.object(
                dialog,
                "_cube_file",
                side_effect=lambda name: os.path.join(self.tmp, f"job_{name}.cube"),
            ),
            patch.object(dialog, "_normalised", return_value=True) as self.checked,
            patch.object(A, "fingerprint", return_value="abc"),
            patch.object(A, "CalcWorker"),
            patch.object(A, "density_surface", return_value=surface),
            patch.object(A, "PotentialWorker") as worker,
            patch.object(dialog, "_run", side_effect=run),
        ):
            worker.return_value.values = np.array([-0.1, 0.1])
            worker.return_value.points = np.ones((2, 3))
            button.clicked.emit()
        return texts

    def test_only_regenerate_replaces_a_saved_density(self):
        dialog = self._dialog()
        self._stamp(version="1.0.0", grid=40)
        dialog.spin_pts.setValue(80)
        self.assertEqual(self._calculate(dialog, dialog.btn_calculate), [])
        self.assertIn("Grid: 40 pts", dialog.lbl_result.text())
        self.checked.assert_called_once()
        self.assertEqual(len(self._calculate(dialog, dialog.btn_regenerate)), 1)
        self.assertIn("Grid: 80 pts", dialog.lbl_result.text())

    def test_a_stopped_run_leaves_the_saved_density(self):
        dialog = self._dialog()
        self._stamp(grid=40)
        self._calculate(dialog, dialog.btn_regenerate, finish=False)
        self.assertEqual(A.read_generation_settings(self.cube)["grid"], 40)

    def test_regenerate_calculates_density_and_potential(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        dialog.spin_iso.setValue(0.002)
        first = self._calculate(dialog, dialog.btn_calculate)
        self.assertEqual(len(first), 2)
        self.assertEqual(self._calculate(dialog, dialog.btn_calculate), [])
        other = os.path.join(self.tmp, "job_potential_0.01.npz")
        shutil.copy(os.path.join(self.tmp, "job_potential_0.002.npz"), other)
        self.assertEqual(self._calculate(dialog, dialog.btn_regenerate), first)
        self.assertFalse(os.path.exists(other))
        self.assertTrue(os.path.exists(other.replace("0.01", "0.002")))

    def test_the_potential_keeps_a_density_of_its_own(self):
        dialog = self._dialog()
        self._stamp(grid=40)
        self._select(dialog, A.POTENTIAL)
        self._calculate(dialog, dialog.btn_calculate)
        self.assertEqual(A.read_generation_settings(self.cube)["grid"], 40)
        path = dialog.results[A.POTENTIAL]["path"]
        self.assertTrue(path.endswith("job_potential_density.cube"))

    def test_the_label_keeps_the_grid_of_the_surface_drawn(self):
        """The cube on disk may be a newer one after a cancelled run."""
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        dialog.spin_pts.setValue(60)
        self._calculate(dialog, dialog.btn_calculate)
        self._stamp(path=dialog.results[A.POTENTIAL]["path"], grid=30)
        dialog.spin_opacity.setValue(0.3)
        dialog.redraw()
        self.assertIn("Grid: 60 pts", dialog.lbl_result.text())

    def test_a_click_that_ends_the_typing_is_not_overtaken(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        self._calculate(dialog, dialog.btn_calculate)
        dialog.spin_iso.setValue(0.05)
        with patch.object(dialog, "_map_potential") as start:
            with patch.object(dialog.btn_regenerate, "isDown", lambda: True):
                dialog._isovalue_entered()
            start.assert_not_called()
            dialog._isovalue_entered()
            start.assert_called_once()

    def test_an_unreadable_density_is_not_called_empty(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        with (
            patch.object(A, "density_surface", side_effect=ValueError("cut")),
            patch.object(A.QMessageBox, "warning") as warning,
        ):
            dialog._map_potential("job_potential_density.cube", (1, 2, 3), "abc")
        self.assertIn("Press Regenerate", warning.call_args[0][2])

    def test_both_workers_say_cancelled_alike(self):
        view = gui_harness.load_isolated("esp_view")
        self.assertEqual(
            view.CANCELLED, gui_harness.load_isolated("mo_engine").CANCELLED
        )

    def test_potential_is_reused_only_for_the_same_density_and_points(self):
        dialog = self._dialog()
        path = os.path.join(self.tmp, "job_potential.npz")
        points, values = np.arange(6.0).reshape(2, 3), np.array([0.1, 0.2])
        moved = points + 0.01
        self.assertIsNone(dialog._saved_potential(path, points, "abc"))
        dialog._save_potential(path, points, moved, values, "abc")
        saved = dialog._saved_potential(path, points, "abc")
        np.testing.assert_array_equal(saved[0], moved)
        np.testing.assert_array_equal(saved[1], values)
        self.assertIsNone(dialog._saved_potential(path, points, "abd"))
        self.assertIsNone(dialog._saved_potential(path, points + 1e-6, "abc"))
        with patch.object(dialog, "_charges", return_value=np.array([1.0, 2.0])):
            self.assertIsNone(dialog._saved_potential(path, points, "abc"))
        # Earlier versions kept the contour as it was.
        charges = dialog._charges()
        np.savez(path, digest="abc", charges=charges, points=points, values=values)
        self.assertIsNone(dialog._saved_potential(path, points, "abc"))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("damaged")
        self.assertIsNone(dialog._saved_potential(path, points, "abc"))

    def test_digest_follows_everything_the_density_depends_on(self):
        density = gui_harness.load_isolated("density")
        engine = _engine()
        base = (engine, np.ones((1, 1)), [2.0], ["H"], [[0.0, 0.0, 0.0]])
        first = density.fingerprint(*base)
        self.assertEqual(first, density.fingerprint(*base))
        for k, other in (
            (0, _engine(0.9)),
            (1, np.full((1, 1), 0.5)),
            (2, [1.0]),
            (3, ["He"]),
            (4, [[0.0, 0.0, 0.1]]),
        ):
            with self.subTest(argument=k):
                changed = [*base[:k], other, *base[k + 1 :]]
                self.assertNotEqual(first, density.fingerprint(*changed))

    def test_each_isovalue_has_a_potential_file_beside_the_cube(self):
        folder = os.path.join(self.tmp, "potential_density_runs")
        os.makedirs(folder)
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        dialog._run = lambda worker, _text, done: done()
        surfaces = [MagicMock(points=np.zeros((1, 3))) for _ in range(3)]
        with (
            patch.object(A, "density_surface", side_effect=surfaces),
            patch.object(A, "PotentialWorker") as worker,
        ):
            worker.return_value.values = np.array([0.1])
            worker.return_value.points = np.ones((1, 3))
            path = os.path.join(folder, "job_potential_density.cube")
            for isovalue in (0.002, 0.0004, 0.002):
                dialog.spin_iso.setValue(isovalue)
                dialog._map_potential(path, (1, 2, 3), "abc")
        self.assertEqual(worker.call_count, 2)  # the first one was saved
        for surface in surfaces:
            np.testing.assert_array_equal(surface.points, np.ones((1, 3)))
        self.assertEqual(
            sorted(os.listdir(folder)),
            ["job_potential_0.0004.npz", "job_potential_0.002.npz"],
        )


class TestOuterSurface(unittest.TestCase):
    """The valence density has a small shell in the core of an ECP atom."""

    def _kept(self, pieces, coords):
        ball = np.vstack([np.eye(3), -np.eye(3)])
        points = np.vstack([np.add(c, r * ball) for c, r in pieces])
        keep = V.outside_cores(points, np.repeat(np.arange(len(pieces)), 6), coords)
        return keep.reshape(-1, 6).all(axis=1).tolist()

    def test_shell_in_the_core_is_dropped(self):
        pieces = [((0, 0, 0), 2.5), ((0, 0, 0), 0.18), ((9, 0, 0), 1.0)]
        self.assertEqual(
            self._kept(pieces, [[0, 0, 0], [9, 0, 0]]), [True, False, True]
        )

    def test_separate_molecules_cavities_and_small_atoms_stay(self):
        pieces = [((0, 0, 0), 5.0), ((0, 0, 0), 2.0), ((9, 0, 0), 0.3)]
        self.assertEqual(self._kept(pieces, [[3.5, 0, 0], [9, 0, 0]]), [True] * 3)


def _heavy_atom(isovalue):
    """An ECP atom whose density falls below *isovalue* within 1.4 Bohr of it.

    One contracted s function with a node-free hollow, as the 6s of bismuth has where
    the potential replaces 78 electrons.
    """
    engine = gui_harness.load_isolated("mo_engine").BasisSetEngine(
        [
            {
                "type": 0,
                "center": np.zeros(3),
                "exps": np.array([0.25, 0.45]),
                "coeffs": np.array([1.0, -0.64]),
                "cartesian": False,
            }
        ]
    )
    matrix = np.ones((1, 1)) / np.sqrt(D.orbital_norms(engine, np.ones((1, 1))))
    source = (engine, matrix, [2.0])
    return D.ValenceDensity(source, ["Bi"], [5.0], np.zeros((1, 3)))


class TestCoreHoles(unittest.TestCase):
    """The density surface around the core that an ECP replaces."""

    ISO = 0.02

    def setUp(self):
        self.atom = _heavy_atom(self.ISO)
        # Steps that differ, and a corner that is off centre.
        self.shape = (61, 51, 41)
        self.low = np.array([-9.0, -8.0, -7.0])
        self.steps = np.array([17.5, 16.5, 15.5]) / (np.array(self.shape) - 1)
        axes = [l + s * np.arange(n) for l, s, n in zip(self.low, self.steps, self.shape)]
        grid = np.meshgrid(*axes, indexing="ij")
        self.points = np.column_stack([g.ravel(order="F") for g in grid])

    def test_a_hole_wider_than_the_old_limit_is_filled(self):
        radius = V._core_hole_radius(self.atom, np.zeros(3), self.ISO)
        self.assertGreater(radius * V.BOHR_TO_ANG, 0.6)
        rho = self.atom.density(self.points)
        before = rho.copy()
        V._fill_core_holes(
            rho, self.low, self.steps, self.shape, self.atom, self.ISO
        )
        away = np.linalg.norm(self.points, axis=1)
        self.assertTrue((before[away < 0.5 * radius] < self.ISO).any())
        self.assertTrue((rho[away < radius] >= self.ISO).all())
        outside = away > radius
        np.testing.assert_array_equal(rho[outside], before[outside])

    def test_only_atoms_without_their_core_count(self):
        self.assertEqual(self.atom.missing_cores(), [0])
        source = (_engine(), np.ones((1, 1)), [2.0])
        for symbol, charge, missing in (("H", 1.0, []), ("Na", 1.0, [0]), ("X", 0, [])):
            with self.subTest(symbol=symbol):
                atom = D.ValenceDensity(source, [symbol], [charge], np.zeros((1, 3)))
                self.assertEqual(atom.missing_cores(), missing)

    def test_gradient(self):
        points = np.array([[0.3, -0.2, 0.9], [2.0, 1.0, 0.0]])
        rho, slope = self.atom.gradient(points)
        np.testing.assert_allclose(rho, self.atom.density(points))
        for k in range(3):
            step = np.zeros(3)
            step[k] = 1e-4
            exact = (self.atom.density(points + step) - self.atom.density(points)) / 1e-4
            np.testing.assert_allclose(slope[:, k], exact, atol=1e-4)


class TestOntoTheIsosurface(unittest.TestCase):
    """The potential belongs to the isosurface, whatever the grid."""

    ISO = 0.002

    def setUp(self):
        engine = _engine()
        matrix = np.ones((1, 1)) / np.sqrt(D.orbital_norms(engine, np.ones((1, 1))))
        self.source = (engine, matrix, [2.0])
        rays = np.vstack([np.eye(3), -np.eye(3), np.ones((1, 3)) / np.sqrt(3.0)])
        # As far outside of the isosurface as the contour of a coarse grid.
        radius = np.linspace(0.0, 6.0, 6001)
        rho = self._density(np.outer(radius, rays[0]))
        self.radius = radius[np.flatnonzero(rho >= self.ISO)[-1]]
        self.points = rays * (self.radius + np.linspace(0.05, 0.2, 7))[:, None]

    def _density(self, points):
        return D.DensityEngine(*self.source).evaluate_mo_on_grid(None, points)

    def _worker(self, spacing=0.4):
        contour = self.points * V.BOHR_TO_ANG
        return V.PotentialWorker(
            self.source, [2.0], np.zeros((1, 3)), contour, self.ISO, spacing
        )

    def test_the_vertices_are_moved_before_the_potential(self):
        self.assertLess(self._density(self.points).max(), 0.95 * self.ISO)
        worker = self._worker()
        worker.run()
        points = worker.points / V.BOHR_TO_ANG
        np.testing.assert_allclose(self._density(points), self.ISO, rtol=1e-3)
        potential = E.ElectrostaticPotential(*self.source, [2.0], np.zeros((1, 3)))
        np.testing.assert_allclose(worker.values, potential.evaluate(points))
        # The same distance from a spherical atom, so the same potential.
        self.assertLess(np.ptp(worker.values), 1e-3 * np.abs(worker.values).max())

    def test_a_vertex_is_not_moved_further_than_a_voxel(self):
        worker = self._worker(spacing=0.1 * V.BOHR_TO_ANG)
        worker.run()
        moved = np.abs(worker.points / V.BOHR_TO_ANG - self.points).max(axis=1) > 1e-9
        self.assertEqual(moved.tolist(), [True, True, True] + [False] * 4)

    def test_cancel_stops_the_moving(self):
        worker = self._worker()
        worker.cancel()
        worker.finished_sig = MagicMock()
        worker.run()
        worker.finished_sig.emit.assert_called_once_with(False, V.CANCELLED)
        self.assertIsNone(worker.values)


class TestClippedSurface(_Case):
    def test_a_surface_that_reaches_a_face_of_the_grid(self):
        rho = np.zeros((4, 5, 6))
        rho[1:3, 1:4, 1:5] = 1.0
        self.assertFalse(D.reaches_edge(rho.ravel(), (6, 5, 4), 0.5))
        for cell in ((0, 2, 2), (3, 2, 2), (1, 0, 2), (1, 4, 2), (1, 2, 0), (1, 2, 5)):
            with self.subTest(cell=cell):
                cut = rho.copy()
                cut[cell] = 0.5
                self.assertTrue(D.reaches_edge(cut.ravel(), (6, 5, 4), 0.5))

    def test_the_potential_is_not_computed_on_it(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        with (
            patch.object(V, "CubeVisualizer") as cube,
            patch.object(A, "density_surface", V.density_surface),
            patch.object(A, "ClippedSurfaceError", V.ClippedSurfaceError),
            patch.object(A, "PotentialWorker") as worker,
            patch.object(A.QMessageBox, "warning") as warning,
        ):
            cube.return_value.current_grid = _grid(np.ones((3, 3, 3)))
            dialog._map_potential("a.cube", (1, 2, 3), "abc")
            dialog._isovalue_entered()
        worker.assert_not_called()
        warning.assert_called_once()
        self.assertIn("Increase the margin", warning.call_args[0][2])

    def test_a_density_picture_says_that_it_is_cut_off(self):
        dialog = self._dialog()
        dialog.results[A.ELECTRON] = "a.cube"
        dialog.redraw()
        self.assertNotIn("cut off", dialog.lbl_result.text())
        self.CubeVisualizer.return_value.current_grid = _grid(np.ones((3, 3, 3)))
        dialog.redraw()
        self.assertIn("cut off", dialog.lbl_result.text())


class TestFollowingTheHost(_Case):
    def setUp(self):
        super().setUp()
        self.dialog = self._dialog()
        self.mw = self.dialog.parent_dlg.mw
        self.show = self.CubeVisualizer.return_value.show_iso
        self.show.side_effect = lambda *a, **k: self.mw.plotter.actors.update(
            {f"{A._PREFIX}_p": 1}
        )
        self.dialog.results[A.ELECTRON] = "a.cube"
        self.dialog.redraw()
        self.show.reset_mock()

    def _tick(self):
        self.dialog.follow_host()
        return self.show.call_count

    def test_the_picture_comes_back_after_a_redraw_of_the_host(self):
        self.assertEqual(self._tick(), 0)
        self.mw.plotter.actors.clear()
        self.assertEqual(self._tick(), 1)
        self.assertEqual(self._tick(), 1)

    def test_it_is_not_drawn_on_another_structure(self):
        shown = self.mw.current_mol
        for other in (None, _Molecule([[0.0, 0.0, 0.0]]), _Molecule(np.ones((2, 3)))):
            with self.subTest(other=other):
                self.show.reset_mock()
                self.mw.current_mol = other
                self.mw.plotter.actors.clear()
                self.dialog.redraw()
                self.assertEqual(self._tick(), 0)
                self.assertIn("another structure", self.dialog.lbl_result.text())
                self.mw.current_mol = shown
                self.assertEqual(self._tick(), 1)
                self.assertIn("a.cube", self.dialog.lbl_result.text())

    def test_it_waits_while_a_vibration_is_played_or_saved(self):
        for state in ("is_playing", "_gif_saving"):
            with self.subTest(state=state):
                self.show.reset_mock()
                self.mw.plotter.actors.clear()
                setattr(self.dialog.parent_dlg.freq_dlg, state, True)
                self.assertEqual(self._tick(), 0)
                setattr(self.dialog.parent_dlg.freq_dlg, state, False)
                self.assertEqual(self._tick(), 1)

    def test_a_structure_drawn_without_becoming_current_gets_no_picture(self):
        """As the force window does with an earlier step."""
        self.mw.plotter.actors.clear()
        self.mw.view_3d_manager.atom_positions_3d = np.ones((2, 3))
        self.dialog.redraw()  # as another opacity does
        self.assertEqual(self._tick(), 0)
        self.assertIn("another structure", self.dialog.lbl_result.text())
        self.mw.view_3d_manager.atom_positions_3d = self.mw.current_mol.GetPositions()
        self.assertEqual(self._tick(), 1)

    def test_a_result_stays_with_its_structure_when_the_output_is_reloaded(self):
        self.dialog._coords[A.ELECTRON] = self.mw.current_mol.GetPositions()
        self.dialog._data["coords"] = [[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]]
        self.mw.plotter.actors.clear()
        self.assertEqual(self._tick(), 1)
        self.mw.current_mol = _Molecule(self.dialog._data["coords"])
        self.mw.plotter.actors.clear()
        self.assertEqual(self._tick(), 1)
        self.assertIn("another structure", self.dialog.lbl_result.text())

    def test_a_failing_picture_is_tried_once(self):
        self.show.side_effect = RuntimeError("VTK")
        self.mw.plotter.actors.clear()
        with self.assertLogs(level="WARNING"):
            self._tick()
        self.assertEqual(self._tick(), 1)

    def test_a_result_without_a_surface_is_not_drawn_again_and_again(self):
        self.show.side_effect = None
        self.mw.plotter.actors.clear()
        self._tick()
        self.show.reset_mock()
        self.assertEqual(self._tick(), 0)

    def test_closing_survives_a_3d_view_that_is_gone(self):
        self.mw.plotter.remove_actor.side_effect = RuntimeError("deleted")
        event = MagicMock()
        self.dialog.closeEvent(event)
        event.accept.assert_called_once()


class TestRunning(_Case):
    def _finish(self, dialog, done, before=None):
        """Run _run() and deliver a success to it, after *before*()."""
        slots = []
        worker = MagicMock()
        with (
            patch.object(
                A, "connect_queued", lambda _signal, slot, *a, **k: slots.append(slot)
            ),
            patch.object(A, "QProgressDialog"),
        ):
            dialog._run(worker, "text", done)
            if before is not None:
                before()
            slots[-1](True, "")

    def test_success_goes_on(self):
        done = MagicMock()
        self._finish(self._dialog(), done)
        done.assert_called_once()

    def test_cancel_at_the_very_end_still_counts(self):
        dialog, done = self._dialog(), MagicMock()
        self._finish(dialog, done, dialog._cancel)
        done.assert_not_called()
        self.assertIsNone(dialog.progress_dialog)

    def test_isovalue_without_a_surface_is_reported_once(self):
        dialog = self._dialog()
        self._select(dialog, A.POTENTIAL)
        dialog.results[A.POTENTIAL] = {
            "path": "a.cube",
            "iso": 0.002,
            "source": (1, 2, 3),
            "digest": "abc",
            "made": {"grid": 60, "margin": 4.0},
        }
        dialog.spin_iso.setValue(9.9)
        with (
            patch.object(A, "density_surface", return_value=None),
            patch.object(A.QMessageBox, "warning") as warning,
        ):
            dialog._isovalue_entered()
            dialog._isovalue_entered()
        warning.assert_called_once()


class TestRefusals(_Case):
    def _message(self, kind, **changes):
        dialog = self._dialog(**changes)
        self._select(dialog, kind)
        with (
            patch.object(A.QMessageBox, "warning") as warning,
            patch.object(A, "CalcWorker") as worker,
        ):
            dialog.calculate()
        worker.assert_not_called()
        return warning.call_args[0][2]

    def _refusal_of_charges(self, **changes):
        with (
            patch.object(A.DensityDialog, "get_engine", return_value=_engine()),
            patch.object(A.DensityDialog, "_normalised", return_value=True),
        ):
            return self._message(A.POTENTIAL, **changes)

    def test_potential_needs_charges_that_add_up(self):
        text = self._refusal_of_charges(
            atomic_numbers=[30, 30], nuclear_charges=[20.0, 20.0]
        )
        self.assertIn("molecular charge of +38.00", text)
        text = self._refusal_of_charges(nuclear_charges=[])
        self.assertIn("does not give the nuclear charges", text)

    def test_core_electrons_left_out_without_a_word_are_noticed(self):
        """An iodine with 25 electrons but the charge 53 has a core potential."""
        text = self._refusal_of_charges(
            atoms=["I", "H"], atomic_numbers=[53, 1], nuclear_charges=[53.0, 1.0]
        )
        self.assertIn("core electrons of I,", text)

    def test_orbitals_that_are_not_normalised_are_refused(self):
        with (
            patch.object(A, "orbital_norms", return_value=np.array([1.0, 1.4])),
            patch.object(A.DensityDialog, "get_engine", return_value=_engine()),
        ):
            for kind in (A.ELECTRON, A.POTENTIAL):
                self.assertIn("not normalised", self._message(kind))

    def test_missing_orbitals_and_occupations_are_refused(self):
        for coeffs in ([], [{"coeff": 0.0}]):
            orbitals = {"0": {"spin": "restricted", "occ": 2.0, "coeffs": coeffs}}
            text = self._message(A.ELECTRON, mo_coeffs=orbitals)
            self.assertIn("every occupied orbital", text)
        orbitals = {
            "0": {"spin": "restricted", "occ": 0.0, "coeffs": [{"coeff": 1.0}]}
        }
        text = self._message(A.ELECTRON, mo_coeffs=orbitals)
        self.assertIn("no occupations", text)


class TestPotential(unittest.TestCase):
    """One normalized s Gaussian has a closed form: erf(sqrt(2a) r) / r."""

    def setUp(self):
        self.engine = _engine()

    def _potential(self):
        return E.ElectrostaticPotential(
            self.engine, np.ones((1, 1)), [2.0], [1.0], np.zeros((1, 3))
        )

    def test_s_gaussian(self):
        from math import erf, sqrt

        r = np.array([0.01, 0.5, 1.0, 3.0, 9.0, 60.0])
        points = np.column_stack([r, 0 * r, 0 * r])
        exact = [(1.0 - 2.0 * erf(sqrt(1.6) * x)) / x for x in r]
        np.testing.assert_allclose(self._potential().evaluate(points), exact, rtol=1e-9)

    def test_boys_function_against_quadrature(self):
        x, w = np.polynomial.legendre.leggauss(80)
        x, w = (x + 1) / 2, w / 2
        t = np.array(
            [0.0, 1e-6, 0.049, 0.05, 0.051, 3.3, 17.0, 39.96, 40.0, 41.0, 90.0]
        )
        found = E.boys(10, t, E._boys_table(10))
        for m in range(11):
            exact = [(w * x ** (2 * m) * np.exp(-value * x * x)).sum() for value in t]
            np.testing.assert_allclose(found[m], exact, rtol=1e-9, atol=1e-15)

    def test_stopping(self):
        points = np.ones((5000, 3))
        self.assertIsNone(self._potential().evaluate(points, lambda _f: False))

    def test_no_points(self):
        self.assertEqual(self._potential().evaluate(np.zeros((0, 3))).shape, (0,))

    def test_a_ghost_atom_adds_nothing_at_its_own_place(self):
        points = np.array([[0.0, 0.0, 2.0]])
        ghost = E.ElectrostaticPotential(
            self.engine, np.ones((1, 1)), [2.0], [1.0, 0.0], [[0, 0, 0], [0, 0, 2.0]]
        )
        np.testing.assert_array_equal(
            ghost.evaluate(points), self._potential().evaluate(points)
        )

    def test_negative_occupations_of_natural_orbitals_count(self):
        coeffs = [{"coeff": 1.0}]
        orbitals = {
            str(k): {"spin": "restricted", "occ": occ, "coeffs": coeffs}
            for k, occ in enumerate((1.99, 0.03, -0.02))
        }
        listed = [{"occ": o["occ"]} for o in orbitals.values()]
        rows, weights = D.occupied_orbitals(orbitals, listed)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(sum(weights), 2.0)

    def test_threads_give_the_same_values(self):
        points = np.random.default_rng(0).normal(size=(5000, 3))
        potential = self._potential()
        np.testing.assert_array_equal(
            potential.evaluate(points), potential.evaluate(points, workers=3)
        )


if __name__ == "__main__":
    unittest.main()
