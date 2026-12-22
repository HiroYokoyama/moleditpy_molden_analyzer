"""
tests/test_mo_selection.py
Covers MODialog's selection handling: auto-loading an already-generated cube
when a row is chosen, the coefficient check that gates the Visualize button
(and the "add these ORCA keywords" hint shown when they are missing), and the
batch generation queue.

The worker that actually evaluates the basis set is stubbed out — these tests
are about the queueing and gating around it.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

M = gui_harness.load_isolated("mo_analysis")


def _mos():
    return {
        str(i): {"id": i, "energy": e, "occ": occ, "spin": "restricted"}
        for i, (e, occ) in enumerate([(-1.0, 2.0), (-0.5, 2.0), (0.2, 0.0)])
    }


class _MOCase(unittest.TestCase):
    def setUp(self):
        # Queue semantics are covered by the native Qt subprocess regressions.
        def connect_double(signal, callback, owner=None, signature=(), cleanup=()):
            signal.connect(callback)
            return callback

        callbacks = patch.object(M, "connect_queued", connect_double)
        callbacks.start()
        self.addCleanup(callbacks.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

        saved = M.__file__
        M.__file__ = os.path.join(self.tmp, "mo_analysis.py")
        self.addCleanup(lambda: setattr(M, "__file__", saved))

        self.out = os.path.join(self.tmp, "job.out")
        self.host = MagicMock()
        self.host.parser.filename = self.out
        self.host.parser.data = {
            "mo_coeffs": {"1": {"coeffs": [0.1, 0.2]}},
            "basis_set_shells": [{"l": 0, "exps": [1.0], "coeffs": [1.0]}],
        }
        self.host.file_path = self.out

        self.dlg = M.MODialog(self.host, _mos(), result_dir=self.tmp)
        self.dlg.parent_dlg = self.host
        self.dlg.mw = MagicMock()

    def _row(self, mo_id):
        """The tree row whose MO column reads `mo_id`."""
        tree = self.dlg.tree
        return next(
            tree.topLevelItem(i)
            for i in range(tree.topLevelItemCount())
            if tree.topLevelItem(i).text(0) == str(mo_id)
        )

    def _select(self, *mo_ids):
        rows = [self._row(i) for i in mo_ids]
        self.dlg.tree.selectedItems = lambda: rows
        return rows

    def _cube_for(self, mo_id):
        cube_dir = os.path.join(self.tmp, "job_cubes")
        os.makedirs(cube_dir, exist_ok=True)
        path = os.path.join(cube_dir, f"job_MO_{mo_id}.cube")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("cube")
        return path


# ---------------------------------------------------------------------------
# Choosing a row
# ---------------------------------------------------------------------------


class TestRowSelected(_MOCase):
    def test_an_already_generated_cube_is_shown(self):
        path = self._cube_for(1)
        with patch.object(self.dlg, "show_cube") as show:
            self.dlg.on_item_changed(self._row(1), None)
        show.assert_called_once_with(path)

    def test_a_row_without_a_cube_shows_nothing(self):
        with patch.object(self.dlg, "show_cube") as show:
            self.dlg.on_item_changed(self._row(1), None)
        show.assert_not_called()

    def test_clearing_the_row_selection_is_ignored(self):
        with patch.object(self.dlg, "show_cube") as show:
            self.dlg.on_item_changed(None, None)
        show.assert_not_called()


class TestVisualiseGating(_MOCase):
    def test_an_orbital_with_coefficients_can_be_visualised(self):
        self._select(1)
        self.dlg.on_selection_changed()
        self.assertTrue(self.dlg.btn_vis.isEnabled())

    def test_an_orbital_without_coefficients_cannot(self):
        self._select(2)
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.btn_vis.isEnabled())

    def test_a_missing_orbital_explains_itself(self):
        self._select(2)
        self.dlg.on_selection_changed()
        self.assertIn("No coefficients", self.dlg.btn_vis.toolTip())

    def test_missing_coefficients_are_explained(self):
        self._select(2)
        self.dlg.on_selection_changed()
        self.assertTrue(self.dlg.lbl_warning.isVisible())
        self.assertIn("[MO]", self.dlg.lbl_warning.text())

    def test_a_file_without_a_basis_cannot_be_drawn(self):
        self.host.parser.data["basis_set_shells"] = []
        self._select(1)
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.btn_vis.isEnabled())
        self.assertIn("[GTO]", self.dlg.lbl_warning.text())

    def test_the_hint_is_hidden_once_coefficients_are_present(self):
        self._select(2)
        self.dlg.on_selection_changed()
        self._select(1)
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.lbl_warning.isVisible())
        self.assertEqual(self.dlg.btn_vis.toolTip(), "")

    def test_no_selection_disables_visualisation(self):
        self.dlg.tree.selectedItems = lambda: []
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.btn_vis.isEnabled())

    def test_no_selection_does_not_show_the_hint(self):
        self.dlg.tree.selectedItems = lambda: []
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.lbl_warning.isVisible())

    def test_a_result_without_coefficients_at_all_is_handled(self):
        self.host.parser.data = {}
        self._select(1)
        self.dlg.on_selection_changed()
        self.assertFalse(self.dlg.btn_vis.isEnabled())


# ---------------------------------------------------------------------------
# Batch generation queue
# ---------------------------------------------------------------------------


class TestGenerationQueue(_MOCase):
    def test_visualising_multiple_orbitals_dispatches_a_parallel_batch(self):
        # Multi-orbital selections are handed together to _generate_batch_mos
        # (parallel ThreadPoolExecutor) rather than drained one by one.
        self._select(0, 1, 2)
        with patch.object(self.dlg, "_generate_batch_mos", return_value=True) as batch:
            self.dlg.visualize_selected_mos()
        batch.assert_called_once_with(["0", "1", "2"])
        self.assertEqual(self.dlg.generation_queue, [])

    def test_visualising_a_single_orbital_uses_single_worker_path(self):
        self._select(0)
        with (
            patch.object(self.dlg, "_generate_single_mo", return_value=True) as gen,
            patch.object(self.dlg, "_generate_batch_mos") as batch,
        ):
            self.dlg.visualize_selected_mos()
        gen.assert_called_once_with("0")
        batch.assert_not_called()

    def test_visualising_nothing_queues_nothing(self):
        self.dlg.tree.selectedItems = lambda: []
        with (
            patch.object(self.dlg, "_generate_single_mo") as gen,
            patch.object(self.dlg, "_generate_batch_mos") as batch,
        ):
            self.dlg.visualize_selected_mos()
        gen.assert_not_called()
        batch.assert_not_called()
        self.assertEqual(self.dlg.generation_queue, [])

    def test_the_queue_is_replaced_not_appended(self):
        self.dlg.generation_queue = ["stale"]
        self._select(1)
        with patch.object(self.dlg, "_generate_single_mo"):
            self.dlg.visualize_selected_mos()
        self.assertEqual(self.dlg.generation_queue, [])

    def test_a_multi_orbital_queue_is_dispatched_as_one_batch(self):
        # Replaces the old sequential one-at-a-time assertion: 2+ queued keys
        # now run in parallel via _generate_batch_mos.
        self.dlg.generation_queue = ["0", "1", "2"]
        with patch.object(self.dlg, "_generate_batch_mos", return_value=True) as batch:
            self.dlg.process_generation_queue()
        batch.assert_called_once_with(["0", "1", "2"])
        self.assertEqual(self.dlg.generation_queue, [])

    def test_draining_an_empty_queue_closes_the_progress_dialog(self):
        progress = MagicMock()
        self.dlg.progress_dialog = progress
        self.dlg.generation_queue = []
        self.dlg.process_generation_queue()
        progress.close.assert_called_once()
        self.assertIsNone(self.dlg.progress_dialog)

    def test_draining_an_empty_queue_starts_no_work(self):
        self.dlg.generation_queue = []
        self.dlg.progress_dialog = None
        with patch.object(self.dlg, "_generate_single_mo") as gen:
            self.dlg.process_generation_queue()
        gen.assert_not_called()


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Regenerate (overwrite) — context menu on the orbital table
# ---------------------------------------------------------------------------


class _RegenCase(_MOCase):
    """Drives _generate_single_mo far enough to reach the cache check."""

    def setUp(self):
        super().setUp()
        self.host.parser.data = {
            "mo_coeffs": {"1": {"coeffs": [{"coeff": 0.1}, {"coeff": 0.2}]}},
            "atoms": ["H", "H"],
            "coords": [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)],
        }
        engine = MagicMock()
        engine.n_basis = 2
        patcher = patch.object(self.dlg, "get_engine", return_value=engine)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.shown = []
        patcher2 = patch.object(self.dlg, "show_cube", self.shown.append)
        patcher2.start()
        self.addCleanup(patcher2.stop)

        self.worker_cls = patch.object(M, "CalcWorker")
        self.worker = self.worker_cls.start()
        self.addCleanup(self.worker_cls.stop)
        retained = patch.object(M, "_RUNNING_WORKERS", set())
        retained.start()
        self.addCleanup(retained.stop)

    def _write_cached_cube(self):
        path = self.dlg.get_cube_path("1")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("stale cube\n")
        return path


class TestGenerationShutdown(_RegenCase):
    def test_closed_dialog_cannot_restart_the_generation_queue(self):
        self.dlg.closeEvent(MagicMock())
        with patch.object(self.dlg, "_generate_single_mo") as generate:
            self.dlg.process_generation_queue()
        generate.assert_not_called()
        self.assertIsNone(self.dlg.progress_dialog)
        self.assertEqual(self.dlg.generation_queue, [])

    def test_close_cancels_the_worker_and_discards_the_batch(self):
        self.dlg.progress_dialog = None
        self.dlg._generate_single_mo("1")
        worker = self.worker.return_value
        self.dlg.generation_queue = ["2"]
        done = MagicMock()
        self.dlg.generation_done_cb = done
        progress = self.dlg.progress_dialog
        with patch.object(progress, "close") as close_progress:
            self.dlg.closeEvent(MagicMock())
        worker.cancel.assert_called_once()
        self.assertEqual(self.dlg.generation_queue, [])
        self.assertIsNone(self.dlg.generation_done_cb)
        close_progress.assert_called_once()
        self.assertIn(worker, M._RUNNING_WORKERS)

    def test_late_results_cannot_redraw_or_advance_the_closed_dialog(self):
        self.dlg._generate_single_mo("1")
        worker = self.worker.return_value
        result = worker.finished_sig.connect.call_args.args[0]
        self.dlg.closeEvent(MagicMock())
        with patch.object(self.dlg, "process_generation_queue") as advance:
            result(True, "old.cube")
        self.assertEqual(self.shown, [])
        advance.assert_not_called()
        self.assertIn(worker, M._RUNNING_WORKERS)
        worker.finished.connect.call_args.args[0]()
        self.assertNotIn(worker, M._RUNNING_WORKERS)


class TestRegenerateOverwrites(_RegenCase):
    def test_an_existing_cube_is_reused_without_recomputing(self):
        path = self._write_cached_cube()
        self.dlg._generate_single_mo("1")
        self.assertEqual(self.shown, [path])
        self.worker.assert_not_called()

    def test_forcing_recomputes_even_though_the_cube_exists(self):
        self._write_cached_cube()
        self.dlg.generation_force = True
        self.dlg._generate_single_mo("1")
        # The cached file must NOT be displayed; a worker must run instead.
        self.assertEqual(self.shown, [])
        self.worker.assert_called_once()

    def test_the_worker_writes_over_the_existing_path(self):
        path = self._write_cached_cube()
        self.dlg.generation_force = True
        self.dlg._generate_single_mo("1")
        self.assertEqual(self.worker.call_args[0][-1], path)

    def test_regenerate_selected_sets_the_force_flag(self):
        self._select(1)
        with patch.object(self.dlg, "_generate_single_mo"):
            self.dlg.regenerate_selected_mos()
        self.assertTrue(self.dlg.generation_force)

    def test_plain_visualise_leaves_the_force_flag_off(self):
        self._select(1)
        with patch.object(self.dlg, "_generate_single_mo"):
            self.dlg.visualize_selected_mos()
        self.assertFalse(self.dlg.generation_force)

    def test_force_is_cleared_once_the_batch_drains(self):
        """Otherwise the next plain Visualize would silently recompute too."""
        self.dlg.generation_force = True
        self.dlg.generation_queue = []
        self.dlg.progress_dialog = None
        self.dlg.process_generation_queue()
        self.assertFalse(self.dlg.generation_force)

    def test_a_stale_force_flag_does_not_survive_into_a_new_batch(self):
        self.dlg.generation_force = True
        self._select(1)
        with patch.object(self.dlg, "_generate_single_mo"):
            self.dlg.visualize_selected_mos()
        self.assertFalse(self.dlg.generation_force)


class TestTreeContextMenu(_RegenCase):
    def _menu(self):
        """Capture the QMenu built for a right-click."""
        created = []

        class _Menu:
            def __init__(self, *a, **k):
                self.actions = []
                created.append(self)

            def addAction(self, text):
                act = MagicMock()
                act.text = text
                act.enabled = True
                act.setEnabled = lambda v, a=act: setattr(a, "enabled", v)
                self.actions.append(act)
                return act

            def addSeparator(self):
                return None

            def exec(self, *a, **k):
                return self.chosen

        return created, _Menu

    def test_no_menu_without_a_selection(self):
        self.dlg.tree.selectedItems = lambda: []
        created, menu_cls = self._menu()
        with patch.object(M, "QMenu", menu_cls):
            self.dlg.show_tree_context_menu(MagicMock())
        self.assertEqual(created, [])

    def test_menu_offers_visualise_regenerate_and_compare(self):
        self._select(1)
        created, menu_cls = self._menu()
        menu_cls.chosen = None
        with patch.object(M, "QMenu", menu_cls):
            self.dlg.show_tree_context_menu(MagicMock())
        labels = [a.text for a in created[0].actions]
        # The cached-cube description sits at the top, above the actions.
        self.assertEqual(len(labels), 4)
        self.assertIn("Visualize", labels[1])
        self.assertIn("Regenerate", labels[2])
        self.assertIn("Compare", labels[3])

    def test_regenerate_is_disabled_when_nothing_is_cached(self):
        self._select(1)
        created, menu_cls = self._menu()
        menu_cls.chosen = None
        with patch.object(M, "QMenu", menu_cls):
            self.dlg.show_tree_context_menu(MagicMock())
        self.assertFalse(created[0].actions[2].enabled)

    def test_regenerate_is_enabled_once_a_cube_exists(self):
        self._write_cached_cube()
        self._select(1)
        created, menu_cls = self._menu()
        menu_cls.chosen = None
        with patch.object(M, "QMenu", menu_cls):
            self.dlg.show_tree_context_menu(MagicMock())
        self.assertTrue(created[0].actions[2].enabled)

    def test_choosing_regenerate_forces_a_rebuild(self):
        self._write_cached_cube()
        self._select(1)
        created, menu_cls = self._menu()

        class _MenuChoosingRegen(menu_cls):
            def exec(self, *a, **k):
                return self.actions[2]

        with patch.object(M, "QMenu", _MenuChoosingRegen):
            with patch.object(self.dlg, "_generate_single_mo"):
                self.dlg.show_tree_context_menu(MagicMock())
        self.assertTrue(self.dlg.generation_force)

    def test_choosing_visualise_does_not_force(self):
        self._write_cached_cube()
        self._select(1)
        created, menu_cls = self._menu()

        class _MenuChoosingVis(menu_cls):
            def exec(self, *a, **k):
                return self.actions[1]

        with patch.object(M, "QMenu", _MenuChoosingVis):
            with patch.object(self.dlg, "_generate_single_mo"):
                self.dlg.show_tree_context_menu(MagicMock())
        self.assertFalse(self.dlg.generation_force)

    def test_dismissing_the_menu_starts_no_work(self):
        self._select(1)
        created, menu_cls = self._menu()
        menu_cls.chosen = None
        with patch.object(M, "QMenu", menu_cls):
            with patch.object(self.dlg, "_generate_single_mo") as gen:
                self.dlg.show_tree_context_menu(MagicMock())
        gen.assert_not_called()


# ---------------------------------------------------------------------------
# One batch at a time, and Cancel
# ---------------------------------------------------------------------------


class _Running:
    """A worker stand-in that reports it is still computing."""

    def __init__(self):
        self.cancelled = False

    def isRunning(self):
        return True

    def cancel(self):
        self.cancelled = True


class TestGenerationBusyGuard(_RegenCase):
    def test_visualise_is_refused_while_a_worker_runs(self):
        self.dlg.worker = _Running()
        self._select(1)
        with (
            patch.object(M, "notify") as note,
            patch.object(self.dlg, "_generate_single_mo") as gen,
        ):
            self.dlg.visualize_selected_mos()
        gen.assert_not_called()
        self.assertIn("already in progress", note.call_args[0][1])

    def test_generate_cubes_is_refused_but_still_calls_back(self):
        self.dlg.worker = _Running()
        self.dlg.generation_queue = ["kept"]
        seen = []
        with patch.object(M, "notify"):
            self.dlg.generate_cubes(["1"], on_done=lambda: seen.append(True))
        self.assertEqual(seen, [True])
        self.assertEqual(self.dlg.generation_queue, ["kept"])

    def test_a_stub_worker_does_not_count_as_running(self):
        self.dlg.worker = MagicMock()
        self.assertFalse(self.dlg._generation_busy())

    def test_a_deleted_worker_does_not_count_as_running(self):
        class _Gone:
            def isRunning(self):
                raise RuntimeError("wrapped C/C++ object has been deleted")

        self.dlg.worker = _Gone()
        self.assertFalse(self.dlg._generation_busy())


class TestCancelGeneration(_RegenCase):
    def test_cancel_drops_the_queue_and_stops_the_worker(self):
        worker = _Running()
        self.dlg.worker = worker
        self.dlg.generation_queue = ["2", "3"]
        self.dlg.cancel_generation()
        self.assertEqual(self.dlg.generation_queue, [])
        self.assertTrue(worker.cancelled)

    def test_the_progress_cancel_button_is_wired(self):
        self.dlg.progress_dialog = None
        self.dlg.generation_force = True
        with patch.object(M, "QProgressDialog") as progress:
            self.dlg._generate_single_mo("1")
        progress.return_value.canceled.connect.assert_called_once_with(
            self.dlg.cancel_generation
        )

    def _finish(self, success, message):
        self.dlg.progress_dialog = None
        self.dlg.generation_force = True
        with patch.object(M, "QProgressDialog"):
            self.dlg._generate_single_mo("1")
        on_finished = self.worker.return_value.finished_sig.connect.call_args[0][0]
        with (
            patch.object(M.QMessageBox, "warning") as warn,
            patch.object(self.dlg, "process_generation_queue") as nxt,
        ):
            on_finished(success, message)
        return warn, nxt

    def test_a_cancelled_worker_is_not_reported_as_a_failure(self):
        warn, nxt = self._finish(False, M.CANCELLED)
        warn.assert_not_called()
        nxt.assert_called_once_with()

    def test_a_real_failure_is_still_reported(self):
        warn, _ = self._finish(False, "disk full")
        self.assertIn("disk full", warn.call_args[0][2])


# ---------------------------------------------------------------------------
# Parallel multi-orbital batch generation
# ---------------------------------------------------------------------------


class TestBatchCalcWorker(unittest.TestCase):
    """Verify BatchCalcWorker parity with CalcWorker, worker-count policy, and concurrency."""

    @staticmethod
    def _make_engine():
        import numpy as np

        shells = [
            {
                "type": 0,
                "center": np.array([0.0, 0.0, 0.0]),
                "exps": np.array([1.2, 0.35]),
                "coeffs": np.array([0.6, 0.4]),
            },
            {
                "type": 1,
                "center": np.array([0.0, 0.0, 1.4]),
                "exps": np.array([0.8]),
                "coeffs": np.array([1.0]),
            },
        ]
        return M.BasisSetEngine(shells)

    def test_batch_cubes_are_byte_identical_to_single_calc_worker(self):
        import numpy as np
        import tempfile

        engine = self._make_engine()
        atoms = ["H", "O"]
        coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]
        orbitals = [
            (0, np.array([0.7, 0.2, -0.3, 0.5])),
            ("1_alpha", np.array([-0.4, 0.8, 0.1, -0.2])),
            (2, np.array([0.1, -0.5, 0.9, 0.3])),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            seq_paths = []
            for mo_idx, coeffs in orbitals:
                out = os.path.join(tmp, f"seq_{mo_idx}.cube")
                w = M.CalcWorker(engine, mo_idx, 6, 2.0, atoms, coords, coeffs, out)
                w.progress_sig = MagicMock()
                w.finished_sig = MagicMock()
                w.run()
                w.finished_sig.emit.assert_called_once_with(True, out)
                seq_paths.append(out)

            batch_tasks = [
                (mo_idx, coeffs, os.path.join(tmp, f"par_{mo_idx}.cube"))
                for mo_idx, coeffs in orbitals
            ]
            bw = M.BatchCalcWorker(engine, batch_tasks, 6, 2.0, atoms, coords)
            bw.progress_sig = MagicMock()
            bw.orbital_finished_sig = MagicMock()
            bw.finished_sig = MagicMock()
            bw.run()

            bw.finished_sig.emit.assert_called_once_with(True, batch_tasks[-1][2])
            self.assertEqual(bw.orbital_finished_sig.emit.call_count, len(orbitals))

            for seq_p, (_idx, _c, par_p) in zip(seq_paths, batch_tasks):
                with open(seq_p, "rb") as f1, open(par_p, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_evaluate_mos_on_grid_matches_single_orbital_and_validates_length(self):
        import numpy as np

        engine = self._make_engine()
        pts = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6], [0.0, 0.0, 1.4]])
        c_mat = np.array(
            [
                [0.7, -0.4, 0.1],
                [0.2, 0.8, -0.5],
                [-0.3, 0.1, 0.9],
                [0.5, -0.2, 0.3],
            ]
        )
        got = engine.evaluate_mos_on_grid(pts, c_mat)
        self.assertEqual(got.shape, (3, 3))
        for col in range(3):
            ref = engine.evaluate_mo_on_grid(col, pts, c_mat[:, col])
            np.testing.assert_allclose(got[:, col], ref, rtol=1e-13, atol=1e-14)
        with self.assertRaises(ValueError):
            engine.evaluate_mos_on_grid(pts, np.ones((2, 2)))

    def test_worker_count_is_min_of_chunks_and_cpu_count(self):
        engine = MagicMock()
        tasks = [(i, [1.0], f"mo_{i}.cube") for i in range(5)]
        bw = M.BatchCalcWorker(engine, tasks, 4, 2.0, ["H"], [[0.0, 0.0, 0.0]])

        with patch.object(os, "cpu_count", return_value=4):
            self.assertEqual(bw._effective_workers(5), 2)
        with patch.object(os, "cpu_count", return_value=16):
            self.assertEqual(bw._effective_workers(5), 5)
            self.assertEqual(bw._effective_workers(20), 8)
        with patch.object(os, "cpu_count", return_value=None):
            self.assertEqual(bw._effective_workers(5), 1)

    def test_chunks_execute_concurrently_in_thread_pool(self):
        import numpy as np
        import tempfile
        import threading

        barrier = threading.Barrier(2, timeout=5.0)
        engine = MagicMock()

        def _eval(pts, c_mat):
            barrier.wait()
            return np.zeros((pts.shape[0], c_mat.shape[1]))

        engine.evaluate_mos_on_grid.side_effect = _eval

        with tempfile.TemporaryDirectory() as tmp:
            tasks = [
                (0, [1.0], os.path.join(tmp, "a.cube")),
                (1, [1.0], os.path.join(tmp, "b.cube")),
            ]
            with patch.object(os, "cpu_count", return_value=4):
                bw = M.BatchCalcWorker(engine, tasks, 21, 2.0, ["H"], [[0.0, 0.0, 0.0]])
                bw.progress_sig = MagicMock()
                bw.orbital_finished_sig = MagicMock()
                bw.finished_sig = MagicMock()
                bw.run()

            bw.finished_sig.emit.assert_called_once_with(True, tasks[-1][2])

    def test_grid_guard_rejects_single_point_grid(self):
        bw = M.BatchCalcWorker(
            MagicMock(),
            [(0, [1.0], "a.cube"), (1, [1.0], "b.cube")],
            1,
            2.0,
            ["H"],
            [[0.0, 0.0, 0.0]],
        )
        bw.finished_sig = MagicMock()
        bw.run()
        ok, msg = bw.finished_sig.emit.call_args[0]
        self.assertFalse(ok)
        self.assertIn("at least 2 points", msg)

    def test_cancelled_batch_reports_cancelled_without_evaluating(self):
        engine = MagicMock()
        bw = M.BatchCalcWorker(
            engine,
            [(0, [1.0], "a.cube"), (1, [1.0], "b.cube")],
            2,
            2.0,
            ["H"],
            [[0.0, 0.0, 0.0]],
        )
        bw.finished_sig = MagicMock()
        bw.cancel()
        bw.run()
        bw.finished_sig.emit.assert_called_once_with(False, M.CANCELLED)
        engine.evaluate_mos_on_grid.assert_not_called()

    def test_orbital_exception_is_reported_via_finished_sig(self):
        engine = MagicMock()
        engine.evaluate_mos_on_grid.side_effect = RuntimeError("eval boom")
        bw = M.BatchCalcWorker(
            engine,
            [(0, [1.0], "a.cube"), (1, [1.0], "b.cube")],
            2,
            2.0,
            ["H"],
            [[0.0, 0.0, 0.0]],
        )
        bw.progress_sig = MagicMock()
        bw.orbital_finished_sig = MagicMock()
        bw.finished_sig = MagicMock()
        bw.run()
        ok, msg = bw.finished_sig.emit.call_args[0]
        self.assertFalse(ok)
        self.assertIn("eval boom", msg)

    def test_empty_tasks_emits_success_immediately(self):
        bw = M.BatchCalcWorker(MagicMock(), [], 2, 2.0, ["H"], [[0.0, 0.0, 0.0]])
        bw.finished_sig = MagicMock()
        bw.run()
        bw.finished_sig.emit.assert_called_once_with(True, "")

    def test_mid_flight_cancel_stops_and_reports_cancelled(self):
        import numpy as np
        import tempfile

        engine = MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            tasks = [(i, [1.0], os.path.join(tmp, f"m{i}.cube")) for i in range(4)]
            bw = M.BatchCalcWorker(engine, tasks, 2, 2.0, ["H"], [[0.0, 0.0, 0.0]])
            bw.progress_sig = MagicMock()
            bw.orbital_finished_sig = MagicMock()
            bw.finished_sig = MagicMock()

            def _eval_and_cancel(pts, c_mat):
                bw.cancel()
                return np.zeros((pts.shape[0], c_mat.shape[1]))

            engine.evaluate_mos_on_grid.side_effect = _eval_and_cancel
            with patch.object(os, "cpu_count", return_value=1):
                bw.run()

            bw.finished_sig.emit.assert_called_once_with(False, M.CANCELLED)

    def test_memory_bounded_sub_batching_produces_identical_cubes(self):
        import numpy as np
        import tempfile

        engine = self._make_engine()
        atoms = ["H", "O"]
        coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]
        orbitals = [
            (0, np.array([0.7, 0.2, -0.3, 0.5])),
            (1, np.array([-0.4, 0.8, 0.1, -0.2])),
            (2, np.array([0.1, -0.5, 0.9, 0.3])),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tasks_full = [
                (mo_idx, coeffs, os.path.join(tmp, f"full_{mo_idx}.cube"))
                for mo_idx, coeffs in orbitals
            ]
            bw_full = M.BatchCalcWorker(engine, tasks_full, 5, 2.0, atoms, coords)
            bw_full.progress_sig = MagicMock()
            bw_full.orbital_finished_sig = MagicMock()
            bw_full.finished_sig = MagicMock()
            bw_full.run()

            tasks_split = [
                (mo_idx, coeffs, os.path.join(tmp, f"split_{mo_idx}.cube"))
                for mo_idx, coeffs in orbitals
            ]
            bw_split = M.BatchCalcWorker(engine, tasks_split, 5, 2.0, atoms, coords)
            bw_split._MAX_BATCH_BYTES = 1
            bw_split.progress_sig = MagicMock()
            bw_split.orbital_finished_sig = MagicMock()
            bw_split.finished_sig = MagicMock()
            bw_split.run()

            for (_, _, p1), (_, _, p2) in zip(tasks_full, tasks_split):
                with open(p1, "rb") as f1, open(p2, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())

    def test_preset_saves_and_restores_grid_points_and_margin(self):
        from types import SimpleNamespace

        dlg = SimpleNamespace(
            presets={
                "Default": {
                    "iso": 0.02,
                    "opacity": 0.5,
                    "style": "Surface",
                    "color_p": "#ff0000",
                    "color_n": "#0000ff",
                    "smooth_shading": True,
                    "grid_points": 40,
                    "margin": 4.0,
                }
            },
            spin_iso=MagicMock(value=MagicMock(return_value=0.05)),
            spin_opacity=MagicMock(value=MagicMock(return_value=0.8)),
            combo_style=MagicMock(
                currentText=MagicMock(return_value="Wireframe"),
                findText=MagicMock(return_value=1),
            ),
            check_smooth=MagicMock(isChecked=MagicMock(return_value=False)),
            spin_pts=MagicMock(value=MagicMock(return_value=80)),
            spin_margin=MagicMock(value=MagicMock(return_value=6.5)),
            combo_presets=MagicMock(),
            btn_color_p=MagicMock(),
            btn_color_n=MagicMock(),
            get_color_hex=lambda w: "#112233" if w == "p" else "#445566",
            set_btn_color=MagicMock(),
            update_vis_only=MagicMock(),
            save_settings=MagicMock(),
        )
        with patch.object(M.QInputDialog, "getText", return_value=("HiRes", True)):
            M.MODialog.save_preset(dlg)

        self.assertEqual(dlg.presets["HiRes"]["grid_points"], 80)
        self.assertEqual(dlg.presets["HiRes"]["margin"], 6.5)

        M.MODialog.apply_preset(dlg, "HiRes")
        dlg.spin_pts.setValue.assert_called_with(80)
        dlg.spin_margin.setValue.assert_called_with(6.5)

        dlg.spin_pts.setValue.reset_mock()
        dlg.spin_margin.setValue.reset_mock()
        dlg.presets["Legacy"] = {"iso": 0.03}
        M.MODialog.apply_preset(dlg, "Legacy")
        dlg.spin_pts.setValue.assert_not_called()
        dlg.spin_margin.setValue.assert_not_called()


class TestBatchDialogDispatch(_RegenCase):
    """Verify MODialog routes 2+ uncached orbitals to BatchCalcWorker and 1 to CalcWorker."""

    def setUp(self):
        super().setUp()
        self.host.parser.data["mo_coeffs"] = {
            "0": {"coeffs": [{"coeff": 0.3}, {"coeff": 0.4}]},
            "1": {"coeffs": [{"coeff": 0.1}, {"coeff": 0.2}]},
            "2": {"coeffs": [{"coeff": 0.5}, {"coeff": -0.5}]},
        }
        self.batch_cls = patch.object(M, "BatchCalcWorker")
        self.batch_worker = self.batch_cls.start()
        self.addCleanup(self.batch_cls.stop)

    def test_multi_uncached_selection_launches_batch_worker(self):
        self._select(0, 1, 2)
        self.dlg.visualize_selected_mos()
        self.batch_worker.assert_called_once()
        self.worker.assert_not_called()
        tasks = self.batch_worker.call_args[0][1]
        self.assertEqual([t[0] for t in tasks], ["0", "1", "2"])

    def test_multi_selection_with_only_one_uncached_falls_back_to_single_worker(self):
        # Cache orbital "1" so only "0" needs calculation.
        self._write_cached_cube()
        self._select(0, 1)
        self.dlg.visualize_selected_mos()
        self.worker.assert_called_once()
        self.batch_worker.assert_not_called()

    def test_multi_selection_all_cached_starts_no_worker_and_displays_last(self):
        for key in ("0", "1"):
            path = self.dlg.get_cube_path(key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("cached\n")
        self._select(0, 1)
        self.dlg.visualize_selected_mos()
        self.worker.assert_not_called()
        self.batch_worker.assert_not_called()
        self.assertEqual(self.shown, [self.dlg.get_cube_path("1")])

    def test_batch_finished_displays_last_cube_and_runs_callback(self):
        done = []
        self.dlg.generate_cubes(["0", "1"], on_done=lambda: done.append(True))
        self.batch_worker.assert_called_once()
        bw = self.batch_worker.return_value
        on_done_cb = bw.finished_sig.connect.call_args[0][0]
        on_done_cb(True, self.dlg.get_cube_path("1"))
        self.assertEqual(done, [True])
        # Silent batch must not redraw the main 3D view.
        self.assertEqual(self.shown, [])

    def test_batch_orbital_finished_highlights_and_updates_diag_status(self):
        self.dlg.diag_dlg = MagicMock()
        self.dlg.diag_dlg.isVisible.return_value = True
        self._select(0, 1)
        self.dlg.visualize_selected_mos()
        bw = self.batch_worker.return_value
        on_orb = bw.orbital_finished_sig.connect.call_args[0][0]
        on_orb("0", True, "/tmp/mo_0.cube")
        self.dlg.diag_dlg.status_label.setText.assert_called_once_with(
            "Generated: mo_0.cube"
        )
        # Ignored once the dialog is closing.
        self.dlg._is_closing = True
        self.dlg.diag_dlg.status_label.setText.reset_mock()
        on_orb("1", True, "/tmp/mo_1.cube")
        self.dlg.diag_dlg.status_label.setText.assert_not_called()

    def test_batch_finished_handles_display_cancel_failure_and_closing(self):
        self._select(0, 1)
        self.dlg.visualize_selected_mos()
        bw = self.batch_worker.return_value
        on_done_cb = bw.finished_sig.connect.call_args[0][0]

        # Non-silent success displays the final cube.
        path = self.dlg.get_cube_path("1")
        with patch.object(self.dlg, "process_generation_queue"):
            on_done_cb(True, path)
        self.assertEqual(self.shown, [path])

        # Cancelled batch does not warn.
        with (
            patch.object(M.QMessageBox, "warning") as warn,
            patch.object(self.dlg, "process_generation_queue"),
        ):
            on_done_cb(False, M.CANCELLED)
        warn.assert_not_called()

        # Real failure reports warning.
        with (
            patch.object(M.QMessageBox, "warning") as warn,
            patch.object(self.dlg, "process_generation_queue"),
        ):
            on_done_cb(False, "disk full")
        self.assertIn("disk full", warn.call_args[0][2])

        # Late completion after closeEvent is ignored.
        self.dlg._is_closing = True
        with patch.object(self.dlg, "process_generation_queue") as advance:
            on_done_cb(True, path)
        advance.assert_not_called()


class TestCubesFromAnEarlierRun(_RegenCase):
    """A rerun job overwrites its Molden file; the cubes beside it are then stale."""

    def setUp(self):
        super().setUp()
        self.path = self._write_cached_cube()
        with open(self.out, "w", encoding="utf-8") as fh:
            fh.write("rerun\n")
        os.utime(self.path, (1000, 1000))
        os.utime(self.out, (2000, 2000))

    def test_visualising_recomputes_the_orbital(self):
        self.dlg._generate_single_mo("1")
        self.assertEqual(self.shown, [])
        self.worker.assert_called_once()

    def test_choosing_the_row_does_not_show_the_old_cube(self):
        self.dlg.on_item_changed(self._row(1), None)
        self.assertEqual(self.shown, [])
        self.assertIn("older", self.dlg.describe_cached_cube(self._row(1)))

    def test_a_cube_newer_than_the_file_is_reused(self):
        os.utime(self.path, (3000, 3000))
        self.dlg._generate_single_mo("1")
        self.assertEqual(self.shown, [self.path])
        self.worker.assert_not_called()
