"""
tests/test_bugfix_molden_other.py
Regressions for the frequency spectrum highlight after rescaling and for
Molden geometry steps that carry no [GEOCONV] energy.
"""

import csv
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

F = gui_harness.load_isolated("freq_analysis")
T = gui_harness.load_isolated("traj_analysis")
P = gui_harness.load_isolated("parser")

COORDS = [[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]]

GEOMETRIES_ONLY = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.74 0.0 0.0
[GEOMETRIES] (XYZ)
2
first
H 0.0 0.0 0.0
H 0.70 0.0 0.0
2
second
H 0.0 0.0 0.0
H 0.74 0.0 0.0
"""


def _parse(text):
    parser = P.MoldenParser()
    parser.load_from_memory(text, "job.molden")
    return parser.data


class TestSpectrumHighlightFollowsScaling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        saved = F.__file__
        F.__file__ = os.path.join(tmp.name, "freq_analysis.py")
        self.addCleanup(lambda: setattr(F, "__file__", saved))
        freqs = [
            {"freq": 1600.0, "ir": 55.0, "raman": 0.0, "vector": [[0, 0.1, 0]] * 3},
            {"freq": 3200.0, "ir": 5.0, "raman": 0.0, "vector": [[0, 0, 0.1]] * 3},
        ]
        self.dlg = F.FrequencyDialog(
            MagicMock(), freqs, ["O", "H", "H"], COORDS, MagicMock()
        )
        self.dlg.settings_file = os.path.join(tmp.name, "settings.json")

    def test_selected_peak_moves_with_the_scaling_factor(self):
        self.dlg.open_spectrum()
        item = self.dlg.tree.invisibleRootItem().child(1)
        self.dlg.on_mode_selected(item, None)
        spectrum = self.dlg.spectrum_win.spectrum
        self.assertAlmostEqual(spectrum.selected_item["freq"], 3200.0)

        self.dlg.spin_sf_a.setValue(0.9614)
        self.dlg.update_data()

        self.assertAlmostEqual(spectrum.selected_item["freq"], 3200.0 * 0.9614)
        self.assertEqual(spectrum.selected_item["_orig_idx"], 1)


class TestGeometryStepsWithoutEnergies(unittest.TestCase):
    def _dialog(self, text):
        steps = _parse(text)["scan_steps"]
        return T.TrajectoryResultDialog(MagicMock(), steps, context=MagicMock())

    def test_frames_without_geoconv_are_kept(self):
        dlg = self._dialog(GEOMETRIES_ONLY)
        self.assertEqual(len(dlg.steps), 2)
        self.assertTrue(all(math.isnan(e) for e in dlg.display_energies))
        dlg.on_step_changed(1)
        self.assertIn("Step 2/2", dlg.lbl_info.text())
        self.assertIn("energy not recorded", dlg.lbl_info.text())

    def test_frames_beyond_the_geoconv_energies_are_kept(self):
        text = GEOMETRIES_ONLY.replace(
            "[GEOMETRIES]", "[GEOCONV]\nenergy\n-1.0\n[GEOMETRIES]"
        )
        dlg = self._dialog(text)
        self.assertEqual(len(dlg.steps), 2)
        self.assertAlmostEqual(dlg.min_e, -1.0)
        dlg.radio_rel.setChecked(True)
        dlg.on_toggle_mode()
        self.assertAlmostEqual(dlg.display_energies[0], 0.0)
        self.assertTrue(math.isnan(dlg.display_energies[1]))

    def test_csv_leaves_a_missing_energy_blank(self):
        text = GEOMETRIES_ONLY.replace(
            "[GEOMETRIES]", "[GEOCONV]\nenergy\n-1.0\n[GEOMETRIES]"
        )
        dlg = self._dialog(text)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.csv")
            with patch.object(
                T.QFileDialog, "getSaveFileName", return_value=(path, "")
            ):
                dlg.save_csv()
            with open(path, encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertAlmostEqual(float(rows[1][1]), -1.0 * 2625.4996395)
        self.assertEqual(rows[2][1], "")

    def test_hover_on_a_step_without_energy_says_so(self):
        dlg = self._dialog(GEOMETRIES_ONLY)
        dlg.scatter = MagicMock()
        dlg.scatter.get_offsets.return_value = [(0.0, 0.0), (1.0, 0.0)]
        dlg.annot = MagicMock()
        with (
            patch.object(T, "point_under_mouse", return_value=1),
            patch.object(T, "place_tooltip") as place,
        ):
            dlg.on_hover(MagicMock())
        self.assertIn("energy not recorded", place.call_args[0][2])


if __name__ == "__main__":
    unittest.main()
