"""
tests/test_bugfix_molden_numbering.py
Regressions for user-visible numbering: the geometry-steps plot and its
tooltip counted steps from 0 while the info label, the CSV and the command
line count from 1, and the frequency list numbered modes from 0 while the
file's [FR-NORM-COORD] says "vibration 1".
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")
T = gui_harness.load_isolated("traj_analysis")
F = gui_harness.load_isolated("freq_analysis")

GEOMETRY_STEPS = """[Molden Format]
[GEOCONV]
energy
-1.10
-1.15
-1.16
[GEOMETRIES] (XYZ)
2
first
H 0.0 0.0 0.0
H 0.80 0.0 0.0
2
second
H 0.0 0.0 0.0
H 0.76 0.0 0.0
2
third
H 0.0 0.0 0.0
H 0.74 0.0 0.0
"""

VIBRATIONS = """[Molden Format]
[FR-COORD]
o 0.0 0.0 0.0
h 1.8 0.0 0.0
[FREQ]
3700.0
1650.0
[FR-NORM-COORD]
vibration 1
0.0 0.0 0.1
0.0 0.0 -0.1
vibration 2
0.1 0.0 0.0
-0.1 0.0 0.0
"""


def _parse(text):
    parser = P.MoldenParser()
    parser.load_from_memory(text, "test.molden")
    return parser.data


class GeometryStepNumbers(unittest.TestCase):
    def setUp(self):
        steps = _parse(GEOMETRY_STEPS)["scan_steps"]
        self.dlg = T.TrajectoryResultDialog(MagicMock(), steps, context=MagicMock())

    def test_plot_x_axis_counts_from_one(self):
        xs = [float(x) for x, _y in self.dlg.scatter.get_offsets()]
        self.assertEqual(xs, [1.0, 2.0, 3.0])

    def test_highlight_sits_on_the_step_the_label_names(self):
        self.dlg.highlight_point(0)
        self.assertEqual(float(self.dlg._highlight_marker.get_xdata()[0]), 1.0)

    def test_tooltip_counts_from_one(self):
        event = MagicMock()
        event.inaxes = self.dlg.canvas.axes
        with patch.object(self.dlg.scatter, "contains", return_value=(True, {"ind": [0]})):
            self.dlg.on_hover(event)
        self.assertTrue(self.dlg.annot.get_text().startswith("Step 1\n"))


class FrequencyModeNumbers(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        saved = F.__file__
        F.__file__ = os.path.join(self._tmp.name, "freq_analysis.py")
        self.addCleanup(setattr, F, "__file__", saved)
        data = _parse(VIBRATIONS)
        self.dlg = F.FrequencyDialog(
            MagicMock(), data["frequencies"], data["atoms"], data["coords"], MagicMock()
        )
        self.dlg.populate_list()

    def _row(self, i):
        return self.dlg.tree.topLevelItem(i)

    def test_modes_are_numbered_as_the_file_numbers_them(self):
        self.assertEqual([self._row(i).text(0) for i in range(2)], ["1", "2"])

    def test_row_one_shows_and_selects_vibration_one(self):
        self.assertEqual(self._row(0).text(2), "3700.00")
        with patch.object(self.dlg, "update_view"):
            self.dlg.on_mode_selected(self._row(0), None)
        self.assertEqual(self.dlg.frequencies[self.dlg.current_mode_idx]["freq"], 3700.0)

    def test_a_spectrum_peak_selects_its_own_row(self):
        self.dlg.select_mode_by_item({"_orig_idx": 1})
        self.assertEqual(self.dlg.tree.currentItem().text(0), "2")

    def test_rescaling_keeps_each_row_on_its_mode(self):
        self.dlg.spin_sf_a.setValue(0.5)
        self.dlg.update_data()
        self.assertEqual(self._row(0).text(1), "1850.00")
        self.assertEqual(self._row(1).text(1), "825.00")


if __name__ == "__main__":
    unittest.main()
