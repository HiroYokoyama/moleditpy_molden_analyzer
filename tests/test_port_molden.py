"""
tests/test_port_molden.py
Wrong-result fixes ported from the sibling analyzers.

- The IR/Raman "Sigma" fed the width w of exp(-((x-x0)/w)^2), drawing bands
  sqrt(2) narrower than a Gaussian of that standard deviation.
- The pure d(x^2-y^2) function carried a 6-digit sqrt(3)/2 and was not unit norm.
- The energy diagram counted any occupation above zero as occupied, while the
  MO table uses 0.1; fractional occupations above the gap became the HOMO.
- The MO table converted Hartree to eV with 27.2114 instead of CODATA.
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
ENG = gui_harness.load_isolated("mo_engine")
E = gui_harness.load_isolated("energy_diag")
M = gui_harness.load_isolated("mo_analysis")

CODATA_EV = 27.211386245988


def _ir_modes():
    return [{"freq": 0.0, "ir": 0.0, "raman": 0.0, "vector": []}] * 6 + [
        {"freq": 1700.0, "ir": 100.0, "raman": 0.0, "vector": []}
    ]


class TestIRSigmaIsTheStandardDeviation(unittest.TestCase):
    """The IR/Raman window's "Sigma" is the band's Gaussian standard deviation."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        saved = F.__file__
        F.__file__ = os.path.join(self._tmp.name, "freq_analysis.py")
        self.addCleanup(lambda: setattr(F, "__file__", saved))
        mw = MagicMock()
        mw.init_manager.current_file_path = os.path.join(self._tmp.name, "job.molden")
        self.dlg = F.FrequencyDialog(
            mw, _ir_modes(), ["C"], [[0.0, 0.0, 0.0]], MagicMock()
        )
        self.dlg.settings_file = os.path.join(self._tmp.name, "settings.json")
        self.win = F.FreqSpectrumWindow(self.dlg, _ir_modes())

    def _drawn_fwhm(self):
        path = os.path.join(self._tmp.name, "ir.csv")
        self.win.chk_auto_x.setChecked(True)
        self.win.spectrum.set_auto_x_range()
        self.assertTrue(self.win.spectrum.save_csv(path))
        with open(path, encoding="utf-8") as f:
            rows = [(float(a), float(b)) for a, b in list(csv.reader(f))[1:]]
        top = max(y for _, y in rows)
        above = [x for x, y in rows if y >= top / 2]
        return max(above) - min(above)

    def test_default_sigma_draws_its_fwhm(self):
        sigma = self.win.spin_sigma.value()
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma
        self.assertAlmostEqual(self._drawn_fwhm(), fwhm, delta=0.05 * fwhm)

    def test_a_changed_sigma_draws_its_fwhm(self):
        self.win.spin_sigma.setValue(8.0)
        self.win.spin_sigma.valueChanged.emit(8.0)
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * 8.0
        self.assertAlmostEqual(self._drawn_fwhm(), fwhm, delta=0.05 * fwhm)


class TestSphericalFunctionsAreUnitNorm(unittest.TestCase):
    def test_every_pure_d_f_g_function_has_unit_angular_norm(self):
        engine = ENG.BasisSetEngine([])
        for l in (2, 3, 4):  # noqa: E741
            for k, comps in enumerate(engine.basis_definitions[l]):
                norm = sum(
                    wa * wb * engine._angular_overlap(a, b)
                    for wa, a in comps
                    for wb, b in comps
                )
                with self.subTest(l=l, component=k):
                    self.assertAlmostEqual(norm, 1.0, delta=1e-12)


class _Point:
    def __init__(self, x, y):
        self._x, self._y = x, y

    def x(self):
        return self._x

    def y(self):
        return self._y


class _Rect:
    def __init__(self, x, y, w, h):
        self._x, self._y, self._w, self._h = x, y, w, h

    def left(self):
        return self._x

    def right(self):
        return self._x + self._w

    def center(self):
        return _Point(self._x + self._w // 2, self._y + self._h // 2)


def _diagram(data):
    dlg = E.EnergyDiagramDialog(data)
    dlg.width = lambda: 500
    dlg.height = lambda: 600
    dlg.unit_combo = MagicMock()
    dlg.unit_combo.currentText.return_value = "eV"
    dlg.status_label = MagicMock()
    return dlg


class TestDiagramFractionalOccupation(unittest.TestCase):
    """Fractional occupations above the gap (natural orbitals, smearing) are not the HOMO."""

    DATA = {
        "type": "RHF",
        "energies": [-1.0, -0.8, -0.5, 0.20, 0.25, 0.6],
        "occupations": [2.0, 2.0, 1.9994, 0.0004, 0.0002, 0.0],
    }

    def setUp(self):
        self._saved = E.QRect
        E.QRect = _Rect
        self.addCleanup(lambda: setattr(E, "QRect", self._saved))

    def test_frontier_energies_follow_the_mo_table_threshold(self):
        dlg = _diagram(self.DATA)
        self.assertEqual(dlg.homo_energy, -0.5)
        self.assertEqual(dlg.lumo_energy, 0.20)

    def test_labels_put_homo_below_the_gap(self):
        dlg = _diagram(self.DATA)
        dlg.current_min, dlg.current_max = -1.5, 1.0
        dlg.paintEvent(object())
        labels = {zone[1]: zone[2] for zone in dlg.hit_zones}
        self.assertEqual(labels[2], "HOMO")
        self.assertEqual(labels[3], "LUMO")
        self.assertEqual(labels[4], "LUMO+1")

    def test_integer_occupations_are_unchanged(self):
        dlg = _diagram(
            {"type": "RHF", "energies": [-1.0, -0.5, 0.2], "occupations": [2, 2, 0]}
        )
        self.assertEqual((dlg.homo_energy, dlg.lumo_energy), (-0.5, 0.2))


class TestMOTableElectronvolts(unittest.TestCase):
    """The eV column uses the CODATA Hartree, as the parser and the diagram do."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        saved = M.__file__
        M.__file__ = os.path.join(tmp.name, "mo_analysis.py")
        self.addCleanup(lambda: setattr(M, "__file__", saved))
        self.host = MagicMock()
        self.host.parser.filename = os.path.join(tmp.name, "job.molden")

    def test_core_level_ev_matches_codata(self):
        # mo_coeffs entries carry only "energy" (Eh); Br 1s is 0.007 eV off with 27.2114.
        mos = {
            "0_restricted": {"id": 0, "energy": -482.8, "occ": 2.0,
                             "spin": "restricted"},
            "1_restricted": {"id": 1, "energy": 0.1, "occ": 0.0,
                             "spin": "restricted"},
        }  # fmt: skip
        dlg = M.MODialog(self.host, mos)
        tree = dlg.tree
        rows = {
            tree.topLevelItem(i).text(0): tree.topLevelItem(i).text(3)
            for i in range(tree.topLevelItemCount())
        }
        self.assertEqual(rows["0"], f"{-482.8 * CODATA_EV:.3f}")

    def test_diagram_gets_codata_hartree_from_ev_only_entries(self):
        mos = {
            "0_restricted": {"id": 0, "energy_ev": -13137.6, "occ": 2.0,
                             "spin": "restricted"},
        }  # fmt: skip
        dlg = M.MODialog(self.host, mos)
        with patch.object(M, "EnergyDiagramDialog") as factory:
            dlg.show_mo_diagram()
        data = factory.call_args.args[0]
        self.assertAlmostEqual(data["energies"][0], -13137.6 / CODATA_EV, places=9)


if __name__ == "__main__":
    unittest.main()


class TestBohrRoundTrip(unittest.TestCase):
    """Bohr coordinates reach the MO engine unchanged."""

    def test_parser_uses_the_engine_constant(self):
        P = gui_harness.load_isolated("parser")
        text = (
            "[Molden Format]\n[Atoms] AU\nO 1 8 0.0 0.0 1.2345678901\n"
            "H 2 1 0.0 1.4 -0.5\n"
        )
        parser = P.MoldenParser()
        parser.load_from_memory(text, "rt.molden")
        z_bohr = parser.data["coords"][0][2] / 0.529177249
        self.assertAlmostEqual(z_bohr, 1.2345678901, places=14)
        self.assertEqual(P.BOHR_TO_ANG, 0.529177249)
