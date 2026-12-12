"""
tests/test_bugfix_molden_frontier.py
Regressions for HOMO/LUMO labels: a file that lists [MO] by symmetry block,
as Molpro and Dalton write it, was labelled by position instead of energy in
the MO table, the energy diagram and the Compare MOs window; the command line
summary gave only the alpha frontier orbitals of an unrestricted file, and
counted any occupation above zero as occupied.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")
E = gui_harness.load_isolated("mo_engine")
V = gui_harness.load_isolated("vis")
M = gui_harness.load_isolated("mo_analysis")
D = gui_harness.load_isolated("energy_diag")
CMP = gui_harness.load_isolated("mo_compare")
CLI = gui_harness.load_isolated("cli")

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")
H2O = os.path.join(SAMPLES, "h2o_qzvp.molden.input")
BOHR_TO_ANG = 0.529177249

# Molpro's C2v irreps in its own numbering, with their parity under x -> -x
# and y -> -y. The sample's water lies in the yz plane with C2 along z.
IRREPS = ((1, 1.0, 1.0), (2, -1.0, 1.0), (3, 1.0, -1.0), (4, -1.0, -1.0))


def _parse(text, name="test.molden"):
    parser = P.MoldenParser()
    parser.load_from_memory(text, name)
    return parser


def _engine(data):
    return E.BasisSetEngine(
        [
            {
                "type": s["l"],
                "pure": s["pure"],
                "center": np.array(s["origin"]) / BOHR_TO_ANG,
                "exps": np.array(s["exps"]),
                "coeffs": np.array(s["coeffs"]),
            }
            for s in data["basis_set_shells"]
        ]
    )


def _vector(data, key):
    return np.array([c["coeff"] for c in data["mo_coeffs"][key]["coeffs"]])


def _symmetry_blocked(text):
    """The sample's [MO] regrouped by C2v irrep with Molpro labels like "1.2"."""
    head, _, body = text.partition("[MO]\n")
    blocks = ["Sym=" + b for b in body.split("Sym=")[1:]]
    data = _parse(text).data
    eng = _engine(data)
    pts = np.random.default_rng(7).uniform(-2.5, 2.5, (300, 3))
    grouped = {irrep: [] for irrep, _px, _py in IRREPS}
    for k, block in enumerate(blocks):
        c = _vector(data, f"{k}_restricted")
        f = eng.evaluate_mo_on_grid(k, pts, c)
        px = f @ eng.evaluate_mo_on_grid(k, pts * [-1, 1, 1], c) / (f @ f)
        py = f @ eng.evaluate_mo_on_grid(k, pts * [1, -1, 1], c) / (f @ f)
        irrep = next(
            i for i, sx, sy in IRREPS if abs(px - sx) < 1e-3 and abs(py - sy) < 1e-3
        )
        grouped[irrep].append((k, block))
    out, order = [], []
    for irrep, members in grouped.items():
        for n, (k, block) in enumerate(members, start=1):
            _sym, _, rest = block.partition("\n")
            out.append(f" Sym= {n}.{irrep}\n{rest.rstrip(' ')}")
            order.append(k)
    return head + "[MO]\n" + "".join(out), order


@unittest.skipIf(np is None, "numpy not installed")
class SymmetryBlockedFrontierLabels(unittest.TestCase):
    """Water def2-QZVP: HOMO 1b1 (-0.3188 Eh), LUMO 4a1 (+0.0055 Eh)."""

    @classmethod
    def setUpClass(cls):
        with open(H2O, encoding="utf-8") as fh:
            cls.text = fh.read()
        cls.original = _parse(cls.text, H2O).data
        blocked_text, cls.order = _symmetry_blocked(cls.text)
        cls.data = _parse(blocked_text, "h2o_molpro.molden").data

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = self._tmp.name
        for mod, name in ((M, "mo_analysis.py"), (CMP, "mo_compare.py")):
            saved = mod.__file__
            mod.__file__ = os.path.join(self.tmp, name)
            self.addCleanup(setattr, mod, "__file__", saved)
        self.host = MagicMock()
        self.host.parser.data = self.data
        self.host.parser.filename = os.path.join(self.tmp, "h2o_molpro.molden")
        self.host.file_path = self.host.parser.filename
        self.dlg = M.MODialog(self.host, self.data["mo_coeffs"], result_dir=self.tmp)
        self.dlg.parent_dlg = self.host

    def _key_for(self, original_index):
        return f"{self.order.index(original_index)}_restricted"

    def _row(self, label):
        tree = self.dlg.tree
        for i in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(i)
            if item.text(1) == label:
                return item
        self.fail(f"no row labelled {label}")

    def test_the_file_really_is_blocked_by_symmetry(self):
        self.assertNotEqual(self.order, sorted(self.order))
        self.assertEqual(self.data["mo_coeffs"][self._key_for(4)]["sym"], "1.2")

    def test_table_labels_follow_the_energies(self):
        expected = {"HOMO": 4, "HOMO-1": 3, "HOMO-2": 2, "LUMO": 5, "LUMO+1": 6}
        for label, original in expected.items():
            with self.subTest(label=label):
                key = self._row(label).data(0, M.Qt.ItemDataRole.UserRole)
                self.assertEqual(key, self._key_for(original))

    def test_the_orbital_drawn_for_homo_is_orcas_homo(self):
        key = self._row("HOMO").data(0, M.Qt.ItemDataRole.UserRole)
        cube = V.CubeVisualizer._parse_cube(
            None, os.path.join(SAMPLES, "h2o_qzvp_cubes", "h2o_qzvp_mo4.cube")
        )
        dims, vecs = cube["dims"], np.array(cube["vectors"])
        gi, gj, gk = np.meshgrid(
            *(np.arange(0, n, 3) for n in dims), indexing="ij"
        )
        pts = (
            np.array(cube["origin"])
            + gi[..., None] * vecs[0]
            + gj[..., None] * vecs[1]
            + gk[..., None] * vecs[2]
        ).reshape(-1, 3)
        ref = np.asarray(cube["data"]).reshape(dims)[::3, ::3, ::3].reshape(-1)
        vals = _engine(self.data).evaluate_mo_on_grid(0, pts, _vector(self.data, key))
        cos = float(vals @ ref / (np.linalg.norm(vals) * np.linalg.norm(ref)))
        self.assertGreater(abs(cos), 0.9999)

    def test_the_table_opens_on_the_homo(self):
        current = self.dlg.tree.currentItem()
        self.assertEqual(current.text(1), "HOMO")
        self.assertEqual(current.data(0, M.Qt.ItemDataRole.UserRole), self._key_for(4))

    def test_energy_ordered_labels_are_unchanged(self):
        dlg = M.MODialog(self.host, self.original["mo_coeffs"], result_dir=self.tmp)
        tree = dlg.tree
        labels = {
            tree.topLevelItem(i).data(0, M.Qt.ItemDataRole.UserRole): tree.topLevelItem(i).text(1)
            for i in range(tree.topLevelItemCount())
        }
        for k in range(117):
            diff = k - 4
            if diff == 0:
                want = "HOMO"
            elif diff == 1:
                want = "LUMO"
            elif 1 < diff < 100:
                want = f"LUMO+{diff - 1}"
            elif -100 < diff < 0:
                want = f"HOMO{diff}"
            else:
                want = ""
            self.assertEqual(labels[f"{k}_restricted"], want)

    def test_compare_window_opens_on_the_frontier_by_energy(self):
        with patch.object(CMP, "Qt", M.Qt), patch.object(CMP, "CubeVisualizer", MagicMock()):
            keys = CMP.MOCompareDialog(self.dlg).default_keys()
        self.assertEqual(
            keys, [self._key_for(4), self._key_for(5), self._key_for(3), self._key_for(6)]
        )

    def test_energy_diagram_labels_follow_the_energies(self):
        captured = {}

        def fake_dialog(data, parent=None, result_dir=None):
            captured["data"] = data
            return MagicMock()

        with patch.object(M, "EnergyDiagramDialog", fake_dialog):
            self.dlg.show_mo_diagram()
        diag = D.EnergyDiagramDialog(captured["data"])
        diag.width = lambda: 500
        diag.height = lambda: 600
        diag.unit_combo = MagicMock()
        diag.unit_combo.currentText.return_value = "eV"
        diag.current_min, diag.current_max = -21.0, 30.0
        with patch.object(D, "QRect", lambda x, y, w, h: (x, y, w, h)):
            diag.paintEvent(object())
        by_label = {label: index for _r, index, label, _s in diag.hit_zones}
        # The diagram's index is the position in the file, as the parser keys it.
        self.assertEqual(by_label["HOMO"], self.order.index(4))
        self.assertEqual(by_label["LUMO"], self.order.index(5))
        self.assertEqual(by_label["HOMO-1"], self.order.index(3))


class FrontierOffsets(unittest.TestCase):
    U = gui_harness.load_isolated("utils")

    def test_symmetry_blocks_are_ranked_by_energy(self):
        # 1.1 (-0.60, occ 2), 2.1 (+0.70, 0), 1.2 (-0.30, 2), 2.2 (+0.20, 0)
        offsets = self.U.frontier_offsets([-0.6, 0.7, -0.3, 0.2], [2, 0, 2, 0])
        self.assertEqual(offsets, {2: 0, 0: -1, 3: 1, 1: 2})

    def test_uhf_labels_follow_the_energies(self):
        data = {
            "type": "UHF",
            "energies": [[-0.6, 0.7, -0.3, 0.2, -0.9], [-0.5, 0.8, 0.1, 0.3, -0.8]],
            "occupations": [[1, 0, 1, 0, 1], [1, 0, 0, 0, 1]],
        }
        diag = D.EnergyDiagramDialog(data)
        diag.width = lambda: 500
        diag.height = lambda: 600
        diag.unit_combo = MagicMock()
        diag.unit_combo.currentText.return_value = "eV"
        diag.current_min, diag.current_max = -1.0, 1.0
        with patch.object(D, "QRect", lambda x, y, w, h: (x, y, w, h)):
            diag.paintEvent(object())
        alpha = {label: index for _r, index, label, s in diag.hit_zones if s == "_A"}
        beta = {label: index for _r, index, label, s in diag.hit_zones if s == "_B"}
        self.assertEqual((alpha["HOMO"], alpha["LUMO"], alpha["HOMO-1"]), (2, 3, 0))
        self.assertEqual((beta["HOMO"], beta["LUMO"]), (0, 2))


class CliFrontierPerSpin(unittest.TestCase):
    @staticmethod
    def _summary(path):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = CLI.main(["parse", path])
        return code, out.getvalue()

    def test_unrestricted_file_reports_both_spins(self):
        code, out = self._summary(os.path.join(SAMPLES, "ch2_triplet_tzvp.molden.input"))
        self.assertEqual(code, 0)
        self.assertIn("HOMO/LUMO a: -6.787 / 1.173 eV (gap 7.960 eV)", out)
        self.assertIn("HOMO/LUMO b: -10.281 / -3.435 eV (gap 6.846 eV)", out)
        self.assertNotIn("HOMO/LUMO:", out)

    def test_restricted_file_keeps_one_line(self):
        code, out = self._summary(os.path.join(SAMPLES, "h2co_tzvp.molden.input"))
        self.assertEqual(code, 0)
        self.assertIn("HOMO/LUMO:   -7.527 / -1.549 eV", out)
        self.assertNotIn("HOMO/LUMO a:", out)

    def test_a_trace_occupation_is_not_the_homo(self):
        # Natural orbitals: 0.02 is as unoccupied in the summary as in the table.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "no.molden")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(
                "[Molden Format]\n[Atoms] Angs\nH 1 1 0 0 0\nH 2 1 0 0 0.74\n"
                "[MO]\n"
                " Sym= 1a\n Ene= -0.5\n Spin= Alpha\n Occup= 1.98\n"
                " Sym= 2a\n Ene= 0.3\n Spin= Alpha\n Occup= 0.02\n"
                " Sym= 3a\n Ene= 0.9\n Spin= Alpha\n Occup= 0.0\n"
            )
        code, out = self._summary(path)
        self.assertEqual(code, 0)
        self.assertIn("HOMO/LUMO:   -13.606 / 8.163 eV (gap 21.769 eV)", out)


if __name__ == "__main__":
    unittest.main()
