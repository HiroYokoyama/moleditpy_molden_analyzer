"""
tests/test_mo_reference_molden_hi_ecp.py
An orca_2mkl Molden file of a molecule with an effective core potential,
checked against the cubes orca_plot wrote from the same .gbw.

Reference, gzip-compressed (gzip -9 -n) copies of the user's reference set
(tests/sample_outputs/mo_reference/orca_hi_ecp/ of that set), otherwise
byte-identical:

- orca_hi_ecp/: HI (r = 1.609 A along z), ORCA 6.1.1 RKS B3LYP/def2-TZVP,
  which puts the def2 ECP (28 core electrons) on I; 56 spherical functions,
  d and f on I. ORCA's output: NEL 26, basis dimension 56, orbital energies
  11 and 12 (a degenerate pi pair) -0.279109, 13 -0.036689 Eh, occupations
  2 for 0-12. hi_ecp.molden.input is orca_2mkl output. Its [Atoms] row keeps
  the real atomic number, "I 2 53", and a separate [Pseudo] section gives
  the effective core charge, "I 2 25" (53 - 28). The cubes are orca_plot
  output (40x40x40, Bohr); their headers name ORCA's 0-based orbital,
  "Molecular orbital 12 of operator 0" (hi_ecp_mo13, the HOMO) and
  "Molecular orbital 13 of operator 0" (hi_ecp_mo14, the LUMO), and list I
  as "53 25.000000". The MO dialog shows the same 0-based numbers: rows
  "12" HOMO and "13" LUMO, picked here by that visible label.

What is checked, and what was measured (2026-12, numpy 2.5, plugin 0.3.1):

(a) The element. [Atoms] gives Z 53, which _ecp_corrected_z (meant for
    PySCF-style files whose Z column is the effective charge) leaves alone:
    the parser, the structure handed to RDKit, the CLI summary ("HI") and
    the CLI xyz all say I. [Pseudo] is not read: it is only listed in
    data["sections"], and deleting it changes nothing the parser returns.
    The same file rewritten with the effective charge in [Atoms] ("I 2 25",
    as PySCF writes it) still reads as I (53), not Mn (25). The parser does
    not estimate a charge: data["charge"] stays None although the nuclear
    charges (54) and the electrons (26) differ by the 28 ECP electrons.

(b) Occupations: 2 for rows 0-12, 0 for 13-55, 26 electrons; energies of
    rows 11, 12, 13 equal ORCA's table to 1e-6. Program detection is ORCA
    and the orca_2mkl sign conversion is applied: the -1 signs fall on
    exactly I 4f+3, 4f-3, 5f+3, 5f-3 (basis functions 48, 49, 55, 56).
    This file cannot tell whether that conversion is right. The HOMO and
    LUMO carry no f(+-3) weight (max |c| 4.2e-7: pi and sigma orbitals of a
    molecule along z), and flipping the sign of every f(+-3) function on one
    centre is an orthogonal change of basis, so C S C^T is the same with or
    without it (asserted below). triplet CH2 in
    test_mo_reference_molden_ch2_pyscf.py is the test that catches it.

(c) C S C^T = 1 over all 56 orbitals, S being the analytic overlap of the
    engine's own functions (coefficient_conventions.overlap_matrix):
        max |C S C^T - 1| = 2.6e-11                           tolerance 1e-8
    The convention detection reports "standard". (1.8e-7 with the parser's
    Bohr constant before 0.3.1, 0.529177210903; the cubes still match then,
    the grid moving by 2e-7 Bohr.)

(d) The orbital the dialog hands to CalcWorker (tree row selected ->
    regenerate_selected_mos -> _generate_single_mo -> get_engine and
    _coefficient_factors -> BasisSetEngine.evaluate_mo_on_grid) on all
    64000 points of each cube's grid, reconstructed as for CH2 (the atoms'
    extent plus 7 Bohr on every side, spacing extent / (n - 1); the header
    prints both rounded to 6 decimals):

        cube         row   label  max|diff|  max|cube|  rel L2   1 - cos
        hi_ecp_mo13  12    HOMO   5.0e-07    0.281      1.6e-06  1.2e-12
        hi_ecp_mo14  13    LUMO   4.7e-07    0.256      1.3e-06  8.5e-13

    5e-7 is half the last printed digit. Tolerances as for CH2:
    max|diff| <= 1e-5 * max|cube|, rel L2 <= 1e-5, 1 - cos <= 1e-9, no sign
    flip allowed.

(e) The checks fail for the wrong orbital: row 11 (the HOMO's degenerate
    pi partner, 1.1e-10 Eh below it), 13 and 14 against the HOMO cube, and
    11, 12 and 14 against the LUMO cube, all rel L2 1.41 (1 - cos 1.0).
    Asserted: rel L2 > 0.01.
"""

import gzip
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")
C = gui_harness.load_isolated("coefficient_conventions")
M = gui_harness.load_isolated("mo_analysis")
V = gui_harness.load_isolated("vis")
G = gui_harness.load_isolated("gui")
CLI = gui_harness.load_isolated("cli")

REF_DIR = os.path.join(os.path.dirname(__file__), "sample_outputs", "mo_reference")
FOLDER = "orca_hi_ecp"
MOLDEN = os.path.join(FOLDER, "hi_ecp.molden.input")

# cube -> (row label in the MO tree, parser key, HOMO/LUMO column, ORCA header)
CUBES = {
    "hi_ecp_mo13": ("12", "12_restricted", "HOMO", "Molecular orbital 12 of operator 0"),
    "hi_ecp_mo14": ("13", "13_restricted", "LUMO", "Molecular orbital 13 of operator 0"),
}
WRONG_ROWS = {"hi_ecp_mo13": ("11", "13", "14"), "hi_ecp_mo14": ("11", "12", "14")}
ORCA_MARGIN = 7.0  # Bohr beyond the atoms on every side
N_BASIS = 56
N_OCC = 13
ECP_CORE = 28
# ORCA's ORBITAL ENERGIES table, Eh
ORCA_ENERGIES = {11: -0.279109, 12: -0.279109, 13: -0.036689}
I_Z_BOHR = 3.0405693495  # the [Atoms] row, AU

ORTHO_TOL = 1e-8
MAX_DIFF_TOL = 1e-5  # times max|cube|
REL_L2_TOL = 1e-5
COS_TOL = 1e-9  # 1 - cosine
WRONG_ORBITAL_REL_L2 = 1e-2


def _read_text(rel):
    with gzip.open(os.path.join(REF_DIR, rel + ".gz"), "rt", encoding="utf-8") as fh:
        return fh.read()


def _parse_text(text, sign_fix=True):
    parser = P.MoldenParser()
    name = os.path.join(REF_DIR, MOLDEN)
    if sign_fix:
        parser.load_from_memory(text, name)
    else:
        with patch.object(P.MoldenParser, "_component_signs", lambda self, n: [1.0] * n):
            parser.load_from_memory(text, name)
    return parser


def _vectors(data, spin="restricted"):
    n = sum(1 for k in data["mo_coeffs"] if k.endswith("_" + spin))
    return np.array(
        [[c["coeff"] for c in data["mo_coeffs"][f"{i}_{spin}"]["coeffs"]] for i in range(n)]
    )


def _read_cube(name, tmp):
    """The cube, read by the plugin's own cube reader, and its two comment lines."""
    plain = os.path.join(tmp, name + ".cube")
    with gzip.open(os.path.join(REF_DIR, FOLDER, name + ".cube.gz"), "rb") as src, open(
        plain, "wb"
    ) as dst:
        shutil.copyfileobj(src, dst)
    with open(plain, encoding="utf-8") as fh:
        lines = [fh.readline() for _ in range(8)]
    return V.CubeVisualizer._parse_cube(None, plain), lines


def _grid(cube, parser, margin):
    """Every cube point (Bohr) on the reconstructed, unrounded grid."""
    dims = np.asarray(cube["dims"], dtype=int)
    atoms = np.asarray(parser.data["coords"], dtype=float) / P.BOHR_TO_ANG
    origin = atoms.min(axis=0) - margin
    spacing = (atoms.max(axis=0) - atoms.min(axis=0) + 2.0 * margin) / (dims - 1)
    printed = np.array([cube["vectors"][i][i] for i in range(3)], dtype=float)
    off_diag = [cube["vectors"][i][j] for i in range(3) for j in range(3) if i != j]
    if (
        any(off_diag)
        or not np.array_equal(np.round(origin, 6), np.asarray(cube["origin"], dtype=float))
        or not np.array_equal(np.round(spacing, 6), printed)
    ):
        raise AssertionError(
            f"reconstructed grid origin {origin} spacing {spacing} does not round "
            f"to the header's {cube['origin']} {printed}"
        )
    ref = np.asarray(cube["data"], dtype=float)
    if ref.size != int(np.prod(dims)):
        raise AssertionError(f"cube holds {ref.size} values for a {dims} grid")
    idx = np.stack(
        [a.ravel() for a in np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")],
        axis=1,
    )  # C order: z fastest, as cubes are
    return origin + idx * spacing, ref


class _DialogPath:
    """Drives the MO dialog from a selected tree row and captures CalcWorker's input."""

    def __init__(self, parser, tmp):
        def connect_direct(signal, callback, owner=None, signature=(), cleanup=()):
            signal.connect(callback)
            return callback

        self.worker = MagicMock()
        self._patches = [
            patch.object(M, "connect_queued", connect_direct),
            patch.object(M, "_RUNNING_WORKERS", set()),
            patch.object(M, "__file__", os.path.join(tmp, "mo_analysis.py")),
            patch.object(M, "CalcWorker", self.worker),
        ]
        for p in self._patches:
            p.start()
        host = MagicMock()
        host.parser = parser
        host.file_path = parser.filename
        self.dlg = M.MODialog(host, parser.data["mo_coeffs"], result_dir=tmp)
        self.dlg.parent_dlg = host
        self.dlg.mw = MagicMock()

    def close(self):
        for p in reversed(self._patches):
            p.stop()

    def rows(self):
        """{label: (HOMO/LUMO column, parser key)} as the tree shows them."""
        tree = self.dlg.tree
        out = {}
        for i in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(i)
            out[item.text(0)] = (item.text(1), item.data(0, M.Qt.ItemDataRole.UserRole))
        return out

    def evaluate_row(self, label, pts):
        """Select the row labelled *label*, regenerate it, evaluate what the worker got."""
        tree = self.dlg.tree
        for i in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(i)
            item.setSelected(item.text(0) == label)
        self.worker.reset_mock()
        self.dlg.regenerate_selected_mos()
        if self.worker.call_count != 1:
            raise AssertionError(f"row {label!r}: CalcWorker started {self.worker.call_count} times")
        args = self.worker.call_args[0]
        key = args[1].split(" | ")[0]
        engine, coeffs = args[0], np.asarray(args[6], dtype=float)
        return key, engine.evaluate_mo_on_grid(key, pts, coeffs)

    def engine(self):
        return self.dlg.get_engine()


def _metrics(vals, ref):
    diff = vals - ref
    return {
        "max_diff": float(np.abs(diff).max()),
        "max_cube": float(np.abs(ref).max()),
        "rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(ref)),
        "one_minus_cos": float(
            1.0 - vals @ ref / (np.linalg.norm(vals) * np.linalg.norm(ref))
        ),
    }


def _f3_positions(parser):
    """0-based basis functions labelled f+3 or f-3."""
    return [
        k for k, (_a, _s, lab) in enumerate(parser._basis_labels()) if lab.endswith(("f+3", "f-3"))
    ]


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = _read_text(MOLDEN)
        cls.parser = _parse_text(cls.text)
        cls._tmp = tempfile.mkdtemp(prefix="molden_ref_hi_")
        # The dialog writes its cubes beside parser.filename: keep them out of the tree.
        cls.parser.filename = os.path.join(cls._tmp, "hi_ecp.molden.input")
        cls.path = _DialogPath(cls.parser, cls._tmp)

    @classmethod
    def tearDownClass(cls):
        cls.path.close()
        shutil.rmtree(cls._tmp, ignore_errors=True)


class TestIodineKeepsItsElement(_Base):
    """[Atoms] "I 2 53" with [Pseudo] "I 2 25": the atom is iodine everywhere."""

    def test_file_carries_the_real_z_and_a_pseudo_section(self):
        self.assertRegex(self.text, r"(?m)^I\s+2\s+53\s")
        pseudo = self.parser.sections["PSEUDO"][1]
        self.assertEqual([line.split() for line in pseudo if line.strip()], [["I", "2", "25"]])

    def test_parser_reads_iodine(self):
        data = self.parser.data
        self.assertEqual(data["atoms"], ["H", "I"])
        self.assertEqual(data["atomic_numbers"], [1, 53])
        self.assertEqual(P._ecp_corrected_z("I", 53), 53)
        np.testing.assert_allclose(
            data["coords"], [[0.0, 0.0, 0.0], [0.0, 0.0, I_Z_BOHR * P.BOHR_TO_ANG]], atol=1e-12
        )
        self.assertAlmostEqual(data["coords"][1][2], 1.609, places=6)
        self.assertIsNone(data["charge"])
        self.assertIsNone(data["mult"])

    def test_pseudo_is_ignored_without_effect(self):
        self.assertIn("PSEUDO", self.parser.data["sections"])
        stripped = re.sub(r"(?m)^\[Pseudo\]\n(?:I\s+2\s+25\s*\n)", "", self.text)
        self.assertNotIn("[Pseudo]", stripped)
        other = _parse_text(stripped).data
        for key in ("atoms", "atomic_numbers", "coords", "n_basis", "orbital_energies"):
            with self.subTest(key=key):
                self.assertEqual(other[key], self.parser.data[key])
        np.testing.assert_array_equal(_vectors(other), _vectors(self.parser.data))

    def test_effective_charge_in_atoms_is_still_iodine(self):
        # PySCF writes the ECP-reduced charge in the Z column instead.
        rewritten, n = re.subn(r"(?m)^(I\s+2\s+)53(\s)", r"\g<1>25\2", self.text)
        self.assertEqual(n, 1)
        data = _parse_text(rewritten).data
        self.assertEqual(data["atoms"], ["H", "I"])
        self.assertEqual(data["atomic_numbers"], [1, 53])

    def test_structure_handed_to_rdkit_is_hi(self):
        added = []

        class FakeAtom:
            def __init__(self, sym):
                self.sym = sym

        class FakeRWMol:
            def AddAtom(self, atom):
                added.append(atom.sym)
                return len(added) - 1

            def AddConformer(self, conf):
                self.conf = conf

            def GetMol(self):
                return self

        table = MagicMock()
        table.GetAtomicNumber.side_effect = lambda s: P._SYMBOL_TO_Z.get(s.upper(), 0)
        chem = types.SimpleNamespace(
            RWMol=FakeRWMol,
            Atom=FakeAtom,
            Conformer=lambda n: MagicMock(),
            GetPeriodicTable=lambda: table,
        )
        rdkit = types.ModuleType("rdkit")
        rdkit.Chem = chem
        context = MagicMock()
        bonds = MagicMock()
        dlg = G.MoldenAnalyzerDialog(MagicMock(), self.parser, "", context=context)
        dlg.traj_dlg = dlg.freq_dlg = None  # no animation playing
        with patch.dict(sys.modules, {"rdkit": rdkit}), patch.object(G, "Chem", chem), patch.object(
            G, "Point3D", lambda x, y, z: (x, y, z)
        ), patch.object(G, "determine_bonds_without_dummies", bonds):
            dlg.load_structure_3d()
        self.assertEqual(added, ["H", "I"])
        self.assertEqual([P._SYMBOL_TO_Z[s.upper()] for s in added], [1, 53])
        self.assertIsNone(bonds.call_args.kwargs["charge"])
        context.draw_molecule_3d.assert_called_once()

    def test_cli_summary_and_xyz_name_iodine(self):
        import contextlib
        import io

        tmp = tempfile.mkdtemp(prefix="molden_ref_hi_cli_")
        self.addCleanup(shutil.rmtree, tmp, True)
        plain = os.path.join(tmp, "hi_ecp.molden.input")
        with open(plain, "w", encoding="utf-8") as fh:
            fh.write(self.text)

        def run(*argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = CLI.main(list(argv))
            return code, out.getvalue(), err.getvalue()

        code, out, err = run("parse", plain)
        self.assertEqual(code, 0, err)
        self.assertIn("Written by:  ORCA", out)
        self.assertIn("Molecule:    HI, 2 atoms, charge unknown, multiplicity unknown", out)
        self.assertIn("Orbitals:    56 (restricted)", out)
        # ORCA: HOMO -7.5949 eV, LUMO -0.9984 eV
        self.assertIn("HOMO/LUMO:   -7.595 / -0.998 eV", out)

        code, out, err = run("xyz", plain)
        self.assertEqual(code, 0, err)
        lines = out.splitlines()
        self.assertEqual(lines[0], "2")
        self.assertEqual([ln.split()[0] for ln in lines[2:4]], ["H", "I"])
        self.assertAlmostEqual(float(lines[3].split()[3]), 1.609, places=6)


class TestOccupationsAndSigns(_Base):
    """26 valence electrons, HOMO 12, LUMO 13, and the orca_2mkl sign conversion."""

    def test_occupations_and_energies(self):
        data = self.parser.data
        self.assertEqual(data["program"], "ORCA")
        self.assertFalse(data["is_unrestricted"])
        self.assertEqual(data["n_basis"], N_BASIS)
        self.assertEqual(len(data["mo_coeffs"]), N_BASIS)
        occ = [data["mo_coeffs"][f"{i}_restricted"]["occ"] for i in range(N_BASIS)]
        self.assertEqual(occ, [2.0] * N_OCC + [0.0] * (N_BASIS - N_OCC))
        self.assertEqual(sum(occ), 26.0)
        self.assertEqual(sum(data["atomic_numbers"]) - sum(occ), ECP_CORE)
        for i, energy in ORCA_ENERGIES.items():
            with self.subTest(orbital=i):
                self.assertAlmostEqual(data["mo_coeffs"][f"{i}_restricted"]["energy"], energy, places=6)

    def test_tree_rows_are_zero_based(self):
        rows = self.path.rows()
        self.assertEqual(rows["11"], ("HOMO-1", "11_restricted"))
        for name, (label, key, frontier, _header) in CUBES.items():
            with self.subTest(cube=name):
                self.assertEqual(rows[label], (frontier, key))

    def test_cube_headers_name_the_same_orbital_and_iodine(self):
        for name, (_label, _key, _frontier, header) in CUBES.items():
            with self.subTest(cube=name):
                _cube, lines = _read_cube(name, self._tmp)
                self.assertEqual(lines[1].strip(), header)
                self.assertEqual(lines[7].split()[:2], ["53", "25.000000"])

    def test_orca_sign_conversion_hits_exactly_the_iodine_f3_functions(self):
        self.assertTrue(self.parser.data.get("orca_sign_fix"))
        signs = self.parser._component_signs(N_BASIS)
        negative = [k for k, s in enumerate(signs) if s < 0]
        self.assertEqual(negative, _f3_positions(self.parser))
        labels = self.parser._basis_labels()
        self.assertEqual(
            [labels[k][1:] for k in negative],
            [("I", "4f+3"), ("I", "4f-3"), ("I", "5f+3"), ("I", "5f-3")],
        )
        raw = _vectors(_parse_text(self.text, sign_fix=False).data)
        np.testing.assert_array_equal(_vectors(self.parser.data)[:, negative], -raw[:, negative])

    def test_frontier_orbitals_carry_no_f3_weight(self):
        # Why this file cannot check the sign conversion on the cubes.
        cmat = _vectors(self.parser.data)
        f3 = _f3_positions(self.parser)
        # measured: 4.2e-7
        self.assertLess(float(np.abs(cmat[[11, 12, 13]][:, f3]).max()), 1e-5)

    def test_orthonormal_over_the_engine_basis(self):
        engine = self.path.engine()
        s = C.overlap_matrix(engine)
        cmat = _vectors(self.parser.data)
        dev = float(np.abs(cmat @ s @ cmat.T - np.eye(N_BASIS)).max())
        # measured: 2.6e-11
        self.assertLess(dev, ORTHO_TOL, f"max |C S C^T - 1| = {dev:.3e}")
        name, factors, _dev = C.detect_coefficient_convention(engine, list(cmat))
        self.assertEqual(name, "standard")
        np.testing.assert_array_equal(factors, np.ones(N_BASIS))

        # Flipping every f(+-3) function on the one centre that has them is an
        # orthogonal change of basis: orthonormality cannot see the conversion.
        raw = _vectors(_parse_text(self.text, sign_fix=False).data)
        dev_raw = float(np.abs(raw @ s @ raw.T - np.eye(N_BASIS)).max())
        self.assertLess(abs(dev_raw - dev), 1e-12)


class TestHIAgainstOrcaPlot(_Base):
    """The dialog's HOMO and LUMO rows against orca_plot's cubes."""

    def _cube(self, name):
        cube, _lines = _read_cube(name, self._tmp)
        return _grid(cube, self.parser, ORCA_MARGIN)

    def test_dialog_rows_match_the_orca_plot_cubes(self):
        for name, (label, key, _frontier, _header) in CUBES.items():
            with self.subTest(cube=name, row=label):
                pts, ref = self._cube(name)
                got_key, vals = self.path.evaluate_row(label, pts)
                self.assertEqual(got_key, key)
                m = _metrics(vals, ref)
                msg = f"{name} row {label}: {m}"
                self.assertLessEqual(m["max_diff"], MAX_DIFF_TOL * m["max_cube"], msg)
                self.assertLessEqual(m["rel_l2"], REL_L2_TOL, msg)
                self.assertLessEqual(m["one_minus_cos"], COS_TOL, msg)

    def test_neighbouring_rows_do_not_match(self):
        for name, wrong_rows in WRONG_ROWS.items():
            pts, ref = self._cube(name)
            for wrong in wrong_rows:
                with self.subTest(cube=name, row=wrong):
                    _k, vals = self.path.evaluate_row(wrong, pts)
                    m = _metrics(vals, ref)
                    # measured: 1.41 for every pair, the degenerate partner included
                    self.assertGreater(m["rel_l2"], WRONG_ORBITAL_REL_L2, f"{name} vs {wrong}: {m}")


if __name__ == "__main__":
    unittest.main()
