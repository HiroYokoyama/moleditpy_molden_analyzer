"""
tests/test_mo_reference_molden_ch2_pyscf.py
Open-shell (orca_2mkl, UKS) and Cartesian (PySCF, [6d] [10f] [15g]) Molden
files checked against the cubes written by the same programs.

References, gzip-compressed (gzip -9 -n) copies of the user's reference set
(tests/sample_outputs/mo_reference/ of that set), otherwise byte-identical:

- orca_ch2_triplet/: triplet CH2, ORCA 6.1.1 UKS B3LYP/def2-TZVP (43
  functions, [5D] [7F] [9G], f on C). ch2_triplet.molden.input is orca_2mkl
  output; the cubes are orca_plot output (40x40x40, Bohr) of the same .gbw.
  The file names carry 1-based numbers; each header names ORCA's 0-based
  orbital and operator ("Molecular orbital 3 of operator 0"):
      alpha_mo4 -> alpha 3,  alpha_mo5 -> alpha 4,
      beta_mo3  -> beta 2,   beta_mo4  -> beta 3.
  The MO dialog shows the same 0-based numbers, with the spin as a suffix:
  rows "3 (a)" HOMO-1, "4 (a)" HOMO, "2 (b)" HOMO, "3 (b)" LUMO (5 alpha
  and 3 beta electrons). The rows are picked by that visible label.
- pyscf_h2o_cart/: H2O, PySCF 2.14.0 RHF/cc-pVTZ with cart=True (65
  Cartesian functions). h2o_ccpvtz_cart.molden is pyscf.tools.molden
  output; the cubes are pyscf.tools.cubegen output (40x40x40, Bohr) of the
  same coefficient matrix, for 1-based MO 5 (HOMO), 6 (LUMO) and 57 (the
  virtual with the largest f Mulliken weight, 1.59); the dialog's rows are
  "4" HOMO, "5" LUMO and "56" LUMO+51. The file has no [Title]: its
  banner, "made by pyscf v[2.14.0]", sits on the [Molden Format] line, so
  the program is PySCF and the orca_2mkl sign conversion is not applied
  (that conversion only touches pure f/g shells, and this file has none).

What is checked, and what was measured (2026-12, numpy 2.5):

(a) Reading. The ORCA file is unrestricted with 43 alpha and 43 beta
    orbitals keyed "N_alpha" / "N_beta", occupations 1 for alpha 0-4 and
    beta 0-2, 0 otherwise. The PySCF file is restricted, every d and f
    shell Cartesian, and the energies of rows 4, 5, 56 equal PySCF's own
    summary (-0.505334, 0.132222, 7.241959 Eh) to 1e-6.

(b) C S C^T = 1 per spin, S being the analytic overlap of the engine's own
    functions (coefficient_conventions.overlap_matrix):
        ORCA alpha 9.5e-11, beta 9.4e-11; PySCF 3.9e-13      tolerance 1e-8
    (3.5e-7 and 5.0e-7 before 0.3.1, when the parser's Bohr constant
    differed from the engine's by 7.2e-8.)
    The convention detection reports "standard" for both. For the PySCF
    file it actually computes the norms, since it has Cartesian shells:
    max |<psi|psi> - 1| = 1.9e-13 as written, and with the other writers'
    factors 5.26 (Psi4 <= 1.3.2), 245 (CFOUR), 474 (Turbomole), so the
    detection cannot misfire into one of them. PySCF evaluates its
    Cartesian functions with one normalization per shell (that of x^l, as
    the old Psi4 did) and its Molden writer rescales the coefficients to
    unit-normalized Cartesian functions: the 5.26 above is what the file
    would show without that rescale. Rewritten into each of the other
    conventions, the same orbitals are recognised and restored (deviation
    1.9e-13 after restoring).

(c) The orbital the dialog hands to CalcWorker (tree row selected ->
    regenerate_selected_mos -> _generate_single_mo -> get_engine and
    _coefficient_factors -> BasisSetEngine.evaluate_mo_on_grid) on all
    64000 points of each cube's grid.

    Both headers round the spacing to 6 decimals, which on the printed grid
    leaves differences of 4-19e-6 where the orbitals are steepest (rel L2
    5e-6 to 2e-5). The grids are reconstructed instead, from the atoms in
    the Molden file: orca_plot used the atoms' extent plus 7 Bohr on every
    side, cubegen its default 3 Bohr margin, both with spacing
    extent / (n - 1). The test asserts the reconstruction rounds to the
    printed origin and spacing, then compares on it:

        file   cube        row     max|diff|  max|cube|  rel L2   1 - cos
        ORCA   alpha_mo4   3 (a)   5.1e-07    0.398      1.4e-06  9e-13
        ORCA   alpha_mo5   4 (a)   5.0e-07    0.367      1.4e-06  1e-12
        ORCA   beta_mo3    2 (b)   5.1e-07    0.300      1.4e-06  1e-12
        ORCA   beta_mo4    3 (b)   5.0e-07    0.340      1.5e-06  1e-12
        PySCF  homo        4       5.0e-07    0.651      1.3e-06  8e-13
        PySCF  lumo        5       5.1e-07    0.241      8.2e-07  3e-13
        PySCF  mo57        56      5.4e-07    0.725      1.2e-06  7e-13

    5e-7 is half the last printed digit (%.5E), so this is the cubes'
    floor. Tolerances: max|diff| <= 1e-5 * max|cube|, rel L2 <= 1e-5,
    1 - cos <= 1e-9. No sign flip is allowed: each cube was written from
    the very vector the Molden file holds, so it has no phase of its own.

(d) The checks fail for the wrong orbital (same full grids). The other
    spin's row with the same number: rel L2 1.99 (alpha 3 vs beta 3,
    cosine -0.98), 0.189 (alpha 4, cosine 0.982), 0.034 (beta 2 vs alpha 2,
    the nearest pair, cosine 0.9994), 1.99 (beta 3). The neighbouring rows
    of the same spin, and of the PySCF file: rel L2 1.33 to 1.52.
    Asserted: rel L2 > 0.01.
    Without the orca_2mkl sign conversion: C S C^T deviates by 3.36 (alpha)
    and 3.31 (beta); alpha 4 and beta 2 miss the cubes by rel L2 2.1e-3
    and 1.4e-2 (alpha 3 and beta 3 carry no f(+-3) weight and still match,
    1.4e-6). The norms give this away, and the dialog reverses the signs
    itself. The PySCF orbitals drawn with another writer's factors miss
    MO 57 by rel L2 1.09 (Psi4 <= 1.3.2), 12.1 (CFOUR), 14.8 (Turbomole).
"""

import gzip
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")
C = gui_harness.load_isolated("coefficient_conventions")
M = gui_harness.load_isolated("mo_analysis")
V = gui_harness.load_isolated("vis")

REF_DIR = os.path.join(os.path.dirname(__file__), "sample_outputs", "mo_reference")
ORCA_MOLDEN = os.path.join("orca_ch2_triplet", "ch2_triplet.molden.input")
PYSCF_MOLDEN = os.path.join("pyscf_h2o_cart", "h2o_ccpvtz_cart.molden")

# cube -> (row label in the MO tree, parser key, HOMO/LUMO column, ORCA header)
ORCA_CUBES = {
    "ch2_triplet_alpha_mo4": ("3 (a)", "3_alpha", "HOMO-1", "Molecular orbital 3 of operator 0"),
    "ch2_triplet_alpha_mo5": ("4 (a)", "4_alpha", "HOMO", "Molecular orbital 4 of operator 0"),
    "ch2_triplet_beta_mo3": ("2 (b)", "2_beta", "HOMO", "Molecular orbital 2 of operator 1"),
    "ch2_triplet_beta_mo4": ("3 (b)", "3_beta", "LUMO", "Molecular orbital 3 of operator 1"),
}
ORCA_MARGIN = 7.0  # Bohr beyond the atoms on every side (from the headers)
SIGN_SENSITIVE = ("ch2_triplet_alpha_mo5", "ch2_triplet_beta_mo3")

# cube -> (row label, parser key, HOMO/LUMO column, PySCF's orbital energy in Eh)
PYSCF_CUBES = {
    "h2o_ccpvtz_cart_homo": ("4", "4_restricted", "HOMO", -0.505334),
    "h2o_ccpvtz_cart_lumo": ("5", "5_restricted", "LUMO", 0.132222),
    "h2o_ccpvtz_cart_mo57": ("56", "56_restricted", "LUMO+51", 7.241959),
}
PYSCF_MARGIN = 3.0  # cubegen's default margin, Bohr

ORTHO_TOL = 1e-8
MAX_DIFF_TOL = 1e-5  # times max|cube|
REL_L2_TOL = 1e-5
COS_TOL = 1e-9  # 1 - cosine
WRONG_ORBITAL_REL_L2 = 1e-2


def _read_text(rel):
    with gzip.open(os.path.join(REF_DIR, rel + ".gz"), "rt", encoding="utf-8") as fh:
        return fh.read()


def _parse(rel, sign_fix=True):
    parser = P.MoldenParser()
    name = os.path.join(REF_DIR, rel)
    if sign_fix:
        parser.load_from_memory(_read_text(rel), name)
    else:
        with patch.object(P.MoldenParser, "_component_signs", lambda self, n: [1.0] * n):
            parser.load_from_memory(_read_text(rel), name)
    return parser


def _vectors(data, spin):
    n = sum(1 for k in data["mo_coeffs"] if k.endswith("_" + spin))
    return np.array(
        [[c["coeff"] for c in data["mo_coeffs"][f"{i}_{spin}"]["coeffs"]] for i in range(n)]
    )


def _read_cube(folder, name, tmp):
    """The cube, read by the plugin's own cube reader, and its two comment lines."""
    plain = os.path.join(tmp, name + ".cube")
    with gzip.open(os.path.join(REF_DIR, folder, name + ".cube.gz"), "rb") as src, open(
        plain, "wb"
    ) as dst:
        shutil.copyfileobj(src, dst)
    with open(plain, encoding="utf-8") as fh:
        comments = [fh.readline().strip(), fh.readline().strip()]
    return V.CubeVisualizer._parse_cube(None, plain), comments


def _grid(cube, parser, margin):
    """Every cube point (Bohr) on the reconstructed, unrounded grid.

    The writer's box is the atoms' extent plus *margin* on each side, with
    spacing extent / (n - 1); the header prints both rounded to 6 decimals.
    """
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


class _Base(unittest.TestCase):
    MOLDEN = ORCA_MOLDEN
    SIGN_FIX = True

    @classmethod
    def setUpClass(cls):
        cls.parser = _parse(cls.MOLDEN, cls.SIGN_FIX)
        cls._tmp = tempfile.mkdtemp(prefix="molden_ref2_")
        cls.path = _DialogPath(cls.parser, cls._tmp)

    @classmethod
    def tearDownClass(cls):
        cls.path.close()
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _cube(self, folder, name, margin):
        cube, comments = _read_cube(folder, name, self._tmp)
        pts, ref = _grid(cube, self.parser, margin)
        return pts, ref, comments

    def _assert_matches(self, m, msg):
        self.assertLessEqual(m["max_diff"], MAX_DIFF_TOL * m["max_cube"], msg)
        self.assertLessEqual(m["rel_l2"], REL_L2_TOL, msg)
        self.assertLessEqual(m["one_minus_cos"], COS_TOL, msg)


class TestTripletCH2AgainstOrca(_Base):
    """orca_2mkl UKS orbitals, per spin, as the MO dialog shows and draws them."""

    def test_file_is_read_as_unrestricted_orca(self):
        data = self.parser.data
        self.assertEqual(data["program"], "ORCA")
        self.assertTrue(data.get("orca_sign_fix"))
        self.assertTrue(data["is_unrestricted"])
        self.assertEqual(data["n_basis"], 43)
        self.assertEqual(len(data["mo_coeffs"]), 86)
        text = _read_text(ORCA_MOLDEN)
        self.assertEqual(len(re.findall(r"^\s*Spin=\s*Alpha\s*$", text, re.M)), 43)
        self.assertEqual(len(re.findall(r"^\s*Spin=\s*Beta\s*$", text, re.M)), 43)
        for spin, n_occ in (("alpha", 5), ("beta", 3)):
            occ = [data["mo_coeffs"][f"{i}_{spin}"]["occ"] for i in range(43)]
            self.assertEqual(occ, [1.0] * n_occ + [0.0] * (43 - n_occ), spin)
            self.assertTrue(
                all(data["mo_coeffs"][f"{i}_{spin}"]["spin"] == spin for i in range(43))
            )
        # ORCA's ORBITAL ENERGIES table: alpha 4 -0.246076, beta 2 -0.436544 Eh.
        self.assertAlmostEqual(data["mo_coeffs"]["4_alpha"]["energy"], -0.246076, places=6)
        self.assertAlmostEqual(data["mo_coeffs"]["2_beta"]["energy"], -0.436544, places=6)

    def test_tree_rows_are_zero_based_with_the_spin_suffix(self):
        rows = self.path.rows()
        for name, (label, key, frontier, _header) in ORCA_CUBES.items():
            with self.subTest(cube=name):
                self.assertEqual(rows[label], (frontier, key))

    def test_cube_headers_name_the_same_orbital(self):
        for name, (_label, _key, _frontier, header) in ORCA_CUBES.items():
            with self.subTest(cube=name):
                _cube, comments = _read_cube("orca_ch2_triplet", name, self._tmp)
                self.assertEqual(comments[1], header)

    def test_each_spin_is_orthonormal_over_the_engine_basis(self):
        engine = self.path.engine()
        s = C.overlap_matrix(engine)
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                cmat = _vectors(self.parser.data, spin)
                dev = float(np.abs(cmat @ s @ cmat.T - np.eye(len(cmat))).max())
                self.assertLess(dev, ORTHO_TOL, f"{spin}: max |C S C^T - 1| = {dev:.3e}")
        vectors = [[c["coeff"] for c in mo["coeffs"]] for mo in self.parser.data["mo_coeffs"].values()]
        name, factors, _dev = C.detect_coefficient_convention(engine, vectors)
        self.assertEqual(name, "standard")
        np.testing.assert_array_equal(factors, np.ones(43))

    def test_dialog_rows_match_the_orca_plot_cubes(self):
        for name, (label, key, _frontier, _header) in ORCA_CUBES.items():
            with self.subTest(cube=name, row=label):
                pts, ref, _c = self._cube("orca_ch2_triplet", name, ORCA_MARGIN)
                got_key, vals = self.path.evaluate_row(label, pts)
                self.assertEqual(got_key, key)
                m = _metrics(vals, ref)
                self._assert_matches(m, f"{name} row {label}: {m}")

    def test_other_spin_and_neighbouring_rows_do_not_match(self):
        for name, (label, _key, _frontier, _header) in ORCA_CUBES.items():
            pts, ref, _c = self._cube("orca_ch2_triplet", name, ORCA_MARGIN)
            idx, spin = label.split()
            other = "(b)" if spin == "(a)" else "(a)"
            for wrong in (f"{idx} {other}", f"{int(idx) - 1} {spin}", f"{int(idx) + 1} {spin}"):
                with self.subTest(cube=name, row=wrong):
                    _k, vals = self.path.evaluate_row(wrong, pts)
                    m = _metrics(vals, ref)
                    # measured: other spin 0.034 to 1.99, neighbours >= 1.41
                    self.assertGreater(m["rel_l2"], WRONG_ORBITAL_REL_L2, f"{name} vs {wrong}: {m}")


class TestTripletCH2WithoutTheOrcaSignConversion(_Base):
    """f(+-3) signs read as written: wrong in the data, corrected by the dialog."""

    SIGN_FIX = False

    def test_orbitals_are_far_from_orthonormal(self):
        s = C.overlap_matrix(self.path.engine())
        for spin in ("alpha", "beta"):
            with self.subTest(spin=spin):
                cmat = _vectors(self.parser.data, spin)
                dev = float(np.abs(cmat @ s @ cmat.T - np.eye(len(cmat))).max())
                # measured: alpha 3.36, beta 3.31
                self.assertGreater(dev, 1.0, f"{spin}: max |C S C^T - 1| = {dev:.3e}")

    def test_the_dialog_corrects_the_orbitals_with_f_weight(self):
        for name in SIGN_SENSITIVE:
            label = ORCA_CUBES[name][0]
            with self.subTest(cube=name):
                pts, ref, _c = self._cube("orca_ch2_triplet", name, ORCA_MARGIN)
                _k, vals = self.path.evaluate_row(label, pts)
                m = _metrics(vals, ref)
                # as read they miss by rel L2 2.1e-3 (alpha 4) and 1.4e-2 (beta 2)
                self._assert_matches(m, f"{name}: {m}")


class TestCartesianPySCF(_Base):
    """PySCF's Cartesian d/f orbitals, as the MO dialog shows and draws them."""

    MOLDEN = PYSCF_MOLDEN

    def test_file_is_read_as_restricted_cartesian_pyscf(self):
        data = self.parser.data
        self.assertEqual(data["program"], "PySCF")
        self.assertEqual(data["title"], "")
        self.assertFalse(data.get("orca_sign_fix"))
        self.assertFalse(data["is_unrestricted"])
        self.assertEqual(data["n_basis"], 65)
        self.assertEqual(data["pure"], {"d": False, "f": False, "g": False})
        high = [(sh["l"], sh["pure"]) for sh in data["basis_set_shells"] if sh["l"] >= 2]
        self.assertEqual(sorted(high), [(2, False)] * 4 + [(3, False)])
        self.assertEqual(len(data["mo_coeffs"]), 65)
        occ = [data["mo_coeffs"][f"{i}_restricted"]["occ"] for i in range(65)]
        self.assertEqual(occ, [2.0] * 5 + [0.0] * 60)
        for name, (_label, key, _frontier, energy) in PYSCF_CUBES.items():
            with self.subTest(cube=name):
                self.assertAlmostEqual(data["mo_coeffs"][key]["energy"], energy, places=6)

    def test_tree_rows_are_zero_based(self):
        rows = self.path.rows()
        for name, (label, key, frontier, _energy) in PYSCF_CUBES.items():
            with self.subTest(cube=name):
                self.assertEqual(rows[label], (frontier, key))

    def test_orbitals_are_orthonormal_in_the_standard_convention(self):
        engine = self.path.engine()
        s = C.overlap_matrix(engine)
        cmat = np.array(
            [
                C.to_canonical_coefficients(engine, v)
                for v in _vectors(self.parser.data, "restricted")
            ]
        )
        dev = float(np.abs(cmat @ s @ cmat.T - np.eye(65)).max())
        self.assertLess(dev, ORTHO_TOL, f"max |C S C^T - 1| = {dev:.3e}")

        name, factors, norm_dev = C.detect_coefficient_convention(engine, list(cmat))
        self.assertEqual(name, "standard")
        np.testing.assert_array_equal(factors, np.ones(65))
        # Computed, not skipped: the basis has Cartesian shells.
        self.assertIsNotNone(norm_dev)
        self.assertLess(norm_dev, ORTHO_TOL)
        for conv, table in C.CARTESIAN_COEFFICIENT_CONVENTIONS.items():
            with self.subTest(convention=conv):
                scaled = cmat * C._convention_factors(engine, table)
                dev = float(np.abs(C.orbital_norms(scaled, s) - 1.0).max())
                # measured: Psi4 <= 1.3.2 5.26, CFOUR 245, Turbomole 474
                self.assertGreater(dev, 1.0, f"{conv}: max |<psi|psi> - 1| = {dev:.3g}")

    def test_dialog_rows_match_the_cubegen_cubes(self):
        for name, (label, key, _frontier, _energy) in PYSCF_CUBES.items():
            with self.subTest(cube=name, row=label):
                pts, ref, _c = self._cube("pyscf_h2o_cart", name, PYSCF_MARGIN)
                got_key, vals = self.path.evaluate_row(label, pts)
                self.assertEqual(got_key, key)
                m = _metrics(vals, ref)
                self._assert_matches(m, f"{name} row {label}: {m}")

    def test_neighbouring_rows_do_not_match(self):
        for name, (label, _key, _frontier, _energy) in PYSCF_CUBES.items():
            pts, ref, _c = self._cube("pyscf_h2o_cart", name, PYSCF_MARGIN)
            for wrong in (str(int(label) - 1), str(int(label) + 1)):
                with self.subTest(cube=name, row=wrong):
                    _k, vals = self.path.evaluate_row(wrong, pts)
                    m = _metrics(vals, ref)
                    # measured: 1.33 to 1.52
                    self.assertGreater(m["rel_l2"], WRONG_ORBITAL_REL_L2, f"{name} vs {wrong}: {m}")

    def test_another_writers_factors_would_not_match(self):
        engine = self.path.engine()
        pts, ref, _c = self._cube("pyscf_h2o_cart", "h2o_ccpvtz_cart_mo57", PYSCF_MARGIN)
        for conv, table in C.CARTESIAN_COEFFICIENT_CONVENTIONS.items():
            with self.subTest(convention=conv):
                factors = C._convention_factors(engine, table)
                forced = lambda _engine, _vectors, f=factors, n=conv: (n, f, 0.0)  # noqa: E731
                with patch.object(M, "detect_coefficient_convention", forced):
                    self.path.dlg._coef_convention = None
                    try:
                        _k, vals = self.path.evaluate_row("56", pts)
                    finally:
                        self.path.dlg._coef_convention = None
                m = _metrics(vals, ref)
                # measured: Psi4 <= 1.3.2 1.09, CFOUR 12.1, Turbomole 14.8
                self.assertGreater(m["rel_l2"], 0.5, f"{conv}: {m}")


class TestCartesianPySCFRewritten(unittest.TestCase):
    """The PySCF orbitals rewritten in another writer's convention are recognised and restored."""

    def test_each_convention_is_detected_and_still_matches(self):
        tmp = tempfile.mkdtemp(prefix="molden_ref2_conv_")
        self.addCleanup(shutil.rmtree, tmp, True)
        for conv, table in C.CARTESIAN_COEFFICIENT_CONVENTIONS.items():
            with self.subTest(convention=conv):
                parser = _parse(PYSCF_MOLDEN)
                path = _DialogPath(parser, tmp)
                try:
                    factors = C._convention_factors(path.engine(), table)
                    for mo in parser.data["mo_coeffs"].values():
                        for c, f in zip(mo["coeffs"], factors):
                            c["coeff"] /= f
                    engine = path.engine()
                    vectors = [
                        C.to_canonical_coefficients(engine, v)
                        for v in _vectors(parser.data, "restricted")
                    ]
                    name, _f, dev = C.detect_coefficient_convention(engine, vectors)
                    self.assertEqual(name, conv)
                    self.assertLess(dev, ORTHO_TOL)
                    cube, _comments = _read_cube("pyscf_h2o_cart", "h2o_ccpvtz_cart_mo57", tmp)
                    pts, ref = _grid(cube, parser, PYSCF_MARGIN)
                    _k, vals = path.evaluate_row("56", pts)
                finally:
                    path.close()
                m = _metrics(vals, ref)
                self.assertLessEqual(m["rel_l2"], REL_L2_TOL, f"{conv}: {m}")


if __name__ == "__main__":
    unittest.main()
