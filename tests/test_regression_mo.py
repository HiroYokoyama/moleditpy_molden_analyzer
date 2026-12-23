"""
tests/test_bugfix_molden_mo.py
MO coefficients checked against the engine's own basis functions (C^T S C).

Turbomole, CFOUR and Psi4 <= 1.3.2 write the MO coefficients of Cartesian
d/f/g shells for differently normalized functions than the unit-normalized
ones the engine evaluates (and the Molden program, PySCF and Molpro write).
Read as written, those orbitals came out with the wrong d/f/g weight -- a
plausible picture with misplaced lobes and, for a pure-d orbital, an amplitude
off by up to sqrt(105) for g.
"""

import gzip
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")
E = gui_harness.load_isolated("mo_engine")
C = gui_harness.load_isolated("coefficient_conventions")
M = gui_harness.load_isolated("mo_analysis")

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")
BOHR_TO_ANG = 0.529177249


def _parse(text, name="job.molden"):
    parser = P.MoldenParser()
    parser.load_from_memory(text, name)
    return parser


def _engine(data):
    """BasisSetEngine built from parser data exactly as MODialog.get_engine does."""
    shells = [
        {
            "type": s["l"],
            "cartesian": s["l"] >= 2 and not s["pure"],
            "center": np.array(s["origin"]) / BOHR_TO_ANG,
            "exps": np.array(s["exps"]),
            "coeffs": np.array(s["coeffs"]),
        }
        for s in data["basis_set_shells"]
    ]
    return E.BasisSetEngine(shells)


def _matrix(data, spin):
    """MO coefficient rows in the engine's canonical component order."""
    keys = sorted(
        (k for k, v in data["mo_coeffs"].items() if v["spin"] == spin),
        key=lambda k: int(k.split("_")[0]),
    )
    eng = _engine(data)
    return np.array(
        [
            C.to_canonical_coefficients(
                eng, [c["coeff"] for c in data["mo_coeffs"][k]["coeffs"]]
            )
            for k in keys
        ]
    )


# Two centres, every shell type the engine draws, all Cartesian (no flags).
_SHELLS = {
    1: [("s", [(5.0, 0.4), (1.2, 0.7)]), ("p", [(1.1, 1.0)]),
        ("d", [(0.9, 1.0)]), ("f", [(0.8, 1.0)]), ("g", [(0.7, 1.0)])],
    2: [("s", [(1.3, 1.0)]), ("p", [(0.9, 1.0)]), ("d", [(0.8, 1.0)])],
}  # fmt: skip
_ATOMS = "[Atoms] AU\nO 1 8 0.0 0.0 0.0\nH 2 1 0.3 0.4 1.8\n"


def _gto_text():
    lines = ["[GTO]"]
    for atom, shells in _SHELLS.items():
        lines.append(f"  {atom} 0")
        for letter, prims in shells:
            lines.append(f"{letter} {len(prims)} 1.00")
            lines += [f"  {a:.6f}  {c:.6f}" for a, c in prims]
        lines.append("")
    return "\n".join(lines) + "\n"


def _molden(coeff_rows, occs):
    # Rows are over the engine's canonical functions; the file holds Molden
    # order. Only the Cartesian f slice (basis functions 10..19 of the
    # synthetic basis) moves, by the inverse of the canonical permutation.
    coeff_rows = np.array(coeff_rows, dtype=float)
    inverse = np.argsort(C.CARTESIAN_F_PERMUTATION)
    coeff_rows[:, 10:20] = coeff_rows[:, 10:20][:, inverse]
    out = ["[Molden Format]", _ATOMS + _gto_text().rstrip("\n"), "[MO]"]
    for i, (row, occ) in enumerate(zip(coeff_rows, occs)):
        out += [" Sym= A", f" Ene= {-1.0 + 0.1 * i:.4f}", " Spin= Alpha", f" Occup= {occ}"]
        out += [f"{k + 1:4d} {v: .12e}" for k, v in enumerate(row)]
    return "\n".join(out) + "\n"


def _true_orbitals():
    """Orthonormal orbitals over the unit-normalized Cartesian functions (Loewdin)."""
    n = sum({"s": 1, "p": 3, "d": 6, "f": 10, "g": 15}[t] for sh in _SHELLS.values() for t, _ in sh)
    probe = _parse(_molden(np.eye(n), [0.0] * n))
    eng = _engine(probe.data)
    vals, vecs = np.linalg.eigh(C.overlap_matrix(eng))
    c = vecs @ np.diag(vals**-0.5) @ vecs.T
    # Mix so that every orbital carries every shell, not one function each.
    q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(n, n)))
    return (c @ q).T, eng


class TestOverlapMatrixAgainstGrid(unittest.TestCase):
    """overlap_matrix() checked by brute-force quadrature, not by itself."""

    def test_two_centre_cartesian_overlaps_match_a_grid_integral(self):
        rows, _eng = _true_orbitals()
        eng = _engine(_parse(_molden(np.eye(len(rows)), [0.0] * len(rows))).data)
        s = C.overlap_matrix(eng)
        ax = np.linspace(-6.0, 8.0, 71)
        h = ax[1] - ax[0]
        x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
        pts = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        picks = [0, 2, 5, 9, 14, 22, 37, 41, 44]  # s, p, d, f, g on O; s, p, d on H
        vals = {}
        for i in picks:
            unit = np.zeros(eng.n_basis)
            unit[i] = 1.0
            vals[i] = eng.evaluate_mo_on_grid(0, pts, unit)
        for i in picks:
            for j in picks:
                grid = float(np.sum(vals[i] * vals[j]) * h**3)
                self.assertAlmostEqual(s[i, j], grid, places=5, msg=(i, j))
        # Each Cartesian function is unit-normalized, the Molden convention.
        np.testing.assert_allclose(np.diag(s), 1.0, atol=1e-12)


class TestSampleFilesAreOrthonormal(unittest.TestCase):
    """C^T S C = 1 for every sample: shells, order, signs and units all agree."""

    def test_every_sample_molden_file(self):
        names = sorted(f for f in os.listdir(SAMPLES) if f.endswith(".molden.input"))
        self.assertTrue(names)
        for name in names:
            with open(os.path.join(SAMPLES, name), encoding="utf-8") as fh:
                data = _parse(fh.read(), name).data
            eng = _engine(data)
            s = C.overlap_matrix(eng)
            for spin in sorted({v["spin"] for v in data["mo_coeffs"].values()}):
                with self.subTest(file=name, spin=spin):
                    c = _matrix(data, spin)
                    dev = np.abs(c @ s @ c.T - np.eye(len(c))).max()
                    self.assertLess(dev, 1e-5)

    def test_orca_g_shell_signs_are_what_make_them_orthonormal(self):
        # orca_2mkl writes f(+-3), g(+-3), g(+-4) with ORCA's own sign;
        # without the parser's sign fix the same file is far from orthonormal.
        with open(os.path.join(SAMPLES, "h2o_qzvp.molden.input"), encoding="utf-8") as fh:
            text = fh.read()
        parser = P.MoldenParser()
        with patch.object(P.MoldenParser, "_component_signs", lambda self, n: [1.0] * n):
            parser.load_from_memory(text, "h2o_qzvp.molden.input")
        data = parser.data
        c = _matrix(data, "restricted")
        s = C.overlap_matrix(_engine(data))
        self.assertGreater(np.abs(c @ s @ c.T - np.eye(len(c))).max(), 1.0)


class TestCartesianCoefficientConventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.eng = _true_orbitals()
        cls.occs = [2.0] * 5 + [0.0] * (len(cls.rows) - 5)

    def _written_as(self, convention):
        factors = (
            np.ones(self.eng.n_basis)
            if convention == "standard"
            else C._convention_factors(self.eng, C.CARTESIAN_COEFFICIENT_CONVENTIONS[convention])
        )
        return _parse(_molden(self.rows / factors, self.occs)).data

    def test_each_writer_is_recognised_and_restored(self):
        for convention in ["standard", "Turbomole", "CFOUR", "Psi4 <= 1.3.2"]:
            with self.subTest(convention=convention):
                data = self._written_as(convention)
                eng = _engine(data)
                vecs = _matrix(data, "restricted")
                name, factors, _dev = C.detect_coefficient_convention(eng, vecs)
                self.assertEqual(name, convention)
                np.testing.assert_allclose(vecs * factors, self.rows, atol=1e-10)
                c = vecs * factors
                s = C.overlap_matrix(eng)
                np.testing.assert_allclose(c @ s @ c.T, np.eye(len(c)), atol=1e-9)

    def test_an_orbital_without_coefficients_does_not_hide_the_convention(self):
        data = self._written_as("Turbomole")
        vecs = _matrix(data, "restricted")
        vecs[-1] = 0.0
        name, _factors, _dev = C.detect_coefficient_convention(_engine(data), vecs)
        self.assertEqual(name, "Turbomole")

    def test_as_written_the_other_conventions_are_not_normalized(self):
        for convention in ["Turbomole", "CFOUR", "Psi4 <= 1.3.2"]:
            with self.subTest(convention=convention):
                data = self._written_as(convention)
                eng = _engine(data)
                norms = C.orbital_norms(_matrix(data, "restricted"), C.overlap_matrix(eng))
                self.assertGreater(np.abs(norms - 1.0).max(), 0.05)

    def test_a_lone_d_shell_as_cfour_writes_it(self):
        # CFOUR writes x^2 + y^2 + z^2 on a lone d shell as 1/sqrt(15) on each
        # of xx, yy, zz and the xy function with coefficient 1: both are
        # normalized only in its own convention (xy alone rules out Turbomole).
        head = (
            "[Molden Format]\n[Atoms] AU\nH 1 1 0.0 0.0 0.0\n[GTO]\n  1 0\n"
            "d 1 1.00\n  0.5 1.0\n\n[MO]\n"
        )
        orbitals = ([1 / math.sqrt(15)] * 3 + [0.0] * 3, [0.0] * 3 + [1.0, 0.0, 0.0])
        text = head + "".join(
            " Sym= A\n Ene= 0.1\n Spin= Alpha\n Occup= 0.0\n"
            + "".join(f"{k} {v}\n" for k, v in enumerate(orb, 1))
            for orb in orbitals
        )
        data = _parse(text).data
        eng = _engine(data)
        vecs = _matrix(data, "restricted")
        s = C.overlap_matrix(eng)
        np.testing.assert_allclose(C.orbital_norms(vecs, s), [1 / 3, 1.0], atol=1e-10)
        name, factors, _dev = C.detect_coefficient_convention(eng, vecs)
        self.assertEqual(name, "CFOUR")
        np.testing.assert_allclose(C.orbital_norms(vecs * factors, s), 1.0, atol=1e-10)

    def _spherical(self, title=None):
        with open(os.path.join(SAMPLES, "h2co_tzvp.molden.input"), encoding="utf-8") as fh:
            text = fh.read()
        if title:
            text = text.replace("Molden file created by orca_2mkl for BaseName=h2co_tzvp", title)
        data = _parse(text).data
        return _engine(data), _matrix(data, "restricted")

    def test_spherical_files_are_checked_and_not_rescaled(self):
        eng, vecs = self._spherical()
        name, factors, dev = C.detect_coefficient_convention(eng, vecs)
        self.assertEqual(name, "standard")
        self.assertLess(dev, 1e-8)
        self.assertTrue(np.all(factors == 1.0))

    def test_signs_the_title_did_not_name_are_found_from_the_norms(self):
        eng, right = self._spherical()
        _eng, as_written = self._spherical("Formaldehyde")
        name, factors, dev = C.detect_coefficient_convention(eng, as_written)
        self.assertEqual(name, C.REVERSED_SIGNS)
        self.assertLess(dev, 1e-8)
        self.assertGreater(np.abs(as_written - right).max(), 0.1)
        np.testing.assert_array_equal(as_written * factors, right)

    def test_the_signs_of_g_h_and_i_functions(self):
        folder = os.path.join(SAMPLES, "mo_reference", "orca_h2o_ccpv6z")
        path = os.path.join(folder, "orca_h2o_ccpv6z.molden.input.gz")
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
        right = _parse(text).data
        with patch.object(P.MoldenParser, "_component_signs", lambda self, n: [1.0] * n):
            data = _parse(text).data
        name, factors, dev = C.detect_coefficient_convention(
            _engine(data), _matrix(data, "restricted")
        )
        self.assertEqual(name, C.REVERSED_SIGNS)
        self.assertLess(dev, 1e-8)
        np.testing.assert_array_equal(
            _matrix(data, "restricted") * factors, _matrix(right, "restricted")
        )

    def test_a_distorted_spherical_file_is_reported(self):
        eng, vecs = self._spherical()
        vecs[:, 10:20] *= 1.7
        name, factors, dev = C.detect_coefficient_convention(eng, vecs)
        self.assertEqual(name, "unknown")
        self.assertTrue(np.all(factors == 1.0))
        self.assertGreater(dev, 0.1)

    def test_a_spherical_file_too_large_to_check_says_so(self):
        eng, vecs = self._spherical()
        with patch.object(C, "MAX_CHECKED_TERMS", 10):
            name, factors, dev = C.detect_coefficient_convention(eng, vecs)
        self.assertEqual((name, dev), (C.UNCHECKED, None))
        self.assertTrue(np.all(factors == 1.0))

    def test_an_unknown_convention_is_reported_and_left_alone(self):
        data = _parse(_molden(self.rows * 1.7, self.occs)).data
        eng = _engine(data)
        name, factors, dev = C.detect_coefficient_convention(eng, _matrix(data, "restricted"))
        self.assertEqual(name, "unknown")
        self.assertTrue(np.all(factors == 1.0))
        self.assertGreater(dev, 1.0)


class TestDialogDrawsRescaledCoefficients(unittest.TestCase):
    """The worker must receive coefficients over the engine's own functions."""

    def setUp(self):
        def connect_direct(signal, callback, owner=None, signature=(), cleanup=()):
            signal.connect(callback)
            return callback

        for target, value in (
            ("connect_queued", connect_direct),
            ("_RUNNING_WORKERS", set()),
        ):
            p = patch.object(M, target, value)
            p.start()
            self.addCleanup(p.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        saved = M.__file__
        M.__file__ = os.path.join(self._tmp.name, "mo_analysis.py")
        self.addCleanup(lambda: setattr(M, "__file__", saved))

        self.rows, eng = _true_orbitals()
        factors = C._convention_factors(eng, C.CARTESIAN_COEFFICIENT_CONVENTIONS["Turbomole"])
        occs = [2.0] * 5 + [0.0] * (len(self.rows) - 5)
        self.data = _parse(_molden(self.rows / factors, occs)).data

        self.host = MagicMock()
        self.host.parser.filename = os.path.join(self._tmp.name, "job.molden")
        self.host.parser.data = self.data
        self.host.file_path = self.host.parser.filename
        self.dlg = M.MODialog(self.host, self.data["mo_coeffs"], result_dir=self._tmp.name)
        self.dlg.parent_dlg = self.host
        self.dlg.mw = MagicMock()
        p = patch.object(self.dlg, "get_engine", side_effect=lambda: _engine(self.data))
        p.start()
        self.addCleanup(p.stop)
        worker = patch.object(M, "CalcWorker")
        self.worker = worker.start()
        self.addCleanup(worker.stop)

    def test_turbomole_coefficients_reach_the_worker_rescaled(self):
        for idx in (0, 7, 30):
            self.dlg.generation_force = True
            self.dlg._generate_single_mo(f"{idx}_restricted")
            sent = self.worker.call_args[0][6]
            np.testing.assert_allclose(sent, self.rows[idx], atol=1e-10)


class TestSignsWithAnOrcaTitle(unittest.TestCase):
    """The title is free text: only orca_2mkl's own words mean its signs."""

    PYSCF = os.path.join(
        SAMPLES, "mo_reference", "pyscf_h2o_ccpv5z", "pyscf_h2o_ccpv5z.molden.gz"
    )

    def _pyscf(self):
        with gzip.open(self.PYSCF, "rt", encoding="utf-8") as fh:
            return fh.read()

    def test_a_title_mentioning_orca_does_not_turn_signs(self):
        text = self._pyscf()
        titled = text.replace("[Atoms]", "[Title]\ncompared with the orca job\n[Atoms]", 1)
        plain, data = _parse(text).data, _parse(titled).data
        self.assertEqual(data["program"], "PySCF")
        self.assertEqual(data["mo_coeffs"], plain["mo_coeffs"])


class TestCoefficientsNotMatchingTheBasis(unittest.TestCase):
    def test_missing_spherical_flags_do_not_pad_the_orbitals(self):
        """h2co without its flags, as cclib's Molden writer leaves them out."""
        with open(os.path.join(SAMPLES, "h2co_tzvp.molden.input"), encoding="utf-8") as fh:
            text = fh.read()
        for flag in ("[5D]", "[7F]", "[9G]"):
            text = text.replace(flag, "")
        data = _parse(text).data
        self.assertGreater(data["n_basis"], 74)
        # The MO window refuses to draw when these two differ.
        self.assertEqual({len(m["coeffs"]) for m in data["mo_coeffs"].values()}, {74})
        self.assertTrue(any("flag may be missing" in w for w in data["warnings"]))

    def test_trailing_zeros_left_out_are_still_padded(self):
        text = (
            "[Molden Format]\n[Atoms] AU\nHe 1 2 0.0 0.0 0.0\n[GTO]\n1 0\n"
            "s 1 1.00\n 1.0 1.0\ns 1 1.00\n 0.3 1.0\nd 1 1.00\n 0.8 1.0\n\n"
            "[MO]\n Ene= -0.9\n Spin= Alpha\n Occup= 2.0\n 1 0.7\n 2 0.4\n"
        )
        data = _parse(text).data
        self.assertEqual(len(data["mo_coeffs"]["0_restricted"]["coeffs"]), data["n_basis"])

    def test_orbitals_that_lost_their_h_shells_are_reported(self):
        """PySCF leaves h shells out of the file but writes all 201 orbitals."""
        path = os.path.join(
            SAMPLES, "mo_reference", "pyscf_h2o_ccpv5z", "pyscf_h2o_ccpv5z.molden.gz"
        )
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = _parse(fh.read()).data
        eng = _engine(data)
        vecs = _matrix(data, "restricted")
        self.assertEqual(vecs.shape, (201, 190))
        name, factors, dev = C.detect_coefficient_convention(eng, vecs)
        self.assertEqual(name, "unknown")
        self.assertGreater(dev, 0.3)
        self.assertTrue(np.all(factors == 1.0))


if __name__ == "__main__":
    unittest.main()
