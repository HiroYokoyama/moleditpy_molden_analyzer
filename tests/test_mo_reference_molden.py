"""
tests/test_mo_reference_molden.py
Ni(CO)4 orbitals from orca_2mkl Molden files checked against ORCA itself.

Reference: ORCA 6.1.1, B3LYP, tetrahedral Ni(CO)4, closed shell, one job
with def2-TZVP (f on Ni, 293 functions) and one with def2-QZVP (g on Ni,
540 functions). The Molden files are orca_2mkl output of those jobs; the
cubes are orca_plot output (40x40x40, Bohr) from the same .gbw files. All
files are byte-identical to tests/sample_outputs/mo_reference/orca_nico4/
of the user's reference set, gzip-compressed (gzip -9 -n) to keep the repo
small. Orbital numbers below are 0-based, as in ORCA and in the parser's
"41_restricted" keys; 41 is the HOMO and 42 the LUMO (84 electrons).

What is checked, and what was measured (2026-12, numpy 2.5):

(a) C S C^T = 1 for every MO of both files, with S the analytic overlap of
    the engine's own basis functions (coefficient_conventions.overlap_matrix,
    itself checked against grid quadrature in test_bugfix_molden_mo.py).
        TZVP  max |C S C^T - 1| = 2.9e-10     tolerance 1e-8
        QZVP  max |C S C^T - 1| = 6.2e-10     tolerance 1e-8
    Before 0.3.1 the parser converted the file's Bohr coordinates with
    another constant than the engine converts back with, so the shell
    centres were 7.2e-8 off and these came out 9.3e-7 and 2.4e-6.
    The convention detection reports "standard" for both. It does so
    without computing a norm: every d/f/g shell of these files is pure
    ([5D7F9G]), and the Cartesian writers differ only for Cartesian shells.

(b) The MO the dialog hands to CalcWorker (parser -> MODialog.get_engine ->
    _coefficient_factors -> BasisSetEngine.evaluate_mo_on_grid) evaluated
    on the orca_plot cube's own grid points, on the even sub-lattice (8000
    points) plus the 2000 points of largest |cube|:

        file  MO   max|diff|  max|cube|  rel L2    1 - cosine
        TZVP  41   1.80e-05   0.888      1.5e-05   1.2e-10
        TZVP  42   7.9e-06    0.560      1.1e-05   6.5e-11
        TZVP  246  1.90e-05   0.581      2.5e-05   3.2e-10
        TZVP  247  1.94e-05   0.571      2.5e-05   3.1e-10
        QZVP  41   1.61e-05   0.958      1.6e-05   1.3e-10
        QZVP  42   1.08e-05   0.530      1.4e-05   9.2e-11
        QZVP  468  1.47e-05   0.891      1.9e-05   1.8e-10
        QZVP  471  2.49e-05   0.494      4.4e-05   9.5e-10

    The full 64000-point grids give the same picture (largest rel L2 4.5e-5,
    QZVP 471); the sample keeps this module at a few seconds.

    Tolerances: max|diff| <= 2e-4 * max|cube|, rel L2 <= 2e-4, cosine >=
    1 - 1e-6. orca_plot writes 5 significant digits, so ~1e-5 relative is
    the floor. No overall sign flip is allowed: orca_plot and orca_2mkl read
    the same .gbw vector, so the cube has no freedom to choose a phase, and
    the comparison is signed. 246/247 (Ni f weight 0.79) are two partners
    of a t2 set and 468 (Ni g 0.45, t2) / 471 (Ni g 0.32, e) belong to
    different irreps; within a degenerate set the vector is still fixed by
    the .gbw, so the partners are compared individually.

(c) Without the parser's orca_2mkl sign conversion (f(+-3), g(+-3), g(+-4)
    negated; MoldenParser._component_signs) the same checks fail:
        C S C^T:  TZVP max dev 1.75, QZVP 14.87 (norm of MO 247 in QZVP 3.39)
        cubes:    TZVP 246 cos 0.624, rel L2 0.88;  247 cos 0.362, rel L2 1.15
                  QZVP 468 cos 0.778, rel L2 0.65;  471 cos -0.093, rel L2 1.42
                  and even the HOMO/LUMO, with little f/g weight, miss the
                  rel L2 tolerance (TZVP 3.6e-3 / 2.4e-3, QZVP 5.4e-3 / 9.1e-3).
    The last class asserts that, so the guard cannot quietly stop guarding.
"""

import gzip
import os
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

REF_DIR = os.path.join(
    os.path.dirname(__file__), "sample_outputs", "mo_reference", "orca_nico4"
)

# basis tag -> (n_basis, MOs with an orca_plot cube)
JOBS = {"tzvp": (293, (41, 42, 246, 247)), "qzvp": (540, (41, 42, 468, 471))}
FG_MOS = {("tzvp", 246), ("tzvp", 247), ("qzvp", 468), ("qzvp", 471)}

ORTHO_TOL = 1e-8
MAX_DIFF_TOL = 2e-4  # times max|cube|
REL_L2_TOL = 2e-4
COS_TOL = 1e-6  # 1 - cosine


def _molden_text(tag):
    path = os.path.join(REF_DIR, f"nico4_{tag}.molden.input.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def _parse(tag, sign_fix=True):
    parser = P.MoldenParser()
    name = os.path.join(REF_DIR, f"nico4_{tag}.molden.input")
    if sign_fix:
        parser.load_from_memory(_molden_text(tag), name)
    else:
        with patch.object(P.MoldenParser, "_component_signs", lambda self, n: [1.0] * n):
            parser.load_from_memory(_molden_text(tag), name)
    return parser


def _coefficient_matrix(data):
    keys = sorted(data["mo_coeffs"], key=lambda k: int(k.split("_")[0]))
    return np.array([[c["coeff"] for c in data["mo_coeffs"][k]["coeffs"]] for k in keys])


def _read_cube(tag, mo, tmp):
    """The orca_plot cube, read by the plugin's own cube reader."""
    name = f"nico4_{tag}.mo{mo}a.cube"
    plain = os.path.join(tmp, name)
    with gzip.open(os.path.join(REF_DIR, name + ".gz"), "rb") as src, open(plain, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return V.CubeVisualizer._parse_cube(None, plain)


def _sample_points(cube):
    """Cube grid points (Bohr) on the even sub-lattice plus the largest |values|."""
    nx, ny, nz = cube["dims"]
    ref = np.asarray(cube["data"], dtype=float)
    if ref.size != nx * ny * nz:
        raise ValueError(f"cube holds {ref.size} values for a {nx}x{ny}x{nz} grid")
    gi, gj, gk = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()  # C order: z fastest, as cubes are
    even = (gi % 2 == 0) & (gj % 2 == 0) & (gk % 2 == 0)
    largest = np.argsort(np.abs(ref))[-2000:]
    pick = np.union1d(np.flatnonzero(even), largest)
    origin = np.asarray(cube["origin"], dtype=float)
    vx, vy, vz = (np.asarray(v, dtype=float) for v in cube["vectors"])
    pts = (
        origin
        + gi[pick, None] * vx
        + gj[pick, None] * vy
        + gk[pick, None] * vz
    )
    return pts, ref[pick]


class _DialogPath:
    """Drives MODialog._generate_single_mo and captures what CalcWorker gets."""

    def __init__(self, parser, tmp):
        def connect_direct(signal, callback, owner=None, signature=(), cleanup=()):
            signal.connect(callback)
            return callback

        self._patches = [
            patch.object(M, "connect_queued", connect_direct),
            patch.object(M, "_RUNNING_WORKERS", set()),
            patch.object(M, "__file__", os.path.join(tmp, "mo_analysis.py")),
        ]
        self.worker = MagicMock()
        self._patches.append(patch.object(M, "CalcWorker", self.worker))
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

    def evaluate(self, mo, pts):
        self.worker.reset_mock()
        self.dlg.generation_force = True
        self.dlg._generate_single_mo(f"{mo}_restricted")
        self.worker.assert_called_once()
        args = self.worker.call_args[0]
        engine, coeffs = args[0], np.asarray(args[6], dtype=float)
        return engine.evaluate_mo_on_grid(mo, pts, coeffs)


def _cube_metrics(tag, mo, parser, tmp):
    cube = _read_cube(tag, mo, tmp)
    pts, ref = _sample_points(cube)
    path = _DialogPath(parser, tmp)
    try:
        vals = path.evaluate(mo, pts)
    finally:
        path.close()
    diff = vals - ref
    return {
        "max_diff": float(np.abs(diff).max()),
        "max_cube": float(np.abs(ref).max()),
        "rel_l2": float(np.linalg.norm(diff) / np.linalg.norm(ref)),
        "cos": float(vals @ ref / (np.linalg.norm(vals) * np.linalg.norm(ref))),
    }


class _Base(unittest.TestCase):
    SIGN_FIX = True

    @classmethod
    def setUpClass(cls):
        cls.parsers = {tag: _parse(tag, cls.SIGN_FIX) for tag in JOBS}
        cls._tmp = tempfile.mkdtemp(prefix="nico4_ref_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def _overlap(self, tag):
        eng = _DialogPath(self.parsers[tag], self._tmp)
        try:
            engine = eng.dlg.get_engine()
        finally:
            eng.close()
        return engine, C.overlap_matrix(engine)


class TestNiCO4AgainstOrca(_Base):
    """orca_2mkl files read the way the MO dialog reads them agree with ORCA."""

    def test_files_are_read_as_orca_with_the_sign_conversion(self):
        for tag, (n_basis, _mos) in JOBS.items():
            with self.subTest(basis=tag):
                data = self.parsers[tag].data
                self.assertEqual(data["program"], "ORCA")
                self.assertTrue(data.get("orca_sign_fix"))
                self.assertFalse(data["is_unrestricted"])
                self.assertEqual(data["n_basis"], n_basis)
                self.assertEqual(len(data["mo_coeffs"]), n_basis)
                # 0-based keys: 41 is the HOMO, 42 the LUMO.
                self.assertEqual(data["mo_coeffs"]["41_restricted"]["occ"], 2.0)
                self.assertEqual(data["mo_coeffs"]["42_restricted"]["occ"], 0.0)

    def test_every_orbital_is_orthonormal_over_the_engine_basis(self):
        for tag, (n_basis, _mos) in JOBS.items():
            with self.subTest(basis=tag):
                engine, s = self._overlap(tag)
                self.assertEqual(engine.n_basis, n_basis)
                cmat = _coefficient_matrix(self.parsers[tag].data)
                dev = float(np.abs(cmat @ s @ cmat.T - np.eye(len(cmat))).max())
                self.assertLess(dev, ORTHO_TOL, f"{tag}: max |C S C^T - 1| = {dev:.3e}")

                name, factors, _dev = C.detect_coefficient_convention(engine, list(cmat))
                self.assertEqual(name, "standard")
                np.testing.assert_array_equal(factors, np.ones(n_basis))

    def test_dialog_orbitals_match_the_orca_plot_cubes(self):
        for tag, (_n, mos) in JOBS.items():
            for mo in mos:
                with self.subTest(basis=tag, mo=mo):
                    m = _cube_metrics(tag, mo, self.parsers[tag], self._tmp)
                    msg = f"{tag} MO {mo}: {m}"
                    self.assertLessEqual(m["max_diff"], MAX_DIFF_TOL * m["max_cube"], msg)
                    self.assertLessEqual(m["rel_l2"], REL_L2_TOL, msg)
                    # Signed: the cube and the Molden file share one .gbw phase.
                    self.assertGreaterEqual(m["cos"], 1.0 - COS_TOL, msg)


class TestWithoutTheOrcaSignConversion(_Base):
    """The same checks fail when orca_2mkl's f/g signs are read as written."""

    SIGN_FIX = False

    def test_orbitals_are_far_from_orthonormal(self):
        for tag in JOBS:
            with self.subTest(basis=tag):
                _engine, s = self._overlap(tag)
                cmat = _coefficient_matrix(self.parsers[tag].data)
                dev = float(np.abs(cmat @ s @ cmat.T - np.eye(len(cmat))).max())
                # measured: TZVP 1.75, QZVP 14.87
                self.assertGreater(dev, 1.0, f"{tag}: max |C S C^T - 1| = {dev:.3e}")

    def test_cubes_no_longer_match(self):
        for tag, (_n, mos) in JOBS.items():
            for mo in mos:
                with self.subTest(basis=tag, mo=mo):
                    m = _cube_metrics(tag, mo, self.parsers[tag], self._tmp)
                    msg = f"{tag} MO {mo}: {m}"
                    self.assertGreater(m["rel_l2"], REL_L2_TOL, msg)
                    if (tag, mo) in FG_MOS:
                        # measured: cos 0.624 / 0.362 / 0.778 / -0.093
                        self.assertLess(m["cos"], 0.8, msg)
                        self.assertGreater(m["rel_l2"], 0.5, msg)


if __name__ == "__main__":
    unittest.main()
