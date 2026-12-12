"""Reference tests for Molden h (l=5) and i (l=6) shells and 6-31G(d).

Verifies MoldenParser + BasisSetEngine against orca_2mkl outputs (6-31G(d),
cc-pV5Z with spherical h, cc-pV6Z with spherical h and i including h-dominant
MO 181 and i-dominant MO 289) and PySCF 6-31G(d) Molden + cubes.
"""

import gzip
import os
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gui_harness

P = gui_harness.load_isolated("parser")
E = gui_harness.load_isolated("mo_engine")
CC = gui_harness.load_isolated("coefficient_conventions")
_BOHR = 0.529177249

_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_outputs",
    "mo_reference",
)


def _read_text(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return fh.read()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _find_molden(job_dir):
    for fn in sorted(os.listdir(job_dir)):
        if ".molden" in fn:
            return os.path.join(job_dir, fn)
    raise FileNotFoundError(f"No molden file in {job_dir}")


def _read_cube(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    n_atoms, *origin = lines[2].split()[:4]
    n_atoms = int(n_atoms)
    axis_rows = [lines[3 + i].split() for i in range(3)]
    counts = [int(a[0]) for a in axis_rows]
    axes = np.array([[float(x) for x in a[1:4]] for a in axis_rows])
    row = 6 + abs(n_atoms)
    if n_atoms < 0:
        row += 1
    values = np.array(" ".join(lines[row:]).split(), dtype=float)
    i, j, k = np.meshgrid(*(np.arange(n) for n in counts), indexing="ij")
    steps = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)
    pts = np.array(origin, float) + steps @ axes
    return pts, values


def _parse_and_engine(job):
    jdir = os.path.join(_ROOT, job)
    mpath = _find_molden(jdir)
    parser = P.MoldenParser()
    name = mpath[:-3] if mpath.endswith(".gz") else mpath
    parser.load_from_memory(_read_text(mpath), name)
    shells = [
        {
            "type": s["l"],
            "center": np.array(s["origin"], dtype=float) / _BOHR,
            "exps": np.array(s["exps"], dtype=float),
            "coeffs": np.array(s["coeffs"], dtype=float),
            "pure": bool(s.get("pure", True)),
        }
        for s in parser.data["basis_set_shells"]
    ]
    return parser, E.BasisSetEngine(shells)


class TestMoldenReferenceHighL(unittest.TestCase):
    """Verify Molden h (l=5) and i (l=6) orbitals against cubes and C^T S C."""

    def test_orca_molden_631gd_ccpv5z_ccpv6z(self):
        jobs = [
            ("orca_h2o_631gd", 18),
            ("orca_h2o_ccpv5z", 201),
            ("orca_h2o_ccpv6z", 322),
        ]
        for job, expected_nbasis in jobs:
            jdir = os.path.join(_ROOT, job)
            parser, eng = _parse_and_engine(job)
            self.assertEqual(eng.n_basis, expected_nbasis, job)
            self.assertTrue(parser.data.get("orca_sign_fix"), job)

            n = eng.n_basis
            C = np.zeros((n, n))
            for mo_idx in range(n):
                C[:, mo_idx] = [
                    x["coeff"]
                    for x in parser.data["mo_coeffs"][f"{mo_idx}_restricted"]["coeffs"]
                ]
            S = CC.overlap_matrix(eng)
            err = float(np.max(np.abs(C.T @ S @ C - np.eye(n))))
            with self.subTest(job=job, check="orthonormality"):
                self.assertLess(err, 1e-5)

            cubes = sorted(
                os.path.join(jdir, fn)
                for fn in os.listdir(jdir)
                if fn.endswith(".cube.gz")
            )
            self.assertGreaterEqual(len(cubes), 4, job)
            for cube_path in cubes:
                fn = os.path.basename(cube_path)
                m = re.search(r"\.mo(\d+)a\.cube\.gz$", fn)
                self.assertIsNotNone(m, fn)
                mo_idx = int(m.group(1))
                pts, ref_v = _read_cube(cube_path)
                vals = eng.evaluate_mo_on_grid(mo_idx, pts[::8], C[:, mo_idx])
                sub_ref = ref_v[::8]
                rel_l2 = float(
                    np.linalg.norm(vals - sub_ref) / np.linalg.norm(sub_ref)
                )
                cos = float(
                    np.dot(vals, sub_ref)
                    / (np.linalg.norm(vals) * np.linalg.norm(sub_ref))
                )
                with self.subTest(job=job, cube=fn):
                    self.assertLess(rel_l2, 2e-4)
                    self.assertGreater(cos, 1.0 - 1e-7)

    def test_pyscf_631gd_cubes(self):
        job = "pyscf_h2o_631gd"
        jdir = os.path.join(_ROOT, job)
        parser, eng = _parse_and_engine(job)
        self.assertEqual(eng.n_basis, 18)
        cubes = sorted(
            os.path.join(jdir, fn)
            for fn in os.listdir(jdir)
            if fn.endswith(".cube.gz")
        )
        self.assertEqual(len(cubes), 4)
        for cube_path in cubes:
            fn = os.path.basename(cube_path)
            m = re.search(r"_mo(\d+)\.cube\.gz$", fn)
            self.assertIsNotNone(m, fn)
            mo_idx = int(m.group(1)) - 1
            coeffs = np.array(
                [
                    x["coeff"]
                    for x in parser.data["mo_coeffs"][f"{mo_idx}_restricted"]["coeffs"]
                ],
                dtype=float,
            )
            pts, ref_v = _read_cube(cube_path)
            vals = eng.evaluate_mo_on_grid(mo_idx, pts[::8], coeffs)
            sub_ref = ref_v[::8]
            cos = abs(
                float(
                    np.dot(vals, sub_ref)
                    / (np.linalg.norm(vals) * np.linalg.norm(sub_ref))
                )
            )
            with self.subTest(job=job, cube=fn):
                self.assertGreater(cos, 1.0 - 1e-6)


if __name__ == "__main__":
    unittest.main()
