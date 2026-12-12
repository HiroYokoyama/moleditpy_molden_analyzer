"""
tests/test_bugfix_molden_parser.py
Regressions for wrong results in parser.py, xyz.py, cli.py and loading.py:
ECP-reduced nuclear charges in [Atoms], stale atomic numbers after a
[FR-COORD] geometry replaces [Atoms], energies invented from integers in XYZ
comment lines, and a UTF-8 byte-order mark hiding the first section.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

P = gui_harness.load_isolated("parser")
X = gui_harness.load_isolated("xyz")
CLI = gui_harness.load_isolated("cli")
L = gui_harness.load_isolated("loading")


def _parse(text):
    parser = P.MoldenParser()
    parser.load_from_memory(text, "test.molden")
    return parser.data


# PySCF's header with a def2 ECP on Au: the Z column is mol.atom_charge(),
# the effective charge 79 - 60 = 19.
PYSCF_AUH_ECP = """[Molden Format]
made by pyscf v[2.6.2]
[Atoms] (AU)
Au   1   19     0.00000000000000     0.00000000000000     0.00000000000000
H   2   1     0.00000000000000     0.00000000000000     2.88000000000000
"""


class EcpReducedChargeInAtoms(unittest.TestCase):
    def test_ecp_atom_keeps_its_element(self):
        data = _parse(PYSCF_AUH_ECP)
        self.assertEqual(data["atoms"], ["Au", "H"])
        self.assertEqual(data["atomic_numbers"], [79, 1])

    def test_ghost_and_plain_atoms_are_unchanged(self):
        text = (
            "[Molden Format]\n[Atoms] Angs\n"
            "C1 1 6 0 0 0\nO 2 8 0 0 1.2\nX 3 0 0 0 2.0\n"
        )
        data = _parse(text)
        self.assertEqual(data["atoms"], ["C", "O", "X"])
        self.assertEqual(data["atomic_numbers"], [6, 8, 0])

    def test_residue_style_labels_keep_their_charge(self):
        # "CA" for an alpha carbon, "HO" for a hydroxyl H: the gap to Ca or Ho
        # is no ECP core size, so the Z column stands.
        text = (
            "[Molden Format]\n[Atoms] Angs\n"
            "CA 1 6 0 0 0\nHO 2 1 0 0 1.0\nCO 3 6 0 0 2.0\n"
        )
        data = _parse(text)
        self.assertEqual(data["atomic_numbers"], [6, 1, 6])
        self.assertEqual(data["atoms"], ["C", "H", "C"])


class FrCoordReplacingAtoms(unittest.TestCase):
    TEXT = """[Molden Format]
[Atoms] Angs
H 1 1 0 0 0
H 2 1 0 0 0.74
H 3 1 0 0 1.5
[FREQ]
4000.0
[FR-COORD]
O 0 0 0
H 0 0 1.8
[FR-NORM-COORD]
vibration 1
0 0 -0.7
0 0 0.7
"""

    def test_atomic_numbers_follow_the_replacing_geometry(self):
        data = _parse(self.TEXT)
        self.assertEqual(data["atoms"], ["O", "H"])
        self.assertEqual(data["atomic_numbers"], [8, 1])


class FrCoordKeepsTheOrbitalGeometry(unittest.TestCase):
    """ORCA's water with a vibration whose [FR-COORD] O-H is 0.02 Bohr longer."""

    SAMPLE = os.path.join(os.path.dirname(__file__), "sample_outputs", "h2o_qzvp.molden.input")
    VIB = """[FREQ]
3700.0
[FR-COORD]
O 0.0 0.0 0.2216648755
H 0.0 1.4509006286 -0.8866595020
H 0.0 -1.4509006286 -0.8866595020
[FR-NORM-COORD]
vibration 1
0.0 0.0 -0.07
0.0 0.42 0.56
0.0 -0.42 0.56
"""

    def setUp(self):
        with open(self.SAMPLE, encoding="utf-8") as fh:
            self.plain = _parse(fh.read())
        with open(self.SAMPLE, encoding="utf-8") as fh:
            text = fh.read()
        self.data = _parse(text.replace("[GTO]", self.VIB + "[GTO]", 1))

    def test_structure_stays_where_the_basis_functions_are(self):
        self.assertEqual(self.data["coords"], self.plain["coords"])
        origins = {tuple(sh["origin"]) for sh in self.data["basis_set_shells"]}
        self.assertEqual(origins, {tuple(c) for c in self.data["coords"]})
        self.assertAlmostEqual(self.data["coords"][1][1], 1.4309006286 * P.BOHR_TO_ANG)

    def test_vibrations_keep_their_own_geometry(self):
        self.assertAlmostEqual(self.data["freq_coords"][1][1], 1.4509006286 * P.BOHR_TO_ANG)
        self.assertEqual(len(self.data["frequencies"][0]["vector"]), 3)

    def test_the_difference_is_reported(self):
        warnings = [w for w in self.data["warnings"] if "[FR-COORD]" in w]
        self.assertEqual(len(warnings), 1)
        self.assertIn("0.0106 Angstrom", warnings[0])

    def test_the_cli_writes_the_orbital_geometry(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        src = os.path.join(tmp, "h2o_freq.molden")
        with open(self.SAMPLE, encoding="utf-8") as fh:
            text = fh.read()
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(text.replace("[GTO]", self.VIB + "[GTO]", 1))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(CLI.main(["xyz", src]), 0)
        h_row = out.getvalue().splitlines()[3].split()
        self.assertAlmostEqual(float(h_row[2]), 1.4309006286 * P.BOHR_TO_ANG, places=5)

    def test_matching_geometries_add_no_warning(self):
        with open(self.SAMPLE, encoding="utf-8") as fh:
            text = fh.read()
        data = _parse(
            text.replace("[GTO]", self.VIB.replace("1.4509006286", "1.4309006286") + "[GTO]", 1)
        )
        self.assertFalse([w for w in data["warnings"] if "[FR-COORD]" in w])
        self.assertEqual(data["coords"], self.plain["coords"])


class XyzFallbackEnergyIsNeverAnInteger(unittest.TestCase):
    @staticmethod
    def _energies(comment):
        return [
            s["energy"]
            for s in X.parse_xyz_content(f"2\n{comment}\nH 0 0 0\nH 0 0 0.74\n")
        ]

    def test_step_numbers_and_file_names_are_not_energies(self):
        self.assertEqual(self._energies("Frame 7"), [0.0])
        self.assertEqual(self._energies("Coordinates from ORCA-job h2o"), [0.0])
        self.assertEqual(self._energies("h2_opt2.molden  step 3"), [0.0])

    def test_a_real_number_is_still_the_fallback_energy(self):
        self.assertEqual(self._energies("Frame 3 -76.5"), [-76.5])
        self.assertEqual(self._energies("Frame 1 -1.23E+02"), [-123.0])

    def test_cli_trajectory_without_geoconv_reads_back_without_energies(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        src = os.path.join(tmp, "h2_opt2.molden")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(
                "[Molden Format]\n[GEOMETRIES] (XYZ)\n"
                "2\nfirst\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n"
                "2\nsecond\nH 0.0 0.0 0.0\nH 0.80 0.0 0.0\n"
            )
        out = os.path.join(tmp, "traj.xyz")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(CLI.main(["xyz", "--all", src, "-o", out]), 0)
        with open(out, encoding="utf-8") as fh:
            steps = X.parse_xyz_content(fh.read())
        self.assertEqual([s["energy"] for s in steps], [0.0, 0.0])


class Utf8ByteOrderMark(unittest.TestCase):
    def test_bom_does_not_hide_the_first_section(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "bom.molden")
        with open(path, "wb") as fh:
            fh.write(
                (
                    "﻿[Atoms] Angs\nH 1 1 0 0 0\nH 2 1 0 0 0.74\n"
                    "[FR-COORD]\nH 0 0 0\nH 0 0 1.4\n"
                ).encode()
            )
        data = _parse(L.read_molden_text(path))
        self.assertIn("ATOMS", data["sections"])
        self.assertAlmostEqual(data["coords"][1][2], 0.74)


if __name__ == "__main__":
    unittest.main()
