"""
tests/test_parser.py

Direct tests for MoldenParser against synthetic Molden text: every section
the parser reads, plus regressions for the bugs found in the 2026-11-28
audit (parenthesised [Atoms] units, coefficient-less [MO] orbitals merging
into the next one, the PySCF banner line, and charge/multiplicity being
estimated instead of reported as not recorded).
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness  # noqa: E402

P = gui_harness.load_isolated("parser")

BOHR = P.BOHR_TO_ANG

WATER_AU = """[Molden Format]
[Title]
Molden file created by orca_2mkl for BaseName=water
[Atoms] (AU)
O 1 8 0.0 0.0 0.0
H 2 1 1.43 0.0 0.0
H 3 1 -1.43 0.0 0.0
[GTO]
1 0
s 1 1.00
 1.0 1.0
2 0
s 1 1.00
 1.0 1.0
3 0
s 1 1.00
 1.0 1.0
[MO]
 Sym= A
 Ene= -0.5
 Spin= Alpha
 Occup= 2.0
 1 1.0
 2 0.0
 3 0.0
 Sym= B
 Ene= 0.3
 Spin= Alpha
 Occup= 0.0
 1 0.0
 2 0.70710678
 3 -0.70710678
"""


def _parse(text):
    parser = P.MoldenParser()
    parser.load_from_memory(text, "synthetic.molden")
    return parser.data


class TestAtomsUnits(unittest.TestCase):
    def test_parenthesised_au_is_scaled_from_bohr(self):
        data = _parse(WATER_AU)
        self.assertAlmostEqual(data["coords"][1][0], 1.43 * BOHR)
        self.assertEqual(data["atoms"], ["O", "H", "H"])
        self.assertEqual(data["atomic_numbers"], [8, 1, 1])

    def test_bare_au_is_scaled_from_bohr(self):
        data = _parse(WATER_AU.replace("(AU)", "AU"))
        self.assertAlmostEqual(data["coords"][1][0], 1.43 * BOHR)

    def test_parenthesised_angs_is_not_scaled(self):
        data = _parse(WATER_AU.replace("(AU)", "(Angs)").replace("1.43", "0.757"))
        self.assertAlmostEqual(data["coords"][1][0], 0.757)

    def test_program_from_orca_title(self):
        self.assertEqual(_parse(WATER_AU)["program"], "ORCA")


class TestProgramBanner(unittest.TestCase):
    def test_pyscf_banner_after_molden_format_header(self):
        text = """[Molden Format]
made by pyscf v[2.15.0]
[Atoms] (AU)
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 1.4
"""
        data = _parse(text)
        self.assertEqual(data["program"], "PySCF")
        self.assertAlmostEqual(data["coords"][1][2], 1.4 * BOHR)

    def test_no_banner_means_program_unknown(self):
        text = "[Molden Format]\n[Atoms] Angs\nH 1 1 0.0 0.0 0.0\n"
        self.assertIsNone(_parse(text)["program"])


class TestMolecularOrbitals(unittest.TestCase):
    def test_energies_occupations_and_coefficients(self):
        data = _parse(WATER_AU)
        self.assertEqual(len(data["orbital_energies"]), 2)
        first = data["orbital_energies"][0]
        self.assertAlmostEqual(first["energy_eh"], -0.5)
        self.assertAlmostEqual(first["energy_ev"], -0.5 * 27.211386245988)
        self.assertEqual(first["type"], "occupied")
        coeffs = data["mo_coeffs"]["0_restricted"]["coeffs"]
        self.assertEqual([c["coeff"] for c in coeffs], [1.0, 0.0, 0.0])
        self.assertFalse(data["is_unrestricted"])

    def test_an_orbital_without_coefficients_is_not_merged(self):
        text = WATER_AU.replace(
            """ Sym= B
 Ene= 0.3
 Spin= Alpha
 Occup= 0.0
 1 0.0
 2 0.70710678
 3 -0.70710678
""",
            """ Sym= B
 Ene= 0.3
 Spin= Alpha
 Occup= 0.0
 Sym= C
 Ene= 1.1
 Spin= Alpha
 Occup= 0.0
 1 0.0
 2 0.70710678
 3 -0.70710678
""",
        )
        data = _parse(text)
        self.assertEqual(
            [o["energy"] for o in data["orbital_energies"]], [-0.5, 0.3, 1.1]
        )
        merged = data["mo_coeffs"]["1_restricted"]
        self.assertAlmostEqual(merged["energy"], 0.3)
        self.assertTrue(all(c["coeff"] == 0.0 for c in merged["coeffs"]))

    def test_unrestricted_beta_orbitals(self):
        text = WATER_AU.replace("Spin= Alpha\n Occup= 0.0", "Spin= Beta\n Occup= 1.0")
        data = _parse(text)
        self.assertTrue(data["is_unrestricted"])
        self.assertIn("0_beta", data["mo_coeffs"])


class TestBasisSet(unittest.TestCase):
    def test_cartesian_d_is_the_default(self):
        text = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
[GTO]
1 0
d 1 1.00
 1.0 1.0
"""
        data = _parse(text)
        self.assertEqual(data["n_basis"], 6)
        self.assertFalse(data["basis_set_shells"][0]["pure"])

    def test_5d_flag_makes_d_spherical(self):
        text = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
[5D]
[GTO]
1 0
d 1 1.00
 1.0 1.0
"""
        data = _parse(text)
        self.assertEqual(data["n_basis"], 5)
        self.assertTrue(data["basis_set_shells"][0]["pure"])

    def test_sp_shell_splits_into_s_and_p(self):
        text = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
[GTO]
1 0
sp 1 1.00
 1.0 1.0 0.5
"""
        data = _parse(text)
        self.assertEqual([sh["l"] for sh in data["basis_set_shells"]], [0, 1])
        self.assertEqual(data["n_basis"], 4)


class TestFrequencies(unittest.TestCase):
    FREQ_TEXT = """[Molden Format]
[FR-COORD]
o 0.0 0.0 0.0
h 1.8 0.0 0.0
[FREQ]
3500.0
1600.0
[FR-NORM-COORD]
vib 1
0.0 0.0 0.1
0.0 0.0 -0.1
vib 2
0.1 0.0 0.0
-0.1 0.0 0.0
[INT]
10.0 1.5
20.0
"""

    def test_every_negative_frequency_is_imaginary(self):
        """No magnitude cutoff: a -4.7 cm-1 mode is counted and marked soft."""
        imaginary, soft = P.classify_imaginary([0.0] * 6 + [-521.4, -4.7, 120.0])
        self.assertEqual(imaginary, [-521.4, -4.7])
        self.assertEqual(soft, [-4.7])

    def test_zero_modes_are_not_imaginary(self):
        self.assertEqual(P.classify_imaginary([0.0] * 6 + [34.1]), ([], []))

    def test_a_small_imaginary_mode_in_a_file_is_counted(self):
        data = _parse(self.FREQ_TEXT.replace("1600.0", "-4.7"))
        imaginary, soft = P.classify_imaginary(
            [m["freq"] for m in data["frequencies"]]
        )
        self.assertEqual((imaginary, soft), ([-4.7], [-4.7]))

    def test_modes_intensities_and_vectors(self):
        data = _parse(self.FREQ_TEXT)
        self.assertEqual([m["freq"] for m in data["frequencies"]], [3500.0, 1600.0])
        self.assertEqual(data["frequencies"][0]["ir"], 10.0)
        self.assertEqual(data["frequencies"][0]["raman"], 1.5)
        self.assertEqual(data["frequencies"][1]["ir"], 20.0)
        self.assertEqual(len(data["frequencies"][0]["vector"]), 2)
        # [FR-COORD] is in Bohr and supplies the atoms when [Atoms] is absent.
        self.assertEqual(data["atoms"], ["O", "H"])
        self.assertAlmostEqual(data["coords"][1][0], 1.8 * BOHR)


class TestTrajectory(unittest.TestCase):
    GEO_TEXT = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.74 0.0 0.0
[GEOCONV]
energy
-1.0
-1.1
max-force
0.01
0.001
[GEOMETRIES] (XYZ)
2
first
H 0.0 0.0 0.0
H 0.74 0.0 0.0
2
second
H 0.0 0.0 0.0
H 0.80 0.0 0.0
"""

    def test_steps_pair_geometries_with_geoconv(self):
        data = _parse(self.GEO_TEXT)
        self.assertEqual(len(data["scan_steps"]), 2)
        self.assertEqual([s["energy"] for s in data["scan_steps"]], [-1.0, -1.1])
        self.assertEqual(data["scan_steps"][1]["convergence"]["max-force"], 0.001)
        self.assertAlmostEqual(data["scf_energy"], -1.1)

    def test_steps_without_geoconv_keep_energy_none(self):
        text = self.GEO_TEXT.replace(
            "[GEOCONV]\nenergy\n-1.0\n-1.1\nmax-force\n0.01\n0.001\n", ""
        )
        data = _parse(text)
        self.assertEqual(len(data["scan_steps"]), 2)
        self.assertTrue(all(s["energy"] is None for s in data["scan_steps"]))
        self.assertIsNone(data["scf_energy"])


class TestChargeAndMultiplicityAreNotEstimated(unittest.TestCase):
    def test_closed_shell_occupations_stay_unknown(self):
        data = _parse(WATER_AU)
        self.assertIsNone(data["charge"])
        self.assertIsNone(data["mult"])
        self.assertNotIn("charge_known", data)

    def test_fractional_occupations_stay_unknown(self):
        text = WATER_AU.replace("Occup= 2.0", "Occup= 1.85").replace(
            "Occup= 0.0", "Occup= 0.15"
        )
        data = _parse(text)
        self.assertIsNone(data["charge"])
        self.assertIsNone(data["mult"])


class TestMalformedInputRobustness(unittest.TestCase):
    """Regressions from the independent re-audit: corrupt files must not
    hang, crash, or silently corrupt the parse."""

    TRAJ_HEAD = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 2 1 0.74 0.0 0.0
[GEOMETRIES] XYZ
"""

    def test_negative_frame_count_does_not_hang(self):
        text = self.TRAJ_HEAD + "-3\nH 0.0 0.0 0.0\n2\ngood\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n"
        data = _parse(text)
        self.assertEqual(len(data["scan_steps"]), 1)
        self.assertEqual(data["scan_steps"][0]["atoms"], ["H", "H"])

    def test_short_frame_does_not_eat_the_next_frame(self):
        text = self.TRAJ_HEAD + (
            "3\nbad\nH 0.0 0.0 0.0\nH 0.0 0.0 1.0\n"
            "2\ngood\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n"
        )
        data = _parse(text)
        self.assertEqual(len(data["scan_steps"]), 1)
        step = data["scan_steps"][0]
        self.assertEqual(step["atoms"], ["H", "H"])
        self.assertEqual(step["coords"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])

    def test_unreadable_mo_header_values_do_not_crash(self):
        text = WATER_AU.replace("Ene= -0.5", "Ene= abc").replace(
            "Occup= 2.0", "Occup= x", 1
        )
        data = _parse(text)
        first = data["orbital_energies"][0]
        self.assertEqual(first["energy"], 0.0)
        self.assertEqual(first["occupation"], 0.0)
        self.assertEqual(len(data["orbital_energies"]), 2)

    def test_gto_primitive_overrun_is_an_error_not_silent_corruption(self):
        text = """[Molden Format]
[Atoms] Angs
H 1 1 0.0 0.0 0.0
H 1 2 0.0 0.0 0.74
[GTO]
1 0
s 2 1.0
1.0 1.0
2 0
s 1 1.0
1.0 1.0
0
"""
        parser = P.MoldenParser()
        with self.assertRaises(P.MoldenFormatError):
            parser.load_from_memory(text, "overrun.molden")


class TestLooksLikeMolden(unittest.TestCase):
    def test_headers(self):
        self.assertTrue(P.looks_like_molden(WATER_AU))
        self.assertTrue(P.looks_like_molden("[FR-COORD]\nh 0 0 0\n"))
        self.assertFalse(P.looks_like_molden("just some text\n"))


class TestRecordsKeepTheirPlace(unittest.TestCase):
    """An unreadable value must not shift the later ones onto the wrong mode or step."""

    FREQ = """[Molden Format]
[FREQ]
-50.0
1600.0
3700.0
[FR-COORD]
O 0.0 0.0 0.0
H 0.0 0.0 1.8
[FR-NORM-COORD]
vibration 1
0.0 0.0 0.1
0.0 0.0 0.1
vibration 2
0.0 0.0 0.2
0.0 0.0 0.2
vibration 3
0.0 0.0 0.3
0.0 0.0 0.3
[INT]
1.0
2.0
3.0
"""

    def _rows(self, text):
        return [
            (m["freq"], m.get("ir"), m["vector"][0][2])
            for m in _parse(text)["frequencies"]
        ]

    def test_an_overflowed_frequency_does_not_shift_the_modes(self):
        text = self.FREQ.replace("-50.0", "********")
        self.assertEqual(self._rows(text), [(1600.0, 2.0, 0.2), (3700.0, 3.0, 0.3)])
        self.assertTrue(any("vibration 1" in w for w in _parse(text)["warnings"]))

    def test_an_overflowed_intensity_does_not_shift_the_others(self):
        text = self.FREQ.replace("\n2.0\n", "\n********\n")
        self.assertEqual(
            self._rows(text), [(-50.0, 1.0, 0.1), (1600.0, None, 0.2), (3700.0, 3.0, 0.3)]
        )

    def test_intensities_not_in_the_file_are_not_reported_as_zero(self):
        for mode in _parse(self.FREQ)["frequencies"]:
            self.assertIn("ir", mode)
            self.assertNotIn("raman", mode)
        for mode in _parse(self.FREQ.split("[INT]")[0])["frequencies"]:
            self.assertNotIn("ir", mode)

    def test_too_few_intensities_are_not_paired_from_the_first_mode(self):
        text = self.FREQ.replace("[INT]\n1.0\n", "[INT]\n")
        self.assertEqual([ir for _f, ir, _v in self._rows(text)], [None] * 3)
        self.assertTrue(any("[INT] has 2 rows" in w for w in _parse(text)["warnings"]))

    def test_too_many_intensities_are_not_paired_either(self):
        text = self.FREQ + "4.0\n"
        self.assertEqual([ir for _f, ir, _v in self._rows(text)], [None] * 3)
        self.assertTrue(any("[INT] has 4 rows" in w for w in _parse(text)["warnings"]))

    def test_intensities_of_the_vibrations_alone_skip_the_zero_modes(self):
        text = self.FREQ.replace("-50.0", "0.00").replace("[INT]\n1.0\n", "[INT]\n")
        self.assertEqual([ir for _f, ir, _v in self._rows(text)], [None, 2.0, 3.0])
        self.assertEqual(_parse(text)["warnings"], [])

    def test_the_scale_factor_of_a_shell_is_ignored(self):
        """The format calls it no longer functional; some writers put 0.00 there."""
        want = _parse(WATER_AU)["basis_set_shells"]
        for factor in ("0.00", "1.24", ""):
            with self.subTest(factor=factor):
                text = re.sub(r"(?m)^(\s*[spd]\s+\d+)\s+1\.0+", rf"\1 {factor}", WATER_AU)
                self.assertNotEqual(text, WATER_AU)
                self.assertEqual(_parse(text)["basis_set_shells"], want)

    def test_a_malformed_geometry_does_not_shift_the_energies(self):
        text = TestTrajectory.GEO_TEXT.replace("H 0.74 0.0 0.0\n2", "H ****** 0.0 0.0\n2")
        self.assertEqual(
            [(s["step"], s["energy"]) for s in _parse(text)["scan_steps"]], [(2, -1.1)]
        )

    def test_a_header_after_coefficients_starts_a_new_orbital(self):
        text = WATER_AU.replace(" Sym= A\n", "", 1)
        self.assertEqual(
            [(o["sym"], o["energy"]) for o in _parse(text)["orbital_energies"]],
            [("", -0.5), ("B", 0.3)],
        )


class TestGhostAtoms(unittest.TestCase):
    SAMPLE = os.path.join(
        os.path.dirname(__file__),
        "sample_outputs",
        "mo_reference",
        "pyscf_h2o_631gd",
        "pyscf_h2o_631gd.molden",
    )

    def test_an_atom_listed_without_shells_is_accepted(self):
        """PySCF writes "4 0" and a blank line for a ghost atom without a basis."""
        with open(self.SAMPLE, encoding="utf-8") as fh:
            text = fh.read()
        plain = _parse(text)
        text = text.replace("[GTO]", "GHOST   4   0   0.0   0.0   3.0\n[GTO]")
        text = text.replace("[5d", "4 0\n\n[5d", 1)
        data = _parse(text)
        self.assertEqual(data["atoms"], ["O", "H", "H", "X"])
        self.assertEqual(data["basis_set_shells"], plain["basis_set_shells"])
        self.assertEqual(data["mo_coeffs"], plain["mo_coeffs"])

    def test_an_element_label_with_zero_charge_is_a_ghost(self):
        """Header of a counterpoise He2 file from Psi4 1.0."""
        data = _parse(
            "[Molden Format]\n[Atoms] (AU)\n"
            "HE   1    0   0.000000000000   0.000000000000  -1.417294599664\n"
            "HE   2    2   0.000000000000   0.000000000000   1.417294599664\n"
        )
        self.assertEqual(data["atoms"], ["X", "He"])
        self.assertEqual(data["atomic_numbers"], [0, 2])


if __name__ == "__main__":
    unittest.main()
