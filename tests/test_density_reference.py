"""Density, spin density and potential of Molden files against Gaussian and ORCA.

sample_outputs/density_reference holds the occupied orbitals of five Gaussian 16
checkpoints as Molden files, and what Gaussian's cubegen wrote for the same checkpoints
at 1,728 points (xz-compressed). The files were converted for this test; the order and
the signs of the functions in files that ORCA and PySCF wrote are checked by the
test_mo_reference_molden files, and here by the dipole moment that ORCA printed.
"""

import gzip
import lzma
import os
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gui_harness

A = gui_harness.load_isolated("density_analysis")
SOURCE = gui_harness.load_isolated("density_source")
DENSITY = gui_harness.load_isolated("density")
ESP = gui_harness.load_isolated("esp")
SAMPLES = os.path.join(HERE, "sample_outputs")
FOLDER = os.path.join(SAMPLES, "density_reference")
BOHR = SOURCE.BOHR_TO_ANG

#: Job: (electrons, unpaired electrons or None without separate beta orbitals)
SYSTEMS = {
    "h2co": (16, None),
    "nh2": (9, 1),
    "feo": (34, 4),  # f functions on a transition metal
    "agcl": (36, None),  # effective core potential, in [Pseudo]
    "oh": (9, 1),  # Cartesian d and f functions
}


def _read(path):
    opener = {".xz": lzma.open, ".gz": gzip.open}.get(os.path.splitext(path)[1], open)
    with opener(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def _parse(text):
    parser = gui_harness.load_isolated("parser").MoldenParser()
    parser.load_from_memory(text, "x.molden")
    return parser


def _orbitals(parser, spin=False):
    """(engine, coefficient matrix, weights) as the window builds them."""
    dialog = A.DensityDialog.__new__(A.DensityDialog)
    dialog.parent_dlg = MagicMock()
    dialog.parent_dlg.parser = parser
    engine = dialog.get_engine()
    rows, weights = SOURCE.occupied(parser.data, spin)
    factors = dialog._coefficient_factors(engine)
    matrix = np.column_stack(
        [A.to_canonical_coefficients(engine, row) * factors for row in rows]
    )
    return engine, matrix, weights


def _potential(parser):
    return ESP.ElectrostaticPotential(
        *_orbitals(parser),
        parser.data["nuclear_charges"],
        np.array(parser.data["coords"]) / BOHR,
    )


def _cube(name):
    """(points in Bohr, values) of a cube file."""
    lines = _read(os.path.join(FOLDER, name + ".cube.xz")).split("\n")
    count, *origin = lines[2].split()
    axes = [line.split() for line in lines[3:6]]
    steps = np.array([[float(x) for x in a[1:4]] for a in axes])
    values = np.array(" ".join(lines[6 + int(count) :]).split(), dtype=float)
    points = np.indices([int(a[0]) for a in axes]).reshape(3, -1).T @ steps
    return points + np.array(origin[:3], dtype=float), values


class TestAgainstCubegen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parsers = {
            name: _parse(_read(os.path.join(FOLDER, name + ".molden.xz")))
            for name in SYSTEMS
        }

    def test_electron_density(self):
        for name, (electrons, _unpaired) in SYSTEMS.items():
            with self.subTest(job=name):
                engine, matrix, weights = _orbitals(self.parsers[name])
                self.assertAlmostEqual(sum(weights), electrons)
                points, expected = _cube(name + ".density")
                found = DENSITY.DensityEngine(
                    engine, matrix, weights
                ).evaluate_mo_on_grid("", points)
                large = expected > 1e-3
                difference = np.abs(found - expected)
                self.assertLess((difference[large] / expected[large]).max(), 2e-5)
                self.assertLess(difference[~large].max(), 2e-8)

    def test_spin_density(self):
        for name, (_electrons, unpaired) in SYSTEMS.items():
            if unpaired is None:
                with self.assertRaisesRegex(ValueError, "lists one set"):
                    SOURCE.occupied(self.parsers[name].data, True)
                continue
            with self.subTest(job=name):
                engine, matrix, weights = _orbitals(self.parsers[name], True)
                self.assertAlmostEqual(sum(weights), unpaired)
                points, expected = _cube(name + ".spin")
                found = DENSITY.DensityEngine(
                    engine, matrix, weights
                ).evaluate_mo_on_grid("", points)
                self.assertLess(np.abs(found - expected).max(), 3e-6)

    def test_electrostatic_potential(self):
        for name in SYSTEMS:
            with self.subTest(job=name):
                points, expected = _cube(name + ".potential")
                found = _potential(self.parsers[name]).evaluate(points)
                # Close to a nucleus the six digits of its position count.
                allowed = 1e-6 + 1e-5 * np.abs(expected)
                self.assertLess((np.abs(found - expected) - allowed).max(), 0.0)


class TestFilesOfOtherPrograms(unittest.TestCase):
    #: File: dipole moment along z that ORCA printed (a.u.)
    DIPOLES = {
        "orca_h2o_631gd/orca_h2o_631gd.molden.input": 0.872800079,
        "pyscf_h2o_631gd/pyscf_h2o_631gd.molden": 0.872800079,  # the same molecule
        "orca_ch2_triplet/ch2_triplet.molden.input.gz": 0.259238522,
        "orca_h2o_ccpv5z/orca_h2o_ccpv5z.molden.input.gz": 0.787390558,
        "orca_hi_ecp/hi_ecp.molden.input.gz": -0.182814603,
    }

    def test_far_potential_is_that_of_the_dipole_orca_printed(self):
        for name, dipole in self.DIPOLES.items():
            with self.subTest(file=name):
                parser = _parse(_read(os.path.join(SAMPLES, "mo_reference", name)))
                r = np.array([60.0, 120.0])
                points = np.zeros((4, 3))
                points[:, 2] = [r[0], -r[0], r[1], -r[1]]
                values = _potential(parser).evaluate(points)
                near, far = (values[::2] - values[1::2]) / 2 * r**2
                # The octupole term falls off as 1/r^2 and is extrapolated away.
                self.assertAlmostEqual((4 * far - near) / 3, dipole, delta=3e-5)

    def test_molecular_charge_and_cores(self):
        path = os.path.join(SAMPLES, "mo_reference", "orca_hi_ecp")
        text = _read(os.path.join(path, "hi_ecp.molden.input.gz"))
        parser = _parse(text)
        self.assertEqual(parser.data["nuclear_charges"], [1.0, 25.0])
        self.assertEqual(parser.data["atomic_numbers"], [1, 53])
        self.assertEqual(SOURCE.molecular_charge(parser.data, *_orbitals(parser)), 0)

        start = text.index("[Pseudo]")
        silent = text[:start] + text[text.index("[GTO]") :]
        parser = _parse(silent)
        with self.assertRaisesRegex(SOURCE.UnknownChargesError, "core electrons of I,"):
            SOURCE.molecular_charge(parser.data, *_orbitals(parser))

        # As PySCF writes it: the effective charge in place of the atomic number.
        parser = _parse(silent.replace("I    2  53", "I    2  25", 1))
        self.assertEqual(parser.data["nuclear_charges"], [1.0, 25.0])
        self.assertEqual(parser.data["atoms"], ["H", "I"])
        self.assertEqual(SOURCE.molecular_charge(parser.data, *_orbitals(parser)), 0)


if __name__ == "__main__":
    unittest.main()
