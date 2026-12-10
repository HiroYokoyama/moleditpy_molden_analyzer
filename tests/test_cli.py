"""
tests/test_cli.py
Covers molden_analyzer/cli.py: ``moleditpy -r molden_analyzer parse``,
which reads an output file without a window and prints a summary or JSON.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

M = gui_harness.load_isolated("cli")

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


def _run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = M.main(list(argv))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def _sample(name):
    return os.path.join(SAMPLES, name)


class Summary(unittest.TestCase):
    def test_restricted_h2co_tzvp(self):
        code, out, err = _run("parse", _sample("h2co_tzvp.molden.input"))
        self.assertEqual(code, 0, err)
        self.assertIn("Written by:  ORCA", out)
        self.assertIn("Molecule:    CH2O, 4 atoms, charge unknown, multiplicity unknown", out)
        self.assertIn("Basis:       74 functions, 30 shells (SPDF)", out)
        self.assertIn("Orbitals:    74 (restricted)", out)
        self.assertIn("HOMO/LUMO:   -7.527 / -1.549 eV", out)

    def test_qzvp_includes_g_shells(self):
        code, out, err = _run("parse", _sample("h2o_qzvp.molden.input"))
        self.assertEqual(code, 0, err)
        self.assertIn("Molecule:    H2O, 3 atoms, charge unknown, multiplicity unknown", out)
        self.assertIn("Basis:       117 functions, 37 shells (SPDFG)", out)
        self.assertIn("Orbitals:    117 (restricted)", out)

    def test_unrestricted_triplet_ch2(self):
        code, out, err = _run("parse", _sample("ch2_triplet_tzvp.molden.input"))
        self.assertEqual(code, 0, err)
        self.assertIn("Molecule:    CH2, 3 atoms, charge unknown, multiplicity unknown", out)
        self.assertIn("Orbitals:    86 (unrestricted)", out)
        sections = out.rsplit("Sections:", 1)[1]
        self.assertIn("MOLDEN FORMAT", sections)
        self.assertIn("9G", sections)


class ImaginaryModes(unittest.TestCase):
    def test_every_imaginary_mode_is_listed_and_small_ones_are_marked(self):
        data = {"frequencies": [{"freq": f} for f in [0.0] * 6 + [-521.4, -4.7, 900.0]]}
        line = next(
            t for t in M.summary_lines("x.molden", data) if t.startswith("Frequencies")
        )
        self.assertEqual(
            line,
            "Frequencies: 3 modes, 2 imaginary (-521.4, -4.7 cm-1; "
            "1 below 10 cm-1 (may be numerical noise; check the mode))",
        )


class Json(unittest.TestCase):
    def test_the_whole_data_dict(self):
        code, out, _ = _run("parse", _sample("h2co_tzvp.molden.input"), "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(len(data["atoms"]), 4)
        self.assertEqual(data["n_basis"], 74)

    def test_selected_sections_only(self):
        code, out, _ = _run(
            "parse",
            _sample("ch2_triplet_tzvp.molden.input"),
            "--json",
            "-s",
            "n_basis",
            "-s",
            "mult",
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), {"n_basis": 43, "mult": None})

    def test_an_unknown_section_lists_the_available_ones(self):
        code, out, err = _run(
            "parse", _sample("h2co_tzvp.molden.input"), "--json", "-s", "nope"
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("no section nope", err)
        self.assertIn("n_basis", err)

    def test_section_without_json_is_refused(self):
        code, _, err = _run("parse", _sample("h2co_tzvp.molden.input"), "-s", "atoms")
        self.assertEqual(code, 2)
        self.assertIn("--section needs --json", err)

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            code, out, _ = _run(
                "parse", _sample("h2co_tzvp.molden.input"), "--json", "-o", path
            )
            self.assertEqual((code, out), (0, ""))
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["program"], "ORCA")


def _frames(text):
    """Split multi-frame XYZ text into (comment, rows) pairs."""
    lines, frames = text.splitlines(), []
    while lines:
        count = int(lines[0])
        frames.append((lines[1], [row.split() for row in lines[2 : 2 + count]]))
        lines = lines[2 + count :]
    return frames


class Xyz(unittest.TestCase):
    def test_the_final_structure(self):
        code, out, _ = _run("xyz", _sample("h2co_tzvp.molden.input"))
        self.assertEqual(code, 0)
        ((comment, rows),) = _frames(out)
        self.assertEqual(comment, "h2co_tzvp.molden.input")
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0][0], "C")
        self.assertEqual(rows[1][0], "O")

    def test_all_without_steps_is_an_error(self):
        code, out, err = _run("xyz", _sample("h2co_tzvp.molden.input"), "--all")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("no [GEOMETRIES] steps", err)

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "final.xyz")
            code, out, _ = _run(
                "xyz", _sample("h2o_qzvp.molden.input"), "-o", path
            )
            self.assertEqual((code, out), (0, ""))
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(handle.readline(), "3\n")

    def test_a_comment_stays_on_one_line(self):
        text = M.xyz_frame(["H"], [(0.0, 0.0, 0.0)], "a\nb")
        self.assertEqual(text.splitlines()[1], "a b")


class Errors(unittest.TestCase):
    def test_a_missing_file(self):
        code, out, err = _run("parse", os.path.join(SAMPLES, "missing.out"))
        self.assertEqual((code, out), (1, ""))
        self.assertIn("cannot read", err)

    def test_a_file_that_is_not_orca_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "notes.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("just some text\n")
            code, out, err = _run("parse", path)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("does not look like a Molden file", err)

    def test_no_command_prints_help(self):
        code, out, _ = _run()
        self.assertEqual(code, 2)
        self.assertIn("parse", out)


class Frontier(unittest.TestCase):
    def test_beta_orbitals_are_ignored(self):
        orbitals = [
            {"spin": "alpha", "occupation": 1.0, "energy_eh": -0.3},
            {"spin": "alpha", "occupation": 0.0, "energy_eh": 0.1},
            {"spin": "beta", "occupation": 1.0, "energy_eh": -0.1},
            {"spin": "beta", "occupation": 0.0, "energy_eh": 0.05},
        ]
        self.assertEqual(M._frontier(orbitals), (-0.3, 0.1))


    def test_formula_is_hill_ordered(self):
        self.assertEqual(M._formula(["Cl", "H", "C", "H", "O"]), "CH2ClO")
        self.assertEqual(M._formula(["O", "H", "H"]), "H2O")


class EntryPoint(unittest.TestCase):
    def test_main_module_runs_main(self):
        path = os.path.join(os.path.dirname(M.__file__), "__main__.py")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        self.assertIn("from .cli import main", source)
        self.assertIn("sys.exit(main())", source)


if __name__ == "__main__":
    unittest.main()
