"""Exercise the Molden parser import in a fresh interpreter without the test Qt stubs.

Restored from the ORCA Result Analyzer's test of the same name: parser.py
imports only the standard library, and it must stay that way (and stay
Python 3.9 compatible) because the CLI loads it without a QApplication.
"""

from pathlib import Path
import subprocess
import sys


def test_parser_import_and_parse_in_fresh_interpreter():
    """parser.py must import and parse coordinates on its own."""
    package = Path(__file__).resolve().parents[1] / "molden_analyzer"
    parser_path = package / "parser.py"
    utils_path = package / "utils.py"
    script = """
import runpy
import sys

# utils.py is imported by gui.py at collection time in half the suite;
# a runtime-evaluated annotation that needs a newer Python (e.g. X | Y
# without the future import) breaks every dialog test on 3.9.
runpy.run_path(sys.argv[2])

parser = runpy.run_path(sys.argv[1])["MoldenParser"]()
parser.load_from_memory(
    "[Molden Format]\\n[Atoms] (AU)\\nH 1 1 0.0 0.0 1.4\\n", "fresh.molden"
)
assert parser.data["atoms"] == ["H"]
assert abs(parser.data["coords"][0][2] - 1.4 * 0.529177249) < 1e-12
assert parser.data["charge"] is None and parser.data["mult"] is None
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(parser_path), str(utils_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
