"""Fixes that only real Qt shows, each checked in a child process.

Skipped without PySide6 and the scientific packages, unless REQUIRE_REAL_QT=1,
which the Real Qt workflow sets.
"""

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = """
import sys
from unittest.mock import MagicMock
try:
    import matplotlib, numpy, pyvista, rdkit
    from PySide6.QtWidgets import QApplication, QWidget
except ImportError as error:
    print(error, file=sys.stderr)
    sys.exit(77)
app = QApplication([])
"""


class TestRealQt(unittest.TestCase):
    def _run(self, body):
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYVISTA_OFF_SCREEN="true")
        env.update(PYTHONPATH=ROOT, PYTHONUTF8="1")
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", PREFIX + body],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=ROOT,
            env=env,
            timeout=120,
            check=False,
        )
        if result.returncode == 77 and os.environ.get("REQUIRE_REAL_QT") != "1":
            self.skipTest("real Qt and the scientific packages are not installed")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_vectors_and_settings_work_without_dipole_derivatives(self):
        self._run("""
from rdkit import Chem
from molden_analyzer import freq_analysis as F
saved = []
F.load_section = lambda *a: {}
F.save_section = lambda _path, _key, values: saved.append(values)
mw = QWidget()
mw.plotter = MagicMock()
mol = Chem.RWMol()
mol.AddAtom(Chem.Atom("H")); mol.AddAtom(Chem.Atom("H"))
mol.AddConformer(Chem.Conformer(2))
mw.current_mol = mol
modes = [{"freq": 4400.0, "vector": [(0, 0, -0.7), (0, 0, 0.7)], "ir": 1.0}]
d = F.FrequencyDialog(mw, modes, ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], context=MagicMock())
d.chk_vector.setChecked(True)
d.tree.setCurrentItem(d.tree.topLevelItem(0))
assert d.vector_actor is not None
d.close()
assert saved
""")


if __name__ == "__main__":
    unittest.main()
