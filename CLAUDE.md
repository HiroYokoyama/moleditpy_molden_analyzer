# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A MoleditPy plugin that parses Molden files (`.molden`, `.molden.input`,
`.mold`) and presents them as analysis dialogs — MO visualisation,
vibrational modes, and geometry steps. Molden files are written by many
programs (ORCA via `orca_2mkl`, Psi4, PySCF, Molpro, xtb, Turbomole, …);
the parser reports only what the file records. In particular a Molden
file records neither the charge nor the multiplicity, and the parser
does **not** estimate them: `data["charge"]` and `data["mult"]` stay
`None`, the CLI reports them as unknown, and bond orders are not
assigned for an invented charge. PySide6 for the UI, pyvista for the 3D
viewer, matplotlib for plots, rdkit for molecule handling.

`molden_analyzer/` is the whole plugin; there is no `src/` layout. It ships
as a zip of that directory. The plugin started as a copy of the ORCA Result
Analyzer; everything ORCA-output-specific (NMR, TD-DFT, charges, forces,
SCF, thermal, NBO) was removed, and `parser.py` is a new Molden reader.

## Layout

- `__init__.py` — plugin entry points (`initialize`, `run`) and the
  `PLUGIN_VERSION` constant. Registers windows through the host's context
  registry rather than holding references itself.
- `parser.py` — `MoldenParser` itself: `__init__`, `load_from_memory`,
  `parse_all`. The `parse_*` steps listed in `PARSE_STEPS` (atoms, basis
  set, MO coefficients, frequencies, geometry steps) all fill one
  `self.data` dict; every dialog reads from that dict. `parser.py` is
  listed in `tests/test_exception_policy.py`'s `_FULLY_NARROWED`: no broad
  `except` is allowed in it.
- `gui.py` — `MoldenAnalyzerDialog`, the main window. Owns the file loading,
  the 3D structure, atom picking, and one `show_*` launcher per analysis dialog.
- One module per analysis type (`freq_analysis.py`, `mo_analysis.py`,
  `traj_analysis.py`), each a self-contained `QDialog`; `mo_compare.py`
  (multi-orbital comparison) and `energy_diag.py` (orbital energy diagram)
  belong to the MO side.
- `mo_engine.py` — basis-set evaluation for MO cubes. Read
  `docs/MO_CALCULATION.md` before changing it: a mis-normalized basis function
  still renders as a plausible orbital, so changes there must be verified
  numerically (spherical-harmonic similarity, unit norm, nodal angles) rather
  than by looking at the picture. The same caution applies to the index/spin
  bookkeeping in `mo_analysis.py` — resolving the wrong orbital also produces a
  plausible picture. Keep the explanatory comments in the MO modules; the usual
  minimum-comment rule does not apply there.
- `coefficient_conventions.py` — the analytic overlap matrix of the engine's
  basis functions, and detection of the Cartesian d/f/g coefficient conventions
  of Turbomole, CFOUR and Psi4 <= 1.3.2 by which one makes the orbitals
  normalized. `mo_analysis.py` rescales the coefficients with it, once per
  file; `mo_engine.py` itself stays identical to its siblings. See
  `docs/MO_CALCULATION.md`.
- `density_analysis.py` — the Density / ESP window, with `density.py`, `esp.py`
  and `esp_view.py`. `density.py` and `esp.py` are the copies of the ORCA,
  Gaussian and GAMESS analyzers; what is specific to Molden files (occupations,
  effective nuclear charges, core potentials the file does not mention) is in
  `density_source.py`.
- `cli.py` / `__main__.py` — the headless command line behind
  `moleditpy -r molden_analyzer parse|xyz FILE`; no QApplication is created.
- `settings.py` — the shared read-merge-atomic-write for the single
  `settings.json` beside the package. Every dialog owns one top-level key, so a
  save must merge rather than replace. Call `load_section(path, key)` /
  `save_section(path, key, values)` and pass the dialog's own `settings_file`;
  the path is deliberately a parameter, because the dialog tests redirect each
  module's `__file__` at a temp dir to keep the suite from writing into the
  package source tree.
- `document.py` — opening another output file starts a new document in MoleditPy:
  unsaved work is offered for saving, the old document is cleared, and undo starts at
  the opened structure. The same file is in the ORCA, Gaussian, GAMESS, Molden, Quantum
  ESPRESSO and VASP analyzers; keep it identical.
- `utils.py` — shared helpers: `save_json_atomic`, `get_default_export_path`,
  and `notify(owner, message, timeout)`. `notify` is the only supported way to
  reach the host's status bar; it walks `self.context` / `parent_dlg` /
  `freq_dialog` / `parent()` itself, logs when there is no host, and survives an
  already-deleted Qt window. Do not call `context.show_status_message` directly.
- `spectrum_widget.py` — the reusable spectrum plot (sticks or Gaussian
  broadening, zoom sync, CSV/PNG export) behind the IR/Raman windows.
- `gif_export.py` — GIF encoding for the mode and trajectory animations, kept
  free of PySide6 so it is tested without Qt stubs.
- `fixed_theme.py` — keeps the analyzer windows light in an OS dark theme; a
  palette on the main window alone does not reach widgets that Windows 11's
  style gives per-class dark palettes.
- `_qt_callbacks.py` — `connect_queued`, which delivers worker callbacks through
  an owned QObject slot on the GUI thread.

## Version bumping

`PLUGIN_VERSION` in `molden_analyzer/__init__.py` is the single source of
truth. The release workflow verifies it matches the pushed tag and fails
otherwise, so bump it in the same commit as the fix it describes.

## Testing

```bash
python run_tests.py                 # whole suite, exactly as CI runs it
python run_tests.py -k parser       # pytest args are forwarded
```

**Always use `run_tests.py`, not `pytest` directly.** It sets
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so local runs match CI, which installs no Qt
binding. An installed `pytest-qt` would otherwise import a real PySide6 during
collection and defeat the stubs the tests rely on — producing failures and
segfaults that do not reproduce in CI.

Coverage (plugin autoload is off, so `-p pytest_cov` is required):

```bash
python run_tests.py -p pytest_cov --cov=molden_analyzer --cov-report=term-missing
```

Target is above 80%. CI reports it but does not gate on it.

### Python version

CI runs 3.9–3.13 and 3.15. Keep the source 3.9-compatible (`from __future__ import
annotations` where `X | Y` annotations are used); treat CI as authoritative.

## Writing dialog tests

The dialogs need Qt and a live 3D viewer at import time. `tests/gui_harness.py`
provides `load_isolated("module_name")`, which loads one source module against
subclassable Qt stand-ins that keep real state (spin boxes, combos, buttons,
trees, tables, lists remember what you set), then restores the shared
`sys.modules`. `tests/test_mo_dialog.py` is a representative example.

Traps worth knowing, each of which has cost real debugging time here:

**The widget stubs are permissive.** An unknown attribute returns a MagicMock
instead of raising, so a mistyped method name in a test *passes silently*.
Assert on observable state, not merely that a call happened.

**Settings paths come from the module directory**, sometimes recomputed inside
each method rather than stored on the dialog. Redirect the loaded module's
`__file__` at a temp dir or the suite writes a `settings.json` into the package
source tree (it is gitignored, and was deliberately untracked, so it is easy to
miss):

```python
saved = M.__file__
M.__file__ = os.path.join(self.tmp, "mod.py")
self.addCleanup(lambda: setattr(M, "__file__", saved))
```

**Never install a crippled third-party module into `sys.modules` permanently.**
Several test modules stub `numpy`, `matplotlib` and `PIL`; those stubs must be
*fallbacks used only when the real package is absent*. A stub that overwrites a
working package breaks every later test doing real numerics — matplotlib
resolves `numpy` and its Agg backend from `sys.modules` at call time, long after
import.

**Qt idioms that hang against a MagicMock.** `while layout.count(): takeAt(0)`
and `while it.value(): ...; it += 1` never terminate when the counter is a
MagicMock. The harness provides stateful layouts and a terminating tree iterator
for this reason; if you add a stub, make sure loop conditions can go falsy.

**Patch where the name is bound.** Some methods import Qt lazily inside the
function body (`from PySide6.QtWidgets import QInputDialog`) — wrap those calls in
`gui_harness.qt_available(QInputDialog=fake)`. Others import at module level —
patch the loaded module's attribute (`patch.object(M, "QInputDialog", fake)`).
Sibling dialogs imported lazily (`from .mo_compare import ...`) are patched
through `sys.modules[f"{G.__package__}.mo_compare"]`.

**Avoid patching `builtins.open`** — it breaks pytest's own I/O and hangs the
run. Point at a genuinely unwritable path instead (e.g. a path under a file).

**Keep exporter tests off the rasteriser.** Assert that `savefig` was driven
rather than writing real bytes; a real render pulls in Agg and Pillow, which
other test modules stub out.

## Fixture shapes

Match what `parser.py` actually produces, or tests pass against fiction:

- MO dicts are keyed `"0_restricted"`, `"0_alpha"` / `"0_beta"` but carry a
  numeric `"id"`.
- `charge` and `mult` are `None` — a Molden file does not record them.
- Geometry steps (`scan_steps`) carry `energy=None` when the file has no
  `[GEOCONV]` energy for them; energies are never invented.
- Frequency entries are dicts with `freq` and `vector` (a per-atom
  displacement list, empty when the mode cannot be animated); `ir` and `raman`
  are present only when `[INT]` records them.

## Conventions

Error handling policy is in `CONTRIBUTING.md` and is enforced in review: never
hide errors, never crash. UI slots and callbacks catch, log, and tell the user;
internal helpers propagate. Empty `except` blocks are not acceptable.

Two tests enforce that mechanically rather than leaving it to review:

- `tests/test_exception_policy.py` — a broad `except Exception` is allowed only
  where it is justified, and `parser.py` permits none at all. The
  count is a ratchet: it may fall freely, and raising it has to change that file.
- `tests/test_log_messages.py` — a caught exception must be logged with the
  operation that failed. **Never write `logging.warning("silenced: %s", e)`** or
  any placeholder like it; they make every log
  unactionable, since a user reporting "nothing happened" produces a line that
  names neither the operation nor the object. Say what was being attempted and
  interpolate the identifying detail. No f-strings in logging calls.

Comments are minimal — one short line only where the logic is genuinely
non-obvious, with the failure scenario in the commit message rather than the
code. Docstrings are the exception to that and are expected: one line, saying
what the function does, never restating the signature. The MO modules
(`mo_analysis.py`, `mo_engine.py`, `mo_compare.py`) are exempt from the
minimum-comment rule entirely — see the note in Layout.

`pylint` runs in CI (`.github/workflows/tests.yml`, the `lint` job) as a score
ratchet via `--fail-under`, so the score may rise but not fall. Treat its
advice as advice: its `unnecessary-lambda` reports are wrong here, because
`connect(lambda: self.method())` deliberately stops Qt feeding a signal's
argument into a method's first parameter.

## Copied maintenance scripts

See [scripts/COMMON_TOOLS.md](scripts/COMMON_TOOLS.md) for canonical ownership, pinned versions and update instructions. Common script unit tests stay in the canonical repository; retain this repository's own integration checks.
