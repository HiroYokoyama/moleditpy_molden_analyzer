# Molden Analyzer — Test Suite

Covering the Molden parser, the pure analysis logic, and every analysis
dialog driven headlessly. No Qt binding, display, or quantum-chemistry
installation is required to run them.

## Running the tests

```bash
python run_tests.py                        # full suite, exactly as CI runs it
python run_tests.py tests/test_parser.py   # one file
python run_tests.py -k cube                # tests matching a keyword
```

`run_tests.py` is a thin wrapper over pytest that sets
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so local runs match CI, which installs
no Qt binding. An installed `pytest-qt` would otherwise import a real
PySide6 during collection and defeat the stubs the tests rely on. Do not
run bare `pytest`.

Coverage (plugin autoload is off, so `-p pytest_cov` is required):

```bash
python run_tests.py -p pytest_cov --cov=molden_analyzer --cov-report=term-missing
```

### Python version

CI runs 3.9–3.13 and 3.15. Keep the source 3.9-compatible; treat CI as
authoritative.

## How the suite is organised

- `test_parser.py`, `test_parser_import_compatibility.py` — the Molden
  reader itself, driven from synthetic file text (units, spherical and
  Cartesian shells, restricted/unrestricted MO sections, frequencies,
  geometry steps), plus a fresh-interpreter check that `parser.py`
  imports with no Qt present.
- `test_mo_cube_reference.py` — the MO engine checked against cube files
  written by ORCA itself for the sample Molden files (see below).
- `test_xyz_regressions.py` — regression tests for the multi-frame XYZ
  reader in `molden_analyzer/xyz.py`, restored from the ORCA Result
  Analyzer, whose copy of the function is identical.
- Dialog and logic tests per module (`test_mo_dialog.py`,
  `test_freq_analysis_dialog.py`, `test_traj_dialog.py`, …), driven
  through the Qt harness.
- `test_cli.py` — the headless `parse`/`xyz` commands against the sample
  files.
- `test_exception_policy.py` and `test_log_messages.py` — mechanical
  enforcement of the error-handling and logging policy in
  [`CONTRIBUTING.md`](../CONTRIBUTING.md).

## The Qt harness

The dialogs need Qt and a live 3D viewer at import time.
`tests/gui_harness.py` provides `load_isolated("module_name")`, which
loads one source module against subclassable Qt stand-ins that keep real
state (spin boxes, combos, buttons, trees, tables, lists remember what
you set), then restores the shared `sys.modules`. The traps this avoids —
permissive stubs that pass mistyped calls silently, settings paths
derived from the module directory, MagicMock counters that never go
falsy in `while` loops — are documented in
[`CLAUDE.md`](../CLAUDE.md#writing-dialog-tests).

## Sample Molden files

`tests/sample_outputs/` holds three real Molden files written by ORCA's
`orca_2mkl`, each with a directory of reference cubes ORCA generated from
the same calculation:

| File | System | Used for |
|---|---|---|
| `h2o_qzvp.molden.input` | H₂O, def2-QZVP | Parser and CLI checks; MO cubes |
| `h2co_tzvp.molden.input` | Formaldehyde, def2-TZVP | Parser and CLI checks; MO cubes |
| `ch2_triplet_tzvp.molden.input` | CH₂ triplet, def2-TZVP | Unrestricted (alpha/beta) checks; MO cubes |

The cube directories (`<name>_cubes/`) let `test_mo_cube_reference.py`
compare the plugin's own MO evaluation against ORCA's numbers orbital by
orbital, instead of against the plugin's own output.

`tests/sample_outputs/density_reference/` holds Molden files converted from Gaussian 16
checkpoints and the densities and potentials that `cubegen` wrote for them; see
`test_density_reference.py`.

The files are small test fixtures generated for this project and are
redistributable under the repository licence.

## Integration test strategy

`test_plugin_integration.py` and `test_api.py` exercise the plugin
through the host's real `PluginContext` when the main app is available,
catching drift invisible to the stub. Real-context mode activates when
the repos are siblings:

```
<parent>/
    moleditpy_molden_analyzer/   ← this plugin
    python_molecular_editor/     ← main app
```

### CI jobs

| Job | Python | Main app | Tests |
|---|---|---|---|
| `test` | 3.9–3.13, 3.15 | Cloned (hard failure if the clone fails) | Full suite with coverage; real-context tests included |
| `test-integration` | 3.11 | Cloned (hard failure if the clone fails) | `test_plugin_integration.py` + `test_api.py` including the real-context tier |

## Adding tests

- Match the fixture shapes `parser.py` actually produces, or the test
  passes against fiction. The shapes that have caught people out are
  listed in [`CLAUDE.md`](../CLAUDE.md#fixture-shapes). In particular,
  `charge` and `mult` are `None`: a Molden file does not record them,
  and the parser does not estimate them.
- Parser behaviour that needs a new Molden dialect belongs in a new
  sample file under `sample_outputs/`, or in synthetic text in
  `test_parser.py` when the dialect detail is small.
