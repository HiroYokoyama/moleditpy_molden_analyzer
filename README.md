# MoleditPy Molden Analyzer Plugin

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159018.svg)](https://doi.org/10.5281/zenodo.25159018)
[![Tests](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/actions/workflows/tests.yml)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![](https://img.shields.io/static/v1?label=Sponsor&message=%E2%9D%A4&logo=GitHub&color=%23fe8e86)](https://github.com/sponsors/HiroYokoyama)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_molden_analyzer?label=version)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_molden_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/releases)

A plugin for MoleditPy that reads Molden files (`.molden`, `.molden.input`, `.mold`)
and presents them as analysis windows: orbitals, electron density and electrostatic
potential, vibrational modes and optimization paths. Molden files are written by many
programs: ORCA (`orca_2mkl name -molden`), Psi4, PySCF, Molpro, xtb, Turbomole and
others.

This plugin is an independent project and is not affiliated with or endorsed by the
authors of Molden or of the programs that write its files.

## Screenshots

The analyzer works beside the MoleditPy window rather than inside a viewer of its
own. Pick an orbital, a normal mode or an optimization step, and MoleditPy's 3D view
follows: orbitals as isosurfaces, modes as arrows and animation, steps as geometries.

![Formaldehyde HOMO, evaluated from the MO coefficients in the file and drawn in MoleditPy](img/mo.gif)

| Normal mode animation | Optimization playback |
|---|---|
| ![Acetone C=O stretch animated in the 3D view](img/freq.gif) | ![Acetone optimization played back step by step](img/opt.gif) |

**Main window**: a button for each analysis, enabled when the file holds the data.
The **Analysis** menu has the same.

![MoleditPy with the Molden Analyzer open on a formaldehyde file](img/main.png)

| Molecular orbitals | Frequencies |
|---|---|
| ![Formaldehyde HOMO](img/mo.png) | ![Acetone C=O stretch with displacement vectors](img/freq.png) |

| Electrostatic potential | Spin density |
|---|---|
| ![Electrostatic potential of formaldehyde on the 0.002 density surface](img/esp.png) | ![Spin density of the NH2 radical](img/spin_density.png) |

| Optimization |
|---|
| ![Acetone optimization energy profile](img/opt.png) |

Formaldehyde and NH2 are files from `tests/sample_outputs`. The acetone file was
written from the ORCA optimization and frequency job in the
[ORCA Result Analyzer](https://github.com/HiroYokoyama/moleditpy_orca_result_analyzer_plugin)'s
samples.

## Features

- **Molecular orbitals**: energy levels with HOMO/LUMO marked, an orbital energy
  diagram, and 3D isosurfaces for restricted and unrestricted wavefunctions, side by
  side in **Compare MOs**. Presets keep the colors, isovalue, grid and margin.
- **Electron density, spin density and electrostatic potential (ESP)**, computed from
  the orbitals and their occupations; the ESP colors a density isosurface. A file
  that does not hold all occupied orbitals is refused, and so is the ESP when core
  electrons are missing and the file does not say how many.
- **Frequencies**: normal modes with IR intensities, displacement vectors, animation
  with GIF export, and a broadened IR spectrum.
- **Geometry steps**: energy against step, with playback in the 3D view and GIF and
  CSV export.

## What it reads

| Section | Used for |
|---|---|
| `[Atoms]` (Angs or AU) | Structure in the 3D view |
| `[Pseudo]` | Effective nuclear charges with a core potential, for the ESP |
| `[GTO]`, `[5D]` `[5D7F]` `[5D10F]` `[7F]` `[9G]` | Basis set, spherical s to i (and Cartesian d to g) |
| `[MO]` | Orbital list, energy diagram, cube generation and isosurfaces; density and ESP |
| `[FREQ]`, `[FR-COORD]`, `[FR-NORM-COORD]`, `[INT]` | Normal modes and IR spectrum; the modes are animated at the `[FR-COORD]` geometry, while the structure and the orbitals stay at `[Atoms]` |
| `[GEOCONV]`, `[GEOMETRIES]` (XYZ) | Optimization steps and energy profile |

Orbitals are evaluated from the basis set and coefficients in the file and checked
against cube files that ORCA and PySCF wrote for the same orbitals (restricted and
unrestricted, up to `cc-pV5Z` h and `cc-pV6Z` i functions): they agree to the
precision the cube is printed at. Two writer conventions are handled
automatically: contraction coefficients given for normalized primitives or with
the primitive norm folded in (as `orca_2mkl` writes them), and the inverted signs
`orca_2mkl` uses for the f(±3) and g/h/i(±3, ±4) components. For Cartesian d, f and g
shells, the coefficient normalization of Turbomole, CFOUR and Psi4 1.3.2 or earlier
is recognised by which convention makes the orbitals normalized, and the
coefficients are rescaled; when none does, the orbitals are drawn as written with a
warning.

HOMO, LUMO, HOMO-n and LUMO+n are ranked by orbital energy within each spin, with
an orbital counted as occupied above 0.1 electrons, so files that list `[MO]` by
symmetry block (Molpro, Dalton) are labelled the same way as files listed by energy.
The command line prints the frontier orbitals of each spin of an unrestricted file
on its own line. Steps and modes are numbered from 1, as the file numbers them.

A Molden file records neither the charge nor the multiplicity, and the plugin
does not estimate them: both are reported as unknown, and no bond orders are
assigned for an invented charge. What the plugin shows is what the file records.

## Command line

```bash
moleditpy -r molden_analyzer parse file.molden          # summary
moleditpy -r molden_analyzer parse file.molden --json   # the parsed data
moleditpy -r molden_analyzer xyz file.molden --all      # every geometry step
```

## Installation

Install it through the MoleditPy Plugin Installer, or download it from the
[MoleditPy Plugin Explorer](https://hiroyokoyama.github.io/moleditpy-plugins/explorer/?n=Molden+Analyzer)
and unpack the zip into your plugins folder.

Open a Molden file with **File > Open**, by dropping it on the window, or from
**Extensions > Molden Analyzer**.

## Requirements

- MoleditPy 5.0 or later
- numpy, pyvista, matplotlib, Pillow, PySide6, rdkit (all provided by MoleditPy)

## Development

Run the test suite with `python run_tests.py`, which forwards any pytest arguments.
See [tests/README.md](tests/README.md) for how it is organised and
[docs/MO_CALCULATION.md](docs/MO_CALCULATION.md) for how orbitals are evaluated.

## Other result analyzers

- [ORCA Result Analyzer](../../../moleditpy_orca_result_analyzer_plugin/): ORCA output
- [Gaussian Result Analyzer](../../../moleditpy_gaussian_result_analyzer/): Gaussian output and formatted checkpoints
- [GAMESS Result Analyzer](../../../moleditpy_gamess_result_analyzer/): GAMESS (US) output
- [Quantum ESPRESSO Result Analyzer](../../../moleditpy_quantum_espresso_result_analyzer/): `pw.x` output and the files of the post-processing programs
- [VASP Result Analyzer](../../../moleditpy_vasp_result_analyzer/): `vasprun.xml`

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [LICENSING.md](LICENSING.md).

The plugin started as a copy of the
[ORCA Result Analyzer](https://github.com/HiroYokoyama/moleditpy_orca_result_analyzer_plugin)
and shares its orbital engine and analysis windows.
