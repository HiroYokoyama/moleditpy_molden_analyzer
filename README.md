# MoleditPy Molden Analyzer Plugin

[![Tests](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/actions/workflows/tests.yml)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_molden_analyzer?label=version)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_molden_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159018.svg)](https://doi.org/10.5281/zenodo.25159018)

A plugin for MoleditPy that reads Molden files (`.molden`, `.molden.input`, `.mold`)
and shows them beside the MoleditPy window: molecular orbitals as isosurfaces,
vibrational modes as arrows and animation, and optimization geometries step by step.

Molden files are written by many programs: ORCA (`orca_2mkl name -molden`), Psi4,
PySCF, Molpro, xtb, Turbomole and others.

## Screenshots

![Molden Analyzer panel with an ORCA-written formaldehyde Molden file loaded](img/main.png)

![MO Analysis: HOMO of formaldehyde, def2-TZVP, in the MoleditPy 3D view](img/mo.png)

![Density / ESP: electrostatic potential of formaldehyde on a density isosurface](img/density.png)

<p>
  <img src="img/freq.png" width="36%" style="display: inline-block; vertical-align: top; margin: 0;" alt="Frequency analysis: normal modes with IR intensities">
  <img src="img/opt.png" width="62%" style="display: inline-block; vertical-align: top; margin: 0;" alt="Geometry steps: energy profile across an optimization">
</p>

In MoleditPy the panel opens beside the 3D viewer, and the MO, density, frequency and
geometry-step windows draw their orbitals, surfaces, mode arrows and structures into it.

## What it reads

| Section | Used for |
|---|---|
| `[Atoms]` (Angs or AU) | Structure in the 3D view |
| `[GTO]`, `[5D]` `[5D7F]` `[5D10F]` `[7F]` `[9G]` | Basis set, spherical s to i (and Cartesian d to g) |
| `[MO]` | Orbital list, energy diagram, cube generation and isosurfaces |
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

## Install

Install from MoleditPy's Plugin Installer, or download the release ZIP and extract
the `molden_analyzer` folder into your MoleditPy plugins directory.

Open a Molden file with **File > Open**, by dropping it on the window, or from
**Extensions > Molden Analyzer**.

## Command line

```bash
moleditpy -r molden_analyzer parse file.molden          # summary
moleditpy -r molden_analyzer parse file.molden --json   # the parsed data
moleditpy -r molden_analyzer xyz file.molden --all      # every geometry step
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and [LICENSING.md](LICENSING.md).

The plugin started as a copy of the
[ORCA Result Analyzer](https://github.com/HiroYokoyama/moleditpy_orca_result_analyzer_plugin)
and shares its orbital engine and analysis windows.
