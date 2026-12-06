# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

## 0.1.0 — 2026-11-28

- First release. The plugin reads Molden files (`.molden`, `.molden.input`,
  `.mold`, `.molf`) written by ORCA (`orca_2mkl`), Psi4, PySCF, Molpro, xtb,
  Turbomole and others, and shows them in a panel beside the MoleditPy window:
  molecular orbitals as isosurfaces, vibrational modes as arrows and
  animation, and optimization geometries step by step. Files are opened with
  File > Open, by dropping them on the window, or from Extensions > Molden
  Analyzer; every opener checks for a Molden header and declines anything
  else.
- MO Analysis: the orbital list, energy diagram, cube generation and
  isosurfaces are evaluated from the basis set and coefficients in the file.
  Basis functions run from s to g, spherical (`[5D]`, `[7F]`, `[9G]`) or
  Cartesian when the file has no purity flag. Two writer conventions are
  handled automatically: contraction coefficients given for unit-normalized
  primitives, or with each primitive's norm folded in as `orca_2mkl` writes
  them (the reading that yields unit-norm contractions is kept and every
  contraction is renormalized), and the inverted signs `orca_2mkl` uses for
  the f(±3) and g(±3, ±4) components. The results were checked against cube
  files ORCA 6.1.1 wrote itself, for restricted and unrestricted runs with
  def2-TZVP and def2-QZVP: every orbital agrees to the precision the cube is
  printed at.
- Frequencies: normal modes from `[FREQ]`, `[FR-COORD]` and
  `[FR-NORM-COORD]`, drawn as arrows and animated, with the IR spectrum from
  `[INT]`.
- Geometry Steps: the optimization steps in `[GEOMETRIES]` are shown one by
  one with the energy profile from `[GEOCONV]`. A step without convergence
  data keeps its energy unknown instead of reporting an invented 0.0, in the
  window, in JSON output and in exported XYZ comments.
- `[Atoms]` coordinates are read in Angstrom or Bohr, including the
  parenthesised `(AU)` form written by PySCF and Psi4. The writing program is
  also detected from the `[Molden Format]` banner, so PySCF files, which have
  no `[Title]` section, are recognised.
- A Molden file records neither the charge nor the multiplicity, and the
  plugin does not estimate them: both are reported as unknown, and bond
  determination uses connectivity only, with no bond orders assigned for an
  invented charge.
- An orbital with no coefficients in `[MO]` keeps its own header and energy;
  it no longer merges into the next orbital.
- Malformed files are refused instead of hanging or crashing the parse: a
  negative `[GEOMETRIES]` frame count, a `[GTO]` block that leaves an atom
  without shells, and non-numeric `[MO]` header values are all rejected with
  an error.
- Command line: `moleditpy -r molden_analyzer parse FILE` prints a summary of
  the basis, orbitals, modes and geometries, `--json` prints the parsed data,
  and `moleditpy -r molden_analyzer xyz FILE --all` writes out every geometry
  step.
