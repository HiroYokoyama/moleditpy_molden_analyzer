# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

## 0.2.1 — 2026-12-11

- The analyzer keeps its light look when the operating system is in dark mode. The main window and every analysis dialog opened from it had turned black, with some menu, label and button text drawn white on light backgrounds and unreadable.

## 0.2.0 — 2026-12-10

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo.

- **Wrong results, 0.1.0: imaginary modes smaller than 10 cm-1 were not counted.** A mode such as -4.7 cm-1 was left out of the status label and the CLI summary, so a structure with a small imaginary mode was reported as a minimum. Every negative frequency is now counted; writers such as `orca_2mkl` print projected translations and rotations as 0.00, which is not negative. The status label and the CLI summary list the values and mark those above -10 cm-1 "may be numerical noise; check the mode". Recheck any minimum whose frequencies were read with 0.1.0.
- **Frequencies window: real vibrations could be hidden, 0.1.0.** The mode list hid the first six (or five) modes whenever all of them were within 20 cm-1, taking them for translations and rotations. For a linear molecule whose lowest vibration is within 20 cm-1 (a small imaginary one included), that vibration was hidden. Only leading modes written as exactly 0.00 are now hidden, so every vibration is listed.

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
