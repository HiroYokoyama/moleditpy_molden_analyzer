# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

## 1.4.2 — 2026-12-30

- **Opening another output file starts a new document in MoleditPy**, as its own File > Open does:
  - A molecule that was not saved was replaced without a question. MoleditPy now asks whether to save it; Cancel leaves everything as it was.
  - The 2D drawing, the 3D constraints and the undo history of the molecule before stayed behind the new structure. They are cleared now.
  - A file that was not opened, because its loading was cancelled or failed, still gave its name to the document that stayed. It no longer does.
  - Windows of other plugins that show the molecule before can close with it, as on File > New.
  - Nothing of this happens when the same file is read again.

## 1.4.1 — 2026-12-30

- **Density / ESP window**, fixes that the ESP Analyzer plugin already has:
  - **Electrostatic potential**: it was evaluated slightly outside of the isosurface that the window names, the more so the larger the molecule or the coarser the grid: single points were up to 2 kcal/mol off for a small molecule with the default 60 points, and up to about 11 kcal/mol on a grid as coarse as that of a 20 Å molecule. The points of the surface are now moved onto the isosurface first. Potentials saved by earlier versions are computed again.
  - A surface that does not fit in the grid was drawn cut open without a word. The potential is no longer computed on one, and the density pictures say so: increase the margin.
  - The picture disappeared when MoleditPy drew the structure again, for example with another 3D style, and was drawn over another structure opened meanwhile. It now comes back, and is hidden while another structure is shown.
  - Around the heaviest atoms with a core potential, a small shell of the density inside the atom remained at isovalues from about 0.025, and widened the color range.
  - The potential around a single closed-shell atom, which is the same everywhere on the surface, was not drawn.
  - A large molecule on a fine grid needs less memory for the potential.

## 1.4.0 — 2026-12-28

- **File > Export Wavefunction (WFN/WFX)...**: export the parsed basis set and occupied molecular orbitals (s through g shells, closed-shell and open-shell) to AIMPAC `.wfn` or AIMAll `.wfx` files, defaulting to the open file's directory and base name.
- **CLI `wfn` subcommand**: convert Molden files to `.wfx` or `.wfn` from the command line (`wfn <file> [-f wfx|wfn] [-o PATH]`).

## 1.3.1 — 2026-12-26

- **Geometry Steps** comes before **Frequencies** in the main window and the **Analysis**
  menu: the order of a calculation, as in the other result analyzers.

## 1.3.0 — 2026-12-26

- New **Density / ESP** window, beside **MO Analysis**: the electron density, the spin
  density (files with alpha and beta orbitals), and the electrostatic potential colored
  on a density isosurface, computed from the occupied orbitals in the file. They agree
  with Gaussian's `cubegen` at every grid point tested.
- Core potentials: the effective nuclear charges are read from `[Pseudo]` (`orca_2mkl`)
  or `[Atoms]` (PySCF). When the core electrons are missing and the file does not say
  how many, the potential is refused with a message; the density can still be drawn.

## 1.2.4 — 2026-12-25

### Wrong results

- **MO cubes** (1.2.3 and earlier): values below 1e-99 ran into the next column, so the cube of a large molecule could not be read, and the orbital shown before stayed in the view under the new name. Such values are now written as 0, and a cube that cannot be read clears the view and is reported (#45).
- An orbital of an earlier file could be drawn after its new calculation was cancelled (#46).

### Fixed

- Frequency window: without dipole derivatives, drawing the vectors and saving the settings failed (#44).
- File > New with the trajectory window open brought the old molecule back (#47).

## 1.2.3 — 2026-12-25

- Trajectory window: the box shown for the point under the mouse was cut off at the right
  and top edges of the graph. It now opens on the side where it fits.
- The box stayed open after the mouse had left the graph.

## 1.2.2 — 2026-12-23

- **Wrong results** (up to 1.2.1): the word "orca" anywhere in the title of a file from another program turned the signs of its f, g, h and i functions (m = 3 and 4), which distorted the orbitals. Only `orca_2mkl`'s own title counts now, and the signs are also checked against the orbital norms and corrected. Redo orbital pictures of such files.
- **Wrong results** (up to 1.2.1): orbital cubes of an earlier calculation could still be shown when the new file had an older date, when they were computed between the overwrite and Reload, or when two files share a name (`h2o.molden`, `h2o.mold`). A cube now records which file it was computed from. Cubes of earlier versions are computed again when they are next needed.
- **Wrong results** (up to 1.2.1): exponents were multiplied by the scale factor in the `[GTO]` shell header, which the format calls no longer functional. It is ignored now; a factor of 0.00 no longer stops the file from opening.
- **Wrong results** (up to 1.2.1): with fewer `[INT]` than `[FREQ]` rows, the intensities were given to the first modes. They now go to the vibrations when `[FREQ]` also lists translations and rotations as zeros, and are otherwise left out with a warning.
- Orbitals over spherical functions are checked for normalization too, as Cartesian ones were, and a message says when their shapes may be distorted. Basis sets above some 1300 functions are not checked, to keep the window responsive.
- Warnings about the file, until now printed only by the command line, are shown in the main window.

## 1.2.1 — 2026-12-22

- **Wrong results** (up to 1.2.0): after rerunning a calculation under the same file name, the orbital cubes of the earlier run were shown. A cube older than the Molden file is now computed again. Redo orbital pictures made after such a rerun.
- **Wrong results** (up to 1.2.0): a file with spherical functions but no `[5D]` / `[7F]` / `[9G]` flag (cclib writes none) drew scrambled orbitals. Such orbitals are now refused with a message.
- **Wrong results** (up to 1.2.0): one orbital without coefficients switched off the correction for Turbomole, CFOUR and old Psi4 files.
- **Wrong results** (up to 1.2.0): an unreadable `[FREQ]`, `[INT]` or `[GEOMETRIES]` entry shifted every later intensity, displacement or energy by one.
- PySCF files that left out h shells now show the "shapes may be distorted" message.
- Ghost atoms: a label with nuclear charge 0 (Psi4) is read as a ghost instead of a real atom, and an atom listed without basis functions (PySCF) no longer stops the file from opening.
- IR and Raman intensities that the file does not contain are left blank instead of 0.00; `parse --json` leaves out the `ir` / `raman` keys.
- A symmetry label is no longer given to the orbital before it when that one has none.
- The energy diagram finds existing cubes in folders with brackets in their name.
- Closing the frequency or trajectory window while it records a GIF stops the export instead of continuing to draw into the closed window.
- Frequency window: Play stays disabled in manual displacement mode when another mode is selected.

## 1.2.0 — 2026-12-20

- Switch multi-orbital MO cube generation (`mo_engine.BatchCalcWorker`) to shared-basis evaluation (`BasisSetEngine.evaluate_mos_on_grid`) with chunk-level parallelism and memory-bounded orbital batching, and optimize `CubeWriter.write` bulk float formatting (100% byte-identical `.cube` output, ~3–3.5× faster than per-orbital threading and lower peak memory).
- Save and restore `Grid Resolution` (`grid_points`) and `Calc Boundary Margin` (`margin`) in MO visualization presets (existing presets without those keys remain compatible).

## 1.1.1 — 2026-12-20

- Shorten the GUI status label's imaginary-mode suffix to frequencies only (up to 3 modes, with the full list in a tooltip) so long status text stays compact.

## 1.1.0 — 2026-12-20

- Parallelize multi-orbital MO cube generation (multi-selection in the MO dialog and multi-orbital compare batches) via `BatchCalcWorker` using `ThreadPoolExecutor` (`max_workers = min(orbitals, cpu_count)`). Single-orbital generation remains unchanged, `mo_engine.py` is untouched, and generated `.cube` files are byte-identical to sequential generation.

## 1.0.5 — 2026-12-16

- `PLUGIN_SUPPORTED_PYTHON_VERSION` is now `">=3.9"` (was `">=3.9, <3.15"`): the plugin no longer declares an upper Python bound, so the Plugin Installer stops warning on Python 3.15 and later. Metadata only; no code or behaviour changes.
- CI also runs the test suite on Python 3.15.

## 1.0.4 — 2026-12-15

- Internal: `mo_engine.py` is now the canonical engine shared byte-identically
  with the ORCA, Gaussian and GAMESS Result Analyzers (spherical s–i,
  Cartesian d–i, per-shell `cartesian` flag). Molden conventions are absorbed
  at the feed boundary: the parser's `pure` flag maps to `cartesian`, and
  Cartesian f coefficient slices are permuted from Molden order into the
  engine's canonical order. Cube values are unchanged (before/after
  comparison on Cartesian and spherical fixtures, max diff at round-off
  level). (#30)

## 1.0.3 — 2026-12-14

- Metadata release: added CITATION.cff so Zenodo records list the
  correct author. No code or behaviour changes.

## 1.0.2 — 2026-12-14

- Metadata release: Zenodo DOI badge added to the README. No code or behaviour changes.

## 1.0.1 — 2026-12-14

- Metadata release: Zenodo DOI archiving enabled. No code or behaviour changes.

## 1.0.0 — 2026-12-13

First stable release. Code and behaviour are identical to `0.4.0` (no new breaking changes); graduating from `0.x` marks the completion of the full correctness audit, multi-writer Cartesian/spherical convention verification, and `s`–`i` (`cc-pV6Z`) reference cube verification.

Users upgrading from `0.x` versions earlier than `0.3.2` should review the **Wrong results** entries below (especially symmetry-ordered `[MO]` HOMO/LUMO labels, `[FR-COORD]` vs `[Atoms]` separation, Turbomole/CFOUR/Psi4 Cartesian `d`/`f`/`g` coefficient scaling, ECP element detection, and `orca_2mkl` `l = 3..6` sign conversion) and regenerate affected cubes or figures.

## 0.4.0 — 2026-12-12

- **Spherical h (`l=5`) and i (`l=6`) shells in the MO window.** Molden files containing h and i functions (such as `orca_2mkl` `cc-pV5Z` and `cc-pV6Z` outputs) are now evaluated in 3D, with `orca_2mkl`'s `m = ±3, ±4` sign inversion extended to `l = 5` and `l = 6` and verified by analytic `C^T S C = I` and point-by-point against `orca_plot` and PySCF cubes (`tests/test_mo_reference_molden_high_l.py`). Shells beyond i (`l >= 7`) raise `UnsupportedBasisError`.

## 0.3.2 — 2026-12-12

- **Wrong results, all earlier versions: HOMO and LUMO were the wrong orbitals in files that list `[MO]` by symmetry block**, as Molpro and Dalton write them. The labels were counted from the highest-numbered occupied orbital, which in such a file is the last occupied orbital of the last irrep. For the water def2-QZVP sample regrouped by C2v irrep with Molpro labels, the MO table, the energy diagram and the Compare MOs window called 1b2 (row 67, -14.578 eV) the HOMO instead of 1b1 (row 44, -8.676 eV), 2b2 (+1.873 eV) the LUMO instead of 4a1 (+0.149 eV), and a virtual orbital at +370.8 eV "HOMO-1"; the table opened on the wrong orbital and its cube had a cosine of 3e-9 with ORCA's HOMO cube instead of 1 - 2e-11. The energy diagram's SOMO highlighting had the same fault. Labels are now ranked by energy within each spin (occupied by the 0.1 occupation threshold); files listed by energy, such as ORCA's, PySCF's and Psi4's, keep exactly the labels they had. **Redo HOMO/LUMO figures, cubes and gaps taken from Molpro or Dalton Molden files.** ([#21](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/21))
- **Wrong results, all earlier versions: a `[FR-COORD]` geometry replaced the `[Atoms]` structure** while the basis functions stayed at `[Atoms]`, so when the two differ the orbitals were drawn at one geometry and the structure shown, exported by `xyz` and printed in `parse --json` at another. With an O-H bond 0.02 Bohr longer in `[FR-COORD]`, the hydrogen was shown 0.0106 Angstrom away from its basis functions. The structure now stays at `[Atoms]`, the normal modes are animated at their own `[FR-COORD]` geometry (`freq_coords` in `parse --json`), and a difference above 0.001 Angstrom is reported as a warning. Files whose two geometries agree, as `orca_2mkl` writes them, are unchanged. ([#22](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/22))
- The command line summary of an unrestricted file gave only the alpha HOMO/LUMO under a plain "HOMO/LUMO" line; it now prints one line per spin. For the triplet CH2 sample: `HOMO/LUMO a: -6.787 / 1.173 eV (gap 7.960 eV)` and `HOMO/LUMO b: -10.281 / -3.435 eV (gap 6.846 eV)`. It also counted any occupation above zero as occupied, so a natural orbital holding 0.02 electrons was its HOMO; it now uses the MO table's 0.1 threshold. ([#23](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/23))
- Step and mode numbers count from 1 everywhere: the geometry-steps plot's x-axis and tooltip counted from 0 while the info label, the CSV and the command line count from 1, and the frequency list numbered "vibration 1" of the file as mode 0. ([#24](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/24))
- New reference test with a Molden file from ORCA with an effective core potential (HI, `tests/test_mo_reference_molden_hi_ecp.py`): the `[Pseudo]` section is skipped without harm, iodine stays element 53, C^T S C deviates from the identity by 2.6e-11, and the cubes match orca_plot's to 1.6e-6 (relative L2). No code change was needed.

## 0.3.1 — 2026-12-12

- Files with `[Atoms] AU` (ORCA's `orca_2mkl`, PySCF and most other writers): the Bohr coordinates were converted to Angstrom with 0.529177210903 and back with 0.529177249, the MO engine's value, so the engine saw the molecule 7.2e-8 smaller than the file. Max |C^T S C - 1| of the Ni(CO)4 def2-QZVP reference was 2.4e-6 instead of 6.2e-10, and of the triplet CH2 reference 3.5e-7 instead of 9.5e-11. The drawn orbitals change by far less than the precision of a cube file. One constant (0.529177249) is now used for both directions, as in the other result analyzers; Angstrom coordinates read from such a file are 7.2e-8 larger. ([#19](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/19))
- New permanent reference tests: triplet CH2 (ORCA UKS, per spin) and Cartesian H2O (PySCF, `[6d] [10f]`) against the programs' own cubes.

## 0.3.0 — 2026-12-12

Correctness release.

- **Wrong results, all earlier versions: Cartesian d, f and g orbitals from Turbomole, CFOUR and Psi4 1.3.2 or earlier were drawn with the wrong d/f/g weight.** These writers normalize their Cartesian functions differently from the unit-normalized ones the engine evaluates (Turbomole's d, f and g coefficients came out sqrt(3), sqrt(15) and sqrt(105) too small), and the coefficients were used as written. The convention is now recognised from which one makes the orbitals normalized over the file's basis set, the coefficients are rescaled, and a warning is shown when no known convention fits. Spherical (`[5D]`, `[7F]`, `[9G]`) files and files from ORCA, PySCF and Molpro are unchanged. **Regenerate cube files and figures made from Cartesian d/f/g files of those programs.** ([#8](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/8))
- **Wrong results, all earlier versions: an atom with an ECP was read as a lighter element** when `[Atoms]` gives its effective charge, as PySCF writes it: gold with a 60-electron ECP (`Au 1 19`) became potassium in the 3D structure, the molecule handed to MoleditPy and the command line's summary and XYZ export. The element now follows the label when the label names a heavier element than the Z column. ([#9](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/9))
- **Wrong results, all earlier versions: geometry steps without a `[GEOCONV]` energy were dropped.** A file with `[GEOMETRIES]` but no `[GEOCONV]` opened an empty geometry-steps window, and a file with fewer energies than geometries lost its last frames. They are now shown, with "energy not recorded" and a blank energy in the CSV. ([#10](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/10))
- **Wrong results, all earlier versions: integers in XYZ comment lines were read as energies**, so `Frame 7` read 7.0 Eh and a trajectory written by `xyz --all` and loaded back plotted its step numbers as an energy profile. Only a real number now counts. ([#11](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/11))
- **Wrong results, all earlier versions: a UTF-8 byte-order mark hid the first section of the file**, such as `[Atoms]` in a file without a `[Molden Format]` line. ([#12](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/12))
- **IR and Raman bands were drawn sqrt(2) narrower than the Sigma setting** (Sigma 20 gave 33.3 cm-1 FWHM instead of 47.1). Sigma is now the Gaussian standard deviation, so bands are sqrt(2) wider than before at the same setting. **Re-export spectra if band widths matter.** ([#13](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/13))
- The energy diagram picked the wrong HOMO and LUMO with fractional occupations; it now uses the MO table's 0.1 threshold. ([#14](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/14))
- The highlighted IR peak stayed at the unscaled frequency after the scaling factor changed. ([#16](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/16))
- `atomic_numbers` in `parse --json` kept the `[Atoms]` values when `[FR-COORD]` replaced the structure. ([#17](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/17))
- The MO table converted Hartree to eV with 27.2114 instead of CODATA 27.211386, visible only for deep core levels. ([#15](https://github.com/HiroYokoyama/moleditpy_molden_analyzer/issues/15))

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
