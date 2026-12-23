# How Molecular Orbitals Are Evaluated

Reference for `molden_analyzer/mo_engine.py`, `molden_analyzer/parser.py`, and `molden_analyzer/coefficient_conventions.py`, which evaluate molecular orbitals parsed from Molden files (`.molden`, `.molden.input`, `.mold`, `.molf`) on a 3-D grid and write Gaussian `.cube` files.

The goal is that anyone changing the MO engine or parser can verify correctness numerically against independent references rather than by eye — see [Verification and reference agreement](#5-verification-and-reference-agreement-s-through-i).

## 1. Overview and supported shells

A molecular orbital is evaluated as a linear combination of atom-centred contracted Gaussian basis functions:

```
psi_i(r) = sum_mu  C[mu][i] * phi_mu(r)
```

`C` comes from the `[MO]` section and `phi_mu` from `[GTO]` (centred on `[Atoms]`). `BasisSetEngine.evaluate_mo_on_grid` evaluates `psi_i(r)` over the 3-D grid.

### Supported shell types (`S` through `I`)

Whether `d`, `f`, and `g` shells are spherical or Cartesian is governed by the file's purity flags (`[5D]`, `[5D7F]`, `[5D10F]`, `[7F]`, `[9G]`). Because the Molden format defines no Cartesian purity flags for `l >= 5`, `h` and `i` shells are evaluated as spherical harmonics:

| `type` | Shell | Count | Order |
|---|---|---|---|
| 0 | S | 1 | — |
| 1 | P | 3 | `px, py, pz` |
| 2 | D (spherical, `[5D]`) | 5 | `m = 0, +1, −1, +2, −2` |
| 2 | D (Cartesian) | 6 | `xx, yy, zz, xy, xz, yz` |
| 3 | F (spherical, `[7F]`) | 7 | `m = 0, +1, −1, +2, −2, +3, −3` |
| 3 | F (Cartesian) | 10 | `xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz` |
| 4 | G (spherical, `[9G]`) | 9 | `m = 0, +1, −1, …, +4, −4` |
| 4 | G (Cartesian) | 15 | Molden standard `15G` order (`xxxx, yyyy, zzzz, xxxy, …`) |
| 5 | H (spherical) | 11 | `m = 0, +1, −1, …, +5, −5` |
| 6 | I (spherical) | 13 | `m = 0, +1, −1, …, +6, −6` |

`SP` shells are split into one `S` shell and one `P` shell.

### Refusing unsupported basis sets

Shells beyond `I` (`K` and higher, `l >= 7`) and Cartesian `l >= 5` have no definitions:

- `_precompute_shells` raises `UnsupportedBasisError` instead of skipping the shell (skipping leaves `start_idx` misaligned and silently shifts every later MO coefficient).
- `mo_analysis` also checks `len(coeffs) == engine.n_basis` and refuses mismatches with an explicit dialog rather than silently truncating the vector.

## 2. Mathematical formulation

### Cartesian Gaussian primitives

A primitive of angular momentum `(l, m, n)` with `L = l + m + n` is

```
g(r) = N(alpha, l, m, n) * x^l y^m z^n * exp(-alpha * r^2)
```

`_normalization_prefactor` computes `N` so that `integral |g|^2 dV = 1`:

```
N = (2*alpha/pi)^(3/4) * sqrt( (8*alpha)^L * l! m! n! / ((2l)! (2m)! (2n)!) )
```

equivalent to `(2*alpha/pi)^(3/4) * (4*alpha)^(L/2) / sqrt((2l-1)!! (2m-1)!! (2n-1)!!)`.

### Spherical solid harmonics (`_build_sph_defs`)

Real solid harmonics `r^l Y_lm` (without Condon–Shortley phase) are written as polynomials in raw Cartesian monomials. `_build_sph_defs` divides each raw monomial coefficient by `N_cart_part(l, m, n)` and normalizes against the closed-form intra-shell overlap `_angular_overlap`:

```
S(a, b) = 2^L * (A-1)!! (B-1)!! (C-1)!! * N_cart_part(a) * N_cart_part(b)
```

where `A = a_x + b_x` (zero if any of `A, B, C` is odd). The `d` table uses exact `np.sqrt(3) / 2` for `d(x^2-y^2)`.

## 3. Molden writer conventions

Molden files are written by many quantum chemistry programs with incompatible conventions that are often not declared in the file:

### Contraction normalization (`parser.py`)

Writers either store contraction coefficients for unit-normalized primitives or fold primitive normalizations into the coefficients (as `orca_2mkl` does). On load, the parser tests both readings, keeps the one yielding unit-norm contractions, and renormalizes every contraction.

### `orca_2mkl` spherical sign convention (`ORCA_INVERTED_COMPONENTS`)

`orca_2mkl` writes `m = ±3` (for `l >= 3`) and `m = ±4` (for `l >= 4`, including `h` at `l = 5` and `i` at `l = 6`, while `m = ±5, ±6` are **not** inverted) with the opposite sign to standard real solid harmonics. When the title is `orca_2mkl`'s own ("created by orca_2mkl"; "orca" alone in a title is not enough), `parser.py` negates those components using the same `ORCA_INVERTED_COMPONENTS` table as the ORCA analyzer (see also [PySCF #2352](https://github.com/pyscf/pyscf/issues/2352)).

*(Upstream writer note: PySCF's `pyscf.tools.molden` sets `IGNORE_H = True` by default and omits all `l >= 5` shells from `.molden` files, whereas `orca_2mkl` writes spherical `h` and `i` shells in full.)*

### Cartesian `d`/`f`/`g` coefficient normalization (`coefficient_conventions.py`)

ORCA, PySCF, Molpro, and Molden write MO coefficients for unit-normalized Cartesian functions. Three other writers do not:

| Writer | Factor on each Cartesian coefficient |
|---|---|
| Turbomole | Every component scaled by `sqrt((2l-1)!!)`: `sqrt(3)`, `sqrt(15)`, `sqrt(105)` |
| CFOUR | Every component normalized like the all-different one (`xy`, `xyz`, `xxyz`) |
| Psi4 `<= 1.3.2` | Every component normalized like `x^l` |

`coefficient_conventions.py` builds the analytic overlap matrix `S` of the engine's functions and evaluates `<psi|psi> = c^T S c` over up to 60 orbitals of every file. If standard normalization satisfies `|<psi|psi> - 1| <= 1e-3`, it is kept; otherwise the best-fitting convention meeting that tolerance is applied once per file in `MODialog._coefficient_factors` (or a warning is shown if none fits). For spherical `f` to `i` shells the reversed `m = ±3, ±4` signs are tried as well, so a file whose title does not name its writer correctly is still drawn right. A spherical basis of more than `MAX_CHECKED_TERMS` Gaussian terms (some 1300 functions, about 6 s) is not checked, unless the file lists more orbitals than functions, as PySCF's do after dropping `h` shells. See also [Psi4 #1973](https://github.com/psi4/psi4/issues/1973) and [IOData #261](https://github.com/theochem/iodata/issues/261) on writer-dependent Cartesian Molden normalizations.

### Symmetry-ordered `[MO]` and `[FR-COORD]`

- **HOMO/LUMO ranking**: Files written by Molpro or Dalton list `[MO]` grouped by irreducible representation rather than energy. Frontier labels (`HOMO`, `LUMO`, `SOMO`) are therefore ranked by orbital energy within each spin using the `0.1` occupation threshold.
- **`[Atoms]` vs `[FR-COORD]`**: Basis functions sit at `[Atoms]`, so the displayed structure stays at `[Atoms]` while vibrational modes animate at `[FR-COORD]` (`freq_coords`), with a warning if the two differ by `> 0.001 Å`.

### `[GTO]` scale factor

The third field of a shell header is ignored: the format calls it no longer functional, and some writers put `0.00` there.

## 4. Grid and cube output

- `CalcWorker` builds a padded bounding box around the molecule, evaluates the MO on it, and writes a Gaussian `.cube` file in **Bohr** (Z-fastest / C order; `vis._build_grid` reshapes to X-fastest / F order for PyVista `StructuredGrid`).
- The first line of a cube ends with `| source=<id>`, a checksum of the Molden text it was computed from (`utils.cube_label`). `utils.cube_is_current` compares it with the loaded file; a cube of this plugin without the mark is computed again.
- Every Bohr ↔ Angstrom conversion across `parser.py` (`[Atoms] AU`), `mo_engine.py`, `mo_analysis.get_engine`, and `vis.py` uses one constant: `0.529177249`.
- A negative voxel count on the `NX` line indicates Angstrom grid spacing; `vis._build_grid` honours that flag rather than converting unconditionally.

## 5. Verification and reference agreement (`s` through `i`)

Changes to basis functions or conventions must be verified numerically, never by eye:

1. **Angular shape (`tests/test_mo_engine.py`)**: Every spherical component (`d` through `i`) is compared against `scipy.special.sph_harm_y` on random unit vectors (cosine similarity = `1.000000`).
2. **Exact normalization (`tests/test_mo_engine.py`, `tests/test_port_molden.py`)**: Quadrature check plus closed-form `_angular_overlap` check to `1e-12`.
3. **Closed-form nodal cones (`tests/test_mo_engine.py`)**: `f(z^3)` at `39.23°` and `g(z^4)` at `30.56°` and `70.12°`.
4. **Convention detection & analytic `C^T S C = I` (`tests/test_bugfix_molden_mo.py`, `tests/test_mo_reference_molden*.py`)**:

| Job | Writer & basis | AOs | `max \|C^T S C - I\|` | Tested cubes | rel. L2 vs cube | Cosine similarity |
|---|---|---|---|---|---|---|
| `orca_nico4` | `orca_2mkl` `def2-TZVP` / `def2-QZVP` (`f`, `g`) | 293 / 540 | `6.2e-10` (`< 1e-8`) | MOs 41, 42, 246, 247 / 468, 471 | `<= 2e-4` | `>= 1 - 1e-6` |
| `orca_hi_ecp` | `orca_2mkl` `def2-TZVP` + ECP (HI) | 56 | `2.6e-11` | MOs 13, 14 | `1.6e-6` | `>= 1 - 1e-11` |
| `orca_ch2_triplet` | `orca_2mkl` UKS triplet CH₂ (α & β) | 58 | `9.5e-11` | α 4, 5 / β 3, 4 | `< 5e-5` | `> 0.99999999` |
| `orca_h2o_631gd` / `pyscf_h2o_631gd` | `orca_2mkl` & PySCF `6-31G(d)` | 18 | `< 1e-8` | HOMO, LUMO, virtuals | `< 5e-5` | `> 0.9999999` |
| `orca_h2o_ccpv5z` | `orca_2mkl` `cc-pV5Z` (spherical `h`, `l=5`) | 201 | `< 1e-8` | MOs 4, 5, 99, 194 | `< 1.2e-4` | `> 0.99999999` |
| `orca_h2o_ccpv6z` | `orca_2mkl` `cc-pV6Z` (spherical `h` & `i`, `l=6`) | 322 | `< 1e-8` | MOs 4, 5, 100, 181 (`h`-max), 200, 289 (`i`-max) | `9.4e-5` (MO 289) | `0.9999999956` (MO 289) |

## 6. Historical bugs

Recorded so regressions in subtle, visually plausible failure modes stay visible:

- **Spherical `h`/`i` shells and `orca_2mkl` `l = 5, 6` signs (fixed in 0.4.0)**: Extended `mo_engine.py` and `ORCA_INVERTED_COMPONENTS` to `l = 5, 6` (`m = ±3, ±4` inverted; without this `C^T S C` deviated by `> 7` on `cc-pV6Z`).
- **Symmetry-ordered `[MO]` HOMO/LUMO & `[FR-COORD]` overwrite (fixed in 0.3.2, #21/#22/#23)**: Molpro/Dalton symmetry-block files misidentified HOMO/LUMO (cosine `3e-9` vs ORCA HOMO); `[FR-COORD]` overwrote `[Atoms]` while basis functions remained at `[Atoms]`; CLI unrestricted summary printed only alpha and used `> 0` instead of `0.1`.
- **`[Atoms] AU` Bohr-to-Angstrom mismatch (fixed in 0.3.1, #19)**: `parser.py` converted `[Atoms] AU` with `0.529177210903` while `mo_engine.py` converted back with `0.529177249`, scaling molecules by `7.2e-8` and limiting `Ni(CO)4` `def2-QZVP` `C^T S C` to `2.4e-6` instead of `6.2e-10`.
- **Cartesian `d`/`f`/`g` writer conventions & `d(x^2-y^2)` rounding (fixed in 0.3.0, #8/#14/#15)**: Turbomole, CFOUR, and Psi4 `<= 1.3.2` Cartesian orbitals had wrong `d`/`f`/`g` weights; fractional occupations misidentified HOMO/LUMO; `27.2114` was used instead of `27.211386`; `d(x^2-y^2)` used `0.866025` instead of `sqrt(3)/2`.
- **Inherited `f`/`g` normalization and silent shell skipping (fixed in the upstream ORCA engine before 0.1.0)**: Recorded for context — old hand-typed `f`/`g` tables distorted `f(z^3)` and `g` relative norms, and unsupported shells were skipped silently.
