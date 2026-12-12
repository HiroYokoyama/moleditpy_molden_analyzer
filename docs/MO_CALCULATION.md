# How molecular orbitals are evaluated

Reference for `molden_analyzer/mo_engine.py`, which turns the basis set
and MO coefficients parsed out of a Molden file into values on a 3-D
grid, and then into a Gaussian cube file.

The intent is that anyone changing this file can check their work against
something other than "the picture still looks like an orbital" — see
[Verifying a change](#verifying-a-change) at the end.

## The quantity being computed

A molecular orbital is a linear combination of atom-centred basis functions:

```
psi_i(r) = sum_mu  C[mu][i] * phi_mu(r)
```

`C` comes from the Molden `[MO]` section (`parser.parse_mo_coeffs`),
and each `phi_mu` is a contracted Gaussian built from the `[GTO]` section
(`parser.parse_basis_set`). `BasisSetEngine.evaluate_mo_on_grid`
sums that expression over every grid point.

Everything below is about getting `phi_mu` exactly right. Getting it *nearly*
right is the failure mode this document exists to prevent: a mis-normalized
basis function still produces a plausible-looking orbital with lobes in the
right places and the right symmetry, and only reveals itself when you measure
a nodal angle.

## Primitives

A Cartesian Gaussian primitive of angular momentum `(l, m, n)` is

```
g(r) = N(alpha, l, m, n) * x^l y^m z^n * exp(-alpha * r^2)
```

`N` is `_normalization_prefactor` and makes the primitive unit-normalized
(`integral |g|^2 dV = 1`):

```
N = (2*alpha/pi)^(3/4) * sqrt( (8*alpha)^L * l! m! n! / ((2l)! (2m)! (2n)!) )
```

with `L = l + m + n`. This follows from the standard form

```
N = (2*alpha/pi)^(3/4) * (4*alpha)^(L/2) / sqrt((2l-1)!! (2m-1)!! (2n-1)!!)
```

by substituting `(2l-1)!! = (2l)! / (2^l l!)`.

**The part that matters:** `N` depends on how `L` is *distributed* across the
three axes, not just on `L`. For an f shell,

```
N(0,0,3) / N(2,0,1) = 1/sqrt(5)
```

so `z^3` and `x^2 z` are scaled differently even though both are f functions.

## Shells

A shell shares one set of exponents and contraction coefficients across all
its components. `_precompute_shells` folds the contraction coefficients, the
per-primitive `N`, and the component weight into a single coefficient array,
so evaluation is a dot product against `exp(-alpha_k r^2)` per shell.

Components per shell type, in Molden order:

| type | shell | count | order |
|---|---|---|---|
| 0 | S | 1 | — |
| 1 | P | 3 | px, py, pz |
| 2 | D (spherical) | 5 | m = 0, +1, −1, +2, −2 |
| 3 | F (spherical) | 7 | m = 0, +1, −1, +2, −2, +3, −3 |
| 4 | G (spherical) | 9 | m = 0, +1, −1, …, +4, −4 |
| 5 | H (spherical) | 11 | m = 0, +1, −1, …, +5, −5 |
| 6 | I (spherical) | 13 | m = 0, +1, −1, …, +6, −6 |

Spherical (`5D`/`7F`) functions for d and above are what the engine
evaluates here; Cartesian shells are expanded in their own component
order by the parser's labels.

## Cartesian coefficient conventions

Writers agree on the Cartesian monomials of a d, f or g shell but not on
how each is normalized, and that choice is folded into the MO coefficients.
ORCA (`orca_2mkl`), PySCF, Molpro and the Molden program write coefficients
for unit-normalized Cartesian functions, which is what the engine evaluates.
Three writers do not, and none of them identifies itself in the file:

| writer | factor on each coefficient |
|---|---|
| Turbomole | every component of the shell by sqrt((2l-1)!!): sqrt(3), sqrt(15), sqrt(105) |
| CFOUR | every component normalized like the all-different one (xy, xyz, xxyz) |
| Psi4 <= 1.3.2 | every component normalized like x^l |

Read as written, such a file draws a plausible orbital with the wrong d/f/g
weight against s and p.

`coefficient_conventions.py` decides which convention a file uses. It
builds the overlap matrix `S` of the functions the engine evaluates
analytically, from the engine's own expanded Cartesian terms (binomial
expansion about the product centre, one axis at a time), and computes
`<psi|psi> = c^T S c` for up to 60 orbitals of the file. The standard
convention is kept whenever every orbital has `|<psi|psi> - 1| <= 1e-3`;
otherwise the convention with the smallest deviation is used if it meets
the same tolerance, and its factors multiply each coefficient vector before
evaluation (`MODialog._coefficient_factors`, once per file). When no
convention fits, the coefficients are used as written and the user is
warned. A basis with no Cartesian d/f/g shell skips the check, since that
is the only place the writers differ. The engine itself is unchanged, so it
stays identical to the copies in the sibling analyzers.

## Refusing what cannot be rendered exactly

Anything beyond I (K shells, `l >= 7`, or Cartesian `l >= 5`)
has no definitions here. `_precompute_shells` raises `UnsupportedBasisError`
rather than skipping the shell: skipping left `start_idx` unset and
`current_idx` unadvanced, so every later shell read the wrong slice of the MO
coefficient vector — a silently wrong orbital with nothing on screen to say
so.

`mo_analysis` adds a second, broader guard. A Molden file holds one
coefficient per basis function, so if `len(coeffs) != engine.n_basis` the basis set that was
rebuilt is not the one the coefficients belong to — most often a shell
`parser.parse_basis_set` did not recognise, since it only matches the letters
`S P D F G H I` (and `SP`). That mismatch used to be absorbed by `min(len(raw), n_basis)`,
which silently truncated the vector and left every coefficient after the gap
paired with the wrong basis function.

Both refusals surface as a dialog naming the cause. Prefer adding that kind
of guard over a best-effort render: a partially-correct orbital is
indistinguishable from a correct one by eye.

## Spherical components: the subtle part

Each spherical component is written as a weighted sum of Cartesian monomials.
For example `f(z^3)` should have the shape of the real solid harmonic

```
r^3 * Y_30  ~  z(5z^2 - 3r^2)  =  2z^3 - 3x^2 z - 3y^2 z
```

The trap is that `(2, -3, -3)` are the coefficients on the **raw monomials**,
while the engine evaluates **normalized** Cartesian functions
`N(l,m,n) * x^l y^m z^n`. Because `N(0,0,3) != N(2,0,1)`, feeding the raw
coefficients through produces a different polynomial:

```
0.894 z^3 - 3x^2 z - 3y^2 z        (wrong — not proportional to any Y_lm)
```

The nodal cone moves from 39.2° to 28.6°, and the lobe proportions are wrong.
It still renders as a recognisable f orbital.

`_build_sph_defs` handles both halves of the correction:

1. **Shape** — divide each raw coefficient by `N(l,m,n)`, recovering the
   intended polynomial in the normalized-Cartesian basis.
2. **Scale** — normalize the whole component so `<phi|phi> = 1`, using the
   exact angular overlap from `_angular_overlap`. This matches s/p/d, which
   are already unit-normalized, so components of different `l` mix correctly
   inside one MO.

The angular overlap is closed-form. For monomials `a` and `b` in the same
shell the radial part cancels, leaving

```
S(a,b) = 2^L * (A-1)!! (B-1)!! (C-1)!! * N(a) * N(b)
```

where `A = a_x + b_x` and so on, zero if any of `A`, `B`, `C` is odd. The
`2^L` is chosen so a single monomial has `S(a,a) = 1`.

Only the polynomials are hand-written; every constant is derived. This is
deliberate — the d table was hand-derived and correct, but the f and g tables
were hand-derived and wrong in two different ways. The one remaining
hand-typed constant, sqrt(3)/2 in d(x^2-y^2), is now computed: the 6-digit
0.866025 left that function at norm 0.9999991.

## Historical bugs

Both were fixed in the ORCA Result Analyzer's v3.12.0, before this engine
was copied here. They are recorded here because both were live for
a long time and neither was visually obvious.

- **f shells** used one hand-typed scalar per component, applied to
  components mixing different `N` topologies. Five of the seven were
  distorted; m = ±2 were correct by luck, being the only ones whose monomials
  share a topology.
- **g shells** did divide by `N`, but used hand-typed angular prefactors that
  disagreed *between* components — `g(+2)` came out with about twice the norm
  of `g(+1)`, so lobes of one component dominated others in a mixed MO.
- **`orca_2mkl` high-`l` sign conventions and writer omissions (0.4.0)**:
  `orca_2mkl` inverts `m = ±3` (for `l >= 3`) and `m = ±4` (for `l >= 4`,
  including `h` at `l = 5` and `i` at `l = 6`, while `m = ±5, ±6` are not
  inverted). Without extending `ORCA_INVERTED_COMPONENTS` to `l = 5, 6`,
  `C^T S C` deviates from the identity by `> 7` on `cc-pV6Z`. Note also an
  upstream writer limitation: PySCF's `pyscf.tools.molden` sets `IGNORE_H =
  True` by default and omits all `l >= 5` shells from `.molden` files, whereas
  `orca_2mkl` writes spherical `h` and `i` shells in full.

## Grid and cube output

`CalcWorker` builds a padded bounding box around the molecule, evaluates the
MO on it, and writes a Gaussian cube. Cube geometry is in **Bohr**; the
molecule is stored in Angstrom, so the engine converts on the way in
(`mo_analysis.get_engine`) and `vis.py` converts back on the way out. A
negative voxel count on the `NX` line means the grid is already in Angstrom —
`vis._build_grid` honours that flag rather than converting unconditionally.

Every conversion between Bohr and Angstrom uses 0.529177249, the value
`mo_engine.py` and `vis.py` use. The parser converts `[Atoms] AU` with it
(`parser.BOHR_TO_ANG`), so the engine's shell centres are the file's Bohr
coordinates exactly. Before 0.3.1 it used 0.529177210903, which scaled the
molecule by 7.2e-8 and limited C^T S C of the Ni(CO)4 def2-QZVP reference to
2.4e-6; with one constant it is 6.2e-10.

Cube values are written Z-fastest (C order); PyVista's `StructuredGrid`
expects points X-fastest (F order), which is why `_build_grid` reshapes and
re-flattens rather than passing the array straight through.

## Verifying a change

Anything touching the basis functions should be checked numerically, not
visually. The first three checks are in `tests/test_mo_engine.py`:

**1. Shape against an external reference.** A pure basis function must be
radial × `Y_lm`. This is convention-independent: a program's normalization
convention fixes an overall constant per component, it cannot make the
angular part something that is not a spherical harmonic. Compare against
`scipy.special.sph_harm_y` on random directions; cosine similarity must be
1.000000 for every component.

**2. Normalization.** Every component of every shell must integrate to 1
against itself. `TestSphericalShellNormalization` does this on a spherical
quadrature grid. Unequal norms within a shell mean the same MO coefficients
produce the wrong linear combination.

**3. Nodal angles.** These have closed forms and are the most sensitive to
the errors above:

| function | condition | angle from +z |
|---|---|---|
| f(z^3) | 5cos²θ = 3 | 39.23° |
| g(z^4) | cos²θ = (3 ± 2√(6/5))/7 | 30.56°, 70.12° |

A distorted component still has the right symmetry and sign pattern, so
these angles are usually the first thing to move.

`tests/test_port_molden.py` also requires every spherical d, f and g
component to have angular norm 1 to 1e-12.

**4. Orthonormality of real orbitals.** `tests/test_bugfix_molden_mo.py`
checks the whole chain from file to engine:

- `overlap_matrix` against brute-force grid quadrature of the engine's own
  functions (s to g on one centre, s to d on another; 5 decimals), with every
  Cartesian function unit-normalized;
- `C^T S C` against the identity, to 1e-5, for every sample file and spin;
  without the parser's `orca_2mkl` sign fix the QZVP sample deviates by more
  than 1;
- orbitals written in each Cartesian convention are recognised and restored
  to orthonormal to 1e-9, and as written are off by more than 0.05;
- the coefficients the dialog sends to the worker are the rescaled ones.

## Reference agreement (s through i)

`tests/test_mo_reference_molden.py` and `tests/test_mo_reference_molden_high_l.py`
check 12-decimal `orca_2mkl` and PySCF Molden files against analytic `C^T S C = I`
and reference cubes (80³ grids, fixed phase for `orca_plot`):

| Job | Writer & basis | AOs | `max \|C^T S C - I\|` | Tested cubes | rel. L2 vs cube | Cosine similarity |
|---|---|---|---|---|---|---|
| `orca_nico4` | `orca_2mkl` `def2-TZVP` / `def2-QZVP` (`f`, `g`) | 293 / 540 | `< 1e-8` | MOs 41, 42, 246, 247 / 468, 471 | `<= 2e-4` | `>= 1 - 1e-6` |
| `orca_h2o_631gd` / `pyscf_h2o_631gd` | `orca_2mkl` & PySCF `6-31G(d)` | 18 | `< 1e-8` | HOMO, LUMO, virtuals | `< 5e-5` | `> 0.9999999` |
| `orca_h2o_ccpv5z` | `orca_2mkl` `cc-pV5Z` (spherical `h`, `l=5`) | 201 | `< 1e-8` | MOs 4, 5, 99, 194 | `< 1.2e-4` | `> 0.99999999` |
| `orca_h2o_ccpv6z` | `orca_2mkl` `cc-pV6Z` (spherical `h` & `i`, `l=6`) | 322 | `< 1e-8` | MOs 4, 5, 100, 181 ($h$-max), 200, 289 ($i$-max) | `9.4e-5` (MO 289) | `0.9999999956` (MO 289) |
