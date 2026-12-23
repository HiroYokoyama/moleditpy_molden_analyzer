"""MO coefficients checked against the MO engine's own basis functions (C^T S C).

Molden writers disagree on how their Cartesian d/f/g functions are normalized.
This module recognises which convention a file's coefficients use, from the
analytic overlap matrix of the functions a BasisSetEngine evaluates, so the
engine itself stays identical to its siblings in the other analyzers.
"""

import math

import numpy as np


def _odd_double_factorial(k):
    """(k-1)!! for even k — the 1-D Gaussian moment integral factor."""
    result = 1.0
    while k > 1:
        result *= k - 1
        k -= 2
    return result


def _primitive_terms(engine):
    """Every Cartesian Gaussian term of every basis function, as flat arrays."""
    rows, coefs, exps, centres, powers = [], [], [], [], []
    for sh in engine.shells:
        for b_i, comps in enumerate(sh.get("basis_data", [])):
            for comp in comps:
                for c, a in zip(comp["coeffs"], sh["exps"]):
                    rows.append(sh["start_idx"] + b_i)
                    coefs.append(c)
                    exps.append(a)
                    centres.append(sh["center"])
                    powers.append((comp["l"], comp["m"], comp["n"]))
    return (
        np.array(rows, dtype=int),
        np.array(coefs, dtype=float),
        np.array(exps, dtype=float),
        np.array(centres, dtype=float).reshape(-1, 3),
        np.array(powers, dtype=int).reshape(-1, 3),
    )


def _binomial_terms(dist, power, comb):
    """C(power, i) * dist**(power - i) for i = 0..max_l (zero where i > power)."""
    max_l = comb.shape[0] - 1
    pows = [np.ones_like(dist)]
    for _ in range(max_l):
        pows.append(pows[-1] * dist)
    terms = []
    for i in range(max_l + 1):
        exponent = np.maximum(power - i, 0)
        term = pows[0]
        for k in range(1, max_l + 1):
            term = np.where(exponent == k, pows[k], term)
        terms.append(comb[power, i] * term)
    return terms


def overlap_matrix(engine, chunk=64):  # pylint: disable=too-many-locals
    """Overlap matrix of the engine's basis functions, as it evaluates them.

    Analytic overlaps of the Cartesian Gaussian terms: what shows whether
    a file's coefficients refer to the functions the engine draws.
    """
    rows, coefs, exps, centres, powers = _primitive_terms(engine)
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    max_l = int(powers.max()) if powers.size else 0
    comb = np.array(
        [[math.comb(n, i) for i in range(max_l + 1)] for n in range(max_l + 1)],
        dtype=float,
    )
    dfact = np.array([_odd_double_factorial(k) for k in range(2 * max_l + 1)])
    overlap = np.zeros((engine.n_basis, engine.n_basis))
    for start in range(0, len(exps), chunk):
        blk = slice(start, start + chunk)
        a, b = exps[blk, None], exps[None, :]
        p = a + b
        d2 = np.sum((centres[blk, None, :] - centres[None, :, :]) ** 2, axis=2)
        olp = np.exp(-a * b / p * d2) * (np.pi / p) ** 1.5
        for ax in range(3):
            pc = (a * centres[blk, None, ax] + b * centres[None, :, ax]) / p
            pa = pc - centres[blk, None, ax]
            pb = pc - centres[None, :, ax]
            l1 = powers[blk, None, ax]
            l2 = powers[None, :, ax]
            # Binomial expansion about the product centre, one axis at a time.
            terms_a = _binomial_terms(pa, l1, comb)
            terms_b = _binomial_terms(pb, l2, comb)
            one_d = np.zeros_like(p)
            for k in range(0, 2 * max_l + 1, 2):
                pair = sum(
                    terms_a[i] * terms_b[k - i]
                    for i in range(max(0, k - max_l), min(k, max_l) + 1)
                )
                one_d += pair * (dfact[k] / (2.0 * p) ** (k // 2))
            olp *= one_d
        # Sum the terms of each basis function: columns, then rows.
        cols = np.add.reduceat(olp * coefs[None, :], starts, axis=1)
        np.add.at(overlap, rows[blk], cols * coefs[blk, None])
    return overlap


def orbital_norms(vectors, overlap):
    """<psi|psi> of each coefficient vector (rows) given the AO overlap matrix."""
    vectors = np.atleast_2d(np.asarray(vectors, dtype=float))
    return np.einsum("ki,ij,kj->k", vectors, overlap, vectors)


#: Canonical component order of a Cartesian f shell, as positions in Molden
#: order: Molden writes xxx yyy zzz xyy xxy xxz xzz yzz yyz xyz, the shared
#: engine evaluates xxx yyy zzz xxy xxz xyy yyz xzz yzz xyz. Every other
#: shell (s/p, spherical d-i, Cartesian d/g) is already in canonical order.
CARTESIAN_F_PERMUTATION = (0, 1, 2, 4, 5, 3, 8, 6, 7, 9)


def to_canonical_coefficients(engine, vector):
    """One MO coefficient vector in Molden order, reordered for the engine.

    Only Cartesian f slices move (see CARTESIAN_F_PERMUTATION); the input is
    not modified.
    """
    out = np.array(vector, dtype=float)
    for sh in engine.shells:
        if sh["type"] == 3 and sh.get("cartesian"):
            start = sh["start_idx"]
            out[start : start + 10] = out[start : start + 10][
                list(CARTESIAN_F_PERMUTATION)
            ]
    return out


#: MO-coefficient factors, per Cartesian component in the engine's canonical
#: order, for writers whose Cartesian d/f/g functions are not the
#: unit-normalized ones the engine evaluates. Multiplying a coefficient by
#: its factor re-expresses
#: it over the engine's functions. Each set was established by C^T S C = 1 on
#: real Molden files from that program; none of them identifies itself.
CARTESIAN_COEFFICIENT_CONVENTIONS = {
    # Every component of the shell scaled by sqrt((2l-1)!!).
    "Turbomole": {
        2: [np.sqrt(3.0)] * 6,
        3: [np.sqrt(15.0)] * 10,
        4: [np.sqrt(105.0)] * 15,
    },
    # Every component normalized like the all-different one (xy, xyz, xxyz...).
    "CFOUR": {
        2: [np.sqrt(3.0)] * 3 + [1.0] * 3,
        3: [np.sqrt(15.0)] * 3 + [np.sqrt(3.0)] * 6 + [1.0],
        4: [np.sqrt(105.0)] * 3 + [np.sqrt(15.0)] * 6 + [3.0] * 3 + [np.sqrt(3.0)] * 3,
    },
    # Every component normalized like x^l.
    "Psi4 <= 1.3.2": {
        2: [1.0] * 3 + [1.0 / np.sqrt(3.0)] * 3,
        3: [1.0] * 3 + [1.0 / np.sqrt(5.0)] * 6 + [1.0 / np.sqrt(15.0)],
        4: [1.0] * 3
        + [1.0 / np.sqrt(7.0)] * 6
        + [1.0 / np.sqrt(35.0 / 3.0)] * 3
        + [1.0 / np.sqrt(35.0)] * 3,
    },
}

#: Largest |<psi|psi> - 1| accepted as a normalized orbital.
NORM_TOLERANCE = 1e-3

#: The spherical m = +-3 and +-4 components of f to i shells with the sign that
#: the parser did not expect: orca_2mkl inverts them, every other writer does not.
REVERSED_SIGNS = "reversed f-i signs"

#: Result for a spherical basis too large to check while the user waits.
UNCHECKED = "unchecked"

#: Gaussian terms up to which a spherical basis is checked. The time grows with
#: the square: 2500 terms (some 1300 functions) take about 6 s.
MAX_CHECKED_TERMS = 2500


def _convention_factors(engine, convention):
    """Per-basis-function coefficient factors for one Cartesian convention."""
    factors = np.ones(engine.n_basis)
    for sh in engine.shells:
        if sh["type"] >= 2 and sh.get("cartesian"):
            comp = convention.get(sh["type"])
            if comp is not None:
                factors[sh["start_idx"] : sh["start_idx"] + len(comp)] = comp
    return factors


def _sign_factors(engine):
    """-1 on the spherical m = +-3, +-4 components of f to i shells, or None without any."""
    factors = np.ones(engine.n_basis)
    for sh in engine.shells:
        if sh["type"] >= 3 and not sh.get("cartesian"):
            # m = 0, +1, -1, +2, -2, then +3, -3 and, from g on, +4, -4.
            start = sh["start_idx"]
            factors[start + 5 : start + min(9, 2 * sh["type"] + 1)] = -1.0
    return factors if np.any(factors < 0) else None


def detect_coefficient_convention(engine, vectors, max_orbitals=60):
    """Which coefficient convention makes the file's orbitals normalized.

    *vectors* are in the engine's canonical component order (see
    to_canonical_coefficients). Returns (name, factors, deviation);
    *factors* multiply each MO coefficient vector before evaluation.
    "standard" (all ones) is kept whenever it normalizes the orbitals.
    "unknown" means no convention tried does, and the coefficients are used as
    written. UNCHECKED means that a spherical basis was too large to test.
    """
    ones = np.ones(engine.n_basis)
    has_cart = any(sh["type"] >= 2 and sh.get("cartesian") for sh in engine.shells)
    # An orbital listed without coefficients says nothing about the convention.
    vecs = [v for v in vectors if len(v) == engine.n_basis and np.any(v)]
    if not vecs:
        return "standard", ones, None
    # More orbitals than functions: PySCF leaves h shells out of the file but
    # keeps their orbitals, so such a file is checked whatever its size.
    if (
        not has_cart
        and len(vecs) <= engine.n_basis
        and len(_primitive_terms(engine)[0]) > MAX_CHECKED_TERMS
    ):
        return UNCHECKED, ones, None
    if len(vecs) > max_orbitals:
        picks = np.linspace(0, len(vecs) - 1, max_orbitals).round().astype(int)
        vecs = [vecs[i] for i in picks]
    vecs = np.array(vecs, dtype=float)

    overlap = overlap_matrix(engine)
    candidates = [("standard", ones)] + [
        (name, _convention_factors(engine, conv))
        for name, conv in CARTESIAN_COEFFICIENT_CONVENTIONS.items()
    ]
    signs = _sign_factors(engine)
    if signs is not None:
        candidates.append((REVERSED_SIGNS, signs))
    results = []
    for name, factors in candidates:
        norms = orbital_norms(vecs * factors, overlap)
        dev = float(np.max(np.abs(norms - 1.0)))
        if name == "standard" and dev <= NORM_TOLERANCE:
            return name, factors, dev
        results.append((dev, name, factors))
    dev, name, factors = min(results, key=lambda r: r[0])
    if dev <= NORM_TOLERANCE:
        return name, factors, dev
    return "unknown", ones, results[0][0]
