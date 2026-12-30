"""Electron and spin density from the printed orbitals.

mo_engine.py is kept identical to the other analyzers' copy, so the density is
an engine of its own here: CalcWorker evaluates it as it would an orbital.
"""

import hashlib
import math

import numpy as np

from .esp import shell_parts


#: Below this share of Z^3 the density at a nucleus lacks the 1s electrons.
_CORE_SHARE = 0.05
#: Elements for which a charge of 1 or 2 is that of the whole nucleus.
_NO_CORE = ("H", "D", "T", "He")


class ClippedSurfaceError(ValueError):
    """The isosurface does not fit in the grid that the density was computed on."""


class IncompleteOrbitalsError(ValueError):
    """The output does not list the orbitals that the density needs."""


def _occupation(orbital):
    return orbital.get("occ", orbital.get("occupation", 0.0)) or 0.0


def occupied_orbitals(mo_coeffs, orbital_energies, spin_density=False):
    """(coefficient rows, weights) of the occupied orbitals.

    A weight is the occupation, negative for beta orbitals in a spin density. Natural
    orbitals of relaxed MP2 and CI densities may have one slightly below zero.
    Raises IncompleteOrbitalsError when electrons would be missing.
    """
    if spin_density and not any(
        orbital.get("spin") == "beta" for orbital in (mo_coeffs or {}).values()
    ):
        raise IncompleteOrbitalsError(
            "The spin density needs separate alpha and beta orbitals, and this "
            "output lists one set."
        )
    rows, weights = [], []
    found = 0.0
    for orbital in (mo_coeffs or {}).values():
        occ = _occupation(orbital)
        if abs(occ) < 1e-6:
            continue
        rows.append([c["coeff"] for c in orbital.get("coeffs") or []])
        found += occ
        beta = spin_density and orbital.get("spin") == "beta"
        weights.append(-occ if beta else occ)
    listed = sum(_occupation(o) for o in orbital_energies or [])
    if not rows or not all(rows) or (listed and abs(found - listed) > 0.01):
        raise IncompleteOrbitalsError(
            "The density needs the coefficients of every occupied orbital, "
            "and this output does not list them all."
        )
    return rows, weights


def _overlaps_1d(la, lb, pa, pb, p):
    """S[i][j] of x_A^i x_B^j along one axis, without the common factor."""
    table = [[None] * (lb + 1) for _ in range(la + 1)]
    table[0][0] = np.ones_like(p)
    for i in range(la + 1):
        for j in range(lb + 1):
            if i:
                value = pa * table[i - 1][j]
                if i > 1:
                    value = value + (i - 1) / (2.0 * p) * table[i - 2][j]
                if j:
                    value = value + j / (2.0 * p) * table[i - 1][j - 1]
                table[i][j] = value
            elif j:
                value = pb * table[0][j - 1]
                if j > 1:
                    value = value + (j - 1) / (2.0 * p) * table[0][j - 2]
                table[0][j] = value
    return table


def orbital_norms(engine, matrix):
    """<psi|psi> of each column of *matrix*, by analytic overlap integrals.

    Anything but 1 means that the coefficients do not belong to this basis, as those
    of semi-empirical methods, which refer to an orthogonalised one.
    """
    matrix = np.asarray(matrix, dtype=float)
    kinds = {}
    for shell in engine.shells:
        exps, radial, monomials, weights = shell_parts(shell)
        key = (tuple(monomials), len(exps), np.round(weights, 9).tobytes())
        kind = kinds.setdefault(key, (monomials, weights, [], [], [], []))
        for store, item in zip(
            kind[2:], (exps, radial, shell["center"], shell["start_idx"])
        ):
            store.append(item)
    kinds = [
        (mono, weights, np.array(e), np.array(c), np.array(r, dtype=float), np.array(s))
        for mono, weights, e, c, r, s in kinds.values()
    ]
    norms = np.zeros(matrix.shape[1])
    for mono_i, weight_i, all_exps, all_radial, all_centres, starts in kinds:
        la = sum(mono_i[0])
        for exps, radial, centre, start in zip(
            all_exps, all_radial, all_centres, starts
        ):
            product = np.zeros((len(weight_i), matrix.shape[1]))
            for mono_j, weight_j, exps_j, radial_j, centres_j, starts_j in kinds:
                lb = sum(mono_j[0])
                a, b = exps[None, :, None], exps_j[:, None, :]
                p = a + b
                apart = centre - centres_j
                factor = (
                    (math.pi / p) ** 1.5
                    * np.exp(-a * b / p * (apart**2).sum(axis=1)[:, None, None])
                    * radial[None, :, None]
                    * radial_j[:, None, :]
                )
                axes = [
                    _overlaps_1d(la, lb, -b / p * d, a / p * d, p)
                    for d in apart.T[:, :, None, None]
                ]
                block = np.array(
                    [
                        [
                            (
                                factor
                                * axes[0][m[0]][n[0]]
                                * axes[1][m[1]][n[1]]
                                * axes[2][m[2]][n[2]]
                            ).sum(axis=(1, 2))
                            for n in mono_j
                        ]
                        for m in mono_i
                    ]
                )
                block = np.einsum(
                    "im,mnk,jn->ikj", weight_i, block, weight_j, optimize=True
                )
                rows = starts_j[:, None] + np.arange(len(weight_j))
                product += block.reshape(len(weight_i), -1) @ matrix[rows.ravel()]
            norms += (matrix[start : start + len(weight_i)] * product).sum(axis=0)
    return norms


def fingerprint(engine, matrix, weights, atoms, coords):
    """Short digest of all that a density or potential depends on, for its files."""
    digest = hashlib.sha256(repr(list(atoms)).encode())
    arrays = [coords, matrix, weights]
    for shell in engine.shells:
        arrays += [shell["center"], shell["exps"]]
        arrays += [c["coeffs"] for f in shell["basis_data"] for c in f]
    for array in arrays:
        digest.update(np.ascontiguousarray(array, dtype=float).tobytes())
    return digest.hexdigest()[:16]


class DensityEngine:
    """Evaluates the weighted sum of squared orbitals through CalcWorker's interface.

    *matrix* is (n_basis, K) in the canonical order of *engine*.
    """

    def __init__(self, engine, matrix, weights):
        self.engine = engine
        self.matrix = np.asarray(matrix, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.n_basis = engine.n_basis

    def evaluate_mo_on_grid(self, _label, grid_coords, _mo_coeffs=None):
        """The density at *grid_coords* (N, 3) in Bohr, in electrons per cubic Bohr."""
        orbitals = self.engine.evaluate_mos_on_grid(grid_coords, self.matrix)
        return (orbitals**2) @ self.weights


class ValenceDensity:
    """The density as the surface code of the ESP Analyzer asks for it, in Bohr.

    *source* is (engine, matrix, weights), *charges* the nuclear charges, reduced where
    an ECP replaces the core. *stop()* returning True raises InterruptedError.
    """

    def __init__(self, source, symbols, charges, coords, stop=None):
        self._stop = stop
        self._density = DensityEngine(*source)
        self.symbols = list(symbols)
        self.charges = np.asarray(charges, dtype=float)
        self.coords = np.asarray(coords, dtype=float).reshape(-1, 3)

    def density(self, points):
        """Electron density at *points* (N, 3)."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        parts = []
        for start in range(0, len(points), 50000):
            if self._stop is not None and self._stop():
                raise InterruptedError("stopped by the user")
            part = points[start : start + 50000]
            parts.append(self._density.evaluate_mo_on_grid(None, part))
        return np.concatenate(parts) if parts else np.zeros(0)

    def gradient(self, points):
        """Density and its gradient, by central differences."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        step = 1e-3 * np.eye(3)
        slopes = [
            (self.density(points + s) - self.density(points - s)) / 2e-3 for s in step
        ]
        return self.density(points), np.stack(slopes, axis=1)

    def missing_cores(self):
        """Indices of the atoms whose core electrons an ECP replaces."""
        rho = self.density(self.coords)
        return [
            k
            for k, (symbol, charge, r) in enumerate(
                zip(self.symbols, self.charges, rho)
            )
            if (charge > 2 and r < _CORE_SHARE * charge**3)
            or (0 < charge <= 2 and symbol not in _NO_CORE)
        ]


def reaches_edge(rho, dims, isovalue):
    """Whether the region above *isovalue* touches a face of the grid."""
    above = rho.reshape(tuple(dims)[::-1]) >= isovalue
    return any(
        above.take(side, axis=axis).any() for axis in range(3) for side in (0, -1)
    )
