"""Electrostatic potential of the printed orbitals, by analytic integrals.

V(r) = sum_A Z_A / |r - A| - integral of rho(r') / |r - r'|. The density is expanded
in Hermite Gaussians (McMurchie and Davidson, J. Comput. Phys. 1978, 26, 218), whose
potential is a derivative of the Boys function F_0.
"""

import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np

#: Products of primitives whose potential stays below this are left out (a.u.).
_THRESHOLD = 1e-11
#: Beyond this argument the Boys function equals its asymptotic form.
_LARGE_T = 40.0
_STEP = 0.1
_TAYLOR = 6
#: Hermite centres times points handled at once.
_BLOCK = 60_000


def _boys_table(order):
    """F_m on a grid of step _STEP, for m up to *order* + _TAYLOR."""
    t = np.arange(0.0, _LARGE_T + 2 * _STEP, _STEP)
    top = order + _TAYLOR
    term = np.full_like(t, 1.0 / (2 * top + 1))
    total = term.copy()
    k = top
    while term.max() > 1e-17 * total.min():
        k += 1
        term = term * 2.0 * t / (2 * k + 1)
        total += term
    decay = np.exp(-t)
    table = np.empty((top + 1, len(t)))
    table[top] = total * decay
    for m in range(top, 0, -1):
        table[m - 1] = (2.0 * t * table[m] + decay) / (2 * m - 1)
    return table


def boys(order, t, table):
    """F_0 ... F_order at *t* (any shape), stacked on the first axis."""
    result = np.empty((order + 1,) + t.shape)
    small = t < _LARGE_T
    near = np.where(small, t, 0.0)
    index = np.rint(near / _STEP).astype(np.intp)
    delta = index * _STEP - near
    value = np.zeros_like(near)
    for k in range(_TAYLOR, -1, -1):
        value = value * delta / (k + 1) + table[order + k][index]
    decay = np.exp(-near)
    result[order] = value
    for m in range(order, 0, -1):
        result[m - 1] = (2.0 * near * result[m] + decay) / (2 * m - 1)
    if not small.all():
        far = t[~small]
        value = 0.5 * np.sqrt(np.pi / far)
        for m in range(order + 1):
            result[m][~small] = value
            value = value * (2 * m + 1) / (2.0 * far)
    return result


def _hermite(la, lb, a, b, distance):
    """E[i, j, t]: expansion of x_A^i x_B^j exp(-a x_A^2 - b x_B^2) in one dimension.

    The exponential prefactor of the product is included.
    """
    p = a + b
    pa, pb = -b / p * distance, a / p * distance
    e = np.zeros((la + 1, lb + 1, la + lb + 2))
    e[0, 0, 0] = math.exp(-a * b / p * distance * distance)
    steps = np.arange(1, la + lb + 2)

    def raised(row, shift):
        new = shift * row
        new[1:] += row[:-1] / (2.0 * p)
        new[:-1] += steps * row[1:]
        return new

    for i in range(la + 1):
        if i:
            e[i, 0] = raised(e[i - 1, 0], pa)
        for j in range(1, lb + 1):
            e[i, j] = raised(e[i, j - 1], pb)
    return e


def shell_parts(shell):
    """(exponents, radial coefficients, monomials, weights[function, monomial]).

    The engine stores contraction, norm and angular weight multiplied together. Its
    norm depends on the exponent through the total angular momentum only, so the
    product separates.
    """
    functions = shell["basis_data"]
    first = functions[0][0]["coeffs"]
    pivot = int(np.argmax(np.abs(first)))
    monomials = sorted({(c["l"], c["m"], c["n"]) for f in functions for c in f})
    weights = np.zeros((len(functions), len(monomials)))
    for row, function in enumerate(functions):
        for c in function:
            weights[row, monomials.index((c["l"], c["m"], c["n"]))] += (
                c["coeffs"][pivot] / first[pivot]
            )
    return np.asarray(shell["exps"], dtype=float), first, monomials, weights


class ElectrostaticPotential:
    """The potential of nuclei and electrons at any set of points.

    *engine* is a BasisSetEngine, *matrix* (n_basis, K) in its canonical order,
    *weights* the K occupations; coordinates are in Bohr. *stop()* is asked while the
    density is expanded, and a true answer raises InterruptedError.
    """

    def __init__(self, engine, matrix, weights, charges, nuclei, stop=None):
        self.charges = np.asarray(charges, dtype=float)
        self.nuclei = np.asarray(nuclei, dtype=float).reshape(-1, 3)
        matrix = np.asarray(matrix, dtype=float)
        density = (matrix * np.asarray(weights, dtype=float)) @ matrix.T
        self._groups = self._expand(engine.shells, density, stop)
        top = max(self._groups, default=0)
        self._table = _boys_table(top)

    @staticmethod
    def _expand(shells, density, stop=None):
        """{L: (exponents, centres, coefficients[centre, tuv])} of the density."""
        parts = [shell_parts(s) for s in shells]
        centres = [np.asarray(s["center"], dtype=float) for s in shells]
        terms = {}
        for i, (exps_i, radial_i, mono_i, weight_i) in enumerate(parts):
            if stop is not None and stop():
                raise InterruptedError("stopped by the user")
            start_i = shells[i]["start_idx"]
            rows = slice(start_i, start_i + len(weight_i))
            la = sum(mono_i[0])
            for j in range(i + 1):
                exps_j, radial_j, mono_j, weight_j = parts[j]
                start_j = shells[j]["start_idx"]
                block = density[rows, start_j : start_j + len(weight_j)]
                block = weight_i.T @ block @ weight_j * (1.0 if i == j else 2.0)
                largest = np.abs(block).max()
                if largest == 0.0:
                    continue
                lb = sum(mono_j[0])
                separation = centres[i] - centres[j]
                squared = float(separation @ separation)
                ma = np.array(mono_i)[:, None, :]
                mb = np.array(mono_j)[None, :, :]
                for a, ca in zip(exps_i, radial_i):
                    for b, cb in zip(exps_j, radial_j):
                        p = a + b
                        size = abs(ca * cb) * largest * 2.0 * math.pi / p
                        if la + lb > 0:
                            size *= (1.0 + math.sqrt(squared) + 1.0 / math.sqrt(p)) ** (
                                la + lb
                            )
                        if size * math.exp(-a * b / p * squared) < _THRESHOLD:
                            continue
                        centre = (a * centres[i] + b * centres[j]) / p
                        ex, ey, ez = (
                            _hermite(la, lb, a, b, separation[k])[
                                ma[..., k], mb[..., k], : la + lb + 1
                            ]
                            for k in range(3)
                        )
                        cube = np.einsum(
                            "ab,abt,abu,abv->tuv",
                            block * ca * cb,
                            ex,
                            ey,
                            ez,
                            optimize=True,
                        )
                        key = (la + lb, round(p, 9), *np.round(centre, 9))
                        if key in terms:
                            terms[key][2] += cube
                        else:
                            terms[key] = [p, centre, cube]
        groups = {}
        for (order, *_rest), term in terms.items():
            groups.setdefault(order, []).append(term)
        return {
            order: (
                np.array([t[0] for t in found]),
                np.array([t[1] for t in found]),
                np.array([[t[2][tuv] for tuv in _indices(order)] for t in found]),
            )
            for order, found in groups.items()
        }

    @staticmethod
    def _step(order, count):
        """Hermite centres of one task for *count* points."""
        return max(1, _BLOCK // max(1, count) // (1 + order // 3))

    def _task_count(self, count):
        return sum(
            math.ceil(len(exps) / self._step(order, count))
            for order, (exps, _centres, _coeffs) in self._groups.items()
        )

    def _tasks(self, count):
        for order, (exps, centres, coeffs) in self._groups.items():
            step = self._step(order, count)
            for i in range(0, len(exps), step):
                part = slice(i, i + step)
                yield order, exps[part], centres[part], coeffs[part]

    def _electronic(self, points, order, exps, centres, coeffs):
        """Contribution of some Hermite Gaussians: 2 pi / p times d_tuv R_tuv."""
        delta = centres[:, None, :] - points[None, :, :]
        t = exps[:, None] * np.einsum("mnk,mnk->mn", delta, delta)
        f = boys(order, t, self._table)
        levels = [f[m] * ((-2.0 * exps) ** m)[:, None] for m in range(order + 1)]
        total = {(0, 0, 0): levels}
        x, y, z = delta[..., 0], delta[..., 1], delta[..., 2]
        result = np.einsum("m,mn->n", coeffs[:, 0] * 2.0 * math.pi / exps, levels[0])
        for column, (i, j, k) in enumerate(_indices(order)):
            if column == 0:
                continue
            if i:
                axis, n, low, lower = x, i, (i - 1, j, k), (i - 2, j, k)
            elif j:
                axis, n, low, lower = y, j, (i, j - 1, k), (i, j - 2, k)
            else:
                axis, n, low, lower = z, k, (i, j, k - 1), (i, j, k - 2)
            rows = []
            for m in range(order - (i + j + k) + 1):
                value = axis * total[low][m + 1]
                if n > 1:
                    value += (n - 1) * total[lower][m + 1]
                rows.append(value)
            total[(i, j, k)] = rows
            result += np.einsum(
                "m,mn->n", coeffs[:, column] * 2.0 * math.pi / exps, rows[0]
            )
        return result

    def evaluate(self, points, progress=None, workers=1):
        """V at *points* (N, 3) in Hartree per unit charge (a.u.).

        *progress(fraction)* may return False to stop; the result is then None.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros(0, dtype=float)
        potential = np.zeros(len(points), dtype=float)
        nonzero = self.charges != 0.0
        if nonzero.any():
            for start in range(0, len(points), 2000):
                part = points[start : start + 2000]
                distance = np.linalg.norm(
                    part[:, None, :] - self.nuclei[None, nonzero, :], axis=2
                )
                with np.errstate(divide="ignore"):
                    potential[start : start + 2000] = (
                        self.charges[nonzero] / distance
                    ).sum(axis=1)
        chunks = [slice(i, i + 2000) for i in range(0, len(points), 2000)]
        total = sum(self._task_count(len(points[chunk])) for chunk in chunks)
        # Made on demand: a large molecule on a fine grid has millions of them.
        jobs = (
            (chunk, task)
            for chunk in chunks
            for task in self._tasks(len(points[chunk]))
        )
        done = 0
        with ThreadPoolExecutor(max(1, workers)) as pool:
            while batch := list(islice(jobs, 8 * max(1, workers))):
                parts = pool.map(
                    lambda job: self._electronic(points[job[0]], *job[1]), batch
                )
                for (chunk, _task), part in zip(batch, parts):
                    potential[chunk] -= part
                done += len(batch)
                if progress is not None and progress(done / total) is False:
                    return None
        return potential


def _indices(order):
    """(t, u, v) with t + u + v <= order, lower sums first."""
    return [
        (t, n - t - v, v)
        for n in range(order + 1)
        for v in range(n + 1)
        for t in range(n - v + 1)
    ]
