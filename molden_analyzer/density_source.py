"""What a Molden file gives for a density or potential: orbitals and nuclear charges."""

import numpy as np

from .density import DensityEngine, IncompleteOrbitalsError

#: As in the orbital window, which puts the basis functions on the nuclei with it.
BOHR_TO_ANG = 0.529177249
#: Share of the cube of Z below which the density at a nucleus lacks the 1s electrons.
#: All-electron densities reach 0.3 to 0.6 of it; without the core it is below 0.01.
_CORE_SHARE = 0.05
#: Molecular charges beyond this mean that electrons or cores are missing.
_MAX_CHARGE = 8


class UnknownChargesError(ValueError):
    """The effective nuclear charges cannot be told from the file."""


def occupied(data, spin_density=False):
    """(coefficient rows, weights) of the occupied orbitals in Molden order.

    A weight is the occupation, negative for beta orbitals in a spin density. Natural
    orbitals of correlated methods have fractional and slightly negative ones.
    """
    orbitals = list((data.get("mo_coeffs") or {}).values())
    if spin_density and not any(o["spin"] == "beta" for o in orbitals):
        raise IncompleteOrbitalsError(
            "The spin density needs separate alpha and beta orbitals, and this "
            "file lists one set."
        )
    rows, weights = [], []
    for orbital in orbitals:
        occ = orbital.get("occ") or 0.0
        if abs(occ) < 1e-8:
            continue
        row = [c["coeff"] for c in orbital.get("coeffs") or []]
        if not any(row):
            raise IncompleteOrbitalsError(
                "The density needs the coefficients of every occupied orbital, "
                "and this file does not list them all."
            )
        rows.append(row)
        beta = spin_density and orbital["spin"] == "beta"
        weights.append(-occ if beta else occ)
    if not rows:
        raise IncompleteOrbitalsError(
            "This file gives no occupations of its orbitals, which the density needs."
        )
    return rows, weights


def molecular_charge(data, engine, matrix, weights):
    """Nuclear charges minus electrons, once both are known to belong together.

    A core potential that the file does not mention would shift the whole potential:
    an atom is taken with its full charge only if its core electrons are there.
    """
    charges = np.asarray(data.get("nuclear_charges") or [], dtype=float)
    numbers = np.asarray(data.get("atomic_numbers") or [], dtype=float)
    if len(charges) != len(data["atoms"]) or len(numbers) != len(charges):
        raise UnknownChargesError("This file does not give the nuclear charges.")
    nuclei = np.asarray(data["coords"], dtype=float) / BOHR_TO_ANG
    density = DensityEngine(engine, matrix, weights).evaluate_mo_on_grid("", nuclei)
    full = (charges == numbers) & (numbers > 2)
    coreless = full & (density < _CORE_SHARE * numbers**3)
    if coreless.any():
        names = sorted({data["atoms"][k] for k in np.flatnonzero(coreless)})
        raise UnknownChargesError(
            f"The orbitals leave out the core electrons of {', '.join(names)}, as with "
            "an effective core potential or a semi-empirical method, and the file does "
            "not say how many. The potential would be wrong."
        )
    charge = charges.sum() - np.sum(weights)
    if abs(charge - round(charge)) > 0.02 or abs(charge) > _MAX_CHARGE:
        raise UnknownChargesError(
            f"The nuclear charges and the occupations in this file give a molecular "
            f"charge of {charge:+.2f}, so electrons are missing or counted twice."
        )
    return int(round(charge))
