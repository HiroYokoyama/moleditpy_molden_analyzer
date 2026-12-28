"""Shared AIMPAC (.wfn) and AIMAll (.wfx) wavefunction writer.

Canonical unified writer shared by the MoleditPy analyzers (ORCA / Gaussian /
GAMESS Result Analyzer). Kept byte-identical across repositories, just like
``mo_engine.py``.

Expands contracted spherical or Cartesian shells from ``BasisSetEngine`` into
unnormalized Cartesian primitives in AIMPAC TYPE order (s through g, types
1..35) and writes standard ``.wfn`` or ``.wfx`` files in atomic units (Bohr,
Hartree).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional, Sequence

import numpy as np

#: Exact Bohr-to-Angstrom constant used by ``mo_engine.py`` and ``fchk.py``.
BOHR_TO_ANGSTROM = 0.529177249
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM

#: AIMPAC / WFN / WFX Cartesian monomial powers (l, m, n) for TYPE 1..35 (s..g).
TYPE_POWERS: tuple[tuple[int, int, int], ...] = (
    # s (1)
    (0, 0, 0),
    # p (2-4)
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    # d (5-10)
    (2, 0, 0),
    (0, 2, 0),
    (0, 0, 2),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    # f (11-20)
    (3, 0, 0),
    (0, 3, 0),
    (0, 0, 3),
    (2, 1, 0),
    (2, 0, 1),
    (0, 2, 1),
    (1, 2, 0),
    (1, 0, 2),
    (0, 1, 2),
    (1, 1, 1),
    # g (21-35)
    (4, 0, 0),
    (0, 4, 0),
    (0, 0, 4),
    (3, 1, 0),
    (3, 0, 1),
    (1, 3, 0),
    (0, 3, 1),
    (1, 0, 3),
    (0, 1, 3),
    (2, 2, 0),
    (2, 0, 2),
    (0, 2, 2),
    (2, 1, 1),
    (1, 2, 1),
    (1, 1, 2),
)

_POWER_TO_TYPE: dict[tuple[int, int, int], int] = {
    power: idx + 1 for idx, power in enumerate(TYPE_POWERS)
}

_ELEMENTS: tuple[str, ...] = (
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
    "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
    "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo",
    "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)  # fmt: skip

_SYMBOL_TO_Z: dict[str, int] = {
    sym.upper(): z for z, sym in enumerate(_ELEMENTS) if sym
}


class WfnExportError(ValueError):
    """Raised when a wavefunction cannot be exported to WFN/WFX."""


def _symbol_to_atomic_number(symbol: str) -> int:
    clean = "".join(ch for ch in str(symbol).strip() if ch.isalpha()).upper()
    if clean in _SYMBOL_TO_Z:
        return _SYMBOL_TO_Z[clean]
    if clean in ("D", "T"):
        return 1
    if clean in ("BQ", "X", "GH"):
        return 0
    raise WfnExportError(f"Unknown element symbol: {symbol!r}")


def _fmt_d(value: float, width: int, decimals: int) -> str:
    """Format a float in Fortran D-exponent notation."""
    return f"{value:{width}.{decimals}E}".replace("E", "D")


def _extract_occupied_orbitals(
    engine: Any,
    mo_coeffs: dict[Any, dict[str, Any]],
    orbital_energies: Optional[Sequence[dict[str, Any]]],
    canonical_fn: Callable[[Any, Sequence[float]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], bool]:
    """Return (mo_matrix[n_basis, n_occ], occs, energies, spins, is_unrestricted).

    ``spins`` entries are ``"Alpha and Beta"``, ``"Alpha"``, or ``"Beta"``.
    """
    if not mo_coeffs:
        raise WfnExportError("No molecular orbital coefficients are available.")

    is_unrestricted = any(
        (orb.get("spin") or "").lower() == "beta" for orb in mo_coeffs.values()
    )

    alpha_orbs: list[dict[str, Any]] = []
    beta_orbs: list[dict[str, Any]] = []

    for key, orb in mo_coeffs.items():
        occ = float(orb.get("occ", orb.get("occupation", 0.0)) or 0.0)
        if abs(occ) < 1e-6:
            continue
        raw_coeffs = [c["coeff"] for c in (orb.get("coeffs") or [])]
        if not raw_coeffs:
            raise WfnExportError(
                "One or more occupied orbitals are missing MO coefficients."
            )
        energy = float(orb.get("energy", 0.0) or 0.0)
        spin = (orb.get("spin") or "alpha").lower()
        idx = orb.get("id", orb.get("index", key[0] if isinstance(key, tuple) else key))
        entry = {
            "index": str(idx),
            "occ": occ,
            "energy": energy,
            "spin": spin,
            "vec": np.asarray(canonical_fn(engine, raw_coeffs), dtype=float),
        }
        if spin == "beta":
            beta_orbs.append(entry)
        else:
            alpha_orbs.append(entry)

    alpha_orbs.sort(key=lambda o: (o["energy"], o["index"]))
    beta_orbs.sort(key=lambda o: (o["energy"], o["index"]))
    ordered = alpha_orbs + beta_orbs

    if not ordered:
        raise WfnExportError("No occupied molecular orbitals found.")

    listed = sum(
        float(o.get("occ", o.get("occupation", 0.0)) or 0.0)
        for o in (orbital_energies or [])
    )
    found = sum(o["occ"] for o in ordered)
    if listed > 0 and abs(found - listed) > 0.01:
        raise WfnExportError(
            "WFN/WFX export requires coefficients for every occupied orbital, "
            "and this output does not list them all."
        )

    mo_matrix = np.column_stack([o["vec"] for o in ordered])
    occs = np.array([o["occ"] for o in ordered], dtype=float)
    energies = np.array([o["energy"] for o in ordered], dtype=float)
    spins: list[str] = []
    for o in ordered:
        if is_unrestricted:
            spins.append("Beta" if o["spin"] == "beta" else "Alpha")
        elif o["occ"] > 1.0 + 1e-6:
            spins.append("Alpha and Beta")
        else:
            spins.append("Alpha")

    return mo_matrix, occs, energies, spins, is_unrestricted


def _expand_primitives(
    engine: Any,
    atoms_bohr: np.ndarray,
    mo_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand contracted shells into unnormalized Cartesian primitives.

    Returns ``(centers_1based, types_1based, exponents, prim_coeffs[n_mo, n_prim])``.
    """
    centers: list[int] = []
    types: list[int] = []
    exponents: list[float] = []
    coeff_cols: list[np.ndarray] = []

    n_mo = mo_matrix.shape[1]
    expected_n_basis = sum(len(s["basis_data"]) for s in engine.shells)
    if mo_matrix.shape[0] != expected_n_basis:
        raise WfnExportError(
            f"MO coefficient count ({mo_matrix.shape[0]}) does not match "
            f"basis function count ({expected_n_basis})."
        )

    for shell in engine.shells:
        shell_type = int(shell["type"])
        if shell_type > 4:
            raise WfnExportError(
                "Basis sets with h or higher functions (L >= 5) are not supported "
                "in WFN/WFX format."
            )

        center_bohr = np.asarray(shell["center"], dtype=float)
        dists = np.linalg.norm(atoms_bohr - center_bohr[None, :], axis=1)
        atom_idx = int(np.argmin(dists))
        if dists[atom_idx] > 1e-2:
            raise WfnExportError(
                "Off-center basis functions (ghost/floating centers) are not "
                "supported in WFN/WFX export."
            )
        center_1based = atom_idx + 1

        exps = np.asarray(shell["exps"], dtype=float)
        n_prim = len(exps)
        functions = shell["basis_data"]
        start = int(shell["start_idx"])
        shell_mo = mo_matrix[start : start + len(functions), :]  # (n_func, n_mo)

        # Collect unique Cartesian monomials in AIMPAC TYPE order for this shell.
        monomial_map: dict[tuple[int, int, int], np.ndarray] = {}
        for func_idx, func in enumerate(functions):
            for term in func:
                power = (int(term["l"]), int(term["m"]), int(term["n"]))
                if power not in _POWER_TO_TYPE:
                    raise WfnExportError(
                        f"Unsupported Cartesian monomial power {power} for WFN/WFX."
                    )
                if power not in monomial_map:
                    monomial_map[power] = np.zeros(
                        (len(functions), n_prim), dtype=float
                    )
                monomial_map[power][func_idx, :] += np.asarray(
                    term["coeffs"], dtype=float
                )

        for power in sorted(monomial_map, key=lambda p: _POWER_TO_TYPE[p]):
            t_num = _POWER_TO_TYPE[power]
            # (n_mo, n_prim) = shell_mo.T @ weight_matrix
            contrib = shell_mo.T @ monomial_map[power]  # (n_mo, n_prim)
            for p_idx in range(n_prim):
                centers.append(center_1based)
                types.append(t_num)
                exponents.append(float(exps[p_idx]))
                coeff_cols.append(contrib[:, p_idx])

    if not centers:
        raise WfnExportError("No basis primitives found in the calculation.")

    prim_coeffs = np.column_stack(coeff_cols)  # (n_mo, n_total_prim)
    assert prim_coeffs.shape == (n_mo, len(centers))
    return (
        np.asarray(centers, dtype=int),
        np.asarray(types, dtype=int),
        np.asarray(exponents, dtype=float),
        prim_coeffs,
    )


def build_wavefunction_data(
    engine: Any,
    atoms_coords: Sequence[Sequence[float]],
    atoms_symbols: Sequence[str],
    mo_coeffs: dict[Any, dict[str, Any]],
    orbital_energies: Optional[Sequence[dict[str, Any]]] = None,
    canonical_fn: Optional[Callable[[Any, Sequence[float]], np.ndarray]] = None,
    *,
    coords_in_bohr: bool = False,
    title: str = "Generated by MoleditPy",
    total_energy: float = 0.0,
    virial_ratio: float = 2.0,
    nuclear_charges: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Assemble primitive-expanded wavefunction arrays ready for WFN/WFX writing."""
    if canonical_fn is None:

        def canonical_fn(_eng: Any, raw: Sequence[float]) -> np.ndarray:
            return np.asarray(raw, dtype=float)

    coords = np.asarray(atoms_coords, dtype=float).reshape(-1, 3)
    atoms_bohr = coords if coords_in_bohr else coords * ANGSTROM_TO_BOHR
    symbols = [str(s).strip() for s in atoms_symbols]
    if len(symbols) != len(atoms_bohr):
        raise WfnExportError("Atom symbols and coordinates have different lengths.")

    atomic_numbers = np.array(
        [_symbol_to_atomic_number(s) for s in symbols], dtype=int
    )
    if nuclear_charges is not None:
        charges = np.asarray(nuclear_charges, dtype=float)
    else:
        charges = atomic_numbers.astype(float)

    mo_matrix, occs, energies, spins, is_unrestricted = _extract_occupied_orbitals(
        engine, mo_coeffs, orbital_energies, canonical_fn
    )
    centers, types, exponents, prim_coeffs = _expand_primitives(
        engine, atoms_bohr, mo_matrix
    )

    n_electrons = float(occs.sum())
    if is_unrestricted:
        n_alpha = float(sum(o for o, s in zip(occs, spins) if s == "Alpha"))
        n_beta = float(sum(o for o, s in zip(occs, spins) if s == "Beta"))
    else:
        n_alpha = float(
            sum(o / 2.0 if s == "Alpha and Beta" else o for o, s in zip(occs, spins))
        )
        n_beta = n_electrons - n_alpha

    multiplicity = int(round(abs(n_alpha - n_beta))) + 1
    net_charge = int(round(float(charges.sum()) - n_electrons))
    n_core = max(0, int(round(float(atomic_numbers.sum()) - float(charges.sum()))))

    return {
        "title": (title or "Generated by MoleditPy").strip(),
        "symbols": symbols,
        "atomic_numbers": atomic_numbers,
        "charges": charges,
        "coords_bohr": atoms_bohr,
        "centers": centers,
        "types": types,
        "exponents": exponents,
        "prim_coeffs": prim_coeffs,
        "occupations": occs,
        "energies": energies,
        "spins": spins,
        "n_electrons": int(round(n_electrons)),
        "n_alpha": int(round(n_alpha)),
        "n_beta": int(round(n_beta)),
        "n_core": n_core,
        "multiplicity": multiplicity,
        "net_charge": net_charge,
        "total_energy": float(total_energy or 0.0),
        "virial_ratio": float(virial_ratio if virial_ratio is not None else 2.0),
    }


def format_wfn(wf: dict[str, Any]) -> str:
    """Format wavefunction data dictionary as an AIMPAC ``.wfn`` string."""
    n_nuclei = len(wf["symbols"])
    n_prim = len(wf["exponents"])
    n_mo = len(wf["occupations"])

    if n_nuclei > 999:
        raise WfnExportError(
            "The .wfn format supports at most 999 nuclei; please export as .wfx."
        )

    lines: list[str] = []
    lines.append(f" {wf['title'][:72]}")
    lines.append(
        f"GAUSSIAN{n_mo:15d} MOL ORBITALS{n_prim:7d} PRIMITIVES{n_nuclei:9d} NUCLEI"
    )

    for idx, (sym, coord, charge) in enumerate(
        zip(wf["symbols"], wf["coords_bohr"], wf["charges"]), start=1
    ):
        x, y, z = coord
        lines.append(
            f"  {sym:<2s}{idx:5d}    (CENTRE{idx:3d})"
            f" {x:11.8f} {y:11.8f} {z:11.8f}  CHARGE ={charge:5.1f}"
        )

    for start in range(0, n_prim, 20):
        chunk = wf["centers"][start : start + 20]
        lines.append("CENTRE ASSIGNMENTS  " + "".join(f"{int(c):3d}" for c in chunk))

    for start in range(0, n_prim, 20):
        chunk = wf["types"][start : start + 20]
        lines.append("TYPE ASSIGNMENTS    " + "".join(f"{int(t):3d}" for t in chunk))

    for start in range(0, n_prim, 5):
        chunk = wf["exponents"][start : start + 5]
        lines.append(
            "EXPONENTS " + "".join(_fmt_d(float(e), 14, 7) for e in chunk)
        )

    for mo_idx in range(n_mo):
        occ = float(wf["occupations"][mo_idx])
        energy = float(wf["energies"][mo_idx])
        lines.append(
            f"MO{mo_idx + 1:5d}     MO 0.0        "
            f"OCC NO ={occ:11.7f}  ORB. ENERGY = {energy:11.6f}"
        )
        coeffs = wf["prim_coeffs"][mo_idx]
        for start in range(0, n_prim, 5):
            chunk = coeffs[start : start + 5]
            lines.append("".join(_fmt_d(float(c), 16, 8) for c in chunk))

    lines.append("END DATA")
    lines.append(
        f" TOTAL ENERGY ={wf['total_energy']:20.12f}"
        f" THE VIRIAL(-V/T)={wf['virial_ratio']:11.8f}"
    )
    return "\n".join(lines) + "\n"


def format_wfx(wf: dict[str, Any]) -> str:
    """Format wavefunction data dictionary as an AIMAll ``.wfx`` string."""
    n_nuclei = len(wf["symbols"])
    n_prim = len(wf["exponents"])
    n_mo = len(wf["occupations"])

    lines: list[str] = [
        "<Title>",
        f" {wf['title']}",
        "</Title>",
        "<Keywords>",
        " GTO",
        "</Keywords>",
        "<Number of Nuclei>",
        f" {n_nuclei}",
        "</Number of Nuclei>",
        "<Number of Occupied Molecular Orbitals>",
        f" {n_mo}",
        "</Number of Occupied Molecular Orbitals>",
        "<Number of Perturbations>",
        " 0",
        "</Number of Perturbations>",
        "<Net Charge>",
        f" {wf['net_charge']}",
        "</Net Charge>",
        "<Number of Electrons>",
        f" {wf['n_electrons']}",
        "</Number of Electrons>",
        "<Number of Alpha Electrons>",
        f" {wf['n_alpha']}",
        "</Number of Alpha Electrons>",
        "<Number of Beta Electrons>",
        f" {wf['n_beta']}",
        "</Number of Beta Electrons>",
        "<Electronic Spin Multiplicity>",
        f" {wf['multiplicity']}",
        "</Electronic Spin Multiplicity>",
        "<Number of Core Electrons>",
        f" {wf.get('n_core', 0)}",
        "</Number of Core Electrons>",
        "<Nuclear Names>",
    ]
    for idx, sym in enumerate(wf["symbols"], start=1):
        lines.append(f" {sym}{idx}")
    lines.append("</Nuclear Names>")

    lines.append("<Atomic Numbers>")
    for z in wf["atomic_numbers"]:
        lines.append(f" {int(z)}")
    lines.append("</Atomic Numbers>")

    lines.append("<Nuclear Charges>")
    for charge in wf["charges"]:
        lines.append(f"{float(charge):20.12e}")
    lines.append("</Nuclear Charges>")

    lines.append("<Nuclear Cartesian Coordinates>")
    for x, y, z in wf["coords_bohr"]:
        lines.append(f"{float(x):20.12e}{float(y):20.12e}{float(z):20.12e}")
    lines.append("</Nuclear Cartesian Coordinates>")

    lines.extend(
        [
            "<Number of Primitives>",
            f" {n_prim}",
            "</Number of Primitives>",
            "<Primitive Centers>",
        ]
    )
    for start in range(0, n_prim, 5):
        chunk = wf["centers"][start : start + 5]
        lines.append("".join(f"{int(c):20d}" for c in chunk))
    lines.append("</Primitive Centers>")

    lines.append("<Primitive Types>")
    for start in range(0, n_prim, 5):
        chunk = wf["types"][start : start + 5]
        lines.append("".join(f"{int(t):20d}" for t in chunk))
    lines.append("</Primitive Types>")

    lines.append("<Primitive Exponents>")
    for start in range(0, n_prim, 5):
        chunk = wf["exponents"][start : start + 5]
        lines.append("".join(f"{float(e):20.12e}" for e in chunk))
    lines.append("</Primitive Exponents>")

    lines.append("<Molecular Orbital Occupation Numbers>")
    for occ in wf["occupations"]:
        lines.append(f"{float(occ):20.12e}")
    lines.append("</Molecular Orbital Occupation Numbers>")

    lines.append("<Molecular Orbital Energies>")
    for energy in wf["energies"]:
        lines.append(f"{float(energy):20.12e}")
    lines.append("</Molecular Orbital Energies>")

    lines.append("<Molecular Orbital Spin Types>")
    for spin in wf["spins"]:
        lines.append(f" {spin}")
    lines.append("</Molecular Orbital Spin Types>")

    lines.append("<Molecular Orbital Primitive Coefficients>")
    for mo_idx in range(n_mo):
        lines.append("<MO Number>")
        lines.append(f" {mo_idx + 1}")
        lines.append("</MO Number>")
        coeffs = wf["prim_coeffs"][mo_idx]
        for start in range(0, n_prim, 4):
            chunk = coeffs[start : start + 4]
            lines.append("".join(f"{float(c):20.12e}" for c in chunk))
    lines.append("</Molecular Orbital Primitive Coefficients>")

    lines.extend(
        [
            "<Energy = T + Vne + Vee + Vnn>",
            f"{wf['total_energy']:20.12e}",
            "</Energy = T + Vne + Vee + Vnn>",
            "<Virial Ratio (-V/T)>",
            f"{wf['virial_ratio']:20.12e}",
            "</Virial Ratio (-V/T)>",
        ]
    )
    return "\n".join(lines) + "\n"


def build_engine_from_shells(
    shells: Sequence[dict[str, Any]],
    engine_cls: Any,
    bohr_to_angstrom: float = BOHR_TO_ANGSTROM,
) -> Any:
    """Build a ``BasisSetEngine`` from parser ``basis_set_shells`` (Angstrom)."""
    clean_shells = []
    for s in shells:
        center_ang = np.asarray(
            s.get("origin", s.get("center", [0.0, 0.0, 0.0])), dtype=float
        )
        clean_shells.append(
            {
                "type": s.get("l", s.get("type", 0)),
                "center": center_ang / bohr_to_angstrom,
                "exps": np.asarray(s["exps"], dtype=float),
                "coeffs": np.asarray(s["coeffs"], dtype=float),
                "cartesian": bool(s.get("cartesian", False)),
            }
        )
    return engine_cls(clean_shells)


def write_wavefunction(filepath: str, wf: dict[str, Any]) -> None:
    """Write ``wf`` to ``filepath`` as ``.wfn`` or ``.wfx`` based on extension."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".wfx":
        text = format_wfx(wf)
    elif ext == ".wfn":
        text = format_wfn(wf)
    else:
        raise WfnExportError(
            f"Unsupported wavefunction extension {ext!r} (expected .wfn or .wfx)."
        )
    with open(filepath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
