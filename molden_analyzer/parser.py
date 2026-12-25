"""MoldenParser: reads a Molden-format file into the data dict the dialogs use.

Sections read: [Atoms], [GTO], [5D]/[5D7F]/[5D10F]/[7F]/[9G], [MO], [FREQ],
[FR-COORD], [FR-NORM-COORD], [INT], [GEOCONV] and [GEOMETRIES] (XYZ).
Anything else is kept by name in ``data["sections"]`` and otherwise ignored.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
import re

__all__ = [
    "ParseCancelled",
    "MoldenParser",
    "MoldenFormatError",
    "IMAGINARY_FREQ_THRESHOLD",
    "classify_imaginary",
    "format_imaginary",
    "BOHR_TO_ANG",
    "looks_like_molden",
]

# The MO engine and dialog convert back with this value, so Bohr input
# round-trips exactly.
BOHR_TO_ANG = 0.529177249
HARTREE_TO_EV = 27.211386245988

#: Imaginary vibrations smaller than this (cm^-1) are counted but marked "soft":
#: often numerical noise (methyl rotors, grid, loose convergence), but not always.
IMAGINARY_FREQ_THRESHOLD = 10.0


def classify_imaginary(freqs):
    """Every negative frequency, and the soft ones above -IMAGINARY_FREQ_THRESHOLD."""
    imaginary = [f for f in freqs if f < 0]
    soft = [f for f in imaginary if f > -IMAGINARY_FREQ_THRESHOLD]
    return imaginary, soft


def format_imaginary(imaginary, soft):
    """'-521.4, -4.7 cm-1; 1 below 10 cm-1 (may be numerical noise; check the mode)', or '' when there are none."""
    if not imaginary:
        return ""
    text = ", ".join(f"{f:.1f}" for f in imaginary) + " cm-1"
    if soft:
        text += (
            f"; {len(soft)} below {IMAGINARY_FREQ_THRESHOLD:.0f} cm-1"
            " (may be numerical noise; check the mode)"
        )
    return text

_ELEMENTS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te "
    "I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No "
    "Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
_SYMBOL_TO_Z = {s.upper(): z for z, s in enumerate(_ELEMENTS)}

_SHELL_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}
_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
_FLOAT_FIX = str.maketrans({"D": "E", "d": "E"})

# Component labels in Molden order. Spherical: m = 0, +1, -1, +2, -2, ...
_CART_LABELS = {
    0: ["s"],
    1: ["px", "py", "pz"],
    2: ["dxx", "dyy", "dzz", "dxy", "dxz", "dyz"],
    3: [
        "fxxx", "fyyy", "fzzz", "fxyy", "fxxy",
        "fxxz", "fxzz", "fyzz", "fyyz", "fxyz",
    ],
    4: [
        "gxxxx", "gyyyy", "gzzzz", "gxxxy", "gxxxz",
        "gxyyy", "gyyyz", "gxzzz", "gyzzz", "gxxyy",
        "gxxzz", "gyyzz", "gxxyz", "gxyyz", "gxyzz",
    ],
}  # fmt: skip


class ParseCancelled(Exception):
    """Raised by a progress callback to abort ``parse_all`` between steps."""


class MoldenFormatError(ValueError):
    """The text is not a Molden file this parser can read."""


def _to_float(token: str) -> float:
    """Float that also accepts Fortran ``D`` exponents."""
    return float(token.translate(_FLOAT_FIX))


def looks_like_molden(text: str) -> bool:
    """Whether *text* (or its first few KB) is plausibly a Molden file."""
    head = text[:4096].lower()
    return "[molden format]" in head or (
        "[atoms]" in head and ("[gto]" in head or "[mo]" in head)
    ) or "[fr-coord]" in head or "[geometries]" in head


def _spherical_labels(l_val: int) -> list[str]:
    letter = "spdfghi"[l_val]
    labels = [f"{letter}0"]
    for m in range(1, l_val + 1):
        labels += [f"{letter}+{m}", f"{letter}-{m}"]
    return labels


def _element_symbol(label: str, z: int | None) -> str:
    """Element symbol from the atomic number, falling back to the label."""
    if z is not None and 0 < z < len(_ELEMENTS):
        return _ELEMENTS[z]
    letters = re.match(r"[A-Za-z]+", label or "")
    if not letters:
        return "X"
    sym = letters.group(0)
    for cand in (sym[:2], sym[:1]):
        if cand.upper() in _SYMBOL_TO_Z:
            return cand[0].upper() + cand[1:].lower()
    return "X"


# Core electrons replaced by the usual ECPs (Stuttgart/Cologne, def2, LANL, CRENB).
_ECP_CORE_SIZES = frozenset({2, 10, 18, 28, 36, 46, 54, 60, 68, 78, 92})


def _ecp_corrected_z(label: str, z: int) -> int:
    """Atomic number for an [Atoms] row, trusting the element label over an ECP-reduced Z."""
    # PySCF writes the effective charge: Au with a 60-electron ECP reads 19.
    # A label such as "CA" for an alpha carbon (Z=6) is not an ECP: 14 is no core size.
    letters = re.match(r"[A-Za-z]+", label or "")
    label_z = _SYMBOL_TO_Z.get(letters.group(0).upper()) if letters else None
    if label_z is not None and 0 < z < label_z and label_z - z in _ECP_CORE_SIZES:
        return label_z
    return z


def _primitive_overlap(a: float, b: float, l_val: int) -> float:
    """Overlap of two unit-normalized, same-centre primitives of angular momentum l."""
    return (2.0 * math.sqrt(a * b) / (a + b)) ** (l_val + 1.5)


def _contraction_norm(exps, coeffs, l_val) -> float:
    """Self-overlap of a contraction over unit-normalized primitives."""
    total = 0.0
    for a, ca in zip(exps, coeffs):
        for b, cb in zip(exps, coeffs):
            total += ca * cb * _primitive_overlap(a, b, l_val)
    return total


def _radial_prefactor(a: float, l_val: int) -> float:
    """(2a/pi)^(3/4) (4a)^(l/2): the primitive norm some writers fold into coefficients."""
    return (2.0 * a / math.pi) ** 0.75 * (4.0 * a) ** (l_val / 2.0)


class MoldenParser:
    """Parser for Molden-format files (``.molden``, ``.molden.input``, ``.mold``)."""

    def __init__(self):
        self.filename = ""
        self.raw_content = ""
        self.source_id = ""
        self.lines = []
        self.sections = {}
        self._reset_data()

    def _reset_data(self):
        """Discard every result derived from the previous input."""
        self.sections = {}
        self.data = {
            "program": None,
            "title": "",
            "atoms": [],
            "coords": [],
            "atomic_numbers": [],
            # Without the electrons of a core potential, where the file says so.
            "nuclear_charges": [],
            # A Molden file records neither the charge nor the multiplicity,
            # and neither is estimated from the occupations: both stay None
            # (not recorded) so nothing downstream treats a guess as data.
            "charge": None,
            "mult": None,
            "basis_set_shells": [],
            "pure": {"d": False, "f": False, "g": False},
            "n_basis": 0,
            "mo_coeffs": {},
            "orbital_energies": [],
            "mos": [],
            "is_unrestricted": False,
            "frequencies": [],
            # Geometry the normal modes belong to: [FR-COORD] when present.
            "freq_coords": [],
            "scan_steps": [],
            "converged": False,
            "scf_energy": None,
            "coefficient_convention": None,
            "sections": [],
            "warnings": [],
            "termination_status": "Molden file",
            "version": None,
        }

    #: (method name, label) in execution order. Atoms first: the basis set
    #: and the vibrations are placed on them.
    PARSE_STEPS = (
        ("parse_header", "Reading header"),
        ("parse_atoms", "Reading atoms"),
        ("parse_basis_set", "Reading basis set"),
        ("parse_mo_coeffs", "Reading molecular orbitals"),
        ("parse_frequencies", "Reading vibrational modes"),
        ("parse_trajectory", "Reading geometry steps"),
    )

    def load_from_memory(self, content, filename="", progress=None):
        """Store the Molden text and run parse_all on it."""
        self._reset_data()
        self.filename = filename
        self.raw_content = content
        self.source_id = hashlib.sha256(
            content.encode("utf-8", "surrogatepass")
        ).hexdigest()[:16]
        self.lines = content.splitlines()
        self._split_sections()
        self.parse_all(progress=progress)

    def parse_all(self, progress=None):
        """Run every parse step.

        *progress* is called as ``progress(done, total, label)`` before each
        step and once when finished; it may raise ``ParseCancelled`` to abort.
        """
        total = len(self.PARSE_STEPS)
        for done, (method, label) in enumerate(self.PARSE_STEPS):
            if progress is not None:
                progress(done, total, label)
            getattr(self, method)()
        if progress is not None:
            progress(total, total, "Finished")

    # ------------------------------------------------------------------
    # Section splitting
    # ------------------------------------------------------------------

    def _split_sections(self):
        """Index every ``[Name] args`` section: name -> (args, body lines)."""
        current = None
        for line in self.lines:
            m = _SECTION_RE.match(line)
            if m:
                name = m.group(1).strip().upper()
                current = name
                # A repeated section (concatenated files) replaces the earlier one.
                self.sections[name] = (m.group(2).strip(), [])
                continue
            if current is not None:
                self.sections[current][1].append(line)
        self.data["sections"] = list(self.sections)
        for flag, shells in (
            ("5D", "df"),
            ("5D7F", "df"),
            ("5D10F", "d"),
            ("7F", "f"),
            ("9G", "g"),
        ):
            if flag in self.sections:
                for letter in shells:
                    self.data["pure"][letter] = True

    def _body(self, name):
        return self.sections.get(name, ("", []))[1]

    def _args(self, name):
        return self.sections.get(name, ("", []))[0]

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    def parse_header(self):
        """Title and, where it says so, the program that wrote the file."""
        title = " ".join(t.strip() for t in self._body("TITLE") if t.strip())
        self.data["title"] = title
        # Some writers put their banner on the line after [Molden Format]
        # instead of in [Title] (PySCF writes "made by pyscf ..." there and
        # has no [Title] at all), so the program search covers both.
        banner = " ".join(t.strip() for t in self._body("MOLDEN FORMAT") if t.strip())
        low = f"{title} {banner}".lower()
        for key, name in (
            # Not a bare "orca": it turns f to i signs, and a title is free text.
            ("orca_2mkl", "ORCA"),
            ("psi4", "Psi4"),
            ("pyscf", "PySCF"),
            ("molpro", "Molpro"),
            ("turbomole", "Turbomole"),
            ("xtb", "xtb"),
            ("multiwfn", "Multiwfn"),
            ("cfour", "CFOUR"),
            ("dalton", "Dalton"),
            ("gamess", "GAMESS"),
            ("nwchem", "NWChem"),
            ("q-chem", "Q-Chem"),
            ("molcas", "Molcas"),
        ):
            if key in low:
                self.data["program"] = name
                break

    def parse_atoms(self):
        """[Atoms] (Angs or AU), falling back to [FR-COORD] for vibration-only files."""
        atoms, coords, zs, charges = [], [], [], []
        if "ATOMS" in self.sections:
            # The spec writes the unit in parentheses, "[Atoms] (AU)" or
            # "[Atoms] (Angs)" (PySCF and Psi4 do exactly that); writers
            # also use the bare forms. Strip everything non-alphabetic
            # before comparing, or "(AU)" never matches and Bohr
            # coordinates are silently read as Angstrom (1.89x too large).
            unit = re.sub(r"[^a-z]", "", self._args("ATOMS").lower())
            scale = BOHR_TO_ANG if unit in ("au", "bohr", "bohrs") else 1.0
            for line in self._body("ATOMS"):
                parts = line.split()
                if len(parts) < 6:
                    continue
                try:
                    z = int(parts[2])
                    xyz = [_to_float(p) * scale for p in parts[3:6]]
                except ValueError:
                    logging.warning("Molden: unreadable [Atoms] row %r", line)
                    continue
                charges.append(float(z))  # the effective one from PySCF
                z = _ecp_corrected_z(parts[0], z)
                # Z = 0 is a ghost atom, whatever its label (Psi4 writes "HE 1 0").
                atoms.append("X" if z == 0 else _element_symbol(parts[0], z))
                zs.append(z)
                coords.append(xyz)
        if not atoms:
            atoms, coords = self._read_fr_coord()
            zs = [_SYMBOL_TO_Z.get(a.upper(), 0) for a in atoms]
            charges = [float(z) for z in zs]
        # orca_2mkl keeps Z in [Atoms] and lists "I 2 25" here for a core potential.
        for line in self._body("PSEUDO"):
            parts = line.split()
            try:
                index, charge = int(parts[1]) - 1, _to_float(parts[2])
            except (IndexError, ValueError):
                if parts:
                    logging.warning("Molden: unreadable [Pseudo] row %r", line)
                continue
            if 0 <= index < len(charges):
                charges[index] = charge
        self.data["nuclear_charges"] = charges
        self.data["atoms"] = atoms
        self.data["coords"] = coords
        self.data["atomic_numbers"] = zs

    def _read_fr_coord(self):
        """Atoms and coordinates (Angstrom) from [FR-COORD], which is in Bohr."""
        atoms, coords = [], []
        for line in self._body("FR-COORD"):
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                xyz = [_to_float(p) * BOHR_TO_ANG for p in parts[1:4]]
            except ValueError:
                logging.warning("Molden: unreadable [FR-COORD] row %r", line)
                continue
            atoms.append(_element_symbol(parts[0], None))
            coords.append(xyz)
        return atoms, coords

    def parse_basis_set(self):
        """[GTO]: shells per atom, with contraction coefficients normalized.

        Writers disagree on what a contraction coefficient means: most give it
        for unit-normalized primitives, while ORCA's orca_2mkl folds each
        primitive's (2a/pi)^(3/4)(4a)^(l/2) norm into it. Both readings are
        tried and the one whose contractions come out closest to unit norm is
        kept; then every contraction is rescaled to unit norm, which is what
        the MO coefficients refer to.
        """
        body = self._body("GTO")
        if not body or not self.data["atoms"]:
            return
        raw_shells = []
        listed = set()
        i = 0
        atom_idx = None
        n = len(body)
        while i < n:
            parts = body[i].split()
            i += 1
            if not parts:
                continue
            head = parts[0].lower()
            if head not in _SHELL_L and head != "sp":
                try:
                    atom_idx = int(parts[0]) - 1
                    listed.add(atom_idx)
                except ValueError:
                    logging.warning("Molden: unexpected [GTO] line %r", body[i - 1])
                continue
            if atom_idx is None:
                raise MoldenFormatError("[GTO] shell before any atom index")
            try:
                # The third field, a scale factor, is no longer functional.
                n_prim = int(parts[1])
            except (IndexError, ValueError) as e:
                raise MoldenFormatError(
                    f"[GTO] shell header {body[i - 1]!r} unreadable: {e}"
                ) from e
            exps, c1, c2 = [], [], []
            for _ in range(n_prim):
                if i >= n:
                    raise MoldenFormatError("[GTO] ended inside a shell")
                vals = body[i].split()
                i += 1
                try:
                    exps.append(_to_float(vals[0]))
                    c1.append(_to_float(vals[1]))
                    if head == "sp":
                        c2.append(_to_float(vals[2]))
                except (IndexError, ValueError) as e:
                    raise MoldenFormatError(
                        f"[GTO] primitive {body[i - 1]!r} unreadable: {e}"
                    ) from e
            if head == "sp":
                raw_shells.append((atom_idx, 0, exps, c1))
                raw_shells.append((atom_idx, 1, exps, c2))
            else:
                raw_shells.append((atom_idx, _SHELL_L[head], exps, c1))

        # A shell whose primitive count overruns its block eats the next
        # atom-index line as a primitive (it parses as two floats), which
        # shifts that atom's shells onto the previous atom and leaves the
        # atom itself bare — silently. Refuse instead. An atom listed without
        # shells is legitimate: PySCF writes "4 0" for a ghost with no basis.
        missing = [
            a + 1 for a in range(len(self.data["atoms"])) if a not in listed
        ]
        if missing:
            raise MoldenFormatError(
                f"[GTO] gives no shells for atom(s) {missing}; a shell's "
                "primitive count may overrun its block"
            )

        convention = self._detect_convention(raw_shells)
        self.data["coefficient_convention"] = convention

        shells = []
        n_basis = 0
        for atom_idx, l_val, exps, coeffs in raw_shells:
            if not 0 <= atom_idx < len(self.data["atoms"]):
                raise MoldenFormatError(
                    f"[GTO] refers to atom {atom_idx + 1}, but [Atoms] has "
                    f"{len(self.data['atoms'])}"
                )
            if convention == "prenormalized":
                coeffs = [
                    c / _radial_prefactor(a, l_val) for a, c in zip(exps, coeffs)
                ]
            norm = _contraction_norm(exps, coeffs, l_val)
            if norm <= 0:
                raise MoldenFormatError(
                    f"[GTO] shell on atom {atom_idx + 1} has zero norm"
                )
            coeffs = [c / math.sqrt(norm) for c in coeffs]
            if l_val < 2:
                pure = False
                n_funcs = 2 * l_val + 1
            else:
                # h and above have no Cartesian convention here; the engine refuses them.
                pure = self.data["pure"].get("dfg"[l_val - 2], True) if l_val <= 4 else True
                n_funcs = 2 * l_val + 1 if pure else (l_val + 1) * (l_val + 2) // 2
            shells.append(
                {
                    "atom_idx": atom_idx,
                    "origin": list(self.data["coords"][atom_idx]),
                    "l": l_val,
                    "pure": bool(pure),
                    "exps": exps,
                    "coeffs": coeffs,
                    "n_funcs": n_funcs,
                }
            )
            n_basis += n_funcs
        self.data["basis_set_shells"] = shells
        self.data["n_basis"] = n_basis

    @staticmethod
    def _detect_convention(raw_shells):
        """'normalized' or 'prenormalized': which reading gives unit-norm contractions."""
        score_plain = 0.0
        score_pre = 0.0
        for _atom, l_val, exps, coeffs in raw_shells:
            plain = _contraction_norm(exps, coeffs, l_val)
            pre = _contraction_norm(
                exps,
                [c / _radial_prefactor(a, l_val) for a, c in zip(exps, coeffs)],
                l_val,
            )
            score_plain += abs(math.log(plain)) if plain > 0 else 50.0
            score_pre += abs(math.log(pre)) if pre > 0 else 50.0
        return "prenormalized" if score_pre < score_plain else "normalized"

    def _basis_labels(self):
        """(atom_idx, symbol, label) for every basis function, in Molden order."""
        labels = []
        counters = {}
        for sh in self.data["basis_set_shells"]:
            a = sh["atom_idx"]
            l_val = sh["l"]
            key = (a, l_val)
            counters[key] = counters.get(key, 0) + 1
            shell_no = counters[key] + l_val
            if l_val >= 2 and sh["pure"]:
                comps = _spherical_labels(l_val)
            else:
                comps = _CART_LABELS.get(l_val) or _spherical_labels(l_val)
            for comp in comps:
                labels.append((a, self.data["atoms"][a], f"{shell_no}{comp}"))
        return labels

    #: Spherical components whose sign orca_2mkl writes inverted relative to
    #: the standard real solid harmonics the Molden format (and every other
    #: writer) uses. Verified against ORCA's own cube output.
    ORCA_INVERTED_COMPONENTS = {
        3: (3, -3),
        4: (3, -3, 4, -4),
        5: (3, -3, 4, -4),
        6: (3, -3, 4, -4),
    }

    def _component_signs(self, n_vec):
        """Per-basis-function sign applied to MO coefficients on reading."""
        signs = [1.0] * n_vec
        if self.data["program"] != "ORCA":
            return signs
        k = 0
        for sh in self.data["basis_set_shells"]:
            l_val = sh["l"]
            if sh["pure"] and l_val in self.ORCA_INVERTED_COMPONENTS:
                ms = [0]
                for m in range(1, l_val + 1):
                    ms += [m, -m]
                for pos, m in enumerate(ms):
                    if m in self.ORCA_INVERTED_COMPONENTS[l_val] and k + pos < n_vec:
                        signs[k + pos] = -1.0
            k += sh["n_funcs"]
        self.data["orca_sign_fix"] = True
        return signs

    def _basis_sizes(self):
        """Basis sizes possible with each d/f/g shell type spherical or Cartesian."""
        shells = self.data["basis_set_shells"]
        fixed = sum(sh["n_funcs"] for sh in shells if not 2 <= sh["l"] <= 4)
        per_l = []
        for l_val in (2, 3, 4):
            count = sum(sh["l"] == l_val for sh in shells)
            per_l.append(
                {count * (2 * l_val + 1), count * (l_val + 1) * (l_val + 2) // 2}
            )
        return {fixed + sum(combo) for combo in itertools.product(*per_l)}

    def parse_mo_coeffs(self):
        """[MO]: energies, spins, occupations and coefficient vectors."""
        body = self._body("MO")
        if not body:
            return
        orbitals = []
        cur = None
        for line in body:
            s = line.strip()
            if not s:
                continue
            if "=" in s:
                key, _, val = s.partition("=")
                key = key.strip().lower()
                val = val.strip()
                # A new orbital starts after coefficients, or when a header key
                # repeats: keying the split only on "coefficients seen" merges an orbital that
                # has no coefficients (writers may omit them) into the next
                # one, silently dropping its energy and occupation.
                if cur is None or cur["_has_coeffs"] or key in cur["_keys"]:
                    cur = {"sym": "", "energy": 0.0, "spin": "alpha", "occ": 0.0,
                           "coeffs": {}, "_has_coeffs": False, "_keys": set()}  # fmt: skip
                    orbitals.append(cur)
                cur["_keys"].add(key)
                if key == "sym":
                    cur["sym"] = val
                elif key == "ene":
                    try:
                        cur["energy"] = _to_float(val)
                    except ValueError:
                        logging.warning(
                            "Molden: unreadable [MO] energy value %r; "
                            "keeping 0.0",
                            val,
                        )
                elif key == "spin":
                    cur["spin"] = "beta" if val.lower().startswith("b") else "alpha"
                elif key == "occup":
                    try:
                        cur["occ"] = _to_float(val)
                    except ValueError:
                        logging.warning(
                            "Molden: unreadable [MO] occupation value %r; "
                            "keeping 0.0",
                            val,
                        )
                continue
            parts = s.split()
            if cur is None or len(parts) < 2:
                continue
            try:
                idx = int(parts[0])
                cur["coeffs"][idx] = _to_float(parts[1])
            except ValueError:
                logging.warning("Molden: unreadable [MO] coefficient line %r", line)
                continue
            cur["_has_coeffs"] = True

        has_beta = any(o["spin"] == "beta" for o in orbitals)
        self.data["is_unrestricted"] = has_beta
        n_basis = self.data["n_basis"]
        max_idx = max((max(o["coeffs"]) for o in orbitals if o["coeffs"]), default=0)
        if n_basis and max_idx > n_basis:
            self.data["warnings"].append(
                f"[MO] uses basis function {max_idx} but [GTO] defines only "
                f"{n_basis}; orbitals cannot be drawn."
            )
        n_vec = max(n_basis, max_idx)
        dense = all(len(o["coeffs"]) in (0, max_idx) for o in orbitals)
        if dense and max_idx < n_basis and max_idx in self._basis_sizes():
            # A [5D]/[7F]/[9G] flag is missing (cclib writes none): padding to
            # n_basis would put coefficients on the wrong functions.
            self.data["warnings"].append(
                f"[MO] gives {max_idx} coefficients per orbital but [GTO] "
                f"defines {n_basis} functions; a [5D]/[7F]/[9G] flag may be "
                "missing. Orbitals cannot be drawn."
            )
            n_vec = max_idx
        labels = self._basis_labels()
        signs = self._component_signs(n_vec)

        counters = {"alpha": 0, "beta": 0}
        mo_coeffs = {}
        energies = []
        for orb in orbitals:
            spin = orb["spin"] if has_beta else "restricted"
            ckey = "beta" if orb["spin"] == "beta" else "alpha"
            idx = counters[ckey]
            counters[ckey] += 1
            vec = [0.0] * n_vec
            for k, v in orb["coeffs"].items():
                if 1 <= k <= n_vec:
                    vec[k - 1] = v * signs[k - 1]
            coeffs = []
            for k, v in enumerate(vec):
                a, sym, lab = labels[k] if k < len(labels) else (-1, "?", f"bf{k + 1}")
                coeffs.append({"atom_idx": a, "sym": sym, "orb": lab, "coeff": v})
            key = f"{idx}_{spin}"
            mo_coeffs[key] = {
                "coeffs": coeffs,
                "spin": spin,
                "energy": orb["energy"],
                "occ": orb["occ"],
                "id": idx,
                "sym": orb["sym"],
            }
            entry = {
                "index": idx,
                "id": idx,
                "occupation": orb["occ"],
                "occ": orb["occ"],
                "energy_eh": orb["energy"],
                "energy_ev": orb["energy"] * HARTREE_TO_EV,
                "energy": orb["energy"],
                "spin": spin,
                "sym": orb["sym"],
                "type": "occupied" if orb["occ"] > 0.1 else "virtual",
            }
            energies.append(entry)
        self.data["mo_coeffs"] = mo_coeffs
        self.data["orbital_energies"] = energies
        self.data["mos"] = energies

    def parse_frequencies(self):
        """[FREQ] with [FR-NORM-COORD] displacements and [INT] IR intensities."""
        freqs = []
        for line in self._body("FREQ"):
            s = line.strip()
            if not s:
                continue
            try:
                freqs.append(_to_float(s.split()[0]))
            except ValueError:
                logging.warning("Molden: unreadable [FREQ] value %r", line)
                # Keep its place: [INT] rows and "vibration N" count it.
                freqs.append(None)
        if all(f is None for f in freqs):
            return
        # "ir" and "raman" are added only when [INT] records them.
        modes = [{"freq": f, "vector": []} for f in freqs]

        n_atoms = len(self.data["atoms"])
        fr_atoms, fr_coords = self._read_fr_coord()
        if fr_atoms and len(fr_atoms) != n_atoms:
            # The vibrations belong to [FR-COORD]; show that geometry.
            self.data["atoms"], self.data["coords"] = fr_atoms, fr_coords
            self.data["atomic_numbers"] = [_SYMBOL_TO_Z.get(a.upper(), 0) for a in fr_atoms]
            n_atoms = len(fr_atoms)
        elif fr_atoms:
            # The structure stays at [Atoms], where parse_basis_set placed
            # the basis functions; only the vibrations use [FR-COORD].
            shift = max(
                math.dist(a, b) for a, b in zip(self.data["coords"], fr_coords)
            )
            if shift > 1e-3:
                self.data["warnings"].append(
                    f"[FR-COORD] differs from [Atoms] by up to {shift:.4f} Angstrom; "
                    "orbitals and the structure are shown at [Atoms], the "
                    "vibrations at [FR-COORD]."
                )
        self.data["freq_coords"] = fr_coords if fr_atoms else self.data["coords"]

        current = None
        for line in self._body("FR-NORM-COORD"):
            parts = line.split()
            if not parts:
                continue
            if parts[0].lower().startswith("vib"):
                try:
                    current = int(parts[-1]) - 1
                except ValueError:
                    current = None
                continue
            if current is None or not 0 <= current < len(modes) or len(parts) < 3:
                continue
            try:
                modes[current]["vector"].append(
                    tuple(_to_float(p) for p in parts[:3])
                )
            except ValueError:
                logging.warning("Molden: unreadable [FR-NORM-COORD] row %r", line)
        for mode in modes:
            if mode["freq"] is not None and mode["vector"] and len(mode["vector"]) != n_atoms:
                self.data["warnings"].append(
                    f"Mode at {mode['freq']:.1f} cm-1 has {len(mode['vector'])} "
                    f"displacements for {n_atoms} atoms; it is not animated."
                )
                mode["vector"] = []

        ints = []
        for line in self._body("INT"):
            parts = line.split()
            if not parts:
                continue
            try:
                ints.append([_to_float(p) for p in parts])
            except ValueError:
                logging.warning("Molden: unreadable [INT] row %r", line)
                ints.append([])
        for mode, row in zip(self._modes_with_intensity(modes, len(ints)), ints):
            if row:
                mode["ir"] = row[0]
            if len(row) > 1:
                mode["raman"] = row[1]
        unread = [str(k + 1) for k, m in enumerate(modes) if m["freq"] is None]
        if unread:
            self.data["warnings"].append(
                f"[FREQ] value of vibration {', '.join(unread)} is unreadable; left out."
            )
        self.data["frequencies"] = [m for m in modes if m["freq"] is not None]

    def _modes_with_intensity(self, modes, n_rows):
        """The modes the *n_rows* rows of [INT] belong to, or [] when it is unclear."""
        if not n_rows or n_rows == len(modes):
            return modes
        # A writer may list translations and rotations in [FREQ] only, as zeros.
        vibrations = [m for m in modes if m["freq"] is None or m["freq"] != 0.0]
        if n_rows == len(vibrations):
            return vibrations
        self.data["warnings"].append(
            f"[INT] has {n_rows} rows for {len(modes)} [FREQ] values; which "
            "vibrations they belong to is not recorded, so intensities are left out."
        )
        return []

    def parse_trajectory(self):
        """[GEOMETRIES] XYZ frames, paired with [GEOCONV] energies."""
        energies = []
        conv = {}
        current = None
        for line in self._body("GEOCONV"):
            s = line.strip()
            if not s:
                continue
            try:
                val = _to_float(s.split()[0])
            except ValueError:
                current = s.split()[0].lower()
                conv[current] = []
                continue
            if current is not None:
                conv[current].append(val)
        energies = conv.get("energy", [])

        frames = []
        if "GEOMETRIES" in self.sections and "zmat" not in self._args(
            "GEOMETRIES"
        ).lower():
            body = self._body("GEOMETRIES")
            i = 0
            while i < len(body):
                s = body[i].strip()
                if not s:
                    i += 1
                    continue
                try:
                    count = int(s.split()[0])
                except ValueError:
                    i += 1
                    continue
                if count <= 0:
                    # A non-positive count cannot start a frame; advancing
                    # by 2 + count would move the index backwards (or not
                    # at all) and loop forever on a corrupt file.
                    logging.warning(
                        "Molden: ignoring invalid [GEOMETRIES] atom count %r",
                        s.split()[0],
                    )
                    i += 1
                    continue
                atoms, coords = [], []
                valid = True
                for row in body[i + 2 : i + 2 + count]:
                    parts = row.split()
                    if len(parts) < 4:
                        valid = False
                        break
                    try:
                        xyz = [_to_float(p) for p in parts[1:4]]
                    except ValueError:
                        valid = False
                        break
                    atoms.append(_element_symbol(parts[0], None))
                    coords.append(xyz)
                if valid and len(atoms) == count:
                    frames.append((atoms, coords))
                    i += 2 + count
                else:
                    # Malformed frame: resync one line at a time instead of
                    # trusting the declared count, so a following intact
                    # frame is still found instead of being eaten as rows.
                    logging.warning(
                        "Molden: skipping malformed [GEOMETRIES] frame at "
                        "body line %d",
                        i,
                    )
                    # Holds its place so later frames keep their own energy.
                    frames.append(None)
                    i += 1

        steps = []
        for k, frame in enumerate(frames):
            if frame is None:
                continue
            atoms, coords = frame
            step_conv = {
                name: vals[k] for name, vals in conv.items() if k < len(vals)
            }
            steps.append(
                {
                    "type": "opt_cycle",
                    "scan_step_id": None,
                    "step": k + 1,
                    "energy": energies[k] if k < len(energies) else None,
                    "atoms": atoms,
                    "coords": coords,
                    "convergence": step_conv,
                    "gradients": [],
                }
            )
        # Steps without a [GEOCONV] energy keep energy=None: the file does
        # not record one, and inventing 0.0 would surface as a real energy
        # in the JSON output and in exported XYZ comments.
        self.data["scan_steps"] = steps
        if not self.data["atoms"] and steps:
            self.data["atoms"] = list(steps[-1]["atoms"])
            self.data["coords"] = [list(c) for c in steps[-1]["coords"]]
        if energies:
            self.data["scf_energy"] = energies[-1]
