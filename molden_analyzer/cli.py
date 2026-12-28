"""Command line: read a Molden file without a window and print what was found.

``moleditpy -r molden_analyzer parse FILE`` prints a summary, and
``--json`` the parsed data that every dialog reads, for scripts and ``jq``;
``xyz FILE`` writes the final structure, and ``xyz --all`` every step.
No QApplication is created.
"""

import argparse
import json
import os
import sys
from collections import Counter

from . import PLUGIN_VERSION
from .loading import read_molden_text
from .parser import (
    MoldenFormatError,
    MoldenParser,
    classify_imaginary,
    format_imaginary,
)
from .utils import OCC_THRESHOLD

PROGRAM = "Molden"
_PACKAGE = __package__ or "molden_analyzer"
_HARTREE_TO_EV = 27.211386245988


def _prog():
    """The command that started us, so usage text names one that exists."""
    if "moleditpy.plugins.plugin_runner" in sys.modules:
        return f"moleditpy -r {_PACKAGE}"
    return f"python -m {_PACKAGE}"


def _empty(value):
    return value is None or value == [] or value == {} or value == ""


def _found_anything(data):
    """Whether the file held a structure, orbitals, vibrations or geometry steps."""
    return any(
        data.get(key)
        for key in ("atoms", "orbital_energies", "frequencies", "scan_steps")
    )


def parse_file(path):
    """Read and parse *path*, returning the parser's data dict."""
    parser = MoldenParser()
    parser.load_from_memory(read_molden_text(path), path)
    return parser.data


def _formula(atoms):
    counts = Counter(atoms)
    order = [s for s in ("C", "H") if s in counts] if "C" in counts else []
    order += sorted(s for s in counts if s not in order)
    return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)


def _frontier(orbitals, spins=("restricted", "alpha")):
    """HOMO and LUMO energies in Eh of the orbitals of *spins*, or None."""
    homo = lumo = None
    for orb in orbitals or []:
        if orb.get("spin", "restricted") not in spins:
            continue
        energy = orb.get("energy_eh", orb.get("energy"))
        if energy is None:
            continue
        # The MO table's rule: a trace occupation (natural orbitals) is empty.
        if orb.get("occupation", orb.get("occ", 0)) > OCC_THRESHOLD:
            homo = energy if homo is None else max(homo, energy)
        else:
            lumo = energy if lumo is None else min(lumo, energy)
    return homo, lumo


def summary_lines(path, data):
    """Human-readable lines describing what *data* holds."""
    lines = [f"File:        {path}"]
    lines.append(f"Written by:  {data.get('program') or 'unknown program'}")
    if data.get("title"):
        lines.append(f"Title:       {data['title']}")
    atoms = data.get("atoms") or []
    if atoms:
        # A Molden file records neither the charge nor the multiplicity;
        # both are reported as unknown rather than estimated.
        charge = data.get("charge")
        mult = data.get("mult")
        lines.append(
            f"Molecule:    {_formula(atoms)}, {len(atoms)} atoms, "
            f"charge {charge if charge is not None else 'unknown'}, "
            f"multiplicity {mult if mult is not None else 'unknown'}"
        )
    shells = data.get("basis_set_shells") or []
    if shells:
        letters = sorted({sh["l"] for sh in shells})
        kinds = "".join("SPDFGHI"[min(l_val, 6)] for l_val in letters)
        lines.append(
            f"Basis:       {data.get('n_basis', 0)} functions, {len(shells)} shells "
            f"({kinds}), coefficients {data.get('coefficient_convention')}"
        )
    orbitals = data.get("orbital_energies") or []
    if orbitals:
        kind = "unrestricted" if data.get("is_unrestricted") else "restricted"
        lines.append(f"Orbitals:    {len(orbitals)} ({kind})")
    if data.get("is_unrestricted"):
        channels = (("HOMO/LUMO a: ", ("alpha",)), ("HOMO/LUMO b: ", ("beta",)))
    else:
        channels = (("HOMO/LUMO:   ", ("restricted", "alpha")),)
    for label, spins in channels:
        homo, lumo = _frontier(orbitals, spins)
        if homo is not None and lumo is not None:
            lines.append(
                f"{label}{homo * _HARTREE_TO_EV:.3f} / {lumo * _HARTREE_TO_EV:.3f} eV "
                f"(gap {(lumo - homo) * _HARTREE_TO_EV:.3f} eV)"
            )
    steps = data.get("scan_steps") or []
    if steps:
        lines.append(f"Geometries:  {len(steps)} steps")
        if data.get("scf_energy") is not None:
            lines.append(f"Last energy: {data['scf_energy']:.10f}")
    all_freqs = [m.get("freq", 0.0) for m in data.get("frequencies") or []]
    modes = [f for f in all_freqs if f]
    if modes:
        imaginary, soft = classify_imaginary(all_freqs)
        text = f"Frequencies: {len(modes)} modes, {len(imaginary)} imaginary"
        if imaginary:
            text += f" ({format_imaginary(imaginary, soft)})"
        lines.append(text)
    for warning in data.get("warnings") or []:
        lines.append(f"Warning:     {warning}")
    lines.append("")
    lines.append("Sections:    " + ", ".join(data.get("sections") or []))
    return lines


def _build_parser():
    parser = argparse.ArgumentParser(
        prog=_prog(),
        description=f"Molden Analyzer {PLUGIN_VERSION}: analyse a Molden file "
        "without opening a window.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    parse = commands.add_parser(
        "parse",
        help="read a Molden file and print a summary or its data",
        description="Read a Molden file and print a summary, or with "
        "--json the parsed data the analysis windows use.",
    )
    parse.add_argument("file", help="Molden file")
    parse.add_argument(
        "--json",
        action="store_true",
        help="print the parsed data as JSON instead of the summary",
    )
    parse.add_argument(
        "-s",
        "--section",
        action="append",
        metavar="NAME",
        help="with --json, only this top-level key (repeatable); "
        "the summary lists the keys present",
    )
    parse.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output",
    )
    parse.add_argument(
        "--indent", type=int, default=1, metavar="N", help="JSON indent (default 1)"
    )
    xyz = commands.add_parser(
        "xyz",
        help="write the final structure, or every step, as XYZ",
        description="Write the structure as XYZ in Angstrom, or with --all "
        "every [GEOMETRIES] step as a multi-frame XYZ.",
    )
    xyz.add_argument("file", help="Molden file")
    xyz.add_argument(
        "--all",
        action="store_true",
        help="every [GEOMETRIES] step, one frame each with its energy in the "
        "comment line",
    )
    xyz.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output",
    )

    wfn = commands.add_parser(
        "wfn",
        help="export the wavefunction as AIMPAC (.wfn) or AIMAll (.wfx)",
        description="Export the parsed basis set and occupied molecular orbitals "
        "to an AIMPAC (.wfn) or AIMAll (.wfx) wavefunction file.",
    )
    wfn.add_argument("file", help=f"{PROGRAM} file")
    wfn.add_argument(
        "-f",
        "--format",
        choices=("wfx", "wfn"),
        default=None,
        help="output format (default: inferred from -o extension, otherwise wfx)",
    )
    wfn.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output",
    )
    return parser


def _load(path):
    """Parse *path*, or report why not; returns (data, None) or (None, status)."""
    try:
        data = parse_file(path)
    except OSError as exc:
        print(f"Error: cannot read {path}: {exc}", file=sys.stderr)
        return None, 1
    except MoldenFormatError as exc:
        print(f"Error: {path} is not a readable Molden file: {exc}", file=sys.stderr)
        return None, 1
    if not _found_anything(data):
        print(f"Error: {path} does not look like a {PROGRAM} file.", file=sys.stderr)
        return None, 1
    return data, None


def _write(args, text):
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


def xyz_frame(atoms, coords, comment):
    """One XYZ frame; the comment is kept to a single line."""
    lines = [str(len(atoms)), " ".join(comment.splitlines())]
    lines += [
        f"{symbol:<2} {x:15.8f} {y:15.8f} {z:15.8f}"
        for symbol, (x, y, z) in zip(atoms, coords)
    ]
    return "\n".join(lines)


def _step_comment(step):
    parts = [f"step {step.get('step', '')}".strip()]
    if step.get("energy") is not None:
        parts.append(f"E = {step['energy']:.10f}")
    return "  ".join(parts)


def trajectory_steps(data):
    """The [GEOMETRIES] steps that carry a structure."""
    return [
        s for s in data.get("scan_steps") or [] if s.get("atoms") and s.get("coords")
    ]


def _xyz_command(args):
    data, status = _load(args.file)
    if data is None:
        return status
    name = os.path.basename(args.file)
    if args.all:
        steps = trajectory_steps(data)
        if not steps:
            print(
                f"Error: {name} has no [GEOMETRIES] steps.",
                file=sys.stderr,
            )
            return 1
        frames = [
            xyz_frame(s["atoms"], s["coords"], f"{name}  {_step_comment(s)}")
            for s in steps
        ]
    else:
        if not data.get("atoms") or not data.get("coords"):
            print(f"Error: {name} has no structure.", file=sys.stderr)
            return 1
        comment = name
        if data.get("scf_energy") is not None:
            comment += f"  E = {data['scf_energy']:.10f}"
        frames = [xyz_frame(data["atoms"], data["coords"], comment)]
    _write(args, "\n".join(frames))
    return 0


def _parse_command(args):
    if args.section and not args.json:
        print("Error: --section needs --json.", file=sys.stderr)
        return 2
    data, status = _load(args.file)
    if data is None:
        return status
    if args.json:
        if args.section:
            missing = [name for name in args.section if name not in data]
            if missing:
                print(
                    f"Error: no section {', '.join(missing)}; "
                    f"available: {', '.join(sorted(data))}",
                    file=sys.stderr,
                )
                return 2
            data = {name: data[name] for name in args.section}
        text = json.dumps(data, indent=args.indent, ensure_ascii=False, default=str)
    else:
        text = "\n".join(summary_lines(os.path.abspath(args.file), data))
    _write(args, text)
    return 0


def _wfn_command(args):
    data, status = _load(args.file)
    if data is None:
        return status
    if not data.get("basis_set_shells") or not data.get("mo_coeffs"):
        print(
            "Error: basis set and MO coefficients are required for WFN/WFX export.",
            file=sys.stderr,
        )
        return 1
    fmt = args.format
    if fmt is None and args.output:
        ext = os.path.splitext(args.output)[1].lower()
        fmt = "wfn" if ext == ".wfn" else "wfx"
    fmt = fmt or "wfx"
    try:
        from .mo_engine import BasisSetEngine, UnsupportedBasisError
        from .wfn_writer import (
            WfnExportError,
            build_engine_from_shells,
            build_wavefunction_data,
            format_wfn,
            format_wfx,
        )

        engine = build_engine_from_shells(data["basis_set_shells"], BasisSetEngine)
        wf = build_wavefunction_data(
            engine,
            data["coords"],
            data["atoms"],
            data["mo_coeffs"],
            data.get("orbital_energies"),
            canonical_fn=None,
            coords_in_bohr=False,
            title=os.path.basename(args.file),
            total_energy=data.get("scf_energy") or 0.0,
            nuclear_charges=data.get("nuclear_charges"),
        )
        text = format_wfn(wf) if fmt == "wfn" else format_wfx(wf)
    except (WfnExportError, UnsupportedBasisError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    _write(args, text.rstrip("\n"))
    return 0


def main(argv=None):
    """Run the command line with *argv* (default sys.argv[1:]); return the status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "parse":
        return _parse_command(args)
    if args.command == "xyz":
        return _xyz_command(args)
    if args.command == "wfn":
        return _wfn_command(args)
    parser.print_help()
    return 2
