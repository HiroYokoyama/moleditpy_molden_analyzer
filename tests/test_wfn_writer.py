"""Tests for AIMPAC (.wfn) and AIMAll (.wfx) wavefunction export."""

from __future__ import annotations

import os
import re
import sys
import tempfile

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import gui_harness

cli = gui_harness.load_isolated("cli")
density = gui_harness.load_isolated("density")
wfn_writer = gui_harness.load_isolated("wfn_writer")
mo_engine = gui_harness.load_isolated("mo_engine")
parser_mod = gui_harness.load_isolated("parser")

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs")


def _eval_wfx_density(wfx_text: str, points: np.ndarray) -> np.ndarray:
    """Independent minimal .wfx density evaluator for round-trip verification."""

    def section(name: str) -> str:
        m = re.search(
            rf"<{re.escape(name)}>(.*?)</{re.escape(name)}>",
            wfx_text,
            re.DOTALL,
        )
        assert m is not None, f"Missing <{name}>"
        return m.group(1)

    n_nuc = int(section("Number of Nuclei").strip())
    n_mo = int(section("Number of Occupied Molecular Orbitals").strip())
    n_prim = int(section("Number of Primitives").strip())
    coords = np.array(
        [float(x) for x in section("Nuclear Cartesian Coordinates").split()]
    ).reshape(n_nuc, 3)
    centers = np.array([int(x) - 1 for x in section("Primitive Centers").split()])
    types = np.array([int(x) for x in section("Primitive Types").split()])
    exps = np.array([float(x) for x in section("Primitive Exponents").split()])
    occs = np.array(
        [float(x) for x in section("Molecular Orbital Occupation Numbers").split()]
    )
    body = re.sub(
        r"<MO Number>.*?</MO Number>",
        "",
        section("Molecular Orbital Primitive Coefficients"),
        flags=re.DOTALL,
    )
    coeffs = np.array([float(x) for x in body.split()]).reshape(n_mo, n_prim)
    powers = np.array([wfn_writer.TYPE_POWERS[t - 1] for t in types])

    delta = points[:, None, :] - coords[centers][None, :, :]
    r2 = (delta**2).sum(axis=2)
    prim_vals = (
        (delta[:, :, 0] ** powers[None, :, 0])
        * (delta[:, :, 1] ** powers[None, :, 1])
        * (delta[:, :, 2] ** powers[None, :, 2])
        * np.exp(-exps[None, :] * r2)
    )
    phi = prim_vals @ coeffs.T
    return (phi * phi) @ occs


@pytest.mark.parametrize(
    ("fname", "expected_e"),
    [
        ("h2co_tzvp.molden.input", 16),
        ("ch2_triplet_tzvp.molden.input", 8),
        ("h2o_qzvp.molden.input", 10),
    ],
)
def test_molden_wfn_wfx_roundtrip(fname: str, expected_e: int):
    path = os.path.join(SAMPLES, fname)
    parser = parser_mod.MoldenParser()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        parser.load_from_memory(fh.read(), path)
    data = parser.data

    engine = wfn_writer.build_engine_from_shells(
        data["basis_set_shells"], mo_engine.BasisSetEngine
    )
    wf = wfn_writer.build_wavefunction_data(
        engine,
        data["coords"],
        data["atoms"],
        data["mo_coeffs"],
        data.get("orbital_energies"),
        canonical_fn=None,
        title=fname,
        total_energy=data.get("scf_energy") or 0.0,
    )
    assert wf["n_electrons"] == expected_e

    wfn_text = wfn_writer.format_wfn(wf)
    wfx_text = wfn_writer.format_wfx(wf)
    assert "GAUSSIAN" in wfn_text and "END DATA" in wfn_text
    assert "<Number of Occupied Molecular Orbitals>" in wfx_text

    rows, weights = density.occupied_orbitals(
        data["mo_coeffs"], data.get("orbital_energies"), spin_density=False
    )
    matrix = np.column_stack([np.asarray(r, dtype=float) for r in rows])
    dens_eng = density.DensityEngine(engine, matrix, weights)

    # 10x10x10 = 1000-point 3D grid covering the entire molecule
    lo = wf["coords_bohr"].min(axis=0) - 2.0
    hi = wf["coords_bohr"].max(axis=0) + 2.0
    gx, gy, gz = [np.linspace(lo[k], hi[k], 10) for k in range(3)]
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    rho_ref = dens_eng.evaluate_mo_on_grid(None, pts).ravel()
    rho_wfx = _eval_wfx_density(wfx_text, pts)
    mask = rho_ref > 1e-6
    rel_err = np.max(np.abs(rho_wfx[mask] - rho_ref[mask]) / rho_ref[mask])
    assert rel_err < 5e-8


def test_molden_cli_wfn_export(monkeypatch):
    pkg = cli.__package__
    monkeypatch.setitem(sys.modules, f"{pkg}.mo_engine", mo_engine)
    monkeypatch.setitem(sys.modules, f"{pkg}.wfn_writer", wfn_writer)
    path = os.path.join(SAMPLES, "h2co_tzvp.molden.input")
    with tempfile.TemporaryDirectory() as tmp:
        out_wfx = os.path.join(tmp, "h2co.wfx")
        out_wfn = os.path.join(tmp, "h2co.wfn")
        assert cli.main(["wfn", path, "-o", out_wfx]) == 0
        assert cli.main(["wfn", path, "-o", out_wfn]) == 0
        with open(out_wfx, encoding="utf-8") as fh:
            assert "<Keywords>\n GTO\n</Keywords>" in fh.read()
        with open(out_wfn, encoding="utf-8") as fh:
            assert "END DATA" in fh.read()


def test_wfn_writer_errors():
    with pytest.raises(wfn_writer.WfnExportError):
        wfn_writer.write_wavefunction("out.xyz", {})
    with pytest.raises(wfn_writer.WfnExportError):
        wfn_writer.build_wavefunction_data(None, [[0, 0, 0]], ["H"], {}, None)
