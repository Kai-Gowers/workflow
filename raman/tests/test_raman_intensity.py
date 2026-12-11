"""Checks of the bond-polarizability Raman intensities (raman_intensity.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raman_common as rc  # noqa: E402
import raman_intensity as ri  # noqa: E402
from analyze import load_dft_ref  # noqa: E402


def test_dalpha_dB_matches_finite_difference():
    rng = np.random.default_rng(0)
    B = rng.normal(size=3) * 2.4
    d_aniso, dd_aniso, d_iso = 6.273, -7.314, 18.549
    app = (d_iso - dd_aniso) / 3
    alp = app + dd_aniso
    r0 = np.linalg.norm(B)

    def alpha(Bv):
        r = np.linalg.norm(Bv)
        b = Bv / r
        al, ap = alp * (r - r0) + d_aniso, app * (r - r0)
        return (al + 2 * ap) / 3 * np.eye(3) + (al - ap) * (np.outer(b, b) - np.eye(3) / 3)

    h = 1e-6
    fd = np.stack([(alpha(B + h * e) - alpha(B - h * e)) / (2 * h) for e in np.eye(3)], -1)
    assert np.abs(fd - ri.dalpha_dB(B[None], (d_aniso, dd_aniso, d_iso))[0]).max() < 1e-7


def test_bond_counts_small_cell_and_forbidden_modes_dark():
    d = load_dft_ref("healthy:MoS2_bilayer_2H")
    dec = rc.decompose(d["symbols"], d["positions"], d["cell"])
    bonds = ri.find_bonds(d["symbols"], np.asarray(d["positions"]), np.asarray(d["cell"]), dec)
    # 2 Mo x 6 S; 2 Mo x 6 Mo neighbours (ordered); 3 interlayer S-S contacts per cell in 2H
    assert {k: len(v[0]) for k, v in bonds.items()} == {"MoS": 12, "MoMo": 12, "SS_inter": 3}

    class A:
        symprec, degeneracy_tol, max_plane_spread, max_cm1 = 1e-3, 1e-6, 0.5, 450.0

    res = ri.run(d, A)
    # 2H (D3d): inversion-odd modes are Raman-silent; the model must give them exactly zero intensity
    for r in res["rows"]:
        if 390 < r["freq_cm1"] < 402:     # A2u partner of A1g
            assert max(r[f"I_{n}"] for n in ri.SS_SETS) < 1e-8


def test_crossed_polarization_and_local_interlayer_character_3R():
    """3R (C3v): the rigid shear E pair is as bright crossed as parallel (orientation-averaged E pair) and slides;
    the breathing A1 mode is dark crossed and breathes."""
    d = load_dft_ref("healthy:MoS2_bilayer_3R")

    class A:
        symprec, degeneracy_tol, max_plane_spread, max_cm1 = 1e-3, 1e-6, 0.5, 450.0

    rows = ri.run(d, A)["rows"]
    sh = max(rows, key=lambda r: r["shear"])
    lb = max(rows, key=lambda r: r["breathing"])
    assert sh["degeneracy"] == 2 and sh["il_slide"] > 0.99 and sh["il_breath"] < 1e-6
    assert lb["degeneracy"] == 1 and lb["il_breath"] > 0.99 and lb["il_slide"] < 1e-6
    for n in ri.SS_SETS:
        if n == "intra":
            continue
        assert abs(sh[f"Ix_{n}"] - sh[f"I_{n}"]) <= 1e-6 * max(sh[f"I_{n}"], 1e-12)
        assert lb[f"Ix_{n}"] <= 1e-8 * max(lb[f"I_{n}"], 1.0)
