#!/usr/bin/env python3
"""Raman intensities of Gamma modes from a bond-polarizability model (BPM), for the same runs/refs as analyze.py.

  uv run python ../workflow/raman/raman_intensity.py runs/<run_dir> [...] [--dft dft:MoS2_twist_m1_near0 ...]

Model (Klein, Liang, Meunier, JPCM 36, 365301 (2024), eq. 3 + table 1; their parameters from DFT, their ref. 24):
  each bond b with vector B contributes alpha_b = (al+2ap)/3 I + (al-ap)(BB^ - I/3), with al, ap functions of |B|;
  dalpha_ij/dB_k = (2ap'+al')/3 d_ij B^_k + (al'-ap')(B^_i B^_j - d_ij/3) B^_k + (al-ap)/|B| (d_ik B^_j + d_jk B^_i - 2 B^_i B^_j B^_k)
  Raman tensor of mode k: R_k = sum_b dalpha/dB . (u_end - u_start), u = e_k / sqrt(m) (mass-weighted eigenvector).
Bonds: intralayer Mo-S and Mo-Mo (Klein's table 1 values; Klein uses only these) + interlayer S-S contacts, whose
parameters are NOT known from the literature here: they are given per set (--ss-sets) and the result is reported for
every set (set "intra" = Klein's intralayer-only model). Rigid-layer shear/breathing modes change no intralayer bond,
so their intensity comes from the S-S term plus whatever non-rigid admixture the mode has.

Intensity (Quan 2021 geometry: backscattering along z, collinear in-plane polarisation, sample orientation averaged):
  I_set = (n(w)+1)/w * sum_{k in set} < |e.R_k.e|^2 >_phi,   e = (cos phi, sin phi, 0),  T = 300 K.
  Ix_set = same with the analyser crossed, < |e_perp.R_k.e|^2 >_phi, e_perp = (-sin phi, cos phi, 0): in the D3/D3d/C3v
  cells here A1 Raman tensors are diag(a, a, b), so A1 sets are dark in Ix and only E sets (shear-type) survive.
  Ix is normalized by the same reference as I (brightest PARALLEL set in 5-60 cm-1), so I and Ix compare directly.
Local interlayer character (independent of the polarizability model): every top-layer metal is paired with the
laterally nearest bottom-layer metal; per pair a = (u_top - u_bot)/2, s = (u_top + u_bot)/2. il_slide = sum|a_xy|^2 /
(sum|a|^2 + sum|s|^2), il_breath = sum|a_z|^2 / (same), set-averaged. Unlike the rigid-layer 'shear'/'breathing'
weights these count sliding/breathing that varies across the moire cell (domains, walls).
Summing over a degenerate set makes the result independent of the basis inside the set. Arbitrary units: compare
intensities only within one cell and one parameter set.

Output: raman/results/<id>/raman_bpm.csv (+ .json) - one row per degenerate set below --max-cm1, with frequency,
shear/breathing weights (rc.character), and I / I_max(5-60 cm-1 non-acoustic) for every parameter set (modes below
5 cm-1 are listed but not measurable).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raman_common as rc  # noqa: E402
from analyze import load_dft_ref, load_model_run  # noqa: E402

# Klein 2024 table 1: (al - ap) [A^3], (al' - ap') [A^2], (2ap' + al') [A^2]
KLEIN = {"MoMo": (8.115, 50.773, 20.751), "MoS": (6.273, -7.314, 18.549)}
# interlayer S-S parameter sets (al-ap, al'-ap', 2ap'+al'): unknown -> scanned. Magnitudes chosen on the Mo-S scale;
# signs/ratios varied so a conclusion that holds for all sets does not hinge on them.
SS_SETS = {
    "intra": None,                       # Klein: intralayer bonds only
    "ss_iso": (0.0, 0.0, 18.5),          # S-S: isotropic derivative only
    "ss_aniso": (0.0, 18.5, 0.0),        # S-S: anisotropic derivative only
    "ss_static": (6.3, 0.0, 0.0),        # S-S: static anisotropy only (bond-rotation term)
    "ss_mos": (6.273, -7.314, 18.549),   # S-S = Mo-S values
    "ss_mix": (6.3, 18.5, 18.5),
}
CUT = {"MoS": 2.8, "MoMo": 3.6, "SS_inter": 4.2}   # A (MoS ~2.41, MoMo ~3.16-3.18, interlayer S-S ~3.4-3.6)


def mic(dv: np.ndarray, cell: np.ndarray) -> np.ndarray:
    f = dv @ np.linalg.inv(cell)
    f -= np.round(f)
    return f @ cell


def find_bonds(symbols, pos, cell, dec):
    """Return dict type -> (i, j, Bvec, w) with Bvec = r_j - r_i over ALL periodic images within the cutoff (small
    cells: one atom pair has several bonded images; same-atom images count too). Pairs are ordered: a bond between two
    atoms of the same kind (Mo-Mo) is listed from both ends and carries weight 1/2 (its contribution is even under
    swapping the ends: dalpha/dB is odd in B and so is u_j - u_i)."""
    sym = np.asarray(symbols)
    A = np.asarray(cell)
    lat_len = np.linalg.norm(A[:2], axis=1)
    reach = [int(np.ceil(max(CUT.values()) / L)) + 1 for L in lat_len]
    shifts = np.array([i * A[0] + j * A[1] for i in range(-reach[0], reach[0] + 1) for j in range(-reach[1], reach[1] + 1)])

    def pairs(ia, ib, cut, same_layer, weight):
        I, J, B = [], [], []
        ib = np.asarray(ib)
        for i in ia:
            dv0 = mic(pos[ib] - pos[i], A)                               # (nb, 3)
            if same_layer is not None:
                ok_l = (dec.layer[ib] == dec.layer[i]) if same_layer else (dec.layer[ib] != dec.layer[i])
            else:
                ok_l = np.ones(len(ib), bool)
            dv = dv0[:, None, :] + shifts[None, :, :]                     # (nb, ns, 3)
            r = np.linalg.norm(dv, axis=2)
            ok = (r < cut) & (r > 1e-6) & ok_l[:, None]
            jj, ss = np.nonzero(ok)
            I.extend([i] * len(jj)), J.extend(ib[jj]), B.extend(dv[jj, ss])
        return np.array(I, int), np.array(J, int), np.array(B).reshape(-1, 3), weight

    M = np.where(np.isin(sym, rc.METALS))[0]
    X = np.where(np.isin(sym, rc.CHALCOGENS))[0]
    out = {"MoS": pairs(M, X, CUT["MoS"], True, 1.0), "MoMo": pairs(M, M, CUT["MoMo"], True, 0.5)}
    out["SS_inter"] = pairs(X[dec.layer[X] == 0], X[dec.layer[X] == 1], CUT["SS_inter"], False, 1.0)
    return out


def dalpha_dB(Bvec: np.ndarray, params) -> np.ndarray:
    """(nb, 3, 3, 3): d alpha_ij / d B_k for every bond."""
    d_aniso, dd_aniso, d_iso = params
    r = np.linalg.norm(Bvec, axis=1)
    b = Bvec / r[:, None]
    I = np.eye(3)
    t1 = (d_iso / 3.0) * np.einsum("ij,nk->nijk", I, b)
    t2 = dd_aniso * np.einsum("nij,nk->nijk", np.einsum("ni,nj->nij", b, b) - I / 3.0, b)
    t3 = (d_aniso / r)[:, None, None, None] * (np.einsum("ik,nj->nijk", I, b) + np.einsum("jk,ni->nijk", I, b)
                                               - 2.0 * np.einsum("ni,nj,nk->nijk", b, b, b))
    return t1 + t2 + t3


def raman_tensors(bonds, U: np.ndarray, params_by_type: dict) -> np.ndarray:
    """U (n_modes, n_atoms, 3) displacement patterns -> R (n_modes, 3, 3)."""
    R = np.zeros((U.shape[0], 3, 3))
    for typ, (i, j, B, w) in bonds.items():
        p = params_by_type.get(typ)
        if p is None or len(i) == 0:
            continue
        D = dalpha_dB(B, p)                         # (nb, 3, 3, 3)
        dU = U[:, j, :] - U[:, i, :]                # (nm, nb, 3)
        R += w * np.einsum("bijk,mbk->mij", D, dU)
    return R


def collinear_avg(R: np.ndarray, nphi: int = 72) -> np.ndarray:
    phi = np.linspace(0, np.pi, nphi, endpoint=False)
    e = np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1)
    amp = np.einsum("pi,mij,pj->mp", e, R, e)
    return (amp ** 2).mean(1)


def crossed_avg(R: np.ndarray, nphi: int = 72) -> np.ndarray:
    phi = np.linspace(0, np.pi, nphi, endpoint=False)
    e = np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1)
    ep = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], 1)
    amp = np.einsum("pi,mij,pj->mp", ep, R, e)
    return (amp ** 2).mean(1)


def interlayer_pairs(symbols, pos, cell, dec):
    """(top metal indices, paired bottom metal indices): laterally nearest bottom metal under each top metal."""
    sym = np.asarray(symbols)
    Mm = np.isin(sym, rc.METALS)
    top, bot = np.where(Mm & (dec.layer == 1))[0], np.where(Mm & (dec.layer == 0))[0]
    A = np.asarray(cell)
    pair = []
    for t in top:
        dv = mic(pos[bot] - pos[t], A)
        pair.append(bot[np.argmin(np.linalg.norm(dv[:, :2], axis=1))])
    return top, np.array(pair, int)


def interlayer_character(U: np.ndarray, top: np.ndarray, pair: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """U (n_modes, n_atoms, 3) -> (il_slide, il_breath) per mode."""
    a = (U[:, top] - U[:, pair]) / 2
    s = (U[:, top] + U[:, pair]) / 2
    tot = (a ** 2).sum((1, 2)) + (s ** 2).sum((1, 2))
    return (a[..., :2] ** 2).sum((1, 2)) / tot, (a[..., 2] ** 2).sum(1) / tot


def bose_factor(f_cm1: np.ndarray, T: float = 300.0) -> np.ndarray:
    x = 1.4387769 * f_cm1 / T                       # hc/kB = 1.4388 cm K
    return (1.0 / np.expm1(x) + 1.0) / f_cm1


def run(d: dict, args) -> dict:
    t0 = time.time()
    _, to_cm = rc.units()
    dec = rc.decompose(d["symbols"], d["positions"], d["cell"], args.max_plane_spread)
    fc, _ = rc.asr_symmetrize(d["fc"])
    ops = rc.space_group_ops(d["symbols"], d["positions"], d["cell"], args.symprec)
    fc = rc.symmetrize_by_ops(fc, ops)
    fc, _ = rc.asr_symmetrize(fc)
    gm = rc.gamma_modes(fc, d["masses"], args.degeneracy_tol)
    rows = rc.character(gm, dec)
    n = len(d["symbols"])
    bonds = find_bonds(d["symbols"], np.asarray(d["positions"]), np.asarray(d["cell"]), dec)
    nb = {k: len(v[0]) for k, v in bonds.items()}
    keep = [k for k, r in enumerate(rows) if 0.0 < np.mean(r["freqs_thz"]) * to_cm < args.max_cm1 and r["acoustic"] < 0.5]
    modes = [m for k in keep for m in rows[k]["modes"]]
    U = (gm.evecs[:, modes].T.reshape(len(modes), n, 3) / np.sqrt(gm.masses)[None, :, None])
    f_cm = gm.freqs_thz[modes] * to_cm
    top, pair = interlayer_pairs(d["symbols"], np.asarray(d["positions"]), np.asarray(d["cell"]), dec)
    sl_m, br_m = interlayer_character(U, top, pair)

    def per_set_sum(x):
        out, pos = [], 0
        for k in keep:
            m = len(rows[k]["modes"])
            out.append(x[pos:pos + m].sum())
            pos += m
        return np.array(out)

    il_slide = per_set_sum(sl_m) / np.array([len(rows[k]["modes"]) for k in keep])
    il_breath = per_set_sum(br_m) / np.array([len(rows[k]["modes"]) for k in keep])
    res_rows = []
    inten = {}
    for name, ss in SS_SETS.items():
        params = {"MoS": KLEIN["MoS"], "MoMo": KLEIN["MoMo"], "SS_inter": ss}
        R = raman_tensors(bonds, U, params)
        I_mode = collinear_avg(R) * bose_factor(f_cm)
        per_set = per_set_sum(I_mode)
        per_set_x = per_set_sum(crossed_avg(R) * bose_factor(f_cm))
        f_set = np.array([np.mean(rows[k]["freqs_thz"]) * to_cm for k in keep])
        win = (f_set >= 5.0) & (f_set < 60.0)   # measurable window: Raman filters cut below ~5 cm-1, where (n+1)/w diverges
        ref = per_set[win].max() if np.any(win) and per_set[win].max() > 0 else 1.0
        inten[name] = per_set / ref
        inten["x_" + name] = per_set_x / ref
        n_fu = int(np.isin(np.asarray(d["symbols"]), rc.METALS).sum())
        inten["abs_" + name] = per_set / n_fu          # per formula unit: comparable between cells, same parameter set
    for idx, k in enumerate(keep):
        r = rows[k]
        res_rows.append({"freq_cm1": float(np.mean(r["freqs_thz"]) * to_cm), "degeneracy": len(r["modes"]),
                         "shear": float(r["shear"]), "breathing": float(r["breathing"]), "folded": float(r["folded"]),
                         "A1'+": float(r["A1'+"]), "E'+": float(r["E'+"]),
                         "il_slide": float(il_slide[idx]), "il_breath": float(il_breath[idx]),
                         **{f"I_{name}": float(inten[name][idx]) for name in SS_SETS},
                         **{f"Iabs_{name}": float(inten["abs_" + name][idx]) for name in SS_SETS},
                         **{f"Ix_{name}": float(inten["x_" + name][idx]) for name in SS_SETS}})
    return {"id": d["id"], "n_atoms": n, "n_bonds": nb, "ss_sets": SS_SETS, "klein": KLEIN, "cutoffs": CUT,
            "seconds": time.time() - t0, "rows": res_rows}


def write(res: dict) -> Path:
    out = rc.RESULTS / res["id"]
    out.mkdir(parents=True, exist_ok=True)
    rc.write_json(out / "raman_bpm.json", res)
    cols = list(res["rows"][0].keys()) if res["rows"] else []
    with open(out / "raman_bpm.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--dft", nargs="*", default=[])
    ap.add_argument("--symprec", type=float, default=1e-3)
    ap.add_argument("--degeneracy-tol", type=float, default=1e-6)
    ap.add_argument("--max-plane-spread", type=float, default=0.5)
    ap.add_argument("--max-cm1", type=float, default=450.0)
    ap.add_argument("--show-below", type=float, default=60.0)
    args = ap.parse_args()
    items = [load_model_run(Path(r) if Path(r).is_absolute() else (Path.cwd() / r if (Path.cwd() / r).exists()
                                                                    else rc.RAMAN_ROOT / r)) for r in args.runs]
    items += [load_dft_ref(s) for s in args.dft]
    for d in items:
        res = run(d, args)
        out = write(res)
        print(f"{res['id']}: bonds {res['n_bonds']}  ({res['seconds']:.0f} s) -> {out.relative_to(rc.RAMAN_ROOT)}")
        names = list(SS_SETS)
        print("    cm-1  deg shear breath | " + " ".join(f"{n[:9]:>9s}" for n in names))
        for r in res["rows"]:
            if r["freq_cm1"] < args.show_below and max(r[f"I_{n}"] for n in names) > 0.02:
                print(f"  {r['freq_cm1']:6.1f}  {r['degeneracy']:3d} {r['shear']:5.2f} {r['breathing']:6.2f} | "
                      + " ".join(f"{r[f'I_{n}']:9.3f}" for n in names))
        hi = [r for r in res["rows"] if r["freq_cm1"] > 350]
        for r in sorted(hi, key=lambda r: -r["I_intra"])[:3]:
            a1, e2 = r["A1'+"], r["E'+"]
            print(f"  high {r['freq_cm1']:6.1f} x{r['degeneracy']}  A1'+ {a1:.2f} E'+ {e2:.2f}  I_intra(rel. low max) {r['I_intra']:.3g}")


if __name__ == "__main__":
    main()
