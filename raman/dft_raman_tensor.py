#!/usr/bin/env python3
"""DFT Raman tensors of the untwisted MoS2 bilayers (3R, 2H), to calibrate the unknown interlayer S-S bond-polarizability
parameters of raman_intensity.py (2026-12-10). Plain ground-state DFT, no DFPT:

  1. Gamma modes from the DFT force constants (FINAL_RESULTS_HEALTHY/MoS2_bilayer_{3R,2H}).
  2. For each selected mode, displace the atoms by +-c along it (u_i = c e_i / sqrt(m_i), c = mass-weighted amplitude).
  3. At each geometry VASP LEPSILON = linear response of the electrons to an electric field -> clamped-ion eps_inf
     (the atom displacements stay finite differences). LCALCEPS (finite field, Berry phase) was tried first and diverges
     in this vacuum slab: the field along z needs a Berry phase over a single k-point string (2026-12-10).
  4. alpha = V (eps - 1) / (4 pi) [A^3, same units as the BPM]; Raman tensor dalpha/dQ = (alpha(+c) - alpha(-c)) / (2c).
     Only in-plane components (xx, yy, xy) are used: the slab's eps_zz in a supercell with vacuum is a series combination
     with the vacuum, not the sheet's own response.
  5. Fit the three S-S parameters (al-ap, al'-ap', 2ap'+al') by linear least squares so that the BPM tensors (Klein Mo-S,
     Mo-Mo fixed) reproduce the DFT in-plane tensors of the interlayer modes (shear pair + breathing, 3R and 2H).
     The high-frequency A1g-/E2g-like modes are a check of Klein's intralayer parameters (absolute scale).

  nequix/.venv/bin/python raman/dft_raman_tensor.py setup      # writes raman/runs/dft_raman/<stacking>/<case>/
  sbatch raman/runs/dft_raman/<stacking>/run_all.sbatch          # one 1-node job per stacking, loops over its cases
  nequix/.venv/bin/python raman/dft_raman_tensor.py analyze    # -> raman/results/dft_raman_tensor.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WORKFLOW / "relaxation" / "monolayer"))
import raman_common as rc  # noqa: E402
import raman_intensity as ri  # noqa: E402
from analyze import load_dft_ref  # noqa: E402

RUNS = HERE / "runs" / "dft_raman"
STACKINGS = ("MoS2_bilayer_3R", "MoS2_bilayer_2H")
# mass-weighted amplitudes c (A amu^1/2); two for the interlayer modes (linearity check), one for the intralayer ones
AMP_INTER = (0.30, 0.60)   # ~0.017 / 0.034 A per atom for rigid-layer modes
AMP_INTRA = (0.30,)         # ~0.03 A on S for the intralayer modes

INCAR = """# DFT Raman tensor by finite differences (raman/dft_raman_tensor.py): clamped-ion eps_inf by linear response (LEPSILON)
PREC = Accurate
ENCUT = 520
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.01
LREAL = .FALSE.
ADDGRID = .TRUE.
ALGO = Normal
NELM = 200
NSW = 0
IBRION = -1
ISYM = 0
IVDW = 12
LEPSILON = .TRUE.
KPAR = 32
NCORE = 1
LWAVE = .FALSE.
LCHARG = .FALSE.
"""
KPOINTS = "Automatic mesh\n0\nGamma\n24 24 1\n0 0 0\n"
SBATCH = """#!/bin/bash
#SBATCH -A m5370
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 06:00:00
#SBATCH -J raman-dft-{tag}
#SBATCH -o {root}/%x-%j.out
module load vasp/6.6.1-cpu
export OMP_NUM_THREADS=2 OMP_PLACES=threads OMP_PROC_BIND=spread
ulimit -s unlimited
for d in {root}/*/; do
  [ -f "$d/OUTCAR" ] && grep -q "General timing" "$d/OUTCAR" && continue
  cd "$d" && srun -n 64 -c 4 --cpu-bind=cores vasp_std > vasp.log 2>&1
  echo "$(date) done $d"
done
"""


def modes_for(stacking: str) -> dict:
    d = load_dft_ref(f"healthy:{stacking}")
    dec = rc.decompose(d["symbols"], d["positions"], d["cell"], 0.5)
    fc, _ = rc.asr_symmetrize(d["fc"])
    ops = rc.space_group_ops(d["symbols"], d["positions"], d["cell"], 1e-3)
    fc, _ = rc.asr_symmetrize(rc.symmetrize_by_ops(fc, ops))
    gm = rc.gamma_modes(fc, d["masses"], 1e-6)
    rows = rc.character(gm, dec)
    to_cm = rc.units()[1]
    pick = {"shear": max(rows, key=lambda r: r["shear"]), "breathing": max(rows, key=lambda r: r["breathing"]),
            "E2g": max(rows, key=lambda r: r["E'+"]), "A1g": max(rows, key=lambda r: r["A1'+"])}
    out = {"symbols": d["symbols"], "positions": np.asarray(d["positions"]).tolist(),
           "cell": np.asarray(d["cell"]).tolist(), "masses": np.asarray(d["masses"]).tolist(), "modes": []}
    for lab, r in pick.items():
        for j, k in enumerate(r["modes"]):
            out["modes"].append({"label": f"{lab}{j}", "group": lab, "freq_cm1": float(gm.freqs_thz[k] * to_cm),
                                 "evec": gm.evecs[:, k].tolist(),
                                 "amps": list(AMP_INTER if lab in ("shear", "breathing") else AMP_INTRA)})
    return out


def write_poscar(path: Path, symbols, pos, cell, comment: str):
    species = list(dict.fromkeys(symbols))
    order = [i for s in species for i, x in enumerate(symbols) if x == s]
    lines = [comment, "1.0"] + [" ".join(f"{v:.12f}" for v in a) for a in cell]
    lines += [" ".join(species), " ".join(str(symbols.count(s)) for s in species), "Cartesian"]
    lines += [" ".join(f"{v:.12f}" for v in pos[i]) for i in order]
    path.write_text("\n".join(lines) + "\n")


def setup(_):
    from generate_potcar import generate_potcar
    for st in STACKINGS:
        m = modes_for(st)
        root = RUNS / st
        root.mkdir(parents=True, exist_ok=True)
        (root / "modes.json").write_text(json.dumps(m))
        pos0, mass = np.array(m["positions"]), np.array(m["masses"])
        cases = [("ref", np.zeros_like(pos0), None)]
        for md in m["modes"]:
            u = np.array(md["evec"]).reshape(-1, 3) / np.sqrt(mass)[:, None]
            for c in md["amps"]:
                for sgn, s in (("p", 1), ("m", -1)):
                    cases.append((f"{md['label']}_c{c:.2f}_{sgn}", s * c * u, (md["label"], s * c)))
        for name, du, _ in cases:
            d = root / name
            d.mkdir(exist_ok=True)
            write_poscar(d / "POSCAR", m["symbols"], pos0 + du, np.array(m["cell"]), f"{st} {name}")
            if not (d / "POTCAR").exists():
                generate_potcar(d / "POSCAR", d / "POTCAR")
            (d / "INCAR").write_text(INCAR)
            (d / "KPOINTS").write_text(KPOINTS)
        (root / "run_all.sbatch").write_text(SBATCH.format(tag=st.split("_")[-1], root=root))
        print(f"{st}: {len(cases)} cases -> {root}  modes: "
              + ", ".join(f"{x['label']} {x['freq_cm1']:.1f}" for x in m["modes"]))


def read_eps(outcar: Path) -> np.ndarray | None:
    if not outcar.exists():
        return None
    txt = outcar.read_text(errors="ignore")
    blocks = re.findall(r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(including local field effects in DFT\)\s*\n\s*-+\s*\n"
                        r"((?:\s*[-\d.Ee+]+\s+[-\d.Ee+]+\s+[-\d.Ee+]+\s*\n){3})", txt)
    if not blocks:
        return None
    e = np.array([[float(v) for v in l.split()] for l in blocks[-1].strip().splitlines()])
    return (e + e.T) / 2   # eps is symmetric; the ISYM=0 run leaves an antisymmetric residue ~2e-3 (numerical noise)


def analyze(_):
    res = {}
    for st in STACKINGS:
        root = RUNS / st
        m = json.loads((root / "modes.json").read_text())
        V = abs(np.linalg.det(np.array(m["cell"])))
        alpha = lambda e: V * (e - np.eye(3)) / (4 * np.pi)  # noqa: E731
        eps0 = read_eps(root / "ref" / "OUTCAR")
        dft = {}
        for md in m["modes"]:
            ders = []
            for c in md["amps"]:
                ep, em = (read_eps(root / f"{md['label']}_c{c:.2f}_{s}" / "OUTCAR") for s in "pm")
                if ep is None or em is None:
                    ders = None
                    break
                ders.append((alpha(ep) - alpha(em)) / (2 * c))
            if ders is not None:
                dft[md["label"]] = {"freq_cm1": md["freq_cm1"], "group": md["group"], "dalpha_dQ": ders[0].tolist(),
                                    "linearity": (float(np.abs(ders[1] - ders[0]).max() / max(np.abs(ders[0]).max(), 1e-12))
                                                  if len(ders) > 1 else None)}
        res[st] = {"V": V, "eps_ref": None if eps0 is None else eps0.tolist(), "dft": dft, "modes": m}
        print(f"{st}: eps_ref in-plane {None if eps0 is None else np.round(eps0[:2, :2], 4).tolist()}; "
              f"{len(dft)}/{len(m['modes'])} modes complete")
    # BPM tensors per mode, split into intralayer part and the three S-S basis responses (BPM is linear in the params)
    A, b, info = [], [], []
    for st, r in res.items():
        m = r["modes"]
        sym, pos, cell = m["symbols"], np.array(m["positions"]), np.array(m["cell"])
        dec = rc.decompose(sym, pos, cell, 0.5)
        bonds = ri.find_bonds(sym, pos, cell, dec)
        mass = np.array(m["masses"])
        for md in m["modes"]:
            U = (np.array(md["evec"]).reshape(-1, 3) / np.sqrt(mass)[:, None])[None]
            R_in = ri.raman_tensors(bonds, U, {"MoS": ri.KLEIN["MoS"], "MoMo": ri.KLEIN["MoMo"]})[0]
            R_ss = [ri.raman_tensors(bonds, U, {"SS_inter": tuple(np.eye(3)[k])})[0] for k in range(3)]
            r.setdefault("bpm", {})[md["label"]] = {"intra": R_in.tolist(), "ss_basis": [x.tolist() for x in R_ss]}
            if md["label"] in r["dft"] and md["group"] in ("shear", "breathing"):
                T = np.array(r["dft"][md["label"]]["dalpha_dQ"])
                for (i, j) in ((0, 0), (1, 1), (0, 1)):
                    A.append([R_ss[k][i, j] for k in range(3)])
                    b.append(T[i, j] - R_in[i, j])
                    info.append((st, md["label"], i, j))
    fit = None
    if len(b) >= 3:
        A, b = np.array(A), np.array(b)
        p, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = A @ p - b
        fit = {"params_ss": p.tolist(), "rms_resid": float(np.sqrt(np.mean(resid ** 2))),
               "rms_target": float(np.sqrt(np.mean((b) ** 2))), "rank": int(np.linalg.matrix_rank(A)),
               "rows": [{"stacking": s, "mode": l, "ij": [i, j], "target": float(t), "fit": float(f)}
                        for (s, l, i, j), t, f in zip(info, b, A @ p)]}
        print(f"S-S fit (al-ap, al'-ap', 2ap'+al') = {np.round(p, 3).tolist()}  rank {fit['rank']}  "
              f"rms resid {fit['rms_resid']:.4g} vs rms target {fit['rms_target']:.4g}")
        print("  scanned sets for comparison:", {k: v for k, v in ri.SS_SETS.items() if v})
    out = HERE / "results" / "dft_raman_tensor.json"
    rc.write_json(out, {"stackings": res, "fit": fit})
    print(f"-> {out.relative_to(HERE)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("setup", "analyze"))
    a = ap.parse_args()
    {"setup": setup, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
