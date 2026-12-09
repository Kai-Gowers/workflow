#!/usr/bin/env python3
"""Reconstruction-ingredients check (2026-12-09): does the model get the two quantities that decide whether a
small-angle MoS2 bilayer forms 3R-like domains?

  1. stacking energy landscape (GSFE): bilayer energy vs rigid top-layer registry shift, model vs the DFT
     registry scan (bilayer_examples_registry_scan6/MoS2_bilayer_3R, bare PBE, grid-tight). Reported at the
     scan gap (dz=0) and with the gap relaxed per registry (parabola in dz), bare and + D3 (D3 added identically).
  2. in-plane stiffness of a MoS2 monolayer: C11, C12, C66 from energy vs small homogeneous strains (atoms relaxed),
     model (+D3) vs PBE+D3 VASP (same strains, grid-tight static settings + IBRION=2).

Domain formation is set by GSFE barrier vs in-plane (mainly shear) stiffness, so the key output is the ratio
(barrier / C66) model vs DFT. Note: the registry scan is part of the v7_cotrain_regonly_mae training data.

Subcommands (model parts from the nequix uv env: cd ../nequix && uv run python ../workflow/scripts/reconstruction_check.py ...):
  setup-dft <run_root>          write strained-monolayer VASP dirs + one SLURM loop script (submit it yourself)
  model <run_root>              model GSFE on the scan structures + model elastic constants -> <run_root>/model.json
  analyze <run_root> [--out f]  DFT GSFE (vasprun) + DFT elastic (vasprun) + model.json -> comparison json + table
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKFLOW = Path(__file__).resolve().parents[1]
SCAN = WORKFLOW / "bilayer_examples_registry_scan6" / "MoS2_bilayer_3R"
MONO = WORKFLOW / "FINAL_RESULTS_HEALTHY" / "MoS2" / "POSCAR"
MODEL = WORKFLOW.parent / "nequix" / "checkpoints" / (
    "nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx")
EVA2_TO_NM = 16.0218  # eV/A^2 -> N/m (J/m^2)

STRAINS = {"zero": (0.0, 0.0, 0.0)}
for s in (-0.01, -0.005, 0.005, 0.01):
    STRAINS[f"uni{s:+.3f}"] = (s, 0.0, 0.0)      # (exx, eyy, gamma_xy engineering)
    STRAINS[f"bi{s:+.3f}"] = (s, s, 0.0)
    STRAINS[f"shear{s:+.3f}"] = (0.0, 0.0, s)

INCAR = """# reconstruction_check.py (2026-12-09): strained MoS2 monolayer, PBE+D3, grid-tight, ions relaxed, cell fixed
PREC = Accurate
ENCUT = 520
EDIFF = 1E-8
ISMEAR = 0
SIGMA = 0.05
LREAL = .FALSE.
ADDGRID = .TRUE.
ALGO = Normal
NELM = 200
IBRION = 2
NSW = 100
ISIF = 2
EDIFFG = -1E-3
ISYM = 0
IVDW = 12
KPAR = 7
NCORE = 6
LWAVE = .FALSE.
LCHARG = .FALSE.
"""
KPOINTS = "Automatic mesh\n0\nGamma\n21 21 1\n0 0 0\n"
BAT = """#!/bin/bash
#SBATCH -A m5370
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 2:00:00
#SBATCH -J recon-elastic
#SBATCH -o slurm-%j.out
# loops over the strain dirs, skips finished ones (resumable)
module load vasp/6.6.1-cpu
export OMP_NUM_THREADS=6 OMP_PLACES=threads OMP_PROC_BIND=spread
ulimit -s unlimited
cd "$SLURM_SUBMIT_DIR"
for d in */; do
  d=${d%/}; [ -f "$d/INCAR" ] || continue
  grep -q "</modeling>" "$d/vasprun.xml" 2>/dev/null && { echo "skip $d"; continue; }
  echo "run $d $(date)"; (cd "$d" && srun -n 21 -c 12 --cpu-bind=cores vasp_std > vasp.out 2>&1)
done
echo "done $(date)"
"""


def strained(atoms, exx, eyy, gxy):
    F = np.eye(3)
    F[0, 0] += exx
    F[1, 1] += eyy
    F[0, 1] = F[1, 0] = gxy / 2
    a = atoms.copy()
    a.set_cell(atoms.cell[:] @ F, scale_atoms=True)
    return a


def fit_elastic(rows, area0):
    """rows: list of (exx, eyy, gxy, E). E/A0 = E0/A0 + s.e + 1/2 (C11 exx^2 + C11 eyy^2 + 2 C12 exx eyy + C66 g^2)
    (hexagonal 2D). Fitted per family so each is independent: uni -> C11, bi -> 2(C11+C12), shear -> C66."""
    out = {}
    e0 = [r[3] for r in rows if r[:3] == (0.0, 0.0, 0.0)][0]
    for fam, idx, fac in (("uni", 0, 1.0), ("bi", 0, 2.0), ("shear", 2, 1.0)):
        pts = [(r[idx], r[3]) for r in rows if (fam == "uni" and r[1] == 0 and r[2] == 0 and r[0] != 0)
               or (fam == "bi" and r[0] == r[1] != 0) or (fam == "shear" and r[2] != 0)]
        x = np.array([0.0] + [p[0] for p in pts]); y = (np.array([e0] + [p[1] for p in pts]) - e0) / area0
        c2, c1, _ = np.polyfit(x, y, 2)
        out[fam] = 2 * c2 / fac * EVA2_TO_NM
    C11 = out["uni"]; C12 = out["bi"] - C11
    return dict(C11=C11, C12=C12, C66=out["shear"], C66_from_C11_C12=(C11 - C12) / 2,
                note="N/m; bi family gives C11+C12")


def scan_configs():
    cfgs = {}
    for d in sorted(SCAN.glob("u*_v*_dz*")):
        u, v, dz = d.name.split("_")
        cfgs[d.name] = (float(u[1:]), float(v[1:]), float(dz[2:]), d)
    return cfgs


def gsfe_tables(E, d3):
    """E, d3: {cfg: energy}. Returns per-registry (u,v): E at dz=0 and E at the dz-relaxed gap, bare and +D3,
    all relative to the lowest registry."""
    reg = {}
    for name, (u, v, dz, _) in scan_configs().items():
        if name not in E:
            continue
        reg.setdefault((u, v), []).append((dz, E[name], d3[name]))
    res = {}
    for key in ("bare", "d3"):
        fixed, relaxed = {}, {}
        for uv, pts in reg.items():
            pts = sorted(p for p in pts if p[0] <= 0.6)
            dz = np.array([p[0] for p in pts]); e = np.array([p[1] + (p[2] if key == "d3" else 0.0) for p in pts])
            fixed[uv] = float(e[np.argmin(np.abs(dz))])
            if len(dz) >= 4:
                c = np.polyfit(dz, e, 3)
                g = np.linspace(dz.min(), dz.max(), 2001)
                relaxed[uv] = float(np.polyval(c, g).min())
        for tag, tab in (("fixed_gap", fixed), ("relaxed_gap", relaxed)):
            m = min(tab.values())
            res[f"{key}_{tag}"] = {f"{u:.3f},{v:.3f}": (val - m) * 1e3 for (u, v), val in sorted(tab.items())}
    return res


def cmd_setup_dft(root: Path):
    from ase.io import read, write
    root.mkdir(parents=True, exist_ok=True)
    mono = read(MONO)
    potcar = (SCAN / "u0.000_v0.000_dz+0.00" / "POTCAR").read_bytes()
    for name, (exx, eyy, g) in STRAINS.items():
        d = root / "dft" / name
        d.mkdir(parents=True, exist_ok=True)
        write(d / "POSCAR", strained(mono, exx, eyy, g), format="vasp", direct=True, sort=False)
        (d / "INCAR").write_text(INCAR); (d / "KPOINTS").write_text(KPOINTS); (d / "POTCAR").write_bytes(potcar)
    (root / "dft" / "bat").write_text(BAT)
    print(f"wrote {len(STRAINS)} dirs under {root/'dft'}; submit: cd {root/'dft'} && sbatch bat")


def cmd_model(root: Path):
    from ase.io import read
    from ase.optimize import BFGS
    sys.path.insert(0, str(WORKFLOW.parent / "nequix" / "explicit_dispersion"))
    from d3 import NequixD3Calculator, d3_efs
    from nequix.calculator import NequixCalculator
    bare = NequixCalculator(model_path=str(MODEL), backend="jax", use_kernel=False)
    full = NequixD3Calculator(NequixCalculator(model_path=str(MODEL), backend="jax", use_kernel=False))
    # 1. GSFE on the scan structures (inputs of the static DFT runs)
    E, D3 = {}, {}
    for name, (_, _, _, d) in scan_configs().items():
        at = read(d / "POSCAR"); at.calc = bare
        E[name] = float(at.get_potential_energy()); D3[name] = float(d3_efs(at)["energy"])
    # 2. elastic: strained monolayer, ions relaxed, model + D3 (as production)
    mono = read(MONO); rows = []
    for name, (exx, eyy, g) in STRAINS.items():
        at = strained(mono, exx, eyy, g); at.calc = full
        BFGS(at, logfile=None).run(fmax=1e-4, steps=500)
        rows.append((exx, eyy, g, float(at.get_potential_energy())))
    out = dict(gsfe_E_bare=E, gsfe_D3=D3, elastic_rows=rows)
    (root / "model.json").write_text(json.dumps(out, indent=1))
    print("wrote", root / "model.json")


def cmd_analyze(root: Path, out_path):
    from ase.io import read
    sys.path.insert(0, str(WORKFLOW.parent / "nequix" / "explicit_dispersion"))
    m = json.loads((root / "model.json").read_text())
    # DFT GSFE: bare PBE energies from the scan; D3 term identical to the model's (same structures)
    E_dft = {n: float(read(d / "vasprun.xml").get_potential_energy()) for n, (_, _, _, d) in scan_configs().items()
             if (d / "vasprun.xml").exists()}
    g_dft = gsfe_tables(E_dft, m["gsfe_D3"]); g_mod = gsfe_tables(m["gsfe_E_bare"], m["gsfe_D3"])
    cell = read(SCAN / "u0.000_v0.000_dz+0.00" / "POSCAR").cell
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    mono = read(MONO); area0 = float(np.linalg.norm(np.cross(mono.cell[0], mono.cell[1])))
    el_mod = fit_elastic([tuple(r) for r in m["elastic_rows"]], area0)
    rows = []
    for name, (exx, eyy, g) in STRAINS.items():
        v = root / "dft" / name / "vasprun.xml"
        if v.exists():
            rows.append((exx, eyy, g, float(read(v, index=-1).get_potential_energy())))
    el_dft = fit_elastic(rows, area0) if len(rows) == len(STRAINS) else None
    print(f"GSFE (meV per {area:.2f} A^2 cell, rel. to the lowest registry); keys u,v")
    res = dict(area_cell_A2=area, gsfe={}, elastic=dict(model=el_mod, dft=el_dft))
    for key in ("bare_fixed_gap", "bare_relaxed_gap", "d3_fixed_gap", "d3_relaxed_gap"):
        dm, dd = g_mod[key], g_dft[key]
        ks = sorted(set(dm) & set(dd))
        a = np.array([dm[k] for k in ks]); b = np.array([dd[k] for k in ks])
        res["gsfe"][key] = dict(model=dm, dft=dd, rmse_meV=float(np.sqrt(((a - b) ** 2).mean())),
                                max_model_meV=float(a.max()), max_dft_meV=float(b.max()),
                                ratio_max=float(a.max() / b.max()))
        print(f"  {key:17s}: max (AA) model {a.max():6.2f} DFT {b.max():6.2f} meV  ratio {a.max()/b.max():.3f}  "
              f"RMSE {np.sqrt(((a-b)**2).mean()):.2f} meV")
        if key == "d3_relaxed_gap":
            for k in ks:
                print(f"      {k}: model {dm[k]:6.2f}  DFT {dd[k]:6.2f}")
    print("elastic (N/m)  model:", {k: round(v, 2) for k, v in el_mod.items() if k != "note"})
    if el_dft:
        print("elastic (N/m)  DFT  :", {k: round(v, 2) for k, v in el_dft.items() if k != "note"})
        g = res["gsfe"]["d3_relaxed_gap"]
        r = (g["max_model_meV"] / el_mod["C66"]) / (g["max_dft_meV"] / el_dft["C66"])
        res["reconstruction_ratio_model_over_dft"] = r
        print(f"(GSFE max / C66) model / DFT = {r:.3f}   (<1: model under-drives reconstruction)")
    else:
        print(f"DFT elastic incomplete ({len(rows)}/{len(STRAINS)} strains)")
    if out_path:
        Path(out_path).write_text(json.dumps(res, indent=1)); print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup-dft", "model", "analyze"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out")
    a = ap.parse_args()
    {"setup-dft": lambda: cmd_setup_dft(a.root), "model": lambda: cmd_model(a.root),
     "analyze": lambda: cmd_analyze(a.root, a.out)}[a.cmd]()
