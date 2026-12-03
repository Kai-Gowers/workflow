#!/usr/bin/env python3
"""Rigid-slide scan of a twisted (moire) bilayer cell: bare-PBE, grid-tight single points (2026-12-01).

Purpose: the fine-tuned Nequix models get the sign of the twisted Gamma shear wrong (MoS2 m1: rigid-slide stiffness
-0.68 meV/A^4 vs DFT +0.59). Averaging the model's own untwisted registry landscape over the registries m1 samples
gives ~0 (+0.18), so the error is in how misaligned (twisted) layers interact, which the untwisted registry x gap scan
(scripts/registry_gap_scan6.py) never shows the model. These configurations give energy/force/stress labels for
exactly that: the top layer of the relaxed twisted cell slid rigidly against the bottom one.

Geometry: FINAL_RESULTS_TWISTED/<name>/POSCAR (PBE+D3 relaxed). The sliding landscape of a commensurate twisted cell
is periodic on the union of the two layer lattices (hexagonal, a/sqrt(7) = 1.18 A for m1), so the slides cover one
irreducible patch of it: along the shortest union vector (to the bridge point at half of it) and toward the two
inequivalent hollow points (|d| = a_u/sqrt(3)), plus small +-slides for the curvature at d=0, two gap offsets, and a
control (whole bilayer shifted: the energy must not change; measures the egg-box error of the settings).

Settings = the registry scan's (common/staticpoint_templates_registry_scan/INCAR: bare PBE, LREAL=.FALSE., ADDGRID,
EDIFF 1E-8, ISYM=0, ISIF=2) with a Gamma n x n x 1 mesh at the scan's k density (21 at 3.15 A -> n = 9 for m1).
One resumable SLURM job per cell (the scan's host-local bat header), run dir bilayer_examples_twisted_slide/<name>/.

  python3 scripts/twisted_slide_scan.py MoS2_twist_m1_near0 --dry-run
  python3 scripts/twisted_slide_scan.py MoS2_twist_m1_near0 --build
  python3 scripts/twisted_slide_scan.py MoS2_twist_m1_near0 --submit
  python3 scripts/twisted_slide_scan.py MoS2_twist_m1_near0 --status
"""
import argparse
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_gap_scan import TEMPLATES, WORKFLOW_ROOT, read_poscar, split_layers, write_poscar  # noqa: E402

SOURCE = WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED"
OUT_ROOT = WORKFLOW_ROOT / "bilayer_examples_twisted_slide"
POTCAR_SRC = WORKFLOW_ROOT / "bilayer_examples_registry_scan6" / "MoS2_bilayer_2H" / "u0.000_v0.000_dz+0.00" / "POTCAR"
K_DENSITY_A = 21 * 3.155  # registry scan: 21x21x1 on the 1x1 cell
WALLTIME = "12:00:00"


def layer_vectors(pos, cell, mask, metal):
    """In-plane nearest-neighbour metal-metal vectors of one layer (all six), A."""
    P = pos[mask & metal][:, :2]
    out = []
    for i, j in itertools.product(range(len(P)), repeat=2):
        for n1, n2 in itertools.product(range(-1, 2), repeat=2):
            d = P[j] - P[i] + n1 * cell[0, :2] + n2 * cell[1, :2]
            if 0.1 < np.linalg.norm(d) < 1.2 * np.linalg.norm(P[0] - P[0] + cell[0, :2]) / math.sqrt(len(P)) + 0.5:
                out.append(d)
    out = np.array(out)
    L = np.linalg.norm(out, axis=1)
    return out[np.abs(L - L.min()) < 1e-2]


def union_vector(pos, cell, top, metal):
    bv, tv = layer_vectors(pos, cell, ~top, metal), layer_vectors(pos, cell, top, metal)
    cands = np.array([b + s * t for b in bv for t in tv for s in (1, -1)])
    cands = cands[np.linalg.norm(cands, axis=1) > 1e-3]
    u = cands[np.linalg.norm(cands, axis=1).argmin()]
    return u, float(np.linalg.norm(bv[0])), float(np.linalg.norm(tv[0]))


def rot(v, deg):
    t = math.radians(deg)
    return np.array([math.cos(t) * v[0] - math.sin(t) * v[1], math.sin(t) * v[0] + math.cos(t) * v[1]])


def config_list(u):
    """(tag, in-plane slide of the top layer (2,), dz, whole_bilayer)"""
    au = np.linalg.norm(u)
    e_a = u / au                      # along the union vector -> bridge point at au/2
    e_k = rot(e_a, 30.0)              # toward hollow point K at au/sqrt(3)
    e_kp = rot(e_a, 90.0)             # toward the inequivalent hollow K'
    hollow = au / math.sqrt(3)
    cfgs = [("ref", np.zeros(2), 0.0, False)]
    for d in (-0.10, 0.05, 0.10, 0.20, 0.30, 0.45, au / 2):
        cfgs.append((f"a{d:+.3f}", d * e_a, 0.0, False))
    for name, e in (("k", e_k), ("kp", e_kp)):
        for d in (0.10, 0.25, 0.45, hollow):
            cfgs.append((f"{name}{d:+.3f}", d * e, 0.0, False))
    for dz in (-0.10, 0.10):
        cfgs.append((f"dz{dz:+.2f}", np.zeros(2), dz, False))
    cfgs.append(("ctrl_whole_a+0.100", 0.10 * e_a, 0.0, True))
    return cfgs, dict(e_a=e_a.tolist(), e_k=e_k.tolist(), e_kp=e_kp.tolist(), a_union_A=au, hollow_A=hollow)


def setup(name, dry_run):
    comment, cell, species, counts, pos = read_poscar(SOURCE / name / "POSCAR")
    top, gap = split_layers(pos)
    sym = [s for s, n in zip(species, counts) for _ in range(n)]
    metal = np.array([s in ("Mo", "W") for s in sym])
    u, ab, at = union_vector(pos, cell, top, metal)
    cfgs, geo = config_list(u)
    a_m = float(np.linalg.norm(cell[0]))
    nk = math.ceil(K_DENSITY_A / a_m)
    print(f"{name}: {len(sym)} atoms ({int(top.sum())} top), moire a {a_m:.3f} A, layer a {ab:.4f}/{at:.4f} A, "
          f"union lattice a_u {geo['a_union_A']:.4f} A (bridge {geo['a_union_A'] / 2:.3f}, hollow {geo['hollow_A']:.3f} A), "
          f"k-mesh Gamma {nk} {nk} 1, {len(cfgs)} configs")
    for t, d, dz, whole in cfgs:
        print(f"   {t:<22} slide ({d[0]:+.4f}, {d[1]:+.4f}) |d| {np.linalg.norm(d):.3f} A  dz {dz:+.2f}" + ("  [whole bilayer]" if whole else ""))
    if dry_run:
        return None
    if not TEMPLATES.exists():
        sys.exit(f"missing {TEMPLATES}")
    titles = re.findall(r"TITEL\s*=\s*PAW_PBE\s+(\S+)", POTCAR_SRC.read_text())
    if [t.split("_")[0] for t in titles] != species:
        sys.exit(f"POTCAR {titles} does not match POSCAR species {species}")
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    kp = f"Automatic mesh\n0\nGamma\n{nk} {nk} 1\n0 0 0\n"
    for t, d, dz, whole in cfgs:
        wd = out / t
        wd.mkdir(exist_ok=True)
        p = pos.copy()
        sel = np.ones(len(p), bool) if whole else top
        p[sel, :2] += d
        p[sel, 2] += dz
        write_poscar(wd / "POSCAR", f"{comment} | {'whole bilayer' if whole else 'top layer'} slid ({d[0]:+.4f},{d[1]:+.4f}) dz {dz:+.2f} A",
                     cell, species, counts, p)
        shutil.copy2(TEMPLATES / "INCAR", wd / "INCAR")
        (wd / "KPOINTS").write_text(kp)
        shutil.copy2(POTCAR_SRC, wd / "POTCAR")
    head = (TEMPLATES / "bat").read_text()
    head = re.sub(r"#SBATCH -t .*", f"#SBATCH -t {WALLTIME}", head)
    head = re.sub(r"#SBATCH -J .*", "#SBATCH -J twisted_slide", head)
    loop = (
        "\n# --- twisted rigid-slide configurations (scripts/twisted_slide_scan.py; resumable) ---\n"
        "for d in " + " ".join(t for t, *_ in cfgs) + "; do\n"
        '  if [ -s "$d/vasprun.xml" ] && grep -q "</modeling>" "$d/vasprun.xml"; then continue; fi\n'
        '  echo "=== $d  $(date)"\n'
        '  ( cd "$d" && ${VASP_RUN:-mpirun $VASP_PATH/vasp_std} > vasp.out 2>&1 )\n'
        "done\n"
        'echo "=== all done  $(date)"\n'
    )
    (out / "bat").write_text(head + loop)
    meta = dict(cell=name, source_poscar=str((SOURCE / name / "POSCAR").relative_to(WORKFLOW_ROOT)), gap_A=float(gap),
                top_layer_atoms=[int(i) for i in np.where(top)[0]], kpoints=[nk, nk, 1], **geo,
                configs=[dict(tag=t, slide_A=[float(d[0]), float(d[1])], dz_A=dz, whole_bilayer=whole) for t, d, dz, whole in cfgs],
                templates=str(TEMPLATES.relative_to(WORKFLOW_ROOT)), potcar=" ".join(titles), jobs=[])
    old = out / "scan.json"
    if old.exists():
        meta["jobs"] = json.loads(old.read_text()).get("jobs", [])
    old.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out.relative_to(WORKFLOW_ROOT)}/ ({len(cfgs)} configs + bat + scan.json)")
    return out


def submit(out):
    r = subprocess.run(["sbatch", "--parsable", f"--job-name=slide-{out.name}", "bat"], cwd=out,
                       capture_output=True, text=True, check=True)
    jid = r.stdout.strip().split(";")[0]
    meta = json.loads((out / "scan.json").read_text())
    meta["jobs"].append(jid)
    (out / "scan.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"submitted job {jid}")


def status(name):
    out = OUT_ROOT / name
    meta = json.loads((out / "scan.json").read_text())
    e = {}
    for c in meta["configs"]:
        osz = out / c["tag"] / "OSZICAR"
        vr = out / c["tag"] / "vasprun.xml"
        if vr.exists() and "</modeling>" in vr.read_text()[-2000:]:
            m = re.findall(r"E0=\s*(\S+)", osz.read_text())
            e[c["tag"]] = float(m[-1])
    print(f"{name}: {len(e)}/{len(meta['configs'])} done, jobs {meta['jobs']}")
    if "ref" in e:
        for t, v in e.items():
            print(f"   {t:<22} E-E_ref {(v - e['ref']) * 1e3:+9.3f} meV")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--build", action="store_true")
    g.add_argument("--submit", action="store_true", help="build + sbatch")
    g.add_argument("--status", action="store_true")
    a = ap.parse_args()
    for name in a.cells:
        if a.status:
            status(name)
            continue
        out = setup(name, a.dry_run)
        if a.submit and out is not None:
            submit(out)


if __name__ == "__main__":
    main()
