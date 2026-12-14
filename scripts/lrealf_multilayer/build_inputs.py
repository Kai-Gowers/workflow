#!/usr/bin/env python3
"""LREAL=.FALSE. multilayer-graphene + hBN heterostructure campaign (started 2026-12-11).

Untwisted DFT phonon references run through the standard relax -> phonopy -> postprocess pipeline,
with LREAL = .FALSE. in BOTH the relaxation and the statics (production uses LREAL = Auto in both;
the 2026-11 lrealf redo only changed the statics). Run with ``TWIST_VARIANT=lrealf_ml``.

Systems (user decision 2026-12-11):
  graphene_bilayer_AB        Bernal bilayer (redo of the LREAL=Auto reference)          4 atoms
  graphene_trilayer_ABA      Bernal trilayer                                            6 atoms
  graphene_trilayer_ABC      rhombohedral trilayer                                      6 atoms
  graphene_tetralayer_ABCA   rhombohedral tetralayer                                    8 atoms
  graphene_BN_AB             1x1, C over B + C over hollow (same registry as production) 4 atoms
  graphene_BN_BA             1x1, C over N + C over hollow (same registry as production) 4 atoms
  MoSe2_BN_3on4              aligned 3x3 MoSe2 / 4x4 hBN, M over B                      59 atoms
  WSe2_BN_3on4               aligned 3x3 WSe2  / 4x4 hBN, M over B                      59 atoms
  MoS2_BN_4on5               aligned 4x4 MoS2  / 5x5 hBN, M over B                      98 atoms

In-plane lattice: the refined production monolayer cells in FINAL_RESULTS_HEALTHY/<mat>/POSCAR;
heterostructures use the average supercell length (both layers strained, workflow default).
Starting gaps: the relaxed production graphene_bilayer_AB / graphene_BN_{AB,BA} gaps; 3.40 A
chalcogen-to-BN for hBN/TMD (ISIF=2 relaxation finds the minimum).

Subcommands
  init-templates   host-local common/{relaxation,staticpoint}_templates_lrealf_ml/ = production
                   templates with LREAL = .FALSE. (nothing else changed)
  build            write bilayer_examples_lrealf_ml/<name>/{POSCAR,POTCAR,INCAR,KPOINTS,bat,
                   phonopy_dim.txt,build.json}
  patch-statics N  after `prepare_and_submit.py --bilayer ... --no-submit`: per-structure static
                   KPOINTS (production k-density) + dipole correction in the staticpoint dir,
                   before `setup_displacements.py` copies them into disp-XXX/

Nothing in the shared pipeline is edited.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write

VARIANT = "lrealf_ml"
WORKFLOW_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKFLOW_ROOT / "common"))
sys.path.insert(0, str(WORKFLOW_ROOT / "relaxation" / "monolayer"))

HEALTHY = WORKFLOW_ROOT / "FINAL_RESULTS_HEALTHY"
PROD_RELAX_K = 21  # production relaxation mesh for a 1x1 cell
PROD_STATIC_K = 7  # production static mesh for the ~12.6 A phonopy supercell
PROD_STATIC_L = 12.6
VAC_2LAYER = 20.0  # production c for every bilayer

GRAPHENE_SYSTEMS = {
    "graphene_bilayer_AB": "AB",
    "graphene_trilayer_ABA": "ABA",
    "graphene_trilayer_ABC": "ABC",
    "graphene_tetralayer_ABCA": "ABCA",
}
GRAPHENE_BN = {
    # registry of the production cells (FINAL_RESULTS/graphene_BN_{AB,BA}/POSCAR): graphene bottom,
    # C at (0,0),(1/3,1/3); top B/N fractional positions; starting gap = relaxed production gap
    "graphene_BN_AB": {"B": (1 / 3, 1 / 3), "N": (2 / 3, 2 / 3)},
    "graphene_BN_BA": {"B": (2 / 3, 2 / 3), "N": (0.0, 0.0)},
}
TMD_BN = {
    "MoSe2_BN_3on4": ("MoSe2", 3, 4),
    "WSe2_BN_3on4": ("WSe2", 3, 4),
    "MoS2_BN_4on5": ("MoS2", 4, 5),
}
TMD_BN_GAP = 3.40  # chalcogen plane -> BN plane, starting value
ALL = list(GRAPHENE_SYSTEMS) + list(GRAPHENE_BN) + list(TMD_BN)


def require_variant():
    if os.environ.get("TWIST_VARIANT") != VARIANT:
        sys.exit(f"export TWIST_VARIANT={VARIANT} first")


def run_dir(kind="bilayer_examples"):
    from run_variant import generated_dir

    return generated_dir(kind)


def tmpl_dir(kind):
    from run_variant import templates_dir

    return templates_dir(kind)


# ---------------------------------------------------------------- structures
def hex_cell(a, c):
    return np.array([[a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]])


def mono(mat):
    """(a, [(symbol, fx, fy, z_rel)]) of the refined production monolayer, z relative to its mean."""
    at = read(HEALTHY / mat / "POSCAR")
    a = float(np.linalg.norm(at.cell[0]))
    fr = at.get_scaled_positions(wrap=True)
    z = at.positions[:, 2]
    z = z - z.mean()
    return a, [(s, f[0], f[1], zz) for s, f, zz in zip(at.get_chemical_symbols(), fr, z)]


def gap_from(name):
    """Interlayer gap of a relaxed production 2-layer POSCAR (upper-layer min z - lower-layer max z)."""
    at = read(HEALTHY / name / "POSCAR") if (HEALTHY / name).exists() else read(
        WORKFLOW_ROOT / "FINAL_RESULTS" / name / "POSCAR"
    )
    z = np.sort(at.positions[:, 2])
    i = int(np.argmax(np.diff(z)))
    return float(z[i + 1] - z[i])


def finish(symbols, frac_xy, z_cart, a, c, comment):
    """Centre the slab at z = c/2, group atoms by element, return Atoms.

    Grouping is stable (elements in order of first appearance, layer order kept within each
    element) so the POSCAR has one species entry per element. Without it the tiled hBN/TMD
    supercells came out as Mo S Mo S ... (50-82 entries); VASP rejected the 82-entry MoS2_BN_4on5
    ("type information is not consistent with the number of types", job 63042726).
    """
    z = np.asarray(z_cart, float)
    z = z - 0.5 * (z.max() + z.min()) + c / 2
    frac = np.column_stack([np.mod(np.asarray(frac_xy), 1.0), z / c])
    symbols = list(symbols)
    order_el = list(dict.fromkeys(symbols))
    idx = sorted(range(len(symbols)), key=lambda i: order_el.index(symbols[i]))
    symbols = [symbols[i] for i in idx]
    frac = frac[idx]
    at = Atoms(symbols=symbols, scaled_positions=frac, cell=hex_cell(a, c), pbc=True)
    at.info["comment"] = comment
    return at


def build_graphene_stack(seq, a, gap):
    off = {"A": 0.0, "B": 1 / 3, "C": 2 / 3}
    c = VAC_2LAYER + gap * (len(seq) - 2)  # keep >= the production bilayer vacuum
    sy, xy, z = [], [], []
    for k, L in enumerate(seq):
        s = off[L]
        for d in (0.0, 1 / 3):
            sy.append("C")
            xy.append((s + d, s + d))
            z.append(k * gap)
    return finish(sy, xy, z, a, c, f"graphene {seq} stack, a={a:.6f}, gap={gap:.4f}")


def build_graphene_bn(reg, a, gap):
    sy = ["C", "C", "B", "N"]
    xy = [(0, 0), (1 / 3, 1 / 3), reg["B"], reg["N"]]
    z = [0, 0, gap, gap]
    return finish(sy, xy, z, a, VAC_2LAYER, f"graphene/hBN 1x1, a={a:.6f}, gap={gap:.4f}")


def build_tmd_bn(tmd, n, p, a_t, mono_t, a_b, mono_b, gap):
    L = 0.5 * (n * a_t + p * a_b)
    sy, xy, z = [], [], []
    ztop_t = max(m[3] for m in mono_t)
    for i in range(n):
        for j in range(n):
            for s, fx, fy, zz in mono_t:
                sy.append(s)
                xy.append(((fx + i) / n, (fy + j) / n))
                z.append(zz)
    for i in range(p):
        for j in range(p):
            for s, fx, fy, zz in mono_b:
                sy.append(s)
                xy.append(((fx + i) / p, (fy + j) / p))
                z.append(ztop_t + gap + zz)
    at = finish(sy, xy, z, L, VAC_2LAYER, f"{tmd}/hBN aligned {n}x{n}/{p}x{p}, L={L:.6f}, gap={gap:.3f}")
    meta = {
        "L": L,
        "strain_tmd_pct": 100 * (L / (n * a_t) - 1),
        "strain_bn_pct": 100 * (L / (p * a_b) - 1),
        "mismatch_pct": 100 * (n * a_t - p * a_b) / L,
    }
    return at, meta


def build(name):
    """Return (atoms, meta) for one system."""
    if name in GRAPHENE_SYSTEMS:
        a, _ = mono("graphene")
        gap = gap_from("graphene_bilayer_AB")
        at = build_graphene_stack(GRAPHENE_SYSTEMS[name], a, gap)
        meta = {"a": a, "gap": gap, "cells": "1x1", "dipole": False, "relax_k": PROD_RELAX_K,
                "dim": "5 5 1", "static_k": PROD_STATIC_K, "ediffg": "-1E-7"}
    elif name in GRAPHENE_BN:
        ag, _ = mono("graphene")
        ab, _ = mono("BN")
        a = 0.5 * (ag + ab)
        gap = gap_from(name)
        at = build_graphene_bn(GRAPHENE_BN[name], a, gap)
        meta = {"a": a, "gap": gap, "cells": "1x1", "dipole": True, "relax_k": PROD_RELAX_K,
                "dim": "5 5 1", "static_k": PROD_STATIC_K, "ediffg": "-1E-7",
                "strain_graphene_pct": 100 * (a / ag - 1), "strain_bn_pct": 100 * (a / ab - 1)}
    elif name in TMD_BN:
        tmd, n, p = TMD_BN[name]
        a_t, mt = mono(tmd)
        a_b, mb = mono("BN")
        at, meta = build_tmd_bn(tmd, n, p, a_t, mt, a_b, mb, TMD_BN_GAP)
        # phonopy supercell: smallest k with k*L >= ~12.6 A (production supercell size)
        k = 1 if meta["L"] >= 12.5 else math.ceil(PROD_STATIC_L / meta["L"])
        sk = math.ceil(PROD_STATIC_K * PROD_STATIC_L / (k * meta["L"]))
        meta.update({"gap": TMD_BN_GAP, "cells": f"{n}x{n}/{p}x{p}", "dipole": True,
                     "relax_k": math.ceil(PROD_RELAX_K / n), "dim": f"{k} {k} 1",
                     "static_k": sk, "ediffg": "-1E-4"})
    else:
        raise KeyError(name)
    meta["natoms"] = len(at)
    meta["c"] = float(at.cell[2, 2])
    return at, meta


# ---------------------------------------------------------------- inputs
def set_tag(text, tag, value, comment=""):
    line = f"{tag} = {value}" + (f"  # {comment}" if comment else "")
    pat = re.compile(rf"^\s*{tag}\s*=.*$", re.M)
    if pat.search(text):
        return pat.sub(line, text, count=1)
    return text.rstrip("\n") + "\n" + line + "\n"


def add_dipole(text):
    if "LDIPOL" in text:
        return text
    return text.rstrip("\n") + (
        "\n# Dipole correction (heteropolar slab, decouples periodic-image electrostatics along vacuum axis)\n"
        "LDIPOL = .TRUE.\nIDIPOL = 3\n"
    )


def kpoints(n):
    return f"Automatic mesh\n0\nGamma\n{n} {n} 1\n0 0 0\n"


def cmd_init_templates(args):
    require_variant()
    for kind in ("relaxation", "staticpoint"):
        src = WORKFLOW_ROOT / "common" / f"{kind}_templates"
        dst = tmpl_dir(kind)
        if dst.exists() and not args.force:
            print(f"exists: {dst} (use --force to rebuild)")
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("INCAR", "KPOINTS", "bat"):
            shutil.copy2(src / f, dst / f)
        inc = (dst / "INCAR").read_text()
        inc = set_tag(inc, "LREAL", ".FALSE.", "lrealf_ml campaign: LREAL=F in relax AND statics")
        (dst / "INCAR").write_text(inc)
        print(f"wrote {dst}")


def cmd_build(args):
    require_variant()
    from generate_potcar import generate_potcar

    root = run_dir()
    root.mkdir(exist_ok=True)
    tr = tmpl_dir("relaxation")
    if not (tr / "INCAR").exists():
        sys.exit("run init-templates first")
    names = args.names or ALL
    bad = set(names) - set(ALL)
    if bad:
        sys.exit(f"unknown: {sorted(bad)}; choose from {ALL}")
    rows = []
    for name in names:
        at, meta = build(name)
        syms = at.get_chemical_symbols()
        n_runs = 1 + sum(s != t for s, t in zip(syms, syms[1:]))
        assert n_runs == len(set(syms)), f"{name}: {n_runs} species entries for {len(set(syms))} elements"
        d = root / name
        rows.append((name, meta))
        if args.dry_run:
            continue
        if d.exists() and not args.force:
            print(f"skip (exists): {d}")
            continue
        d.mkdir(parents=True, exist_ok=True)
        write(d / "POSCAR", at, format="vasp", direct=True)
        lines = (d / "POSCAR").read_text().splitlines(True)
        (d / "POSCAR").write_text(at.info["comment"] + "\n" + "".join(lines[1:]))
        generate_potcar(poscar_path=d / "POSCAR", potcar_path=d / "POTCAR")
        inc = (tr / "INCAR").read_text()
        inc = set_tag(inc, "SYSTEM", name)
        inc = set_tag(inc, "EDIFFG", meta["ediffg"])
        if meta["dipole"]:
            inc = add_dipole(inc)
        bat = (tr / "bat").read_text()
        if meta["natoms"] > 20:
            # supercells: 4 nodes x 21 ranks = 84, KPAR=7 -> 12 ranks/group; 24 h
            inc = set_tag(inc, "KPAR", "7")
            bat = re.sub(r"#SBATCH -N \d+", "#SBATCH -N 4", bat)
            bat = re.sub(r"#SBATCH -t \S+", "#SBATCH -t 24:00:00", bat)
            bat = re.sub(r"srun -n \d+", "srun -n 84", bat)
        (d / "INCAR").write_text(inc)
        (d / "KPOINTS").write_text(kpoints(meta["relax_k"]))
        (d / "bat").write_text(bat)
        (d / "phonopy_dim.txt").write_text(meta["dim"] + "\n")
        (d / "build.json").write_text(json.dumps({"name": name, **meta}, indent=2) + "\n")
        print(f"built {d}")
    print(f"\n{'name':26s} {'nat':>4s} {'a/L':>8s} {'c':>6s} {'gap':>6s} {'kR':>3s} {'dim':>6s} {'kS':>3s} dip strain")
    for name, m in rows:
        a = m.get("a", m.get("L"))
        st = ""
        if "strain_tmd_pct" in m:
            st = f"TMD {m['strain_tmd_pct']:+.2f}% BN {m['strain_bn_pct']:+.2f}%"
        elif "strain_bn_pct" in m:
            st = f"C {m['strain_graphene_pct']:+.2f}% BN {m['strain_bn_pct']:+.2f}%"
        print(f"{name:26s} {m['natoms']:4d} {a:8.4f} {m['c']:6.2f} {m['gap']:6.3f} {m['relax_k']:3d} "
              f"{m['dim']:>6s} {m['static_k']:3d} {'Y' if m['dipole'] else '-':>3s} {st}")


def cmd_patch_statics(args):
    require_variant()
    for name in args.names:
        meta = json.loads((run_dir() / name / "build.json").read_text())
        sp = run_dir("phonopy_bilayer_examples") / f"{name}_staticpoint"
        if not sp.exists():
            sys.exit(f"missing {sp}: run prepare_and_submit.py --no-submit first")
        if list(sp.glob("disp-*")):
            sys.exit(f"{sp} already has disp-* dirs; patch BEFORE setup_displacements.py")
        (sp / "KPOINTS").write_text(kpoints(meta["static_k"]))
        inc = (sp / "INCAR").read_text()
        assert re.search(r"^\s*LREAL\s*=\s*\.FALSE\.", inc, re.M), "static INCAR is not LREAL=.FALSE."
        if meta["dipole"]:
            inc = add_dipole(inc)
        (sp / "INCAR").write_text(inc)
        print(f"patched {sp}: KPOINTS {meta['static_k']}x{meta['static_k']}x1, dipole={meta['dipole']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-templates")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init_templates)
    p = sub.add_parser("build")
    p.add_argument("names", nargs="*", default=[])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("patch-statics")
    p.add_argument("names", nargs="+", choices=ALL)
    p.set_defaults(func=cmd_patch_statics)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
