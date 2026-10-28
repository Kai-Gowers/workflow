#!/usr/bin/env python3
"""Export the bare-PBE registry x gap scan as energy/force/stress labels (extxyz, tracked).

Reads every finished config of bilayer_examples_registry_scan/<bilayer>/<cfg>/vasprun.xml (scripts/registry_gap_scan.py)
and writes nequix_datasets/<version>/<bilayer>.extxyz, one frame per configuration, with the bare-PBE (IVDW off,
grid-tight) total energy, forces and stress in ASE conventions, plus a materials.txt manifest. The frames are the
geometry exactly as run (unit cell, 6 atoms). Consumed by nequix/explicit_dispersion/build_registry_scan_dataset.py,
which turns a version directory into the PFT `extra_train_path` .aselmdb.

Consistency (2026-10-28, pilot): the (0,0,0) frame agrees with the v5 bare-subtract training row of the same bilayer
to 0.4 meV/atom (energy), 0.01 GPa (stress) and 3 meV/A (forces).

  python3 scripts/registry_gap_scan_labels.py --pilot --version registry_scan_v1_pilot4
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_gap_scan import OUT_ROOT, PILOT, WORKFLOW_ROOT, tag, tmd_bilayers  # noqa: E402

DATASETS = WORKFLOW_ROOT / "nequix_datasets"
FUNCTIONAL = "PBE (bare, IVDW off; grid-tight LREAL=F ADDGRID EDIFF 1E-8, ISYM=0)"


def frames_for(name):
    meta = json.loads((OUT_ROOT / name / "scan.json").read_text())
    frames = []
    e0 = None
    for c in meta["configs"]:
        vr = OUT_ROOT / name / c / "vasprun.xml"
        if not vr.exists() or "</modeling>" not in vr.read_text()[-2000:]:
            sys.exit(f"{name}: {c} not finished")
        v = read(vr, index=-1)
        u, v_, dz = (float(x.lstrip("uvdz")) for x in c.split("_"))
        atoms = v.copy()
        atoms.calc = SinglePointCalculator(atoms, energy=float(v.get_potential_energy()), forces=v.get_forces(),
                                           stress=v.get_stress())
        atoms.info.update(material=name, config_type="registry_gap_scan", tag=c, u=u, v=v_, dz_A=dz,
                          gap_A=meta["gap_A"] + dz, top_layer_atoms=np.array(meta["top_layer_atoms"]),
                          functional=FUNCTIONAL, source_poscar=meta["source_poscar"], jobs=",".join(meta["jobs"]))
        if c == tag(0.0, 0.0, 0.0):
            e0 = atoms.get_potential_energy()
        frames.append(atoms)
    for a in frames:
        a.info["Erel_meV"] = (a.get_potential_energy() - e0) * 1e3
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--materials", nargs="+")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--version", required=True, help="nequix_datasets/<version>/ (new, immutable)")
    ap.add_argument("--force", action="store_true", help="allow writing into an existing version dir")
    args = ap.parse_args()
    names = PILOT if args.pilot else tmd_bilayers() if args.all else args.materials
    out = DATASETS / args.version
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; dataset versions are immutable (use a new --version, or --force to add materials)")
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in names:
        frames = frames_for(name)
        write(out / f"{name}.extxyz", frames, format="extxyz")
        counts[name] = len(frames)
        er = [a.info["Erel_meV"] for a in frames]
        print(f"{name}: {len(frames)} frames -> {out.relative_to(WORKFLOW_ROOT) / (name + '.extxyz')}  "
              f"E-E0 [{min(er):+.1f}, {max(er):+.1f}] meV")
    with open(out / "materials.txt", "w") as f:
        f.write(f"# Registry x gap scan labels (bare PBE, grid-tight) — {len(counts)} bilayers, {sum(counts.values())} frames\n")
        f.write(f"# Generated: python3 {' '.join(sys.argv)}\n\n")
        for m, n in counts.items():
            f.write(f"{m}  # {n} frames\n")
    print(f"wrote {out / 'materials.txt'}")


if __name__ == "__main__":
    main()
