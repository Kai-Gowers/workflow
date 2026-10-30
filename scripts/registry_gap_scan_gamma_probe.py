#!/usr/bin/env python3
"""Grid-tight Gamma-point phonon probe of a reference bilayer (1x1 cell, finite displacements).

Motivation (2026-10-28): the bare-PBE registry scan (scripts/registry_gap_scan.py) gives a rigid-shift sliding curvature
K_shear that, with the analytic D3 term, reproduces the reference Gamma shear frequency of the homobilayers to 1-2 % but
exceeds it by 0.13-0.37 THz in MoS2_MoTe2_2H / MoTe2_WSe2_2H. The references come from 4x4x1 production-INCAR statics with
0.01 A displacements (interlayer forces ~1-2 meV/A, at the egg-box noise level that broke the twisted Gamma shear pair).
Gamma frequencies are exact from a 1x1 cell, so this probe recomputes them with the grid-tight settings
(LREAL=F, ADDGRID, EDIFF 1E-8; ISYM=0) and IVDW=12 at two displacement amplitudes, from the same
FINAL_RESULTS_HEALTHY/<bilayer>/POSCAR. The undisplaced cell is run as well so residual forces can be subtracted.

Result (2026-10-29, jobs 3235340-43): probe shear 0.766/0.601/0.741/0.586 THz (MoS2_3R/WS2_2H/MoS2_MoTe2_2H/MoTe2_WSe2_2H),
identical at 0.01 and 0.03 A, = the scan's corrected rigid-shift curvature (0.743/0.601/0.751/0.595; the "1-2 %" agreement
with the homobilayer references quoted above was a factor-2 bug in registry_gap_scan_analyze.gsfe_fit, fixed the same day).
The references (1.069/0.861/0.693/0.715) are the outliers: their interlayer shear K is ~2x too stiff in 3 of 4.

Controls (2026-10-29, jobs 3244189-90; gamma_probe/a0.010_prod = production static INCAR verbatim + 21x21x1,
gamma_probe/a0.010_k35 = grid-tight + 35x35x1): k35 reproduces the probe to 0.001 THz (k-mesh cleared); the production
INCAR on the same 1x1 cell gives Gamma shear 1.335 / 1.223 THz (MoS2_3R / WS2_2H; probe 0.766 / 0.601), breathing
1.241 / 1.002 (probe 1.206 / 1.046), with the unsymmetrised acoustic modes at -0.11 / -0.13 THz (sum-rule violation; the
grid-tight ones are < 0.002). The interlayer response forces at 0.01 A are a few 1e-4 eV/A, the egg-box self-force scale, so
the production INCAR (LREAL=Auto, EDIFF 1E-6, no ADDGRID) is the cause of the inflated reference modes; one-factor split
in gamma_probe/a0.010_prod_{lrealF,addgrid,ediff8,isym0} (job 3247233).

Run dirs: bilayer_examples_registry_scan/<bilayer>/gamma_probe/a<amp>/disp-XXX (gitignored), one resumable job per bilayer.
  python3 scripts/registry_gap_scan_gamma_probe.py --pilot --submit
  python3 scripts/registry_gap_scan_gamma_probe.py --pilot --collect     # Gamma frequencies vs the reference band.yaml
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_gap_scan import OUT_ROOT, PILOT, RESULTS, TEMPLATES, WORKFLOW_ROOT, tag, tmd_bilayers  # noqa: E402

DEFAULT_AMPLITUDES = [0.01, 0.03]
INCAR_EXTRA = ("\n# Gamma probe (scripts/registry_gap_scan_gamma_probe.py): PBE+D3 like the reference, grid-tight settings\n"
               "IVDW = 12\n")


def amp_tag(a):
    return f"a{a:.3f}"


def phonopy_obj(name):
    from phonopy import Phonopy
    from phonopy.interface.vasp import read_vasp
    unitcell = read_vasp(str(RESULTS / name / "POSCAR"))
    return Phonopy(unitcell, supercell_matrix=np.eye(3, dtype=int), primitive_matrix="P")


def build(name, amplitudes, dry_run):
    from phonopy.interface.vasp import write_vasp
    scan_eq = OUT_ROOT / name / tag(0.0, 0.0, 0.0)
    if not (scan_eq / "POTCAR").exists():
        sys.exit(f"{name}: no registry-scan equilibrium dir with POTCAR ({scan_eq}); build the scan first")
    root = OUT_ROOT / name / "gamma_probe"
    dirs = []
    meta = {"bilayer": name, "source_poscar": str((RESULTS / name / "POSCAR").relative_to(WORKFLOW_ROOT)),
            "amplitudes_A": amplitudes, "n_displacements": {}, "jobs": []}
    for a in amplitudes:
        ph = phonopy_obj(name)
        ph.generate_displacements(distance=a)
        cells = ph.supercells_with_displacements
        meta["n_displacements"][amp_tag(a)] = len(cells)
        print(f"{name} {amp_tag(a)}: {len(cells)} displacements + 1 undisplaced")
        if dry_run:
            continue
        d = root / amp_tag(a)
        d.mkdir(parents=True, exist_ok=True)
        ph.save(d / "phonopy_disp.yaml")
        for i, sc in enumerate([ph.supercell] + list(cells)):
            wd = d / f"disp-{i:03d}"
            wd.mkdir(exist_ok=True)
            write_vasp(str(wd / "POSCAR"), sc)
            (wd / "INCAR").write_text((TEMPLATES / "INCAR").read_text() + INCAR_EXTRA)
            shutil.copy2(TEMPLATES / "KPOINTS", wd / "KPOINTS")
            shutil.copy2(scan_eq / "POTCAR", wd / "POTCAR")
            dirs.append(wd)
    if dry_run:
        return None
    loop = (
        "\n# --- loop over the Gamma-probe displacements (resumable: finished vasprun.xml are skipped) ---\n"
        "for d in " + " ".join(str(w.relative_to(root)) for w in dirs) + "; do\n"
        '  if [ -s "$d/vasprun.xml" ] && grep -q "</modeling>" "$d/vasprun.xml"; then continue; fi\n'
        '  echo "=== $d  $(date)"\n'
        '  ( cd "$d" && mpirun $VASP_PATH/vasp_std > vasp.out 2>&1 )\n'
        "done\n"
        'echo "=== all done  $(date)"\n'
    )
    (root / "bat").write_text((TEMPLATES / "bat").read_text() + loop)
    existing = root / "probe.json"
    if existing.exists():
        meta["jobs"] = json.loads(existing.read_text()).get("jobs", [])
    existing.write_text(json.dumps(meta, indent=2) + "\n")
    return root


def submit(root):
    r = subprocess.run(["sbatch", "--parsable", f"--job-name=gprobe-{root.parent.name}", "bat"],
                       cwd=root, capture_output=True, text=True, check=True)
    jid = r.stdout.strip().split(";")[0]
    meta = json.loads((root / "probe.json").read_text())
    meta["jobs"].append(jid)
    (root / "probe.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"    submitted job {jid}")


def finished(wd):
    vr = wd / "vasprun.xml"
    return vr.exists() and "</modeling>" in vr.read_text()[-2000:]


def gamma_frequencies(ph, forces, symmetrize):
    ph.forces = forces
    ph.produce_force_constants()
    if symmetrize:
        ph.symmetrize_force_constants()
    ph.run_qpoints([[0, 0, 0]])
    f = np.sort(ph.get_qpoints_dict()["frequencies"][0])
    return f


def reference_gamma(name):
    import yaml
    b = yaml.safe_load(open(RESULTS / name / "band.yaml"))
    return np.array([x["frequency"] for x in b["phonon"][0]["band"]])


def collect(names, variants=None):
    from ase.io import read
    for name in names:
        root = OUT_ROOT / name / "gamma_probe"
        if not (root / "probe.json").exists():
            print(f"{name}: not built"); continue
        meta = json.loads((root / "probe.json").read_text())
        ref = reference_gamma(name)
        print(f"\n=== {name}  reference (FINAL_RESULTS_HEALTHY band.yaml) Gamma: " + " ".join(f"{x:.3f}" for x in ref[:6]))
        # default: the amplitude dirs; --variants: control dirs such as a0.010_prod_lrealF (amplitude parsed from the name)
        subdirs = variants or [amp_tag(a) for a in meta["amplitudes_A"]]
        for sub in subdirs:
            a = float(sub.split("_")[0][1:])
            d = root / sub
            ph = phonopy_obj(name)
            ph.generate_displacements(distance=a)
            n = len(ph.supercells_with_displacements)
            wds = [d / f"disp-{i:03d}" for i in range(n + 1)]
            done = [finished(w) for w in wds]
            if not all(done):
                print(f"  {sub}: {sum(done)}/{len(wds)} finished"); continue
            f_all = [read(w / "vasprun.xml", index=-1).get_forces() for w in wds]
            f_eq, f_disp = f_all[0], f_all[1:]
            line = f"  {sub} ({n} disp): |F_eq|max {np.abs(f_eq).max():.4f} eV/A"
            for label, forces in (("raw", f_disp), ("fz", [f - f_eq for f in f_disp])):
                for sym in (False, True):
                    fr = gamma_frequencies(ph, forces, sym)
                    line += f"\n      {label:3s} {'sym' if sym else 'nosym'}: " + " ".join(f"{x:+.3f}" for x in fr[:6])
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--materials", nargs="+")
    g.add_argument("--pilot", action="store_true", help="the 4 pilot bilayers: " + " ".join(PILOT))
    g.add_argument("--all", action="store_true")
    ap.add_argument("--amplitudes", type=float, nargs="+", default=DEFAULT_AMPLITUDES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--variants", nargs="+", help="collect these gamma_probe/<subdir>s instead of the amplitude dirs")
    args = ap.parse_args()
    names = PILOT if args.pilot else tmd_bilayers() if args.all else args.materials
    if args.collect:
        collect(names, args.variants); return
    for name in names:
        root = build(name, args.amplitudes, args.dry_run)
        if root is not None and args.submit:
            submit(root)


if __name__ == "__main__":
    main()
