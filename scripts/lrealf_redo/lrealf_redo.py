#!/usr/bin/env python3
"""
LREAL=.FALSE. redo of the 42 TMD bilayer phonon statics (``TWIST_VARIANT=lrealf``).

Why: the production static INCAR (LREAL = Auto) over-stiffens the interlayer (rigid-layer) force
constants of every bilayer reference in FINAL_RESULTS_HEALTHY. One-factor split on the MoS2_3R 1x1
Gamma probe (job 3247233, 2026-10-30): production 1.335 THz shear, production + LREAL=.FALSE. 0.752,
grid-tight 0.766; ADDGRID / EDIFF 1E-8 / ISYM=0 change nothing. See README.md in this folder.

One factor changes. Each production ``phonopy_bilayer_examples/<m>_staticpoint`` is replayed into
``phonopy_bilayer_examples_lrealf/<m>_staticpoint`` with the SAME POSCAR, SPOSCAR, POSCAR-NNN,
phonopy_disp.yaml, KPOINTS and POTCAR (titles checked against the production OUTCAR); the INCAR is the
lrealf template (= production template with LREAL = .FALSE.) plus the production SYSTEM line, and the
setup asserts no physics tag other than LREAL differs (KPAR/NCORE are parallelisation only: 8 of the 42
ran on Perlmutter with KPAR 21 / NCORE 6). Production directories are only read, never written.

Stages (all require ``export TWIST_VARIANT=lrealf``; run from workflow/):
    python3 scripts/lrealf_redo/lrealf_redo.py setup      [names...]   # build run dirs (never overwrites)
    python3 scripts/lrealf_redo/lrealf_redo.py submit     [names...]   # sbatch every unsubmitted disp dir
    python3 scripts/lrealf_redo/lrealf_redo.py status     [names...]   # done / converged / queued per bilayer
    python3 scripts/lrealf_redo/lrealf_redo.py postprocess [names...]  # -> FINAL_RESULTS_LREALF/<m>/ (per-name --dim)
    python3 scripts/lrealf_redo/lrealf_redo.py verify     [names...]   # -> FINAL_RESULTS_LREALF/verification.csv
``postprocess`` and ``verify`` load phonopy: run them under srun (login-node CPU policy).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKFLOW_ROOT = HERE.parent.parent
sys.path.insert(0, str(WORKFLOW_ROOT / "common"))
sys.path.insert(0, str(WORKFLOW_ROOT / "scripts" / "maintenance"))
sys.path.insert(0, str(WORKFLOW_ROOT / "relaxation" / "monolayer"))

from run_variant import generated_dir, templates_dir, variant  # noqa: E402

VARIANT = "lrealf"
NAMES_FILE = HERE / "bilayers42.txt"
JOBS_FILE = HERE / "jobs.json"
PROD_PHONOPY = WORKFLOW_ROOT / "phonopy_bilayer_examples"   # production, read-only
HEALTHY = WORKFLOW_ROOT / "FINAL_RESULTS_HEALTHY"
PARALLEL_TAGS = {"SYSTEM", "KPAR", "NCORE"}

# 1x1 grid-tight Gamma probe (2026-10-29 log; scan curvature agrees to <= 0.02 THz): shear, breathing
PROBE_GAMMA = {
    "MoS2_bilayer_3R": (0.766, 1.206),
    "WS2_bilayer_2H": (0.601, 1.046),
    "MoS2_MoTe2_2H": (0.741, 1.189),
    "MoTe2_WSe2_2H": (0.586, 0.930),
}


# ----------------------------------------------------------------------------- helpers
def require_variant() -> None:
    if variant() != VARIANT:
        sys.exit(f"Refusing to run: export TWIST_VARIANT={VARIANT} first (got {variant()!r}).")


def all_names() -> list[str]:
    return [l.strip() for l in NAMES_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]


def pick(names: list[str]) -> list[str]:
    known = all_names()
    bad = [n for n in names if n not in known]
    if bad:
        sys.exit(f"Not in {NAMES_FILE.name}: {bad}")
    return names or known


def run_dir(m: str) -> Path:
    return generated_dir("phonopy_bilayer_examples") / f"{m}_staticpoint"


def incar_tags(text: str) -> dict[str, str]:
    tags = {}
    for line in text.splitlines():
        line = line.split("#")[0].split("!")[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            tags[k.strip().upper()] = v.strip()
    return tags


def disp_dirs(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("disp-[0-9][0-9][0-9]") if p.is_dir())


def potcar_titles_from_potcar(p: Path) -> list[str]:
    return [l.split("=", 1)[1].strip() for l in p.read_text(errors="ignore").splitlines()
            if l.strip().startswith("TITEL")]


def potcar_titles_from_outcar(outcar: Path, n: int) -> list[str]:
    out = []
    with open(outcar, errors="ignore") as fh:
        for line in fh:
            if line.strip().startswith("POTCAR:"):
                out.append(line.split(":", 1)[1].strip())
                if len(out) == n:
                    break
    return out


def nodes_of(bat: Path) -> str | None:
    m = re.search(r"^#SBATCH\s+--nodes=(\d+)", bat.read_text(), re.M)
    return m.group(1) if m else None


def supercell_dim(d: Path) -> str:
    import yaml
    sm = yaml.safe_load((d / "phonopy_disp.yaml").read_text())["supercell_matrix"]
    assert all(sm[i][j] == 0 for i in range(3) for j in range(3) if i != j), sm
    return " ".join(str(sm[i][i]) for i in range(3))


def load_jobs() -> dict:
    return json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}


def vasp_done(d: Path) -> tuple[bool, bool]:
    """(finished, scf_converged) for one disp dir."""
    vr, oc = d / "vasprun.xml", d / "OUTCAR"
    if not vr.exists() or not oc.exists():
        return False, False
    with open(vr, "rb") as fh:
        fh.seek(max(0, vr.stat().st_size - 2000))
        finished = b"</modeling>" in fh.read()
    conv = "aborting loop because EDIFF is reached" in oc.read_text(errors="ignore")
    return finished, conv


# ----------------------------------------------------------------------------- stages
def stage_setup(names: list[str]) -> None:
    from setup_displacements_impl import setup_displacement_folder
    from generate_potcar import generate_potcar

    tmpl = templates_dir("staticpoint")
    tmpl_incar = (tmpl / "INCAR").read_text()
    assert incar_tags(tmpl_incar).get("LREAL") == ".FALSE.", f"{tmpl}/INCAR must have LREAL = .FALSE."
    tmpl_nodes = nodes_of(tmpl / "bat")

    for m in names:
        src, dst = PROD_PHONOPY / f"{m}_staticpoint", run_dir(m)
        if dst.exists():
            print(f"{m}: {dst.relative_to(WORKFLOW_ROOT)} exists, skipped (never overwritten)")
            continue
        dst.mkdir(parents=True)
        for f in ["POSCAR", "SPOSCAR", "phonopy_disp.yaml", "KPOINTS"] + \
                 sorted(p.name for p in src.glob("POSCAR-[0-9][0-9][0-9]")):
            shutil.copy2(src / f, dst / f)

        # INCAR: lrealf template + production SYSTEM line; assert one physics change (LREAL)
        prod_incar = (src / "INCAR").read_text()
        sys_lines = [l for l in prod_incar.splitlines() if l.strip().upper().startswith("SYSTEM")]
        new_incar = "".join(l + "\n" for l in sys_lines) + tmpl_incar
        (dst / "INCAR").write_text(new_incar)
        a, b = incar_tags(prod_incar), incar_tags(new_incar)
        changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} - PARALLEL_TAGS
        assert changed == {"LREAL"} and a["LREAL"] == "Auto", f"{m}: unexpected INCAR diff {changed}"

        # POTCAR: production copy, or regenerated (Perlmutter runs) -- titles must match the production OUTCAR
        if (src / "POTCAR").exists():
            shutil.copy2(src / "POTCAR", dst / "POTCAR")
            potcar_src = "copied"
        else:
            generate_potcar(dst / "POSCAR", output_path=dst / "POTCAR")
            potcar_src = "regenerated"
        titles = potcar_titles_from_potcar(dst / "POTCAR")
        prod_titles = potcar_titles_from_outcar(src / "disp-001" / "OUTCAR", len(titles))
        assert titles == prod_titles, f"{m}: POTCAR {titles} != production {prod_titles}"

        # disp-NNN via the unchanged pipeline function; node count as in production (4 for the 6x6 cells)
        prod_bat = src / "disp-001" / "bat"
        nodes = nodes_of(prod_bat) if prod_bat.exists() else tmpl_nodes
        for p in sorted(dst.glob("POSCAR-[0-9][0-9][0-9]")):
            n = int(p.name.split("-")[1])
            dd = setup_displacement_folder(dst, p, n)
            if nodes != tmpl_nodes:
                bat = dd / "bat"
                bat.write_text(re.sub(r"^#SBATCH\s+--nodes=\d+", f"#SBATCH --nodes={nodes}",
                                      bat.read_text(), flags=re.M))
            assert (dd / "POSCAR").read_bytes() == (src / f"disp-{n:03d}" / "POSCAR").read_bytes(), \
                f"{m} disp-{n:03d}: POSCAR differs from production"
        n_disp = len(disp_dirs(dst))
        assert n_disp == len(disp_dirs(src)), f"{m}: {n_disp} disp dirs vs production {len(disp_dirs(src))}"

        (dst / "lrealf_provenance.json").write_text(json.dumps({
            "source": str(src.relative_to(WORKFLOW_ROOT)),
            "changed_physics_tags": {"LREAL": [a["LREAL"], b["LREAL"]]},
            "parallel_tags_prod": {k: a.get(k) for k in ("KPAR", "NCORE")},
            "parallel_tags_new": {k: b.get(k) for k in ("KPAR", "NCORE")},
            "potcar": {"titles": titles, "source": potcar_src},
            "nodes": nodes, "n_disp": n_disp, "dim": supercell_dim(dst),
        }, indent=2) + "\n")
        print(f"{m}: {n_disp} disp, dim {supercell_dim(dst)}, nodes {nodes}, POTCAR {potcar_src}, "
              f"KPAR/NCORE {a.get('KPAR')}/{a.get('NCORE')} -> {b.get('KPAR')}/{b.get('NCORE')}")


def stage_submit(names: list[str], dry_run: bool) -> None:
    from job_tracking import submit_bat
    jobs = load_jobs()
    n_new = 0
    for m in names:
        d = run_dir(m)
        if not d.exists():
            print(f"{m}: no run dir, run setup first")
            continue
        for dd in disp_dirs(d):
            if dd.name in jobs.get(m, {}) or (dd / "vasprun.xml").exists():
                continue
            ok, jid, msg = submit_bat(dd, job_name=f"lrealf-{m}-{dd.name}",
                                      job_type="phonopy-displacement", dry_run=dry_run)
            if not ok:
                sys.exit(f"{m}/{dd.name}: {msg}")
            if dry_run:
                print(msg)
                continue
            jobs.setdefault(m, {})[dd.name] = jid
            JOBS_FILE.write_text(json.dumps(jobs, indent=1, sort_keys=True) + "\n")
            n_new += 1
        print(f"{m}: {len(jobs.get(m, {}))} job(s) recorded")
    print(f"submitted {n_new} new job(s); ids in {JOBS_FILE.relative_to(WORKFLOW_ROOT)}")


def stage_status(names: list[str]) -> None:
    jobs = load_jobs()
    ids = [j for m in names for j in jobs.get(m, {}).values()]
    states = {}
    if ids:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-o", "JobID,State", "-j", ",".join(ids)],
                             capture_output=True, text=True).stdout
        states = dict(l.split("|")[:2] for l in out.splitlines() if "|" in l)
    tot = {"disp": 0, "done": 0, "conv": 0}
    print(f"{'bilayer':20s} {'disp':>4s} {'done':>4s} {'conv':>4s}  slurm states")
    for m in names:
        d = run_dir(m)
        dds = disp_dirs(d) if d.exists() else []
        res = [vasp_done(dd) for dd in dds]
        done, conv = sum(r[0] for r in res), sum(r[0] and r[1] for r in res)
        st: dict[str, int] = {}
        for jid in jobs.get(m, {}).values():
            s = states.get(jid, "?").split()[0]
            st[s] = st.get(s, 0) + 1
        print(f"{m:20s} {len(dds):4d} {done:4d} {conv:4d}  {st}")
        tot["disp"] += len(dds); tot["done"] += done; tot["conv"] += conv
    print(f"TOTAL disp {tot['disp']}, finished {tot['done']}, SCF-converged {tot['conv']}")


def stage_postprocess(names: list[str]) -> None:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for m in names:
        d = run_dir(m)
        dds = disp_dirs(d) if d.exists() else []
        if not dds or not all(all(vasp_done(dd)) for dd in dds):
            print(f"{m}: not complete/converged, skipped")
            continue
        r = subprocess.run([sys.executable, str(WORKFLOW_ROOT / "phonopy" / "postprocess_results.py"),
                            "--bilayer", d.name, "--dim", supercell_dim(d)],
                           cwd=WORKFLOW_ROOT, env=env, capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:]
        print(f"{m}: rc={r.returncode} {tail}")


def _gamma_mesh_band(ph):
    import numpy as np
    ph.run_qpoints([[0, 0, 0]])
    g = np.sort(ph.get_qpoints_dict()["frequencies"][0])
    ph.run_mesh([96, 96, 1], is_gamma_center=True)
    fmin = float(ph.get_mesh_dict()["frequencies"].min())
    # Gamma-K-M-Gamma in phonopy's 120 deg primitive basis (see band.conf)
    path = [(0, 0, 0), (1 / 3, 1 / 3, 0), (0.5, 0, 0), (0, 0, 0)]
    qs = [np.array(a) + (np.array(b) - np.array(a)) * t
          for a, b in zip(path[:-1], path[1:]) for t in np.linspace(0, 1, 61)]
    ph.run_qpoints(qs)
    band = np.sort(ph.get_qpoints_dict()["frequencies"], axis=1)
    return g, fmin, band


def stage_verify(names: list[str], new_root: Path) -> None:
    import numpy as np
    import phonopy

    def load(d: Path, fc: bool):
        kw = dict(force_constants_filename=str(d / "FORCE_CONSTANTS"), symmetrize_fc=False) if fc else \
            dict(force_sets_filename=str(d / "FORCE_SETS"), produce_fc=True, symmetrize_fc=True)
        return phonopy.load(str(d / "phonopy.yaml"), log_level=0, **kw)

    rows = []
    for m in names:
        nd, rd = new_root / m, HEALTHY / m
        if not (nd / "FORCE_CONSTANTS").exists():
            print(f"{m}: no result in {new_root.name}, skipped")
            continue
        gn, mn, bn = _gamma_mesh_band(load(nd, True))      # new, plain phonopy
        gr, mr, br = _gamma_mesh_band(load(rd, True))      # shipped reference (plain or hiphive)
        gp, mp, bp = _gamma_mesh_band(load(rd, False))     # reference rebuilt plain from its FORCE_SETS
        hi = 3.0  # THz: intralayer optical modes, should barely move with LREAL
        row = {
            "material": m,
            "shear_new": gn[3:5].mean(), "breath_new": gn[5],
            "shear_ref": gr[3:5].mean(), "breath_ref": gr[5],
            "shear_probe": PROBE_GAMMA.get(m, (np.nan, np.nan))[0],
            "breath_probe": PROBE_GAMMA.get(m, (np.nan, np.nan))[1],
            "acoustic_max_abs_new": np.abs(gn[:3]).max(),
            "mesh_min_new": mn, "mesh_min_ref": mr, "mesh_min_ref_plain": mp,
            "band_rms_vs_ref_plain": float(np.sqrt(((bn - bp) ** 2).mean())),
            "band_rms_optical_gt3THz": float(np.sqrt(((bn - bp)[bp > hi] ** 2).mean())),
            "band_rms_vs_ref_shipped": float(np.sqrt(((bn - br) ** 2).mean())),
            "needs_hiphive": mn < -0.01,
        }
        rows.append(row)
        print(f"{m:20s} shear {row['shear_ref']:.3f}->{row['shear_new']:.3f} (probe {row['shear_probe']:.3f})  "
              f"breath {row['breath_ref']:.3f}->{row['breath_new']:.3f}  mesh_min {mn:+.3f}  "
              f"optRMS {row['band_rms_optical_gt3THz']:.3f}")
    if rows and new_root.resolve() != generated_dir("FINAL_RESULTS").resolve():
        print("(--new-root is not FINAL_RESULTS_LREALF: table printed only, no csv written)")
    elif rows:
        out = new_root / "verification.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["setup", "submit", "status", "postprocess", "verify"])
    ap.add_argument("names", nargs="*", help="bilayer names (default: all 42 in bilayers42.txt)")
    ap.add_argument("--dry-run", action="store_true", help="submit: print sbatch commands only")
    ap.add_argument("--new-root", type=Path, default=None,
                    help="verify: results dir to check (default FINAL_RESULTS_LREALF)")
    args = ap.parse_args()
    require_variant()
    names = pick(args.names)
    if args.stage == "setup":
        stage_setup(names)
    elif args.stage == "submit":
        stage_submit(names, args.dry_run)
    elif args.stage == "status":
        stage_status(names)
    elif args.stage == "postprocess":
        stage_postprocess(names)
    else:
        stage_verify(names, args.new_root or generated_dir("FINAL_RESULTS"))


if __name__ == "__main__":
    main()
