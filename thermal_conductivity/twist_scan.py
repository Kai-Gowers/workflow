#!/usr/bin/env python3
"""kappa(theta) effect-size scan (started 2026-12-11): is in-plane kappa_sheet(theta) changing by much more than our
~3 % numerical error? RTA, model (v7 default) FC2 + FC3, untwisted endpoints + commensurate twisted cells.

  setup    build_cells.py for every cell x q-mesh length; the first (primary) mesh tag runs relax + FC3 forces, the other
           mesh tags symlink its relaxed/ and fc3/ (identical geometry and force constants; only the q-mesh differs)
  submit   prints the sbatch lines (mesh variants depend on their primary job: pass --submit to actually submit)
  report   kappa_sheet(300 K) table, cell x mesh length, + relative to the 3R endpoint at the same mesh length

Mesh: n = ceil(L / a) per cell, so every cell samples the same reciprocal-space density. 3R check (2026-11-04): RTA
converged to +-0.4 % for L >= 300 A (n 96..160), and the primitive-vs-2x2-repeat gap shrinks to -0.8 % at L = 500 A.

  python3 thermal_conductivity/twist_scan.py setup
  python3 thermal_conductivity/twist_scan.py submit --submit
  python3 thermal_conductivity/twist_scan.py report
"""
from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import DEFAULT_MODEL, RESULTS, RUNS, SOURCES, TC_ROOT, WORKFLOW_ROOT, read_json, write_json  # noqa: E402

# (name, source, q-mesh lengths L in A, FC2 variants). The first L is the primary (runs relax + forces).
# RTA cost ~ n_ir * n_q * bands^3: m2 at L = 500 would take ~2 days, so m2/m3 stop at 300 and drop the raw variant.
CELLS = [
    ("MoS2_bilayer_3R", "healthy", (300, 200, 500), ("raw", "projected")),
    ("MoS2_bilayer_2H", "healthy", (300, 200, 500), ("raw", "projected")),
    ("MoS2_twist_m1_near0", "builder", (300, 200, 500), ("raw", "projected")),
    ("MoS2_twist_m2_near0", "builder", (300, 200), ("projected",)),
    ("MoS2_twist_m3_near0", "builder", (300, 200), ("projected",)),
]
COMMON = ["--transport", "rta"]
SHARED = ("relaxed", "fc3")
SBATCH_GPU = "thermal_conductivity/sbatch/kappa_pipeline_perlmutter.sbatch"  # relax + FC3 forces (KAPPA_STOP_AFTER_FORCES=1)
SBATCH_CPU = "thermal_conductivity/sbatch/kappa_cpu_perlmutter.sbatch"      # run_kappa on a full CPU node


def tag_for(mtag: str, L: int) -> str:
    return f"{mtag}__tscan_L{L}"


def setup(args) -> None:
    from ase.io import read

    from build_cells import model_tag, resolve_d3

    mtag = model_tag(args.model, resolve_d3(args.model, "auto"))
    for name, src, lengths, variants in CELLS:
        a = float(read(SOURCES[src] / name / "POSCAR", format="vasp").cell.lengths()[0])
        primary = None
        for L in lengths:
            n = math.ceil(L / a)
            cmd = [sys.executable, str(TC_ROOT / "build_cells.py"), "--source", src, name, "--model", args.model,
                   "--variant", f"tscan_L{L}", "--mesh", str(n), "--fc2-variants", *variants, "--force"] + COMMON
            subprocess.run(cmd, check=True)
            td = RUNS / f"{name}__{src}" / tag_for(mtag, L)
            if primary is None:
                primary = td
                continue
            # the shared stages must come from settings identical except for the mesh
            p0, p1 = read_json(primary / "params.json"), read_json(td / "params.json")
            diff = {k for k in p0 if p0[k] != p1.get(k)} - {"tag", "mesh", "dq_invA"}
            assert not diff, f"{td}: params differ from the primary beyond the mesh: {diff}"
            for s in SHARED:
                link = td / s
                if link.is_symlink() or not link.exists():
                    if link.is_symlink():
                        link.unlink()
                    os.symlink(os.path.relpath(primary / s, td), link)
                else:
                    sys.exit(f"{link} is a real directory; refusing to replace it")
            write_json(td / "shared_from.json", {"primary": primary.name, "shared": list(SHARED)})


def submit(args) -> None:
    from build_cells import model_tag, resolve_d3

    mtag = model_tag(args.model, resolve_d3(args.model, "auto"))
    (TC_ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)
    def sb(cmd):
        if not args.submit:
            print(" ".join(cmd))
            return "DRYRUN"
        out = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=WORKFLOW_ROOT).stdout.strip()
        print(f"{out}  {' '.join(cmd)}")
        return out.split(";")[0]

    for name, src, lengths, _ in CELLS:
        tds = [(L, (RUNS / f"{name}__{src}" / tag_for(mtag, L)).relative_to(WORKFLOW_ROOT)) for L in lengths]
        primary = tds[0][1]
        dep = []
        if not (WORKFLOW_ROOT / primary / "fc3" / "forces_fc3.npz").exists():
            jid = sb(["sbatch", "--parsable", f"--job-name=kforces-{name}", "--time=12:00:00",
                      "--export=ALL,KAPPA_STOP_AFTER_FORCES=1", SBATCH_GPU, str(primary)])
            dep = [f"--dependency=afterok:{jid}"]
        for L, td in tds:
            if (RESULTS / td.parent.name / td.name / "kappa.json").exists():
                print(f"done: {td}")
                continue
            sb(["sbatch", "--parsable", f"--job-name=kappa-{name}-L{L}",
                f"--time={'48:00:00' if '_m2_' in name or '_m3_' in name else args.time}", *dep, SBATCH_CPU, str(td)])


def report(args) -> None:
    from build_cells import model_tag, resolve_d3

    mtag = model_tag(args.model, resolve_d3(args.model, "auto"))
    rows, ref = [], {}
    for name, src, lengths, _ in CELLS:
        for L in lengths:
            f = RESULTS / f"{name}__{src}" / tag_for(mtag, L) / "kappa.json"
            if not f.exists():
                rows.append((name, L, None, None, None, None, "missing"))
                continue
            k = read_json(f)
            T = k["temperatures_K"]
            iT = min(range(len(T)), key=lambda j: abs(T[j] - 300))
            th = k["meta"].get("theta_deg")
            r = k["results"]
            vals = {v: (r[v].get("kappa_sheet_nWK") or [None] * len(T))[iT] for v in ("raw", "projected") if v in r}
            st = r.get("projected", {}).get("status")
            rows.append((name, L, th, k["params"]["mesh"][0], vals.get("raw"), vals.get("projected"), st))
            if name == "MoS2_bilayer_3R" and vals.get("projected"):
                ref[L] = vals["projected"]
    rows.sort(key=lambda r: (r[1], r[0]))
    lines = ["| cell | θ (°) | L (Å) | n | κ_sheet raw | κ_sheet projected | vs 3R | status |", "|---|---|---|---|---|---|---|---|"]
    for name, L, th, n, kr, kp, st in rows:
        rel = f"{kp / ref[L] - 1:+.1%}" if kp and L in ref else ""
        f2 = lambda x: f"{x:.1f}" if x is not None else "-"  # noqa: E731
        lines.append(f"| {name} | {th if th is None else f'{th:.2f}'} | {L} | {n or '-'} | {f2(kr)} | {f2(kp)} | {rel} | {st} |")
    txt = f"# kappa(theta) effect-size scan, {mtag}, RTA, 300 K, κ_sheet in nW/K\n\n" + "\n".join(lines) + "\n"
    out = RESULTS / "twist_scan" / mtag
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(txt)
    print(txt)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "submit", "report"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--time", default="24:00:00", help="CPU kappa job walltime")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    os.chdir(WORKFLOW_ROOT)
    {"setup": setup, "submit": submit, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
