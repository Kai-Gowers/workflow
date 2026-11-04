#!/usr/bin/env python3
"""Validation suite on a small untwisted bilayer (default MoS2_bilayer_3R, 6 atoms), run before any twisted transport.

  setup   writes the run configurations (via build_cells.py) for every check; prints the sbatch command
  report  collects the finished results into results/checks/<cell>/<model_tag>/{report.json,report.md}

Checks (all with the same model):
  base         amp 0.03 A, cutoff 6 A, k3 = 4, mesh ceil(100 A / a), RTA, raw + projected FC2, + fdcheck (analytic vs FD Hessian)
  amp*         FC3 displacement amplitude 0.01 / 0.02 A                         (vs base 0.03)
  cut* / k3*   pair cutoff 8 / 10 A / none at k3 = 5, k3 = 5 / 6 at 6 A, none at k3 = 4   (cutoff + FC3 supercell together)
  lbte         direct LBTE solution                                             (vs base RTA)
  wigner       Wigner (SMM19) populations + coherences                          (vs base)
  mesh*        q-mesh length 60 / 150 A                                         (vs base 100 A)
  rep2         2x2 repeat of the cell with primitive reduction off, k2/k3/mesh halved = the same physical supercells and
               q-sampling: kappa_sheet must equal base to numerical precision (atom mapping / normalisation / sampling)
  mscan_m<n> / mscan_rep2_m<n>   (added 2026-11-03 after the first report: mesh 20/32/48 not converged, rep2 -3.3 %)
               q-mesh scan n = 32..96 at 300 K with LBTE (+ its RTA), primitive vs 2x2 repeat at the SAME q-point set
               (rep2 mesh n/2). Both converging to one value = mesh converged and cross-cell comparison safe.
  rscan_m<n> / rscan_rep2_m<n>   (added 2026-11-04: LBTE m96 timed out at 12 h, m80 still +1.2 %/step, rep2 gap -3.2 %;
               LBTE/RTA = 1.263 +- 0.002 for m32..m80) same scan with RTA only, n = 96 / 128 / 160
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import DEFAULT_MODEL, RESULTS, RUNS, TC_ROOT, read_json, write_json  # noqa: E402

BUILD = [sys.executable, str(TC_ROOT / "build_cells.py")]
MSCAN = (32, 48, 64, 80, 96)  # primitive-cell q-mesh n (rep2 uses n/2: identical q-point set)
RSCAN = (96, 128, 160)  # RTA-only continuation of MSCAN


def configs(a: float) -> dict[str, list[str]]:
    n_base = math.ceil(100.0 / a)
    k2_base = math.ceil(25.0 / a)
    k2_base += k2_base % 2  # even, so the 2x2 repeat can use k2/2
    n_base += n_base % 2
    both = ["--fc2-variants", "raw", "projected"]
    base = ["--k2", str(k2_base), "--k3", "4", "--mesh", str(n_base)]
    return {
        "base": base + both,
        "amp0.01": base + ["--amplitude", "0.01"],
        "amp0.02": base + ["--amplitude", "0.02"],
        "cut8_k35": ["--k2", str(k2_base), "--k3", "5", "--mesh", str(n_base), "--cutoff", "8"],
        "cut10_k35": ["--k2", str(k2_base), "--k3", "5", "--mesh", str(n_base), "--cutoff", "10"],
        "cutnone_k34": base + ["--cutoff", "0"],
        "cutnone_k35": ["--k2", str(k2_base), "--k3", "5", "--mesh", str(n_base), "--cutoff", "0"],
        "cut6_k35": ["--k2", str(k2_base), "--k3", "5", "--mesh", str(n_base)],
        "cut6_k36": ["--k2", str(k2_base), "--k3", "6", "--mesh", str(n_base)],
        "lbte": base + ["--lbte"],
        "wigner": base + ["--wigner"],
        "mesh60": ["--k2", str(k2_base), "--k3", "4", "--mesh-length", "60"],
        "mesh150": ["--k2", str(k2_base), "--k3", "4", "--mesh-length", "150"],
        "rep2": ["--repeat", "2", "--k2", str(k2_base // 2), "--k3", "2", "--mesh", str(n_base // 2)],
        **{f"mscan_m{n}": ["--k2", str(k2_base), "--k3", "4", "--mesh", str(n), "--temperatures", "300",
                           "--transport", "lbte"] for n in MSCAN},
        **{f"mscan_rep2_m{n}": ["--repeat", "2", "--k2", str(k2_base // 2), "--k3", "2", "--mesh", str(n // 2),
                                "--temperatures", "300", "--transport", "lbte"] for n in MSCAN},
        **{f"rscan_m{n}": ["--k2", str(k2_base), "--k3", "4", "--mesh", str(n), "--temperatures", "300",
                           "--transport", "rta"] for n in RSCAN},
        **{f"rscan_rep2_m{n}": ["--repeat", "2", "--k2", str(k2_base // 2), "--k3", "2", "--mesh", str(n // 2),
                                "--temperatures", "300", "--transport", "rta"] for n in RSCAN},
    }


def tag_dirs(cell: str, source: str, mtag: str, cfgs: dict) -> dict[str, Path]:
    out = {}
    for name, opts in cfgs.items():
        rep = "__rep2" if "--repeat" in opts else ""
        tag = mtag if name == "base" else f"{mtag}__{name}"
        out[name] = RUNS / f"{cell}__{source}{rep}" / tag
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "report"])
    ap.add_argument("--cell", default="MoS2_bilayer_3R")
    ap.add_argument("--source", default="healthy")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="+", default=None, help="subset of check names")
    args = ap.parse_args()

    from ase.io import read

    sys.path.insert(0, str(TC_ROOT))
    from build_cells import model_tag, resolve_d3
    from tc_common import SOURCES

    a = float(read(SOURCES[args.source] / args.cell / "POSCAR", format="vasp").cell.lengths()[0])
    mtag = model_tag(args.model, resolve_d3(args.model, "auto"))
    cfgs = configs(a)
    if args.only:
        cfgs = {k: v for k, v in cfgs.items() if k in args.only}
    tds = tag_dirs(args.cell, args.source, mtag, cfgs)

    if args.cmd == "setup":
        for name, opts in cfgs.items():
            variant = [] if name == "base" else ["--variant", name]
            subprocess.run(BUILD + ["--source", args.source, args.cell, "--model", args.model, "--force"] + variant + opts,
                           check=True)
        print("\nsubmit from workflow/ (base with the FD Hessian check):")
        for name, td in tds.items():
            ex = " --export=ALL,KAPPA_FDCHECK=1" if name == "base" else ""
            print(f"  sbatch --job-name=kappa-{args.cell}-{name}{ex} thermal_conductivity/sbatch/kappa_pipeline.sbatch "
                  f"{td.relative_to(TC_ROOT.parent)}")
        return

    # report
    rep: dict = {"cell": args.cell, "model_tag": mtag, "checks": {}}
    base_k = None
    for name, td in tds.items():
        res = RESULTS / td.parent.name / td.name / "kappa.json"
        if not res.exists():
            rep["checks"][name] = {"status": "missing"}
            continue
        k = read_json(res)
        T = k["temperatures_K"]
        iT = min(range(len(T)), key=lambda i: abs(T[i] - 300))
        row = {"params": {p: k["params"][p] for p in ("k2", "k3", "amplitude", "cutoff_pair_distance", "mesh", "wigner")},
               "transport": k.get("transport", "LBTE" if k["params"].get("lbte") else "RTA"),
               "n_supercells": (k.get("estimate") or {}).get("n_supercells_to_compute"),
               "fc3_residuals": k["fc3_residuals"]["symmetrized"]}
        for v, e in k["results"].items():
            if "kappa_sheet_nWK" in e:
                row[f"sheet300_{v}"] = e["kappa_sheet_nWK"][iT]
                for extra in ("kappa_RTA_sheet_nWK", "kappa_intra_sheet_nWK", "kappa_inter_sheet_nWK"):
                    if extra in e:
                        row[f"{extra.replace('_nWK', '')}300_{v}"] = e[extra][iT]
            row[f"status_{v}"] = e["status"]
        if name == "base":
            base_k = row.get("sheet300_projected")
            fd = td / "fdcheck.json"
            if fd.exists():
                row["fdcheck"] = read_json(fd)["deltas"]
        rep["checks"][name] = row
    for name, row in rep["checks"].items():
        s = row.get("sheet300_projected")
        if base_k and s is not None:
            row["rel_vs_base"] = s / base_k - 1.0
    out = RESULTS / "checks" / args.cell / mtag
    write_json(out / "report.json", rep)
    lines = [f"# kappa validation checks: {args.cell}, {mtag}", "",
             "kappa_sheet at 300 K (nW/K), projected FC2 unless noted; rel = relative to base", "",
             "| check | k3 | amp | cutoff | mesh | supercells | κ_sheet | rel | extra |", "|---|---|---|---|---|---|---|---|---|"]
    for name, row in rep["checks"].items():
        if row.get("status") == "missing":
            lines.append(f"| {name} | | | | | | missing | | |")
            continue
        p = row["params"]
        extra = ", ".join(f"{k}={v:.4g}" for k, v in row.items() if k.startswith(("sheet300_raw", "kappa_")) and isinstance(v, float))
        s = row.get("sheet300_projected")
        s_txt = "-" if s is None else f"{s:.4g}"
        rel_txt = f"{row['rel_vs_base']:+.2%}" if "rel_vs_base" in row else ""
        lines.append(f"| {name} | {p['k3']} | {p['amplitude']} | {p['cutoff_pair_distance']} | {p['mesh'][0]} | "
                     f"{row['n_supercells']} | {s_txt} | {rel_txt} | {extra} |")
    ms = [n for n in MSCAN if f"mscan_m{n}" in rep["checks"] or f"mscan_rep2_m{n}" in rep["checks"]]
    if ms:
        lines += ["", "## q-mesh scan at 300 K (projected FC2): primitive vs 2x2 repeat on the same q-point set", "",
                  "| n (primitive) | prim LBTE | prim RTA | rep2 LBTE | rep2 RTA | rep2/prim − 1 (LBTE) |", "|---|---|---|---|---|---|"]

        def g(name, key):
            v = rep["checks"].get(name, {}).get(key)
            return v

        for n in ms:
            pl, pr = g(f"mscan_m{n}", "sheet300_projected"), g(f"mscan_m{n}", "kappa_RTA_sheet300_projected")
            rl, rr = g(f"mscan_rep2_m{n}", "sheet300_projected"), g(f"mscan_rep2_m{n}", "kappa_RTA_sheet300_projected")
            fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
            d = f"{rl / pl - 1:+.2%}" if (pl and rl) else ""
            lines.append(f"| {n} | {fmt(pl)} | {fmt(pr)} | {fmt(rl)} | {fmt(rr)} | {d} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
