#!/usr/bin/env python3
"""kappa_sheet(theta) table and plot across cells for one model tag.

  python3 thermal_conductivity/summarize.py --tag pft-v5-tmd-cellrelax-omat-baresub-e20_d3 [--T 300] [--fc2 projected]

Reads results/<run_id>/<tag>/kappa.json (exact tag match, so check variants are excluded), writes
results/summary/<tag>/kappa_vs_theta_<T>K.{csv,png}. Every row carries its status (ran / diagnostic / invalid);
invalid rows are plotted as open markers and never connected by lines.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import RESULTS, read_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--fc2", default="projected", choices=["raw", "projected"])
    args = ap.parse_args()

    rows = []
    for f in sorted(RESULTS.glob(f"*/{args.tag}/kappa.json")):
        k = read_json(f)
        e = k["results"].get(args.fc2)
        if e is None:
            continue
        T = k["temperatures_K"]
        iT = min(range(len(T)), key=lambda i: abs(T[i] - args.T))
        m = k["meta"]
        rows.append({
            "run_id": k["run_id"], "material": m["material"], "theta_deg": m.get("theta_deg"), "n_atoms": m["n_atoms"],
            "T_K": T[iT], "status": e["status"], "min_freq_THz": e.get("min_freq_THz"),
            "kappa_sheet_nWK": e["kappa_sheet_nWK"][iT] if "kappa_sheet_nWK" in e else None,
            "kappa_2D_WmK": e["kappa_2D_WmK"][iT] if "kappa_2D_WmK" in e else None,
            "stress_inplane_GPa": k["relax"].get("stress_inplane_GPa"), "label": k["label"],
            "k3": k["params"]["k3"], "cutoff": k["params"]["cutoff_pair_distance"], "mesh": k["params"]["mesh"][0],
        })
    if not rows:
        sys.exit(f"no results for tag {args.tag}")
    rows.sort(key=lambda r: (r["material"], r["theta_deg"] if r["theta_deg"] is not None else 1e9))
    out = RESULTS / "summary" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    stem = f"kappa_vs_theta_{int(args.T)}K_{args.fc2}"
    with open(out / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        ks = "-" if r["kappa_sheet_nWK"] is None else f"{r['kappa_sheet_nWK']:.3f}"
        print(f"{r['run_id']:40s} θ={r['theta_deg'] if r['theta_deg'] is not None else '?':>7} "
              f"κ_sheet={ks:>8} nW/K  [{r['status']}]")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for mat in sorted({r["material"] for r in rows}):
        rs = [r for r in rows if r["material"] == mat and r["theta_deg"] is not None and r["kappa_sheet_nWK"] is not None]
        ok = [r for r in rs if r["status"] != "invalid"]
        bad = [r for r in rs if r["status"] == "invalid"]
        line, = ax.plot([r["theta_deg"] for r in ok], [r["kappa_sheet_nWK"] for r in ok], "o-", label=mat)
        if bad:
            ax.plot([r["theta_deg"] for r in bad], [r["kappa_sheet_nWK"] for r in bad], "o", mfc="none",
                    color=line.get_color(), label=f"{mat} (invalid)")
    ax.set_xlabel("twist angle θ (deg)")
    ax.set_ylabel(f"κ·h at {args.T:.0f} K (nW/K)")
    ax.legend(fontsize=8)
    ax.set_title(f"{args.tag} ({args.fc2} FC2)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=150)
    print(f"wrote {out}/{stem}.{{csv,png}}")


if __name__ == "__main__":
    main()
