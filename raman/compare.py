#!/usr/bin/env python3
"""Raman shift vs twist angle: model and DFT (results/*/gamma_modes.json) against experiment (data/quan2021_fig3.csv)
and REBO theory (data/klein2024_table3.csv).

  uv run python ../workflow/raman/compare.py [--model-tag v7_cotrain_regonly_mae] [--geom relax]

Per analysed cell it extracts
  - shear     : the degenerate set with the largest rigid-shear weight (its weight is printed: < 0.5 = no clean shear mode),
  - breathing : every Raman-active set with breathing weight >= 0.05 (hybridized LB modes, as LB1/LB2 in Quan), weight shown,
  - A1g-like  : Raman-active sets with A1' weight >= 0.05, A1'-weighted mean frequency,
  - E2g-like  : Raman-active sets with E' weight >= 0.05, E'-weighted mean frequency and the weighted spread.
Weights are mass-weighted eigenvector projections (fraction of the mode's motion; see README). They are NOT Raman
intensities: no polarizability model is included.
Writes results/compare_<tag>_<geom>.csv and results/compare_<tag>_<geom>.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raman_common as rc  # noqa: E402


def theta_of(name: str) -> float | None:
    if name.endswith("_bilayer_3R"):
        return 0.0
    if name.endswith("_bilayer_2H"):
        return 60.0
    tj = rc.SOURCES["builder"] / name / "twist.json"
    if tj.exists():
        t = json.loads(tj.read_text())["theta_deg"]
        return float(t) if "near0" in name else 60.0 - float(t) if "near60" in name and float(t) < 30 else float(t)
    return None


def extract(res: dict) -> dict:
    g = res["groups"]
    shear = max(g, key=lambda r: r["shear"])
    lb = [r for r in g if r["raman_active"] and r["breathing"] >= 0.05]
    a1 = [r for r in g if r["raman_active"] and r["A1'"] >= 0.05]
    e2 = [r for r in g if r["raman_active"] and r["E'"] >= 0.05]

    def wmean(rows, key):
        w = np.array([r[key] * r["degeneracy"] for r in rows])
        f = np.array([r["freq_cm1"] for r in rows])
        if w.sum() == 0:
            return None, None
        m = float((w * f).sum() / w.sum())
        return m, float(np.sqrt((w * (f - m) ** 2).sum() / w.sum()))

    a1m, a1s = wmean(a1, "A1'")
    e2m, e2s = wmean(e2, "E'")
    return {"shear_cm1": shear["freq_cm1"], "shear_w": shear["shear"],
            "lb": [(r["freq_cm1"], r["breathing"]) for r in sorted(lb, key=lambda r: r["freq_cm1"])],
            "a1_cm1": a1m, "a1_spread": a1s, "e2_cm1": e2m, "e2_spread": e2s,
            "e2_sets": [(r["freq_cm1"], r["E'"]) for r in sorted(e2, key=lambda r: -r["E'"])[:4]]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="v7_cotrain_regonly_mae")
    ap.add_argument("--geom", default="relax")
    ap.add_argument("--family", default="near0", help="near0 (3R-seeded, compared with Quan) or near60")
    args = ap.parse_args()
    rows = []
    for f in sorted(rc.RESULTS.glob("*/gamma_modes.json")):
        res = json.loads(f.read_text())
        parts = res["id"].split("__")
        name = parts[0]
        kind = "dft" if res["kind"] == "dft" else f"model_{parts[2]}"
        if res["kind"] == "model":
            if parts[-1] != args.model_tag:
                continue
            # relaxed: only the production starts (as-built moire cells, untwisted refs); fixed: model at the DFT geometry
            if not ((parts[2] == args.geom and parts[1] in ("builder", "healthy")) or (parts[2] == "fixed" and parts[1] == "dft")):
                continue
        if args.family == "near0" and ("near60" in name or name.endswith("_2H")):
            continue
        if args.family == "near60" and ("near0" in name or name.endswith("_3R")):
            continue
        th = theta_of(name)
        e = extract(res)
        rows.append({"name": name, "kind": kind, "source": parts[1], "theta_deg": th, "n_atoms": res["n_atoms"],
                     "pointgroup": res["pointgroup"], **e})
    rows.sort(key=lambda r: (r["kind"], r["name"].startswith("MoS2_WS2"), r["theta_deg"] or 0))
    out = rc.RESULTS / f"compare_{args.model_tag}_{args.geom}_{args.family}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "kind", "source", "theta_deg", "n_atoms", "pointgroup", "shear_cm1", "shear_weight",
                    "LB_modes(freq:weight)", "A1g_like_cm1", "A1g_spread", "E2g_like_cm1", "E2g_spread", "E2g_sets"])
        for r in rows:
            w.writerow([r["name"], r["kind"], r["source"], f"{r['theta_deg']:.3f}", r["n_atoms"], r["pointgroup"],
                        f"{r['shear_cm1']:.2f}", f"{r['shear_w']:.3f}",
                        " ".join(f"{a:.2f}:{b:.2f}" for a, b in r["lb"]),
                        f"{r['a1_cm1']:.2f}" if r["a1_cm1"] else "", f"{r['a1_spread']:.2f}" if r["a1_spread"] is not None else "",
                        f"{r['e2_cm1']:.2f}" if r["e2_cm1"] else "", f"{r['e2_spread']:.2f}" if r["e2_spread"] is not None else "",
                        " ".join(f"{a:.2f}:{b:.2f}" for a, b in r["e2_sets"])])
            print(f"{r['kind']:13s} {r['name']:28s} {r['theta_deg']:6.2f}  shear {r['shear_cm1']:6.2f} (w {r['shear_w']:.2f})  "
                  f"LB {[(round(a, 2), round(b, 2)) for a, b in r['lb']]}  A1g {r['a1_cm1'] or 0:.2f}  E2g {r['e2_cm1'] or 0:.2f}"
                  f"±{r['e2_spread'] or 0:.2f}")
    print(f"-> {out.relative_to(rc.RAMAN_ROOT)}")
    plot(rows, args, out.with_suffix(".png"))


def plot(rows, args, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = list(csv.DictReader(l for l in open(rc.RAMAN_ROOT / "data" / "quan2021_fig3.csv") if not l.startswith("#")))
    kle = list(csv.DictReader(l for l in open(rc.RAMAN_ROOT / "data" / "klein2024_table3.csv") if not l.startswith("#")))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    sty = {"dft": dict(marker="s", color="#1f4e9c", label="DFT (PBE+D3)"),
           "model_relax": dict(marker="o", color="#d1495b", label="Nequix (relaxed)"),
           "model_fixed": dict(marker="^", color="#edae49", label="Nequix @ DFT geometry")}
    hom = [r for r in rows if not r["name"].startswith("MoS2_WS2")]
    # low frequency
    a = ax[0]
    for m, c in (("S", "k"), ("LB1", "#555555"), ("LB2", "#999999"), ("unassigned", "c")):
        pts = [(float(e["theta_deg"]), float(e["freq_cm1"])) for e in exp if e["mode"] == m]
        if pts:
            a.plot(*zip(*pts), "x", color=c, ms=7, label=f"Quan 2021 {m}")
    kb = [(float(k["theta_deg"]), float(k["freq_cm1"])) for k in kle if float(k["freq_cm1"]) < 60]
    a.plot(*zip(*kb), "+", color="green", ms=8, label="Klein 2024 (REBO)")
    for kind, s in sty.items():
        rr = [r for r in hom if r["kind"] == kind]
        if not rr:
            continue
        a.scatter([r["theta_deg"] for r in rr], [r["shear_cm1"] for r in rr], marker=s["marker"], facecolors="none",
                  edgecolors=s["color"], s=50, label=f"{s['label']} shear")
        for r in rr:
            for f, w in r["lb"]:
                a.scatter([r["theta_deg"]], [f], marker=s["marker"], color=s["color"], s=15 + 120 * w)
        a.scatter([], [], marker=s["marker"], color=s["color"], label=f"{s['label']} LB (size = weight)")
    a.set(xlabel="twist angle (deg)", ylabel="Raman shift (cm$^{-1}$)", title="interlayer modes", xlim=(-0.5, 23), ylim=(-2, 50))
    a.legend(fontsize=6.5, loc="lower right")
    for i, (key, lab, ex) in enumerate((("a1_cm1", "A1g-like", "A1g"), ("e2_cm1", "E2g-like", "E2g"))):
        a = ax[i + 1]
        r0 = {k: next((r[key] for r in hom if r["kind"] == k and r["theta_deg"] == 0.0), None) for k in sty}
        e0 = next(float(e["freq_cm1"]) for e in exp if e["mode"] == ex and float(e["theta_deg"]) == 0.0)
        pts = [(float(e["theta_deg"]), float(e["freq_cm1"]) - e0) for e in exp if e["mode"].startswith(ex)]
        a.plot(*zip(*pts), "x", color="k", label=f"Quan 2021 {ex} (minus 0°)")
        for kind, s in sty.items():
            rr = [r for r in hom if r["kind"] == kind and r[key] is not None]
            if rr and r0[kind] is not None:
                a.plot([r["theta_deg"] for r in rr], [r[key] - r0[kind] for r in rr], marker=s["marker"], color=s["color"],
                       ls="none", label=f"{s['label']} (minus own 0°)")
        a.axhline(0, color="0.8", lw=0.8)
        a.set(xlabel="twist angle (deg)", ylabel="shift relative to 0° (cm$^{-1}$)", title=lab, xlim=(-0.5, 23))
        a.legend(fontsize=7)
    fig.suptitle(f"MoS2 bilayer Raman vs twist ({args.family}); model {args.model_tag}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"-> {path.relative_to(rc.RAMAN_ROOT)}")


if __name__ == "__main__":
    main()
