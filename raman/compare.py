#!/usr/bin/env python3
"""Raman shift vs twist angle: model and DFT (results/*/gamma_modes.json) against experiment (data/quan2021_fig3.csv)
and REBO theory (data/klein2024_table3.csv).

  uv run python ../workflow/raman/compare.py [--model-tag v7_cotrain_regonly_mae] [--family near0|near60]

Per analysed cell it extracts
  - shear     : the degenerate set with the largest rigid-shear weight (its weight is printed: < 0.5 = no clean shear mode),
  - breathing : every Raman-active set with breathing weight >= 0.05 (hybridized LB modes, as LB1/LB2 in Quan), weight shown,
  - A1g-like  : homobilayers: Raman-active sets with in-phase A1' (Davydov A1'+) weight >= 0.05, A1'+-weighted mean.
                Only the in-phase partner: it is the A1g peak of 2H (A1'- is A2u there), the A1 partner of D3 twisted
                cells (A1'- is A2), and the strong peak of 3R (where A1'- is formally A1 but nearly dark); counting
                A1'- would switch the reference between stackings and with any symmetry breaking.
                heterobilayers: per layer (A1'@L0, A1'@L1), since the two layers' A1' modes do not combine.
  - E2g-like  : Raman-active sets with E' weight >= 0.05, E'-weighted mean frequency and the weighted spread;
                heterobilayers per layer (E'@L0, E'@L1).
Peaks (2026-12-10): where results/<cell>/peak_id.csv exists (raman/peak_id.py: symmetry + crossed-polarizer BPM + local
interlayer motion), the low-frequency panel plots ITS shear (S, filled) / near-miss (S?, open) / breathing peaks, sized by
BPM intensity. The old 'shear' (largest UNIFORM-sliding weight anywhere) is kept in the CSV as uniform_slide_cm1 and drawn
as a faint grey dot: it is not a Raman peak (at m13 it is the 5 cm-1 sliding mode).
Weights are mass-weighted eigenvector projections (fraction of the mode's motion; see README). They are NOT Raman
intensities: no polarizability model is included.
Writes results/compare_<tag>_<family>.csv/.png (all three series: DFT, model relaxed, model at the DFT geometry).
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


MATERIAL_PREFIXES = ("MoS2_bilayer_3R", "MoS2_bilayer_2H", "MoS2_twist_", "MoS2_WS2_twist_")


def is_hetero(res: dict) -> bool:
    return [tuple(s) for s in res["species"][:1]] != [tuple(s) for s in res["species"][1:2]]


def extract(res: dict) -> dict:
    g = res["groups"]
    shear = max(g, key=lambda r: r["shear"])
    act = [r for r in g if r["raman_active"]]
    lb = [r for r in act if r["breathing"] >= 0.05]
    het = is_hetero(res)

    def wmean(rows, key):
        w = np.array([r[key] * r["degeneracy"] for r in rows])
        f = np.array([r["freq_cm1"] for r in rows])
        if w.sum() == 0:
            return None, None
        m = float((w * f).sum() / w.sum())
        return m, float(np.sqrt((w * (f - m) ** 2).sum() / w.sum()))

    def pick(key):
        rows = [r for r in act if r[key] >= 0.05]
        m, sd = wmean(rows, key)
        return m, sd, [(r["freq_cm1"], r[key]) for r in sorted(rows, key=lambda r: -r[key])[:4]]

    out = {"shear_cm1": shear["freq_cm1"], "shear_w": shear["shear"], "hetero": het,
           "lb": [(r["freq_cm1"], r["breathing"]) for r in sorted(lb, key=lambda r: r["freq_cm1"])]}
    if het:   # layer L0 / L1 as in res["species"]
        for L in (0, 1):
            out[f"a1_L{L}_cm1"], out[f"a1_L{L}_spread"], _ = pick(f"A1'@L{L}")
            out[f"e2_L{L}_cm1"], out[f"e2_L{L}_spread"], _ = pick(f"E'@L{L}")
        out.update(a1_cm1=None, a1_spread=None, e2_cm1=None, e2_spread=None, e2_sets=[])
    else:
        out["a1_cm1"], out["a1_spread"], _ = pick("A1'+")
        out["e2_cm1"], out["e2_spread"], out["e2_sets"] = pick("E'")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", default="v7_cotrain_regonly_mae")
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
            # relaxed: only the production starts (as-built moire cells, untwisted refs);
            # fixed: the model at the DFT geometry (source dft = twisted refs, healthy = untwisted refs)
            if not ((parts[2] == "relax" and parts[1] in ("builder", "healthy"))
                    or (parts[2] == "fixed" and parts[1] in ("dft", "healthy"))):
                continue
        if args.family == "near0" and ("near60" in name or name.endswith("_2H")):
            continue
        if args.family == "near60" and ("near0" in name or name.endswith("_3R")):
            continue
        if not name.startswith(MATERIAL_PREFIXES):
            print(f"skip {res['id']}: not a MoS2 / MoS2_WS2 cell")
            continue
        th = theta_of(name)
        if th is None:
            raise ValueError(f"no twist angle for {name}")
        e = extract(res)
        pk = rc.RESULTS / res["id"] / "peak_id.csv"
        e["peaks"] = ([(r["kind"], float(r["freq_cm1"]), float(r["I"]) if r["kind"] == "LB" else float(r["Ix"]))
                       for r in csv.DictReader(open(pk))] if pk.exists() else None)
        rows.append({"name": name, "kind": kind, "source": parts[1], "theta_deg": th, "n_atoms": res["n_atoms"],
                     "pointgroup": res["pointgroup"], **e})
    rows.sort(key=lambda r: (r["kind"], r["name"].startswith("MoS2_WS2"), r["theta_deg"] or 0))
    out = rc.RESULTS / f"compare_{args.model_tag}_{args.family}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "kind", "source", "theta_deg", "n_atoms", "pointgroup", "uniform_slide_cm1", "uniform_slide_weight",
                    "peak_id(kind:freq:I)",
                    "LB_modes(freq:weight)", "A1g_like_cm1", "A1g_spread", "E2g_like_cm1", "E2g_spread", "E2g_sets",
                    "A1g_L0_cm1", "A1g_L1_cm1", "E2g_L0_cm1", "E2g_L1_cm1"])
        fmt = lambda v: f"{v:.2f}" if v is not None else ""  # noqa: E731
        for r in rows:
            w.writerow([r["name"], r["kind"], r["source"], f"{r['theta_deg']:.3f}", r["n_atoms"], r["pointgroup"],
                        f"{r['shear_cm1']:.2f}", f"{r['shear_w']:.3f}",
                        " ".join(f"{k}:{f:.2f}:{i:.3f}" for k, f, i in r["peaks"]) if r["peaks"] is not None else "",
                        " ".join(f"{a:.2f}:{b:.2f}" for a, b in r["lb"]),
                        fmt(r["a1_cm1"]), fmt(r["a1_spread"]),
                        fmt(r["e2_cm1"]), fmt(r["e2_spread"]),
                        " ".join(f"{a:.2f}:{b:.2f}" for a, b in r["e2_sets"]),
                        *(fmt(r.get(k)) for k in ("a1_L0_cm1", "a1_L1_cm1", "e2_L0_cm1", "e2_L1_cm1"))])
            print(f"{r['kind']:13s} {r['name']:28s} {r['theta_deg']:6.2f}  shear {r['shear_cm1']:6.2f} (w {r['shear_w']:.2f})  "
                  f"LB {[(round(a, 2), round(b, 2)) for a, b in r['lb']]}  "
                  + (f"A1g L0/L1 {fmt(r['a1_L0_cm1'])}/{fmt(r['a1_L1_cm1'])}  E2g L0/L1 {fmt(r['e2_L0_cm1'])}/{fmt(r['e2_L1_cm1'])}"
                     if r["hetero"] else f"A1g {fmt(r['a1_cm1'])}  E2g {fmt(r['e2_cm1'])}±{fmt(r['e2_spread'])}"))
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
    hom = [r for r in rows if not r["hetero"]]
    near0 = args.family == "near0"
    th_ref, xlim = (0.0, (-0.5, 23)) if near0 else (60.0, (36, 61))
    # low frequency
    a = ax[0]
    if near0:   # both literature sets are near-0 (3R-side) twist series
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
        a.scatter([r["theta_deg"] for r in rr], [r["shear_cm1"] for r in rr], marker=".", color="0.75", s=20, zorder=1)
        for r in rr:
            if r["peaks"] is None:      # no peak_id: old rule (breathing weight >= 0.05, size = weight)
                for f, w in r["lb"]:
                    a.scatter([r["theta_deg"]], [f], marker=s["marker"], facecolors="none", edgecolors=s["color"],
                              s=15 + 120 * w, lw=0.8)
                continue
            for k, f, inten in r["peaks"]:
                if k == "LB":
                    a.scatter([r["theta_deg"]], [f], marker=s["marker"], color=s["color"], s=15 + 120 * inten, alpha=0.6)
                elif k == "S":
                    a.scatter([r["theta_deg"]], [f], marker="D", color="#2a7fff", edgecolors="k", s=30 + 300 * inten, zorder=5)
                else:
                    a.scatter([r["theta_deg"]], [f], marker="D", facecolors="none", edgecolors="#2a7fff", s=30 + 300 * inten,
                              lw=1.2, zorder=5)
        a.scatter([], [], marker=s["marker"], color=s["color"], alpha=0.6, label=f"{s['label']} LB peak (size = I)")
    a.scatter([], [], marker="D", color="#2a7fff", edgecolors="k", label="shear peak, all checks (size = crossed I)")
    a.scatter([], [], marker="D", facecolors="none", edgecolors="#2a7fff", label="shear near-miss (1 check failed)")
    a.scatter([], [], marker=".", color="0.75", label="uniform-sliding mode (old 'shear'; not a peak)")
    a.set(xlabel="twist angle (deg)", ylabel="Raman shift (cm$^{-1}$)", title="interlayer modes", xlim=xlim, ylim=(-2, 50))
    a.legend(fontsize=6.5, loc="lower right")
    for i, (key, lab, ex) in enumerate((("a1_cm1", "A1g-like", "A1g"), ("e2_cm1", "E2g-like", "E2g"))):
        a = ax[i + 1]
        r0 = {k: next((r[key] for r in hom if r["kind"] == k and r["theta_deg"] == th_ref), None) for k in sty}
        if near0:
            e0 = next(float(e["freq_cm1"]) for e in exp if e["mode"] == ex and float(e["theta_deg"]) == 0.0)
            pts = [(float(e["theta_deg"]), float(e["freq_cm1"]) - e0) for e in exp if e["mode"].startswith(ex)]
            a.plot(*zip(*pts), "x", color="k", label=f"Quan 2021 {ex} (minus 0°)")
        for kind, s in sty.items():
            rr = [r for r in hom if r["kind"] == kind and r[key] is not None]
            if rr and r0[kind] is None:
                print(f"warning: no {th_ref:g}° {kind} reference, {lab} panel omits {kind}")
            if rr and r0[kind] is not None:
                a.plot([r["theta_deg"] for r in rr], [r[key] - r0[kind] for r in rr], marker=s["marker"], color=s["color"],
                       ls="none", label=f"{s['label']} (minus own {th_ref:g}°)")
        a.axhline(0, color="0.8", lw=0.8)
        a.set(xlabel="twist angle (deg)", ylabel=f"shift relative to {th_ref:g}° (cm$^{{-1}}$)", title=lab, xlim=xlim)
        a.legend(fontsize=7)
    fig.suptitle(f"MoS2 bilayer Raman vs twist ({args.family}); model {args.model_tag}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"-> {path.relative_to(rc.RAMAN_ROOT)}")


if __name__ == "__main__":
    main()
