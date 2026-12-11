#!/usr/bin/env python3
"""Shear / layer-breathing PEAK identification from symmetry + polarized BPM intensity + local interlayer motion.

Replaces the rigid-layer rule (compare.py 'shear' = the set with the largest uniform-sliding weight anywhere), which is
zero by construction for moire shear that varies across the cell (domains, walls). Criteria fixed 2026-12-10 BEFORE
looking at m13/m16 with them, and calibrated on 3R/2H (model + DFT), m1-m3 (model + DFT) and m4-m9:

  SHEAR peak     : Raman-active degenerate pair (E)            [symmetry: in-plane x/y sliding is a pair under C3]
                   il_slide  >= 0.5                            [mostly interlayer in-plane motion, measured locally]
                   Ix_<set>  >= 0.05                           [visible with CROSSED polarizers, rel. to brightest
                                                                parallel peak 5-60 cm-1 of the cell]
                   |f - f_S(ref 3R)| <= 5 cm-1                 [near the SAME method's untwisted 3R shear]
  BREATHING peak : Raman-active singlet (A)
                   il_breath >= 0.5
                   I_<set>   >= 0.05                           [parallel polarizers]
Primary intensity set: ss_mix (all three S-S terms on, i.e. "all bonds contribute"); robustness = number of the five
S-S sets (intra excluded: it cannot see rigid shear) in which the intensity criterion also holds.
Near misses (failing exactly one shear criterion) are listed so nothing is hidden by a threshold.

  nequix/.venv/bin/python raman/peak_id.py [--tag v7_cotrain_regonly_mae] [--family near0]
Writes results/<cell>/peak_id.csv and results/peak_id_<tag>_<family>.csv (one row per identified peak).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raman_common as rc  # noqa: E402
from compare import theta_of  # noqa: E402

SLIDE_MIN, BREATH_MIN, INT_MIN, WINDOW_CM1 = 0.5, 0.5, 0.05, 5.0
PRIMARY = "ss_mix"
SS = ("ss_iso", "ss_aniso", "ss_static", "ss_mos", "ss_mix")


def read_csv(p: Path) -> list[dict]:
    with open(p) as fh:
        return list(csv.DictReader(fh))


def load_cell(d: Path) -> list[dict] | None:
    bp = d / "raman_bpm.csv"
    if not bp.exists():
        return None
    rows = read_csv(bp)
    if "Ix_ss_mix" not in rows[0]:
        print(f"  skip {d.name}: raman_bpm.csv predates the crossed-polarizer columns (rerun raman_intensity.py)")
        return None
    modes = read_csv(d / "modes.csv") if (d / "modes.csv").exists() else []
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except ValueError:
                pass
        r["degeneracy"] = int(r["degeneracy"])
        m = min(modes, key=lambda x: abs(float(x["freq_cm1"]) - r["freq_cm1"])) if modes else None
        if m is not None and abs(float(m["freq_cm1"]) - r["freq_cm1"]) < 0.02:
            r["irreps"], r["raman_active"] = m["irreps"], m["raman_active"] == "True"
        else:   # no symmetry info: fall back to degeneracy (D3/C3v/D3d: pair = E, singlet = A)
            r["irreps"], r["raman_active"] = ("E" if r["degeneracy"] == 2 else "A"), True
    return rows


def shear_checks(r: dict, f_ref: float) -> dict[str, bool]:
    return {"pair_E": r["degeneracy"] == 2 and r["raman_active"],
            "slides": r["il_slide"] >= SLIDE_MIN,
            "crossed_bright": r[f"Ix_{PRIMARY}"] >= INT_MIN,
            "near_3R_shear": abs(r["freq_cm1"] - f_ref) <= WINDOW_CM1}


def breathing_checks(r: dict) -> dict[str, bool]:
    return {"singlet_A": r["degeneracy"] == 1 and r["raman_active"],
            "breathes": r["il_breath"] >= BREATH_MIN,
            "parallel_bright": r[f"I_{PRIMARY}"] >= INT_MIN}


def classify(rows: list[dict], f_ref: float) -> list[dict]:
    out = []
    for r in rows:
        if not 5.0 <= r["freq_cm1"] < 60.0:
            continue
        sc, bc = shear_checks(r, f_ref), breathing_checks(r)
        kind = "S" if all(sc.values()) else "LB" if all(bc.values()) else None
        miss = [k for k, v in sc.items() if not v]
        if kind is None and len(miss) == 1:
            kind = "S?"   # near miss
        if kind is None:
            continue
        if kind.startswith("S"):
            n_rob = sum(r[f"Ix_{s}"] >= INT_MIN for s in SS)
        else:
            n_rob = sum(r[f"I_{s}"] >= INT_MIN for s in SS)
        out.append({"kind": kind, "freq_cm1": r["freq_cm1"], "deg": r["degeneracy"], "irreps": r["irreps"],
                    "il_slide": r["il_slide"], "il_breath": r["il_breath"], "rigid_shear": r["shear"],
                    "rigid_breathing": r["breathing"], "I": r[f"I_{PRIMARY}"], "Ix": r[f"Ix_{PRIMARY}"],
                    "n_sets_bright": n_rob, "failed": ";".join(miss) if kind == "S?" else ""})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v7_cotrain_regonly_mae")
    ap.add_argument("--family", default="near0")
    a = ap.parse_args()
    res = rc.RESULTS
    ref_dirs = {"model": res / f"MoS2_bilayer_3R__healthy__relax__{a.tag}", "dft": res / "MoS2_bilayer_3R__healthy__dft"}
    f_ref = {}
    for k, d in ref_dirs.items():
        rows = load_cell(d)
        f_ref[k] = max(rows, key=lambda r: r["shear"])["freq_cm1"]
    print(f"reference 3R shear: model {f_ref['model']:.2f}, DFT {f_ref['dft']:.2f} cm-1 (window +-{WINDOW_CM1})")
    cells = sorted([d for d in res.iterdir() if d.is_dir() and d.name.startswith("MoS2_")
                    and "WS2" not in d.name and (d.name.endswith("__dft") or d.name.endswith(f"__relax__{a.tag}"))
                    and ("bilayer" in d.name or f"_{a.family}_" in d.name)])
    summary = []
    for d in cells:
        rows = load_cell(d)
        if rows is None:
            continue
        kind = "dft" if d.name.endswith("__dft") else "model"
        name = d.name.split("__")[0]
        th = theta_of(name)
        peaks = classify(rows, f_ref[kind])
        with open(d / "peak_id.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, ["kind", "freq_cm1", "deg", "irreps", "il_slide", "il_breath", "rigid_shear",
                                    "rigid_breathing", "I", "Ix", "n_sets_bright", "failed"])
            w.writeheader()
            for p in peaks:
                w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in p.items()})
        src = d.name.split("__")[1]
        print(f"\n{kind:5s} {name:26s} [{src}] theta {th if th is None else round(th, 2)}")
        if not peaks:
            print("   (no shear, breathing or near-miss peaks)")
        for p in sorted(peaks, key=lambda p: p["freq_cm1"]):
            print(f"   {p['kind']:3s} {p['freq_cm1']:6.2f} {p['irreps']:>3s} slide {p['il_slide']:.2f} breath "
                  f"{p['il_breath']:.2f} (rigid S {p['rigid_shear']:.2f} LB {p['rigid_breathing']:.2f}) "
                  f"I {p['I']:.3f} Ix {p['Ix']:.3f} sets {p['n_sets_bright']}/5 {p['failed']}")
            summary.append({"cell": d.name, "kind_calc": kind, "theta_deg": th, **p})
    out = res / f"peak_id_{a.tag}_{a.family}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in s.items()})
    print(f"\n-> {out.relative_to(rc.RAMAN_ROOT)}")


if __name__ == "__main__":
    main()
