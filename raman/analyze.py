#!/usr/bin/env python3
"""Gamma-mode analysis (frequencies, character, irreps, Raman activity) for model runs and DFT references.

  uv run python ../workflow/raman/analyze.py runs/<run_dir> [...]                 model: raman/runs/<run>/gamma_fc.npz
  uv run python ../workflow/raman/analyze.py --dft dft:MoS2_twist_m1_near0 healthy:MoS2_bilayer_2H

Steps (identical for model and DFT):
  1. Phi_G (model: the periodic-cell Hessian; DFT: sqrt(m m) D(Gamma) from the supercell FCs)
  2. ASR + symmetric (rc.asr_symmetrize); 3. average over the space group found at --symprec (rc.symmetrize_by_ops)
     -- the change of every frequency from step 2 to step 3 is recorded (max_freq_shift_sym_thz) and must stay small
  4. eigenmodes; irreps with phonopy + character reduction (cross-checked); 5. character weights per degenerate set.
Output: raman/results/<id>/{gamma_modes.json, modes.csv}.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raman_common as rc  # noqa: E402


def load_model_run(run: Path):
    z = np.load(run / "gamma_fc.npz")
    return {"id": run.name, "kind": "model", "symbols": [str(s) for s in z["symbols"]], "positions": z["positions"],
            "cell": z["cell"], "masses": z["masses"], "fc": z["fc_gamma"], "meta": {"model": str(z["model"]),
                                                                                    "run_dir": str(run)}}


def load_dft_ref(spec: str):
    import phonopy

    source, name = spec.split(":")
    d = rc.SOURCES[source] / name
    ph = phonopy.load(str(d / "phonopy.yaml"), force_constants_filename=str(d / "FORCE_CONSTANTS"),
                      primitive_matrix="P", symprec=1e-5, log_level=0)
    p = ph.primitive
    return {"id": f"{name}__{source}__dft", "kind": "dft", "symbols": list(p.symbols), "positions": p.positions,
            "cell": p.cell, "masses": np.asarray(p.masses), "fc": rc.gamma_fc_from_phonopy(ph),
            "meta": {"ref_dir": str(d), "supercell": ph.supercell_matrix.diagonal().tolist()}}


def analyze(d: dict, symprec: float, deg_tol: float, max_plane_spread: float = 0.5) -> dict:
    to_thz, to_cm = rc.units()
    # layer split first: it is cheap and fails fast (m13 lost 109 min to a late decompose error)
    dec = rc.decompose(d["symbols"], d["positions"], d["cell"], max_plane_spread)
    fc_asr, asr_info = rc.asr_symmetrize(d["fc"])
    gm_asr = rc.gamma_modes(fc_asr, d["masses"], deg_tol)
    ops = rc.space_group_ops(d["symbols"], d["positions"], d["cell"], symprec)
    fc = rc.symmetrize_by_ops(fc_asr, ops)
    fc, asr2 = rc.asr_symmetrize(fc)          # (group average preserves the ASR; this only removes round-off)
    gm = rc.gamma_modes(fc, d["masses"], deg_tol)
    shift = float(np.abs(np.sort(gm.freqs_thz) - np.sort(gm_asr.freqs_thz)).max())
    ir = rc.irreps(d["symbols"], d["positions"], d["cell"], fc, symprec, deg_tol, d["masses"])
    # phonopy and rc.gamma_modes diagonalize the same matrix: frequencies must agree mode by mode
    f_ir = np.array([f for s in ir["sets"] for f in s["freqs_thz"]])
    idx = np.array([i for s in ir["sets"] for i in s["modes"]])
    if np.abs(np.sort(f_ir) - np.sort(gm.freqs_thz)).max() > 1e-6 or not np.array_equal(np.sort(idx), np.arange(len(idx))):
        raise RuntimeError("phonopy irreps frequencies/indices do not match rc.gamma_modes")
    # use phonopy's degenerate sets as the groups (one grouping for irreps and character); index order = ascending freq
    order = np.argsort(gm.freqs_thz, kind="stable")
    gm.groups = [[int(order[i]) for i in s["modes"]] for s in ir["sets"]]
    # an accidental degeneracy (several irreps within deg_tol) is split into its irrep subspaces by projection, so
    # every group carries one irrep and its weights are not mixed between Raman-active and inactive motion
    pg = ir["pointgroup"]
    new_groups, new_sets, n_split = [], [], 0
    for grp, s in zip(gm.groups, ir["sets"]):
        comp = s["components"]
        is_acoustic = abs(float(np.mean(s["freqs_thz"]))) < 1e-3
        if sum(comp.values()) == 1 or is_acoustic:
            new_groups.append(grp)
            new_sets.append(s)
            continue
        n_split += 1
        parts = rc.split_by_irreps(gm.evecs[:, grp], ops, pg, comp)
        cols = list(grp)
        for lab, vecs in parts:                                     # one group per irrep (all its copies)
            take = [cols.pop(0) for _ in range(vecs.shape[1])]
            gm.evecs[:, take] = vecs
            new_groups.append(take)
            new_sets.append({"modes": None, "freqs_thz": [float(gm.freqs_thz[i]) for i in take], "label": None,
                             "components": {lab: comp[lab]}, "split_from": comp})
    gm.groups, ir["sets"] = new_groups, new_sets
    rows = rc.character(gm, dec)
    groups = []
    mixed = []
    for r, s in zip(rows, ir["sets"]):
        f = float(np.mean(r["freqs_thz"]))
        comp = s["components"]
        act = rc.raman_components(pg, comp)
        # the three uniform translations (acoustic, f = 0 after the ASR) carry irreps too (A1+E in 3m) but scatter no light
        acoustic = r["acoustic"] > 0.99
        if acoustic and abs(f) > 1e-3:
            raise RuntimeError(f"acoustic set at {f:.4f} THz: ASR not effective")
        # after the projection split above no set may hold two different irreps (assertion)
        if not acoustic and len(comp) > 1:
            mixed.append(f"{f * to_cm:.3f} cm-1 {comp}")
        groups.append({**r, "freq_thz": f, "split_from_accidental": s.get("split_from"), "freq_cm1": f * to_cm, "degeneracy": len(r["modes"]),
                       "irreps": comp, "raman": act, "raman_active": bool(any(act.values())) and not acoustic,
                       "label": rc.dominant_label(r)})
    if mixed:
        raise RuntimeError(f"{d['id']}: {len(mixed)} degenerate set(s) mix irreps at tol {deg_tol} THz: {mixed[:5]}")
    sym_ladder = {}
    for sp in (1e-5, 1e-4, 1e-3, 1e-2):
        try:
            sym_ladder[str(sp)] = len(rc.space_group_ops(d["symbols"], d["positions"], d["cell"], sp))
        except ValueError as e:
            sym_ladder[str(sp)] = f"error: {e}"
    return {"id": d["id"], "kind": d["kind"], "meta": d["meta"], "n_atoms": len(d["symbols"]),
            "species": dec.species, "interlayer_metal_dz_A": dec.z_metal[1] - dec.z_metal[0],
            "pointgroup": pg, "spacegroup": ir["spacegroup"], "irreps_source": ir["source"], "symprec": symprec, "n_ops_vs_symprec": sym_ladder,
            "n_accidental_sets_split": n_split, "asr": asr_info, "max_freq_shift_sym_thz": shift, "degeneracy_tol_thz": deg_tol,
            "units": {"THz_to_cm1": to_cm, "DefaultToTHz": to_thz}, "groups": groups}


def write(res: dict) -> Path:
    out = rc.RESULTS / res["id"]
    rc.write_json(out / "gamma_modes.json", res)
    cols = ["freq_thz", "freq_cm1", "degeneracy", "irreps", "raman_active", "label", "acoustic", "shear", "breathing",
            "E'", "E''", "A1'", "A2''", "folded", "E'+", "E'-", "E''+", "E''-", "A1'+", "A1'-", "A2''+", "A2''-"]
    with open(out / "modes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for g in res["groups"]:
            w.writerow([("+".join(f"{v}{k}" if v > 1 else k for k, v in g["irreps"].items()) if c == "irreps"
                         else (f"{g[c]:.6f}" if isinstance(g[c], float) else g[c])) for c in cols])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="model run dirs (raman/runs/<run>)")
    ap.add_argument("--dft", nargs="*", default=[], help="source:name, e.g. dft:MoS2_twist_m1_near0")
    ap.add_argument("--symprec", type=float, default=1e-3)
    ap.add_argument("--degeneracy-tol", type=float, default=1e-6,
                    help="THz, applied after the space-group average (exact degeneracies are then ~1e-10 THz; "
                         "1e-3 merged accidental near-degeneracies of different irreps in the folded spectrum)")
    ap.add_argument("--max-plane-spread", type=float, default=0.5,
                    help="A, largest z spread of a metal plane accepted by the layer split (corrugated cells, e.g. m11)")
    args = ap.parse_args()
    items = [load_model_run(Path(r) if Path(r).is_absolute() else (Path.cwd() / r if (Path.cwd() / r).exists()
                                                                    else rc.RAMAN_ROOT / r)) for r in args.runs]
    items += [load_dft_ref(s) for s in args.dft]
    for d in items:
        res = analyze(d, args.symprec, args.degeneracy_tol, args.max_plane_spread)
        out = write(res)
        low = [g for g in res["groups"] if g["freq_thz"] < 2.5 and g["acoustic"] < 0.5]
        print(f"{res['id']}: {res['pointgroup']} ({res['spacegroup']}), sym shift {res['max_freq_shift_sym_thz']:.2e} THz"
              f" -> {out.relative_to(rc.RAMAN_ROOT)}")
        for g in low[:6]:
            print(f"   {g['freq_cm1']:8.2f} cm-1  x{g['degeneracy']}  {g['irreps']}  Raman={g['raman_active']}  "
                  f"shear {g['shear']:.2f} breathing {g['breathing']:.2f} folded {g['folded']:.2f}")


if __name__ == "__main__":
    main()
