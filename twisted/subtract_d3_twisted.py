#!/usr/bin/env python3
"""Bare-PBE (D3-subtracted) force constants of a twisted cell, for the twisted-cell-in-training ablation (2026-11-30).

Same recipe as the 48-TMD FINAL_RESULTS_BARE_PBE_SUBTRACT, reusing its code unchanged:
  1. phonopy/subtract_d3_force_sets.process() pointed at FINAL_RESULTS_TWISTED/<cell> (module globals redirected):
     F_bare(disp) = F_ref(disp) - [F_D3(disp) - F_D3(eq)]  -> FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT/<cell>/FORCE_SETS
     (its hiphive flag in d3_subtraction.json is meaningless here: the twisted reference FC is projected, not plain).
  2. plain phonopy on the bare FORCE_SETS (produce + symmetrize = FC_SYMMETRY, as in stage 2), written as
     FORCE_CONSTANTS / phonopy.yaml / band.yaml.
  3. The twisted-cell post-processing step, not hiphive: run phonopy/project_invariant_force_constants.py on the
     output dir afterwards (separate command, below).
Control: the same plain rebuild on the PBE+D3 FORCE_SETS must reproduce FINAL_RESULTS_TWISTED/<cell>/plain_phonopy/
FORCE_CONSTANTS, otherwise step 2 is not the pipeline's FC construction.

Run from the nequix uv env (simple-dftd3):
  cd ~/twist/nequix && uv run python ../workflow/twisted/subtract_d3_twisted.py MoS2_twist_m1_near0
  uv run python ../workflow/phonopy/project_invariant_force_constants.py ../workflow/FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT/MoS2_twist_m1_near0
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import phonopy
from phonopy.file_IO import parse_FORCE_CONSTANTS, write_FORCE_CONSTANTS
from phonopy.harmonic.force_constants import compact_fc_to_full_fc

WORKFLOW_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKFLOW_ROOT / "phonopy"))
import subtract_d3_force_sets as s  # noqa: E402

SRC = WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED"
OUT = WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT"
WAYPOINTS = [[0, 0, 0], [1 / 3, 1 / 3, 0], [0.5, 0, 0], [0, 0, 0]]


def plain_fc(phonopy_yaml, force_sets):
    ph = phonopy.load(str(phonopy_yaml), force_sets_filename=str(force_sets), log_level=0)
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    fc = ph.force_constants
    if fc.shape[0] != fc.shape[1]:
        fc = compact_fc_to_full_fc(ph.primitive, fc)
    return ph, np.asarray(fc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    s.FINAL_RESULTS_HEALTHY = SRC
    s.OUT_ROOT = OUT
    OUT.mkdir(exist_ok=True)
    for cell in a.cells:
        src, out = SRC / cell, OUT / cell
        # control: plain rebuild of the PBE+D3 FORCE_SETS vs the shipped raw (pre-projection) FC
        _, fc_ref_plain = plain_fc(src / "phonopy.yaml", src / "FORCE_SETS")
        shipped = parse_FORCE_CONSTANTS(str(src / "plain_phonopy" / "FORCE_CONSTANTS"))
        if shipped.shape[0] != shipped.shape[1]:
            ph0 = phonopy.load(str(src / "phonopy.yaml"), produce_fc=False, log_level=0)
            shipped = compact_fc_to_full_fc(ph0.primitive, shipped)
        ctrl = float(np.abs(fc_ref_plain - shipped).max())
        print(f"{cell}: control plain rebuild vs shipped plain_phonopy FC max|diff| = {ctrl:.2e} eV/A^2")
        if ctrl > s.FC_REPRODUCE_TOL:  # 5e-3, the 48-TMD stage-1 tolerance
            sys.exit("  control FAILED: FC construction differs from the pipeline's; not writing")

        info = s.process(cell, a.overwrite)
        ph, fc = plain_fc(out / "phonopy_disp.yaml", out / "FORCE_SETS")
        write_FORCE_CONSTANTS(fc, filename=str(out / "FORCE_CONSTANTS"))
        ph.save(str(out / "phonopy.yaml"))
        segs = [[WAYPOINTS[i], WAYPOINTS[i + 1]] for i in range(3)]
        from phonopy.phonon.band_structure import get_band_qpoints
        ph.run_band_structure(get_band_qpoints(segs, npoints=51), labels=["Γ", "K", "M", "Γ"])
        ph.write_yaml_band_structure(filename=str(out / "band.yaml"))
        for f in ("equilibrium.extxyz",):
            shutil.copy2(src / f, out / f)
        ph.run_qpoints([[0, 0, 0]])
        g = np.sort(ph.get_qpoints_dict()["frequencies"][0])[:6]
        info.update(control_plain_rebuild_maxdiff_eV_per_A2=ctrl, gamma_lowest6_plain_bare_THz=g.tolist(),
                    note2="twisted cell: hiphive flag above does not apply; next step = invariance projection")
        (out / "d3_subtraction.json").write_text(json.dumps(info, indent=2))
        print(f"  bare plain FC written; |F_D3(eq)|max {info['max_abs_F_d3_eq_eV_per_A']:.3f} eV/A; "
              f"Gamma lowest 6 (plain, bare) {np.round(g, 3)} THz")


if __name__ == "__main__":
    main()
