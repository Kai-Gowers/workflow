# LREAL=.FALSE. redo of the 42 TMD bilayer references (`TWIST_VARIANT=lrealf`)

**Why (2026-11-02).** The 42 bilayer references in `FINAL_RESULTS_HEALTHY` have an over-stiff interlayer block. The
reference Γ shear is too high by up to +0.30 THz, and the training Hessians inherit the error. A one-factor INCAR split
on the MoS2_3R 1×1 Γ probe (job 3247233, 0.01 Å) isolated the cause:

| variant | Γ shear (THz) | breathing (THz) |
|---|---|---|
| grid-tight probe | 0.766 | 1.206 |
| production static INCAR | 1.335 | 1.241 |
| production + LREAL = .FALSE. | **0.752** | **1.198** |
| production + ADDGRID / EDIFF 1E-8 / ISYM=0 | 1.335–1.343 | 1.241–1.247 |

So `LREAL = Auto` is the sole cause. This campaign reruns every production bilayer static with that one line changed.

**One factor only.** `lrealf_redo.py setup` replays each production `phonopy_bilayer_examples/<m>_staticpoint` into
`phonopy_bilayer_examples_lrealf/<m>_staticpoint`:
- POSCAR, SPOSCAR, POSCAR-NNN, `phonopy_disp.yaml` and KPOINTS (7×7×1) are copied unchanged. Every `disp-NNN/POSCAR` is
  asserted byte-identical to production.
- POTCAR is copied. For the 8 Te bilayers that ran on Perlmutter (MoS2_MoTe2, MoS2_WTe2, MoTe2_WS2, WS2_WTe2; 2H+3R), it
  is regenerated, and the titles are asserted equal to the production OUTCAR.
- INCAR = `common/staticpoint_templates_lrealf/INCAR` (production template with `LREAL = .FALSE.`) plus the production
  SYSTEM line. Setup asserts LREAL is the only physics tag that differs. KPAR/NCORE change for the Perlmutter 8
  (21/6 → 4/2), which is parallelization only.
- Nodes match production: 4 for the two 6×6×1 cells (MoS2_WS2_3R, MoS2_WSe2_3R), 2 otherwise.
- `lrealf_provenance.json` in each run dir records all of this.

Production run dirs and `FINAL_RESULTS*` are only read. With `TWIST_VARIANT` unset nothing changes, and no existing
script was edited.

**New files.** `scripts/lrealf_redo/{README.md, lrealf_redo.py, bilayers42.txt, jobs.json}`, plus the host-local
template `common/staticpoint_templates_lrealf/` (gitignored). To recreate the template on another host, copy
`staticpoint_templates/` and change only the LREAL line.

## Stages (run from `workflow/` with `export TWIST_VARIANT=lrealf`)

1. **setup** (done 2026-11-02): 42 bilayers, 468 statics (28 at 4×4×1, 12 at 5×5×1, 2 at 6×6×1).
2. **submit** (done 2026-11-02): jobs 3286954–3287421, ids per displacement in `jobs.json`.
   Rerunning `submit` only sends dirs that have no recorded job and no vasprun.xml.
3. **status**: `python3 scripts/lrealf_redo/lrealf_redo.py status` shows finished and SCF-converged counts plus SLURM states.
   For a failed run (hang, IB error), delete its `jobs.json` entry and rerun `submit`.
4. **postprocess** (under srun): `srun -p short -c 2 --mem=8G -t 60 python3 scripts/lrealf_redo/lrealf_redo.py postprocess`.
   It runs the unchanged `phonopy/postprocess_results.py` per bilayer with that bilayer's `--dim`, writing
   `FINAL_RESULTS_LREALF/<m>/` (tracked). This is plain phonopy: no hiphive yet.
5. **verify** (under srun, same prefix): `... lrealf_redo.py verify` writes `FINAL_RESULTS_LREALF/verification.csv`.
   It compares Γ shear and breathing old vs new, the 4 pilot probes, the min frequency on a 96×96×1 Γ-centred mesh,
   and band RMS vs the plain rebuild of the old FORCE_SETS (all modes, and modes above 3 THz).

## Acceptance criteria (before promotion)

- 468/468 statics finished and SCF-converged.
- The 4 probe bilayers (MoS2_3R, WS2_2H, MoS2_MoTe2_2H, MoTe2_WSe2_2H) land within ~0.03 THz of the probe Γ shear and
  breathing. This is the independent check that the supercell redo is right.
- Intralayer optical modes (above 3 THz): for the 4 probe bilayers, all optical Γ modes within ~0.01 THz of the 1×1
  grid-tight probe (`bilayer_examples_registry_scan/<m>/gamma_probe/a0.010`). Changed 2026-11-10 (user decision): the old
  criterion "RMS ≲ 0.03 THz vs the old plain rebuild" assumed the old optical modes were right, but LREAL=Auto also shifts
  them. Old − probe optical Γ RMS: WS2_2H 0.029, MoS2_MoTe2_2H 0.024, MoS2_3R 0.034, MoTe2_WSe2_2H 0.055 THz (max 0.16);
  redo − probe: WS2_2H 0.002, MoS2_MoTe2_2H 0.002 (max 0.006). `band_rms_optical_gt3THz` in verification.csv
  (0.01–0.08 THz on 29/42) therefore measures the old LREAL error and is informational only; a value far above ~0.1 THz
  would still warrant a look. Diagnostic scripts used: `/scratch/gowers/lrealf_optshift_2026-11-10/`.
- Acoustic modes at Γ near 0. Mesh minimum ≥ −0.01 THz, otherwise `needs_hiphive` is flagged.
  For flagged bilayers: `TWIST_VARIANT=lrealf python3 phonopy/hiphive_fit_force_constants.py --bilayer <m>_staticpoint`
  (variant-aware: writes into `FINAL_RESULTS_LREALF/<m>`, backup in `backups/`). Rerun verify afterwards.
  Expect fewer flags than the 18/42 hiphive references today, since part of those dips was likely the LREAL noise.

## Promotion (after acceptance and user go-ahead; same pattern as the cellrelax campaign)

1. Archive the 42 old entries of `FINAL_RESULTS_HEALTHY/` and `FINAL_RESULTS/`, and the 42 production
   `phonopy_bilayer_examples/<m>_staticpoint`, into `backups/pre_lrealf_promotion_<date>/` (also in git history).
2. Copy `FINAL_RESULTS_LREALF/<m>` into both result dirs and the lrealf run dirs into production. Verify they are identical.
3. Rebuild the 42 bilayer entries of `FINAL_RESULTS_BARE_PBE_SUBTRACT/` from the new FORCE_SETS (stage 1 + 2 scripts),
   with the hiphive rule decided from step 5. Geometries are unchanged, so the nequix `d3_cache` stays valid.
4. New nequix dataset version (never overwrite v5), retrain e20, rerun the evals. Γ interlayer metrics become meaningful again.
5. Decide whether the production static template gets `LREAL = .FALSE.` for future runs (host-local file).
6. Remove `FINAL_RESULTS_LREALF/` and the variant run dirs, and document the date cut in `workflow/CLAUDE.md`.

**Steps 1–2 DONE 2026-11-29 (user go):** the 42 old entries of `FINAL_RESULTS_HEALTHY/`, `FINAL_RESULTS/` and
`phonopy_bilayer_examples/<m>_staticpoint` were moved to `backups/pre_lrealf_promotion_2026-11-29/`, and the lrealf
results/run dirs copied in (`diff -r` identical for all 42; script + log in `/scratch/gowers/lrealf_promotion_2026-11-29/`).
Promoted entries carry `plain_phonopy/` + `invariance_projection.json` where projected; the 8 old `FINAL_RESULTS/` mesh-check
files (computed from the old FCs) are only in the backup. Steps 3–6 still pending (each needs a user go).

**No-dip fix after promotion (2026-11-30, user: no negative frequencies at all).** The 96×96 verify mesh misses shallow
ZA dips that sit closer to Γ than the first grid point. A dense check (near-Γ 12 directions × 400 points out to |q| = 0.08,
plus a 192×192 mesh; column `dense_min` in verification.csv) found −0.0004…−0.0153 THz in 20 of the 23 uncorrected cells.
Fix: invariance projection on 11 (Γ unchanged), hiphive on the 9 tellurides where projection deepens the dip, at the best
cutoff from a sandbox scan (6.32 Å or 6.7 Å; 4×4 supercells cap the cutoff below L/2 ≈ 7 Å). Result: all 42 dense_min ≥
−1e-5 THz. Corrections now: none 3 / projection 26 / hiphive 13. Γ vs probe (mean |err| shear/breathing): projection
0.013/0.010, hiphive 0.037/0.032 (hiphive is systematically +shear / −breathing), all 42 0.020/0.017 THz. Scripts/logs:
`/scratch/gowers/lrealf_promotion_2026-11-29/` (dense_check.py, proj_sandbox*, hiphive_sandbox/, install_fix.*, final_check.*).
Use the dense check, not the 96 mesh alone, for the no-dip rule.

Not in scope: the 6 monolayers (no interlayer block; LREAL noise there is in the ≲0.02 THz ZA class), and the twisted
cells (already redone grid-tight).

## Force-constant correction (2026-11-19, user rule: minimum mesh frequency must be 0.00, no dips)
Per-bilayer method in `FINAL_RESULTS_LREALF/verification.csv` column `fc_correction`:
- `invariance_projection` (15): `phonopy/project_invariant_force_constants.py` (default pins: rigid-layer Γ block +
  3 lowest optical Γ modes). Γ shear/breathing unchanged from raw DFT; raw FCs kept in `<m>/plain_phonopy/`.
- `hiphive` (4: MoSe2_MoTe2_2H, MoTe2_bilayer_3R, WTe2_bilayer_2H, WTe2_bilayer_3R): projection DEEPENS their ZA dip
  (q⁴-type telluride error), so hiphive is used; pre-fit FCs in `backups/pre_hiphive_fit_correction_*`. Cost: breathing
  vs grid-tight probe −0.054 (MoSe2_MoTe2_2H, WTe2_2H) and −0.122 (WTe2_3R).
- `none` (23): no negative mesh frequency.
Γ probe comparison for all 42: `probe_vs_lrealf_42.csv` (old refs / pre-correction; its WS2_bilayer_3R row is the
EDIFF 1E-6 result, superseded below).

## EDIFF 1E-8 supercell reruns (2026-11-21)
At EDIFF 1E-6 the 4×4×1 supercell forces carry a small, coherent SCF error (per-atom ≤4e-4 eV/Å) that adds up over the
other layer's atoms and softens the interlayer zz block. WS2_bilayer_3R (one-factor rerun, EDIFF 1E-6 → 1E-8, same
displacements; jobs 3492500–511): Γ breathing 0.749 → 0.960 THz vs probe 0.974, shear 0.575 → 0.579 vs 0.594, Γ zz
sum-rule violation 0.19 → 0.006 eV/Å². Installed in the run dir (`disp-XXX/` = EDIFF 1E-8 outputs, old ones in
`disp-XXX/ediff6_<jobid>/`, `ediff8_provenance.json`) and `FINAL_RESULTS_LREALF/WS2_bilayer_3R` (old copy in
`backups/lrealf_ediff6_2026-11-21/`). Analysis: `/scratch/gowers/lrealf_ediff8_2026-11-19/analyze.{py,log}`.
User 2026-11-21: rerun at EDIFF 1E-8 only the cells that need it (MoS2_bilayer_3R, MoTe2_WSe2_3R and the 4 hiphive
tellurides), not all 42.

**Installed 2026-11-26 (user go):** MoS2_bilayer_3R, MoTe2_WSe2_3R, MoSe2_MoTe2_2H, WTe2_bilayer_2H, WTe2_bilayer_3R. Same
layout as WS2_3R (`disp-XXX/ediff6_<jobid>/`, `ediff8_provenance.json`), old results in `backups/lrealf_ediff6_2026-11-26/`.
EDIFF 1E-8 puts Γ shear and breathing within 0.013 THz of the probe in all five. It does **not** remove the ≈−0.025 THz
near-Γ ZA dips, so those are not SCF noise. Corrections (no-dip rule):
- MoS2_bilayer_3R: invariance projection (Γ exact, mesh min 0).
- MoTe2_WSe2_3R: none needed.
- 3 tellurides: projection deepens the dip, so hiphive is used with the best cutoff from a scan on the E8 data:
  MoSe2_MoTe2_2H 7.0 Å, WTe2_bilayer_2H 7.9 Å (= auto), WTe2_bilayer_3R 6.7 Å (auto 6.32 gave breathing −0.125).
  hiphive's Γ error is intrinsic (same on E6 and E8 input). Shear/breathing vs probe: +0.026/−0.016, +0.026/−0.056,
  +0.039/−0.031 THz.

Analysis: `/scratch/gowers/lrealf_ediff8_2026-11-21/{analyze.log, analysis/, hiphive/check.log, postprocess_install.log}`.
**Installed 2026-11-29 (user go): MoTe2_bilayer_3R**, same layout, old results in `backups/lrealf_ediff6_2026-11-29/`
(WAVECARs from the LWAVE fallback left in the scratch rerun dir, not copied). E8 raw Γ vs probe −0.004/−0.000 THz but
mesh min −0.033 → hiphive at 7.62 Å (= auto 7.88, best of a 6.32–8.4 Å scan): shear/breathing vs probe +0.012/+0.002,
mesh min 0. Log: `/scratch/gowers/lrealf_ediff8_2026-11-21/{analyze_MoTe2_3R.log, hiphive/run_MoTe2_3R.log,
postprocess_install_2026-11-29.log}`. All 42 cells are now on their final force constants (all mesh minima 0).

**Re-postprocess gotcha:** the phonopy CLI READS an existing `FORCE_CONSTANTS` in the run dir instead of rebuilding from
the new `FORCE_SETS` (`--noreadfc` is off by default), so `postprocess` on a run dir that was postprocessed before silently
returns the OLD force constants. Move `FORCE_CONSTANTS`, `band.*` and `phonopy.yaml` out of the run dir first, and check
the Γ values from `FORCE_SETS` against `FORCE_CONSTANTS`.
