# LREAL=.FALSE. multilayer graphene + hBN heterostructures (`TWIST_VARIANT=lrealf_ml`)

Started 2026-12-11. Untwisted PBE+D3 phonon references with `LREAL = .FALSE.` in **both** the relaxation and
the statics. Additive only: `build_inputs.py` and host-local templates `common/*_templates_lrealf_ml/` (production
templates with only the LREAL line changed); no shared script edited. Run dirs `bilayer_examples_lrealf_ml/`,
`phonopy_bilayer_examples_lrealf_ml/` (gitignored) → `FINAL_RESULTS_LREALF_ML/` (variant default output).

| name | what | atoms | phonopy dim | displacements |
|---|---|---|---|---|
| graphene_bilayer_AB | Bernal bilayer (redo of LREAL=Auto reference) | 4 | 5 5 1 | 4 |
| graphene_trilayer_ABA | Bernal trilayer (P-6m2) | 6 | 5 5 1 | 6 |
| graphene_trilayer_ABC | rhombohedral trilayer (P-3m1) | 6 | 5 5 1 | 6 |
| graphene_tetralayer_ABCA | rhombohedral tetralayer (P-3m1) | 8 | 5 5 1 | 8 |
| graphene_BN_AB / _BA | 1x1, production registries, a = mean (±0.86 %) | 4 | 5 5 1 | 8 |
| MoSe2_BN_3on4 / WSe2_BN_3on4 | aligned 3x3 TMD / 4x4 hBN, M over B (±0.9 %) | 59 | 2 2 1 (236 at) | 76 |
| MoS2_BN_4on5 | aligned 4x4 MoS2 / 5x5 hBN, M over B (∓0.28 %) | 98 | 1 1 1 (12.6 Å) | 120 |

Lattice from the refined monolayers in `FINAL_RESULTS_HEALTHY/<mat>/POSCAR`. Heterostructures get `LDIPOL/IDIPOL=3`.
1x1 cells keep the production relaxation (21x21x1, EDIFFG -1E-7, 2 nodes/5 h). Supercells use the same k-density
(ceil(21/n)), EDIFFG -1E-4 (twisted precedent), 4 nodes/24 h. Graphene stacks with N > 2 use c = 20 + 3.42(N-2) Å so the
vacuum stays at the production bilayer value. ENCUT stays 520 eV (production).

## Steps (export `TWIST_VARIANT=lrealf_ml`, phonon-env)

```bash
python3 scripts/lrealf_multilayer/build_inputs.py init-templates      # once per host
python3 scripts/lrealf_multilayer/build_inputs.py build               # all 9 (or names)
python3 relaxation/bilayer/submit_bilayer_job.py bilayer_examples_lrealf_ml/<name>
# after relaxation:
python3 phonopy/prepare_and_submit.py --bilayer bilayer_examples_lrealf_ml/<name> \
    --dim "$(cat bilayer_examples_lrealf_ml/<name>/phonopy_dim.txt)" --no-submit
python3 scripts/lrealf_multilayer/build_inputs.py patch-statics <name>   # static KPOINTS + dipole, BEFORE disp dirs
python3 phonopy/bilayer/setup_displacements.py <name>
python3 phonopy/postprocess_results.py --bilayer <name>_staticpoint --dim "..."
```

Relaxations submitted 2026-12-11: jobs 63042714 (graphene_bilayer_AB), 63042717 (graphene_BN_AB), 63042720 (graphene_BN_BA),
63042722 (ABCA), 63042724 (ABA), 63042725 (ABC), 63042726 (MoS2_BN_4on5), 63042728 (MoSe2_BN_3on4), 63042729 (WSe2_BN_3on4).

**LDIPOL two-step start (2026-12-11).** graphene_BN_AB (63042717) diverged in its first SCF (LDIPOL/IDIPOL=3 from random
wavefunctions → "Sub-Space-Matrix is not hermitian", E → −250 eV, MPI_Abort). `dipole_twostep.py <dir>...` patches a run dir:
step 1 = `INCAR.pre` (SCF only, no LDIPOL, writes WAVECAR/CHGCAR), step 2 = the original INCAR + ISTART=1, ICHARG=1,
DIPOL = slab centre, AMIX=0.2; both steps run in one `bat`; old outputs → `failed_<jobid>/`. Applied to graphene_BN_AB/BA,
resubmitted as 63053275 / 63053277 (63042720 cancelled before it started). If the hBN/TMD dipole jobs (63042726/28/29) diverge
the same way, apply the same script.

2026-12-12: MoS2_BN_4on5 (63042726) failed in 27 s with VASP "type information is not consistent with the number of types":
the builder kept tiled layer order, so the POSCAR had one species entry per Mo-S / B-N run (82 entries; MoSe2/WSe2_BN_3on4 had 50
and ran). `finish()` now groups atoms by element (stable; layer order kept within each element) and `build` asserts one entry per
element. Rebuilt (same 98 atoms, cell, INCAR/KPOINTS/bat; failed outputs in `MoS2_BN_4on5/failed_63042726/`) and resubmitted as
63088131. The running MoSe2/WSe2_BN_3on4 relaxations (63042728/29) keep the 50-entry layout (same POTCAR per element, so forces
are unaffected); regroup their CONTCARs by element before `prepare_and_submit.py` so the statics get the normal layout.

2026-12-12 (evening): all three hBN/TMD LDIPOL relaxations diverged without crashing: total energy jumping between steps
(MoSe2_BN: -1230, -438, +120, -18120, -31496 eV; sensible ~ -430), the first 13 ionic steps all at NELM = 200, forces still
1.5-2.6 eV/A (MoS2_BN 275 eV/A) after 8-20 steps. Cancelled 63042728 (20.3 h), 63042729 (20.2 h), 63088131 (6.1 h); outputs in
`<name>/failed_<jobid>/`. MoSe2/WSe2_BN rebuilt with the species-grouping fix (same atoms/cell/INCAR/KPOINTS/bat, verified), then
`dipole_twostep.py` on all three. Resubmitted: MoSe2_BN_3on4 63098295, WSe2_BN_3on4 63098296, MoS2_BN_4on5 63098297.

2026-12-13: the two-step runs 63098295/96/97 converged energetically (no divergence) but hit NSW=400 with fmax 3.5e-4 / 3.5e-4 /
5.0e-4 eV/Å (still halving every ~100 steps; residual on the hBN B/N atoms). Continued from CONTCAR: outputs moved to
`<name>/run1/` (incl. `POSCAR.initial`), CONTCAR → POSCAR, same two-step bat (fresh no-dipole SCF on the new geometry, then LDIPOL
relax). Resubmitted: MoSe2_BN_3on4 63128676, WSe2_BN_3on4 63128678, MoS2_BN_4on5 63128679.

2026-12-13 (later): continuations converged — MoSe2_BN_3on4 in 60 steps (fmax 9.1e-5 eV/Å), WSe2_BN_3on4 in 88 (7.0e-5); energy
unchanged to 1e-5 eV. MoS2_BN_4on5 (63128679) still running. Statics for the two converged cells (user go-ahead, all submitted at once):
- `prepare_and_submit.py --no-submit` already creates the `disp-*` dirs (with template KPOINTS 7x7x1, no dipole). Since
  `patch-statics` refuses once they exist, the fresh input-only dirs were deleted, `patch-statics` run (5x5x1, LDIPOL), then
  `setup_displacements.py <name> --no-submit`. Order for the next cell: prepare (no-submit) → delete disp-* → patch-statics →
  setup_displacements --no-submit → per-disp patches below → submit.
- Per disp dir (campaign-local, templates untouched): `dipole_twostep.py` (no-dipole SCF → LDIPOL SCF from its WAVECAR/CHGCAR; a
  cold-start LDIPOL SCF diverged for every hetero cell in this campaign), `KPAR = 7` (template 21 is for 7x7x1; 5x5x1 displaced
  supercells have ~13 ir k-points), `-t 8:00:00` (template 5 h), and `rm -f WAVECAR CHG CHGCAR` after a successful step 2.
- 76 displacements each (P3m1, 236-atom 2x2x1 supercells). Jobs MoSe2_BN 63132737–63132820, WSe2_BN 63132821–63132907.
  Cost estimate (scaled from twisted MoS2_WS2 m2 grid-tight statics, 1.3 node-h each) ≈ 3–5 node-h per static, ~500–900 node-h
  for both; check the first finished ones (pre/ SCF converged, step-2 energy close to step 1, no NELM hits).

2026-12-14: MoSe2_BN_3on4 / WSe2_BN_3on4 statics all COMPLETED (76 + 76; 6.7–7.4 h each on 6 nodes, ~6,500 node-h in total,
7–13× the estimate above). All vasprun complete, no NELM hits, E0 spread 2.5 meV. `postprocess_results.py --bilayer <name>_staticpoint
--dim "2 2 1"` → `FINAL_RESULTS_LREALF_ML/{MoSe2_BN_3on4,WSe2_BN_3on4}/`. Both bands are ≥ 0 except a doubly-degenerate imaginary
Γ mode: MoSe2_BN −0.238 THz (−8.0 cm-1), WSe2_BN −0.157 THz (−5.2 cm-1), fading out ~0.05 along Γ-K. Its eigenvector is the
rigid in-plane interlayer shear (99.4–99.5 % explained by uniform per-layer translations, TMD against hBN): the near-flat sliding
landscape of the aligned cell plus FC noise, not a structural instability. Left UNCORRECTED (no projection/hiphive applied).
MoS2_BN_4on5 relaxation converged (E0 −811.2137 eV); its 120 statics were fully prepared (8x8x1 since L = 12.585 < 12.6 Å, KPAR 21,
two-step dipole, 8 h) in `phonopy_bilayer_examples_lrealf_ml/MoS2_BN_4on5_staticpoint/` on NERSC, but sbatch refused them (user
balance 0 node-h). **Campaign ended here: no compute left (user decision 2026-12-14).**
