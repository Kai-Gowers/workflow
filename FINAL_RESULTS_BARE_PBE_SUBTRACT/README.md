# FINAL_RESULTS_BARE_PBE_SUBTRACT — bare-PBE phonons by explicit D3 subtraction

Generated 2026-11-30 by `phonopy/subtract_d3_force_sets.py` (stage 1, nequix uv env) and
`phonopy/postprocess_bare_pbe_subtract.py` (stage 2, workflow conda env). 48 Mo/W TMDs, same set and
geometries as `FINAL_RESULTS_HEALTHY` restricted to `nequix_datasets/v4_tmd_only`.

**What these are.** Bare-PBE harmonic phonons *at the PBE+D3-relaxed geometry*. The DFT-D3(BJ) term (VASP
`IVDW = 12` parameters, evaluated with simple-dftd3; see `nequix/explicit_dispersion/README.md`) is subtracted
from the VASP forces on every displaced supercell, together with the equilibrium D3 force, so the result is what
phonopy would give for PBE-only forces on a structure that *is* a PBE minimum in the harmonic sense:

    F_bare(disp) = F_ref(disp) - [ F_D3(disp) - F_D3(eq) ]

The structures were **not** re-relaxed with bare PBE (that was the separate `TWIST_VARIANT=bare_pbe` DFT campaign,
retired 2026-10-06; its `FINAL_RESULTS_BARE_PBE/` is archived in `workflow/backups/bare_pbe/`). The residual bare-PBE force -F_D3(eq) (0.10-0.17 eV/A, mostly interlayer / chalcogen z)
is recorded per material and the stress placeholder is unchanged from the reference.

**Pipeline per material** (`<material>/`):

| file | content |
|---|---|
| `POSCAR`, `phonopy_disp.yaml`, `band.conf` | unchanged geometry / cell setup / band path from the reference run |
| `FORCE_SETS` | bare-PBE displaced forces (above) |
| `d3_subtraction.npz/.json` | every D3 quantity used (F_D3 per displacement, F_D3(eq), E_D3, stress) and sanity numbers |
| `plain_phonopy/` | step 1: plain `phonopy -p -s --writefc` result (FC_SYMMETRY on), kept for all 48 |
| `FORCE_CONSTANTS`, `band.yaml`, `band.pdf`, `phonopy.yaml` | final result: = plain for 31 materials, hiphive-fit for 17 |
| `hiphive_fit.json` | (17 materials) cutoff, lambda sweep, chosen lambda — where the PBE+D3 reference had been hiphive-corrected, plus forced (--force-hiphive, user request 2026-10-06) on MoS2, MoTe2, MoTe2_bilayer_2H to remove the small ZA dips their plain references also carry |
| `bare_vs_pbed3.json` | band-path / 40x40x1-mesh minima and RMS difference to the PBE+D3 reference on its own q-points |

**Headline.** RMS(bare - PBE+D3) over all bands: mean 0.0106 THz, range 0.0059-0.0402 THz.
The pure D3 effect at fixed geometry is `rmse_plain_bare_vs_plain_pbed3_THz` (plain phonopy on both sides); for the
17 hiphive materials `rmse_vs_pbed3_THz` additionally contains the mismatch between this refit and the reference's own
hiphive step (`rmse_pbed3_ref_vs_plain_pbed3_THz` shows how large that step was), so use the plain-vs-plain column for
"what does D3 do to the bands".
Lowest band-path frequency after post-processing: -0.0000 THz (MoS2_WS2_2H).
See `summary.csv` for every material.

## 2026-11-30 rebuild of the 42 bilayers (lrealf promotion step 3) — hand-written addendum

The auto-generated text above predates this rebuild and only knows "plain" or "hiphive". For the 42 bilayers it is
superseded as follows (the 6 monolayers are unchanged):

- **Source.** Stage 1 was re-run on the promoted LREAL=.FALSE. references in `FINAL_RESULTS_HEALTHY` (lrealf campaign,
  campaign README archived in `workflow/backups/lrealf_redo/lrealf_redo/README.md` and git history). Geometries are unchanged, so D3 values are unchanged in kind. The old
  entries are in `backups/pre_lrealf_bare_subtract_2026-11-30/` (and git history).
- **No-dip rule (user, 2026-11-19 / 2026-11-30): no negative frequency anywhere**, checked densely (near-Γ 12 directions ×
  400 points out to |q| = 0.08 + 192×192 mesh, threshold −1e-4 THz). The 40×40 mesh and band path used by stage 2 miss shallow
  near-Γ ZA dips. All 42 plain bare FCs dipped (−0.0002…−0.065 THz; the old LREAL=Auto set had plain dips up to −0.51).
- **Correction** (per cell in `no_dip_correction.csv`):
  - 28: invariance projection (`phonopy/project_invariant_force_constants.py`, default pins). Γ shear/breathing exactly
    equal to the raw bare FC; `invariance_projection.json` written; raw in `plain_phonopy/`.
  - 14 tellurides, where projection deepens the dip: stage-2 hiphive (`--force-hiphive`) at the cutoff that best preserves
    the raw Γ shear+breathing among dip-free fits (auto / 6.32 / 6.7 Å; 4×4 supercells cap the cutoff below L/2 ≈ 7 Å). Cost vs
    raw: Γ shear +0.030 (max 0.058), breathing −0.061 (max 0.080) THz on average. Their `hiphive_reason` says "forced
    (--force-hiphive)…" and the line above attributes that to 2026-10-06; for these 14 the reason is this no-dip rule.
  - `hiphive_rotational_fit_required` in `d3_subtraction.json` compares the plain rebuild against the new reference FCs,
    which are themselves projection- or hiphive-corrected. It is no longer a decision input; ignore it.
- **Result.** All 42 `dense_min` ≥ −1e-5 THz. RMS(bare − PBE+D3) over the 42: mean 0.0095 THz (old set 0.0108). The plain-vs-plain
  D3 effect is 0.0095 in both.
- Logs and scripts: `/scratch/gowers/lrealf_baresub_2026-11-30/`.
