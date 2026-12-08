# raman/: Gamma phonons and Raman activity of (twisted) TMD bilayers vs twist angle

Goal: Raman shift (= Gamma phonon frequency, cm⁻¹) vs twist angle for MoS2 bilayers from the production Nequix model
(`v7_cotrain_regonly_mae` + D3), validated against the DFT references, compared with experiment (e.g. Quan et al.,
Nat. Mater. 2021). Started 2026-12-07 (branch `raman-twist-2026-12`).

Read-only on `twisted/structures/`, `FINAL_RESULTS_TWISTED/`, `FINAL_RESULTS_HEALTHY/`; writes only inside `raman/`
(`runs/` gitignored, `results/` tracked). Imports nequix's `NequixD3Calculator` and
`scripts/eval_twisted_phonons.{relax_positions,displace_along_mode}`. Everything runs in the nequix uv env
(phonopy 2.47.1, spglib 2.7.0).

## Method

1. **Gamma force constants Φ_G** (n, n, 3, 3), eV/Å²: second derivative of the energy of the periodic cell with respect to
   moving atom i together with all its images. q = 0 needs no supercell: the result is exact for the cell.
   - model: the analytic Hessian of the periodic cell itself (`model_gamma.py`);
   - DFT: Φ_G = √(m_i m_j) D(q=0) from phonopy's dynamical matrix of the supercell FCs (`rc.gamma_fc_from_phonopy`).
2. **ASR + symmetric** (`rc.asr_symmetrize`: alternating orthogonal projections, converges to the closest valid FC).
3. **Space-group average** at symprec 1e-3 (`rc.symmetrize_by_ops`) so degeneracies and irreps are exact. The largest
   frequency change of this step is stored (`max_freq_shift_sym_thz`); DFT refs: ≤ 4e-4 THz (m3), others ≤ 5e-5.
4. **Modes**: eigenvectors of D = Φ_G/√(m m) (phonopy masses and THz conversion). Irreps: phonopy `set_irreps`, every
   set re-derived by character reduction (`rc.reduce_characters`); a disagreement with phonopy's label raises.
   Degenerate sets use a 1e-6 THz tolerance (after step 3 exact degeneracies are ~1e-10 THz). A set that still holds
   more than one irrep (outside the acoustic set) stops the analysis: its weights would mix Raman-active and inactive
   motion. (Fixed 2026-12-07 after review: the earlier 1e-3 THz tolerance merged A2 + E sets in the dense folded
   spectrum, e.g. m3 DFT 400.6 cm⁻¹, and the A2 A1'− weight was counted as Raman-active.)
5. **Raman activity** from the irreps (point groups: twisted homobilayer 32 → A1, E active, A2 inactive; heterobilayer
   3 → all active; 3R 3m → A1, E; 2H −3m → A1g, Eg).
6. **Character weights** (fractions of each degenerate set's motion, mass-weighted, sum to 1):
   - rigid layers: `acoustic`, `shear` (layers against each other in-plane), `breathing` (along z);
   - per-layer monolayer Gamma patterns (fixed by symmetry + centre-of-mass orthogonality): `E'` (M vs X in-plane,
     bulk E2g¹ ~383 cm⁻¹), `E''` (Xt vs Xb in-plane), `A1'` (Xt vs Xb along z, bulk A1g ~405 cm⁻¹), `A2''` (M vs X along z);
     `<label>+` / `<label>-` = same / opposite coefficient in the two layers (Davydov pair);
   - `folded` = 1 − weight on the sublattice-uniform subspace = motion that varies across the moiré cell
     (zone-folded monolayer modes from q ≠ 0).
   Convention check (tests): in 2H, inversion maps Xt(L0) → Xb(L1) and u → −u, so the Raman-active A1g = `A1'+`.
7. **Comparison** (`compare.py`): shear = set with the largest shear weight; LB = Raman-active sets with breathing ≥ 0.05;
   A1g-like = Raman-active sets weighted by the in-phase `A1'+` only (the 2H A1g, the D3 A1 partner, the bright 3R peak;
   `A1'−` is A2u / A2 / nearly dark); E2g-like = Raman-active sets weighted by `E'`. Heterobilayers: per layer
   (`A1'@L0/L1`, `E'@L0/L1`). Three series: DFT, model relaxed (production recipe), model at the DFT geometry
   (`--geom fixed` on `dft` and `healthy` sources). Shifts are plotted relative to each series' own untwisted cell
   (3R at 0° for near0, 2H at 60° for near60); the Quan/Klein overlays are near-0 data and shown for near0 only.
   Caveat: mode-following can break D3 → C2 in model-relaxed cells (m1: imaginary shear pair at the symmetric
   geometry); then every irrep is formally Raman-active. The A1'+/E' weighting keeps the extracted peaks comparable;
   the point group of every row is in the CSV.

## Validation (tests/test_raman_common.py, 30 tests; run from nequix/: `uv run --no-sync python -m pytest ../workflow/raman/tests -q`)

- linear algebra: tensor/matrix round trip, ASR result symmetric + ASR + idempotent + orthogonal projection, eigen
  equation in physical units, degenerate grouping;
- Φ_G by three independent routes (phonopy D(0), explicit image sum with phonopy's maps, explicit supercell fold) agree
  to 1e-8 relative on 5 DFT refs, and the eigen-solver reproduces phonopy's Gamma frequencies to 1e-6 THz;
- basis: 18 layer vectors and 6 rigid vectors orthonormal, rigid span = layer translations, per-set weights sum to 1,
  each basis vector fully distributed over the modes;
- textbook 2H bilayer (D3d): shear = Eg (2-fold, weight > 0.99), breathing = A1g, A1'-pair = {A1g, A2u};
- irreps: integer character reduction for every set, phonopy labels agree, total irrep count = the mechanical
  representation computed independently from spglib operations;
- space-group symmetrization: invariant under every operation, idempotent, keeps ASR, restores degeneracies after noise.

Model-side checks (run-time): `--check-supercell k` folds the k×k×1 supercell Hessian to Gamma and compares with the
direct periodic Hessian; relaxations from the as-built and from the DFT geometry are compared.

## Large cells (m8+, added 2026-12-07)
`model_gamma.py --optimizer auto` (default) keeps ASE BFGS up to 1100 atoms (every run through m7, unchanged) and uses
L-BFGS (memory 100, same maxstep 0.1 Å and fmax) above, because BFGS stores and diagonalizes a dense (3n)² matrix each
step. Equivalence check: m7 re-relaxed with `--optimizer lbfgs --tag-suffix lbfgs` must reproduce the BFGS minimum
(frequencies, gap); result in the log of 2026-12-07. Suffixed runs are ignored by compare.py.

## Commands

```bash
cd nequix
uv run --no-sync python -m pytest ../workflow/raman/tests -q                          # tests
uv run --no-sync python ../workflow/raman/analyze.py --dft dft:MoS2_twist_m1_near0      # DFT reference
cd ../workflow
sbatch --job-name=raman-x raman/sbatch/model_gamma_perlmutter.sbatch --source builder MoS2_twist_m2_near0
cd ../nequix && uv run --no-sync python ../workflow/raman/analyze.py ../workflow/raman/runs/<run>
```
