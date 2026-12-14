# thermal_conductivity/: lattice κ of (twisted) TMD bilayers from MLIP force constants

Goal: in-plane lattice thermal conductivity versus twist angle, κ(θ), to look for "magic" angles. Uses phono3py with
force constants from the Nequix MLIP (started 2026-11-03).

The DFT data only has harmonic force constants (FC2) for a few moiré cells. κ also needs the 3rd-order force constants (FC3),
which would take 10⁴–10⁵ DFT supercells per moiré cell. So FC3, and for an angle scan FC2 as well, come from the model.

This folder is separate from the DFT pipeline:
- It only reads from the sources below and only writes inside `thermal_conductivity/`.
- It edits no existing script; it imports a few functions.

## Status levels: read these before quoting a number

Every `kappa.json` carries a per-FC2-variant `status`:

| status | meaning |
|---|---|
| `invalid` | FC2 has an imaginary mode < −1e-3 THz (near-Γ G–M/G–K scans or the κ mesh). κ is skipped, or with `--allow-imaginary` computed but flagged. Not a physical result. |
| `diagnostic` | `--no-relax` (geometry not at the model's minimum) or `--fc2 dft` (DFT FC2 + model FC3, a sensitivity test only, not a validation of the anharmonicity). |
| `ran` | The plumbing worked. No convergence claim. |

Two higher levels are set by evidence, not by a flag:
- **converged**: FC3 cutoff, FC3 supercell, amplitude and q-mesh checked for that cell type (`checks.py`).
- **validated**: the MLIP's FC3 has been checked against DFT FC3 on a small cell. That check is DFT work, done only on request.

No κ(θ) claim before "validated".

## Inputs (read only)

| `--source` | path | used for |
|---|---|---|
| `builder` | `twisted/structures/<name>/{POSCAR,twist.json}` | any commensurate angle; the κ(θ) scan |
| `dft` | `FINAL_RESULTS_TWISTED/<name>/{POSCAR,phonopy.yaml,plain_phonopy/FORCE_CONSTANTS}` | DFT-relaxed cells; DFT FC2 for `--fc2 dft` |
| `healthy` | `FINAL_RESULTS_HEALTHY/<mat>_bilayer_{3R,2H}/POSCAR` | θ = 0 / 60° endpoints; also the per-material thickness `t` |

Imported, unchanged:
- `phonopy/project_invariant_force_constants.{project,evaluate}` for the FC2 invariance projection and its diagnostics.
- `nequix/explicit_dispersion/d3.NequixD3Calculator`:
  - forces = F_nequix + F_D3
  - `get_hessian` = H_nequix + the analytic D3 Hessian
- `nequix/scripts/eval_twisted_phonons.relax_positions`: positions-only BFGS relaxation, cell fixed.

## Environments

| stages | env | why |
|---|---|---|
| 0, 2, 4 (`build_cells`, `make_fc3_disps`, `run_kappa`, `checks`, `summarize`) | workflow conda env with phono3py matching its phonopy: Andromeda **4.1.0** (2026-11-03); NERSC `phonon-env` **4.4.0** (pip `--no-deps`, 2026-12-07; phonopy 4.4.0 there) | phono3py |
| 1, 3 (`model_forces relax/forces/fdcheck`) | nequix uv env, GPU | the model |

Data moves between the two only through files in `runs/`. Nothing changes in nequix's pyproject or lock.

## Pipeline

```
build_cells.py      runs/<run_id>/input/{POSCAR,meta.json} + runs/<run_id>/<tag>/params.json
model_forces relax  <tag>/relaxed/{POSCAR,relax.json}        positions-only, fmax 1e-4 eV/Å, cell fixed
make_fc3_disps      <tag>/fc3/{phono3py_disp.yaml,supercells.extxyz,phonon_supercell.extxyz,estimate.json}
model_forces forces <tag>/fc3/{forces_fc3.npz,fc2_model_raw.npy}
run_kappa           results/<run_id>/<tag>/{kappa.json,kappa_T.csv,kappa_cumulative_*K_*.csv,fc2_check.json,kappa_T.png}
```

Names:
- `run_id = <name>__<source>[__rep<N>]`
- `tag = <model stem minus "nequix-healthy-2d-">[_d3][__<variant>]`

`params.json` holds every knob, so a run is reproducible from it plus `input/`.

### Commands

Run from `workflow/`. Use the cluster for all compute; the login node is capped at 15 % CPU.

```bash
# configure (light)
python3 thermal_conductivity/build_cells.py --source dft MoS2_twist_m1_near0
python3 thermal_conductivity/make_fc3_disps.py --from-input runs/MoS2_twist_m1_near0__dft/<tag>   # cost estimate only

# run (one GPU job per cell; skips finished stages, so a resubmit resumes)
# NERSC Perlmutter: use sbatch/kappa_pipeline_perlmutter.sbatch (same args; wraps the Andromeda body)
mkdir -p thermal_conductivity/runs/logs
sbatch --job-name=kappa-MoS2_twist_m1_near0 thermal_conductivity/sbatch/kappa_pipeline.sbatch \
       thermal_conductivity/runs/MoS2_twist_m1_near0__dft/<tag>

# validation suite on the untwisted 3R bilayer
python3 thermal_conductivity/checks.py setup        # prints the sbatch lines
python3 thermal_conductivity/checks.py report       # results/checks/<cell>/<tag>/report.{json,md}

# kappa(theta)
python3 thermal_conductivity/summarize.py --tag <tag> --T 300
```

### Defaults (all are `build_cells.py` flags)

| knob | default | note |
|---|---|---|
| model | `checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx` (production twisted model `v7_cotrain_regonly_mae`, since 2026-12-07; the v5 default was deleted 2026-12-06) | `--d3 auto`: on for baresub models, refused for others (`nequix-omat-1` has dispersion in its targets) |
| relaxation | positions only, fmax 1e-4 eV/Å, cell fixed, then mode-following: Γ of the FC2 supercell below −0.005 THz → kick 0.3 Å along the softest mode, re-relax at fmax 2e-5, ≤ 5 rounds (production twisted recipe, 2026-12-06) | `--no-relax` → `diagnostic`; `--max-follow 0` = the pre-2026-12 plain relaxation |
| FC2 supercell `k2` | `twist.json` `phonopy_k_recommended`, else ceil(25 Å/a) capped at 900 atoms; DFT dim for `--fc2 dft` | |
| FC3 supercell `k3` | ceil(12 Å/a) | convergence knob |
| FC3 amplitude / pair cutoff | 0.03 Å / 6 Å | `cutoff_pair_distance` chooses which displaced **pairs** are computed. It is not a cutoff on triplet distance. 6 Å is a starting value only. |
| q-mesh | n×n×1, n = ceil(100 Å/a); Δq recorded | converge per cell type; 2D ZA modes converge slowly |
| transport | RTA + isotope scattering, T = 100–500 K | `--lbte`, `--wigner` (SMM19 populations + coherences), `--boundary-mfp` |
| FC2 for κ | `projected` | `--fc2-variants raw projected` runs both |
| Huang projection | applied only if the residual in-plane model stress ≤ 0.3 GPa | otherwise translational + rotational only, recorded |

### Units

Phono3py normalises κ by the vacuum-padded cell volume, so `kappa_cell` depends on the vacuum and is never compared across cells.
- **Primary: sheet conductance** `kappa_sheet = kappa_cell · h` in nW/K, with h = V/A. It needs no thickness convention.
- `kappa_2D = kappa_sheet / t` in W/(m·K), for literature comparison.
  - t = 2 × the interlayer metal–metal z distance of the untwisted 3R bilayer (FINAL_RESULTS_HEALTHY); MoS2 gives 12.05 Å.
  - t is fixed per material and the same at every angle, so it cannot create an angle trend.

### Integrity checks built in

- **Force handoff.** The disp_ids in `forces_fc3.npz`, `supercells.extxyz` and phono3py's dataset must agree.
  - Each evaluated supercell must match phono3py's within 1e-6 Å.
  - Position digests must agree between what was evaluated and what was written.
  - A stage-2 spot check confirms that each id moves only its own atoms.
  - Phono3py numbers first-atom displacements 1..N₁ before the pairs, and `supercells_with_displacements[k]` has id k+1.
  - Same-atom ±d pairs give the perfect cell; that is expected.
- `primitive_matrix='P'` everywhere. Phono3py and phonopy 4.x default to `auto`, which re-expresses the 60° cells.
- FC3 translational and j↔k permutation residuals are recorded before and after symmetrization.
- FC2 raw vs projected: Γ modes, near-Γ ZA fits on G–M and G–K, mesh minimum, and κ for both on the validation cells.
- `fdcheck`: analytic Hessian (incl. D3) vs central finite differences of the wrapped forces (δ = 0.002/0.005/0.01 Å).
- `estimate.json`: displacement count, FC2/FC3 memory, irreducible q-points, LBTE collision-matrix size, before any heavy run.

## Campaign scripts (2026-12-11)

- `twist_scan.py {setup,submit,report}`: κ(θ) effect-size scan. MoS2 3R / 2H / twisted m1–m3 (near0), RTA, v7 model, FC2 raw + projected
  (projected only for m2/m3). Every cell is sampled at the same q-point density, n = ceil(L/a), with L = 200 / 300 / 500 Å
  (m2/m3: 200 / 300 only; m2 at 500 would take about 2 days). Only the primary (L = 300) tag runs relax + forces; the other mesh tags
  symlink its `relaxed/` and `fc3/`. Forces run on a GPU job (`KAPPA_STOP_AFTER_FORCES=1`); κ runs on a full CPU node
  (`sbatch/kappa_cpu_perlmutter.sbatch`, dependent job). Report → `results/twist_scan/<tag>/report.md`.
- `bulk_kappa.py {build,relax,disps,forces,kappa,report}`: bulk 2H-MoS2 (P6₃/mmc, built from the 2H bilayer with c = 2·dz, then
  a full cell relaxation with the model under FixSymmetry). FC2 8×8×3, FC3 4×4×2, cutoff 6 Å, amplitude 0.03 Å. Gives LBTE + RTA
  for κ_inplane and κ_zz at the Eriksson mesh (30×30×10, with and without isotopes) and at 40×40×12, plus RTA at 48×48×16 and
  64×64×20. Compared against Eriksson et al. ACS Nano 2023 Fig. 2c and experiment. This is a setup sanity check, not a validation
  of FC3. Sbatch: `sbatch/bulk_gpu_perlmutter.sbatch`, then the CPU sbatch with `KAPPA_SCRIPT="thermal_conductivity/bulk_kappa.py kappa"`.

### Split RTA runs (`run_kappa.py --part I/N` / `--assemble`, 2026-12-13)

The unsplit RTA computes every ir grid point in one process with no checkpoint. m1 L500 and bulk 2H hit the 24 h wall and
lost everything; m2 L300, m3 L300 and m3 L200 were OOM-killed (490 GB) 19–29 min into the transport step. `--part I/N` computes the
scattering rates (incl. isotope) of the strided slice I::N of phono3py's ir grid points (BZ-grid indices, `is_kappa_star`) and
writes per-grid-point `kappa-m<mesh>-g<gp>.<variant>.hdf5` files plus a `part_III_of_NNN.json` marker into
`runs/<run>/<tag>/kappa/gamma_parts_<variant>/`; nothing goes to `results/`. `--assemble` checks that the markers form one complete
split on the same mesh, that the slices cover the ir set exactly once and that every gamma file exists, then lets phono3py read the
gammas back (`read_gamma`) and writes the usual results (`kappa.json` gets `assembled_from_parts`). RTA only. Every part
re-does the FC3/FC2 setup, which is deterministic and takes ~10 min for m1. Validated on 3R at 16×16: 3-part split + assemble is
bit-identical to the unsplit run (κ(T) tensor, per-mode gamma, gamma_isotope). The CPU sbatch takes `KAPPA_NPARTS` (array
task i → `--part i/N`) and `KAPPA_ARGS` (e.g. `--assemble`); the usage is in its header.
Splitting bounds the wall time per job and keeps finished grid points. It does not lower the peak memory of a single grid
point, so whether it also fixes the m2/m3 OOM still has to be measured.

Results (2026-12-13/14, NERSC):
- m1 L300 split (4 parts, 45–52 min, MaxRSS ~33 GB each, + 12 min assemble) is bit-identical to the unsplit run
  (κ_sheet(300 K) projected 112.677 nW/K). Part times sum to the unsplit transport time (no overhead beyond the ~10 min setup).
- m1 L500 split (8 parts, 2.5–3.8 h each): projected κ_sheet(300 K) = 113.331 nW/K, +0.6 % vs L300 → converged in L.
  Raw FC2 is again INVALID (−0.0012 THz on Γ-K).
- **m3 OOM is not fixed by splitting.** One ir grid point (`--part 2/1000`) of m3 L300 at OMP 128 / 32 / 8 was OOM-killed every
  time at ~1150 s. RSS stays at 6–15 GB, then jumps to 325–490 GB inside one 15 s sample, regardless of the thread count, so it
  is a single large allocation, not per-thread buffers. Which array it is has not been found (paused 2026-12-14).
  Probe script: `$SCRATCH/claude_scratch/kappa_memprobe/` on NERSC (not in git).

## Physics limitations (also in every `kappa.json`)

- **3-phonon scattering only, with FC2/FC3 at 0 K.**
  - Not included: 4-phonon scattering, temperature-renormalised phonons, thermal expansion of the vdW gap. All three matter most for the soft ZA and interlayer modes.
  - Phono3py has no 4-phonon solver, and 4-phonon (FC4 plus a quartic phase space) is out of reach at 126–666 bands.
  - Bilayers lack the σh mirror, so the 3-phonon ZA selection rule that makes 4-phonon decisive in flat monolayers (graphene) does not apply.
  - Optional follow-up: a 4-phonon check on the 6-atom 3R endpoint with an external code (e.g. FourPhonon) and MLIP FC4.
- **Only commensurate angles exist** (near0: 21.8 / 13.2 / 9.4 / 7.3 / 6.0°, …).
  - A "magic angle" means an extremum on that discrete set.
  - Each cell has its own imposed strain; the residual model stress is recorded in `relax.json`.
- **Fixed in-plane cell.** Moiré reconstruction below about 3° would need much larger cells.
- **Deployed-model caveats (2026-11):**
  - It inherits the LREAL-inflated interlayer FCs of the reference set (Γ shear about 2× too stiff; the `lrealf` redo is running).
  - It gives an imaginary Γ shear pair in twisted cells, so twisted runs are expected to come out `invalid` until the retrained model exists.
- **The MLIP never saw 3rd derivatives in training.** Its FC3 is untested until the DFT FC3 check.
