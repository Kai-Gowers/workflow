# Workflow

Automated VASP + phonopy pipeline for harmonic phonons of 2D materials (monolayers, bilayers and
twisted/moiré bilayers) on a SLURM cluster (NERSC Perlmutter or Andromeda). Structures come from the
Materials Project API with template fallbacks; results land in `FINAL_RESULTS*/` and are converted into
Nequix phonon-fine-tuning (PFT) training data.

`CLAUDE.md` is the detailed reference (campaign history, conventions, gotchas). This file is the overview.

## Pipeline

```
structure → VASP relax → phonopy displacements → VASP statics → FORCE_SETS → phonopy → FINAL_RESULTS/ → Nequix dataset
```

1. **Relaxation**: VASP ionic relaxation (`ISIF = 2`; in-plane `a` fixed, from the MP cache, overrides or the relaxed monolayers)
2. **Phonopy prep**: copy the relaxed CONTCAR to a staticpoint dir and generate displaced supercells (`4 4 1` by default)
3. **Statics**: one VASP single point per displacement (`disp-XXX/`)
4. **Post-process**: build `FORCE_SETS`, run phonopy and copy `band.pdf`, `band.yaml`, `phonopy.yaml`, `FORCE_SETS`,
   `FORCE_CONSTANTS` and `POSCAR` to `FINAL_RESULTS/<material>/`
5. **Curate and correct**: check stability (dense near-Γ check, not just the band path), remove spurious near-Γ dips
   with invariance projection or hiphive, and copy accepted materials into `FINAL_RESULTS_HEALTHY/`
6. **Convert**: write split manifests in `nequix_datasets/`; the training databases are built in `../nequix`

## Requirements

```bash
export MP_API_KEY=<your_key>   # Materials Project API calls (structure / lattice lookups)
```

| Dependency | Role |
|---|---|
| `phonopy` 4.x (CLI `phonopy-init` / `phonopy` + Python API) | displacements, force sets, band structures |
| `mp-api`, `pymatgen` | structure fetch and validation |
| `ase` | structure I/O, dataset conversion |
| `hiphive` (optional) | sum-rule refits of force constants |
| VASP 6, SLURM | external |

Python environments on Perlmutter: the `phonon-env` conda env for the workflow scripts, and the nequix uv env
(`../nequix/.venv`) for anything that needs D3 (`dftd3`) or a Nequix model (e.g. `phonopy/subtract_d3_force_sets.py`,
`phonopy/project_invariant_force_constants.py`, `scripts/export_bare_pbe_subtract_dataset_v4.py`).

Host-specific settings (POTCAR path, VASP module) are auto-detected by `common/host_config.py`
(override with `TWIST_HOST=nersc|andromeda` or `TWIST_POTCAR_PATH`). The VASP/SLURM templates in
`common/*_templates*/` are gitignored and host-local; recreate them on a new host.

## Quick start

### Batch workflow (normal route)

```bash
# 1. relaxations
python3 scripts/batch_management/submit_batch.py --monolayer 1      # or --bilayer N

# 2. displacements + statics (after the relaxations finish)
python3 phonopy/submit_batch.py --monolayer --batch 1

# 3. band structures -> FINAL_RESULTS/
python3 phonopy/postprocess_batch.py --monolayer --batch 1
python3 scripts/check_phonon_stability.py --monolayer          # --bilayer --batch N for a bilayer batch
```

`check_phonon_stability.py` reads only the band path, with a −0.10 THz threshold. The current acceptance rule is
stricter (no negative frequency anywhere, checked with a dense near-Γ scan + fine mesh); see `HANDOFF_lattice_protocol.md`.

`phonopy/submit_batch.py` and `phonopy/prepare_and_submit.py` take `--no-submit` (set up only) and `--dry-run`.
Note: `--dry-run` still writes the staticpoint inputs (POSCAR/INCAR/KPOINTS/POTCAR/bat); it only skips
displacement setup and submission.

### Single material

```bash
python3 phonopy/prepare_and_submit.py --monolayer MoS2               # needs monolayer_examples/MoS2/CONTCAR
python3 phonopy/prepare_and_submit.py --bilayer MoS2_WS2_3R --dim "5 5 1"
# ... wait for the statics ...
python3 phonopy/postprocess_results.py --bilayer MoS2_WS2_3R_staticpoint --dim "5 5 1"
```

Pass the same `--dim` to post-processing that was used for the displacements.

### Bilayers with residual strain or near-Γ dips

Follow `HANDOFF_lattice_protocol.md`: interlayer-gap check, ISIF=4 lattice refinement, phonons, then
force-constant correction (`phonopy/project_invariant_force_constants.py` or the hiphive scripts).

### Twisted bilayers

```bash
python3 twisted/build_twisted_bilayer.py --m 4 --family near0       # model-only moiré cells -> twisted/structures/
```

The DFT route for twisted cells (`TWIST_VARIANT=twisted` / `twisted_gridtight`) is in `CLAUDE.md`.

### Nequix data

The training databases are built in `../nequix` (e.g. `explicit_dispersion/build_bare_subtract_dataset.py`) from the
split manifests in `nequix_datasets/` and the result folders. `scripts/convert_to_nequix.py` writes a plain PBE+D3
database directly:

```bash
python3 scripts/convert_to_nequix.py --source FINAL_RESULTS_HEALTHY \
    --output nequix_datasets/vN_<count>materials/dataset.aselmdb
```

Never regenerate into an existing version folder (see `nequix_datasets/README.md`).

## Repository layout

```
workflow/
├── common/                  shared library, MP client, run variants, host config, VASP templates (host-local)
├── relaxation/              monolayer/ and bilayer/ structure generation + relaxation submission
├── phonopy/                 staticpoint prep, displacements, post-processing, FC corrections, D3 subtraction
├── twisted/                 moiré-cell builders, twisted DFT inputs, labels, share bundle
├── scripts/                 batch management, maintenance, dataset exporters, registry/slide scans
├── thermal_conductivity/    MLIP + phono3py lattice thermal conductivity (own README)
├── data/                    batches/, lattice and material overrides, MP caches, job registries
├── template_structures/     pre-relaxation start structures for the Nequix end-to-end evals
├── nequix_datasets/         dataset split manifests (+ registry-scan labels)
├── FINAL_RESULTS/                          pipeline output, every material (incl. unstable ones)
├── FINAL_RESULTS_HEALTHY/                  hand-curated stable subset (73) used for training
├── FINAL_RESULTS_BARE_PBE_SUBTRACT/        bare-PBE FCs of the 48 Mo/W TMDs by D3 subtraction (own README)
├── FINAL_RESULTS_TWISTED/                  twisted DFT references (grid-tight + invariance-projected)
├── FINAL_RESULTS_TWISTED_BARE_PBE_SUBTRACT/ bare-PBE FCs of MoS2 m1
├── monolayer_examples/, bilayer_examples/, phonopy_bilayer_examples/      run dirs (gitignored)
├── bilayer_examples_twisted/, phonopy_bilayer_examples_twisted_gridtight/ twisted run dirs (gitignored)
├── bilayer_examples_registry_scan6/, bilayer_examples_twisted_slide/      scan run dirs (gitignored)
├── backups/                 archived runs and retired campaigns (gitignored, host-local: older archives cited in
│                            CLAUDE.md may exist only on the host that made them)
├── HANDOFF_lattice_protocol.md   bilayer equilibrium + negative-frequency protocol
└── CLAUDE.md                     detailed reference
```

Module READMEs: [`relaxation/README.md`](relaxation/README.md),
[`relaxation/bilayer/README.md`](relaxation/bilayer/README.md), [`phonopy/README.md`](phonopy/README.md),
[`common/README.md`](common/README.md), [`thermal_conductivity/README.md`](thermal_conductivity/README.md),
[`nequix_datasets/README.md`](nequix_datasets/README.md).

## Materials, stackings and batches

Master list: `common/materials_list.txt`: 13 materials (graphene, BN, MoS2, MoSe2, MoTe2, WS2, WSe2, WTe2, TiS2,
silicene, germanene, GaSe, InSe).

`common/structural_families.py` assigns each material a family and the valid bilayer stackings per pair:

| Pair | Stackings |
|---|---|
| TMD / TMD | `3R`, `2H` |
| honeycomb / honeycomb, monochalcogenide / monochalcogenide | `AB`, `BA` |
| TMD / honeycomb, monochalcogenide / TMD, monochalcogenide / honeycomb | `TM_H`, `TM_H2` |

Batches (`data/batches/`, one JSON per batch): monolayer batches 1–4 and bilayer batches 1–7 are the PBE+D3 production
set (batch 7 = the lattice-mismatch experiment). Monolayer batch 5 and bilayer batches 8–11 belong to the retired
bare-PBE campaign and only make sense with `TWIST_VARIANT=bare_pbe` (see `CLAUDE.md`).

Bilayer example names are `<mat1>_<mat2>_<stacking>` or `<mat>_bilayer_<stacking>` (e.g. `MoS2_WS2_3R`,
`MoS2_bilayer_2H`); a duplicate gets a `_1` suffix.

## VASP settings (Perlmutter templates)

| | relaxation | statics |
|---|---|---|
| INCAR | PBE + D3(BJ) (`IVDW = 12`), `ENCUT = 520`, `PREC = Accurate`, `EDIFF = 1E-6`, `ISIF = 2`, `EDIFFG = -1E-7`, `NSW = 400` | same electronic settings, `IBRION = -1`, `NSW = 0` |
| k-mesh | Γ 21×21×1 | Γ 7×7×1 (supercell) |
| parallel | 2 nodes, `KPAR = 7`, `NCORE = 6` | 6 nodes, `KPAR = 21`, `NCORE = 6` |

Production statics used `LREAL = Auto`. The 42 Mo/W TMD bilayer references were redone with `LREAL = .FALSE.`
(2026-11), because `LREAL = Auto` inflates the interlayer force constants. Twisted references use grid-tight statics
(`LREAL = .FALSE.`, `ADDGRID`, `EDIFF = 1E-8`).

## Outputs

Each `FINAL_RESULTS*/<material>/` holds `POSCAR`, `phonopy.yaml`, `FORCE_SETS`, `FORCE_CONSTANTS`, `band.yaml` and
`band.pdf`. Corrected entries also carry `plain_phonopy/` (the uncorrected phonopy result) and
`invariance_projection.json`. Twisted entries also carry `displacements.extxyz` / `equilibrium.extxyz` (DFT labels)
and `total_dos.dat`.

The band path is Γ–K–M–Γ in phonopy's standardized 120° primitive cell, where K = (1/3, 1/3, 0) (fixed 2026-09-17;
see `CLAUDE.md`).

## Maintenance

```bash
python3 scripts/maintenance/list_jobs.py               # SLURM jobs mapped to workflow dirs
python3 scripts/maintenance/list_jobs.py --job-id 123  # look up one job
```

`scripts/maintenance/cleanup_all.py` is destructive. It cancels **every** SLURM job you own, including jobs that are
not part of this workflow (e.g. nequix GPU jobs), and then deletes `monolayer_examples/` and `bilayer_examples/`.
`--include-phonopy` also deletes the phonopy run dirs **and `FINAL_RESULTS/`**. Run it with `--dry-run` first.
