# phonopy/

Finite-displacement phonons for relaxed monolayers and bilayers: staticpoint prep, displacement jobs,
post-processing into `FINAL_RESULTS/`, and the force-constant (FC) corrections applied afterwards.

## Files

| File | Role |
|---|---|
| `prepare_and_submit.py` | all-in-one: staticpoint prep + displacements + `disp-XXX/` setup + `sbatch` for one or all examples |
| `submit_batch.py` | the same for every entry of `data/batches/<kind>_batch_<N>.json` |
| `monolayer/`, `bilayer/` `prepare_staticpoint.py` | step 1 only (thin wrappers around `common/prepare_staticpoint_impl.py`) |
| `monolayer/`, `bilayer/` `setup_displacements.py` | step 2 only (wrappers around `common/setup_displacements_impl.py`) |
| `postprocess_results.py` | `FORCE_SETS` → phonopy → `FINAL_RESULTS/<name>/` |
| `postprocess_batch.py` | `postprocess_results` for every entry of a batch |
| `poscar_utils.py` | POSCAR read/write, species regrouping for phonopy |
| `project_invariant_force_constants.py` | cutoff-free invariance projection of FCs (ASR + Born–Huang rotational + Huang); first-choice near-Γ dip fix |
| `hiphive_fit_force_constants.py` | hiphive constraint fit from the raw `disp-*/vasprun.xml`, λ sweep (stronger) |
| `hiphive_fix_force_constants.py` | hiphive sum-rule enforcement on the existing FCs (quick, weaker) |
| `write_phonon_dos.py` | `total_dos.dat` from stored `phonopy.yaml` + `FORCE_CONSTANTS` |
| `regenerate_band_structures.py` | re-draw `band.yaml`/`band.pdf` from stored FCs along the corrected Γ–K–M–Γ path |
| `subtract_d3_force_sets.py`, `postprocess_bare_pbe_subtract.py` | bare-PBE-by-D3-subtraction pipeline → `FINAL_RESULTS_BARE_PBE_SUBTRACT/` (see its README) |

All scripts honour `TWIST_VARIANT` (dirs become `phonopy_*_examples_<v>/`, `FINAL_RESULTS_<v>/`; templates
`common/staticpoint_templates_<v>/`).

## Workflow

1. **Prepare staticpoint** (`phonopy_<kind>_examples/<name>_staticpoint/`):
   - `POSCAR` ← the relaxed `CONTCAR` of `<kind>_examples/<name>/` (bilayers: atoms regrouped by species for phonopy)
   - `POTCAR` copied from the relaxation; `KPOINTS` from `common/staticpoint_templates/` (Γ 7×7×1), falling back to the
     relaxation's; `INCAR` from the static template with the SYSTEM line set; `bat` from the template
   - displacements: `phonopy-init --dim <dim> -d -c POSCAR` (`phonopy` if `phonopy-init` is missing) →
     `POSCAR-001…`, `SPOSCAR`, `phonopy_disp.yaml`
2. **Set up displacements**: for each `POSCAR-XXX`, a `disp-XXX/` with POSCAR, INCAR, KPOINTS, POTCAR, bat, then
   `sbatch bat` (recorded in `data/job_registry.json`), unless `--no-submit`.
3. **Post-process** (after every `disp-*/vasprun.xml` exists):
   - `phonopy-init --vasp -f disp-*/vasprun.xml` → `FORCE_SETS`
   - writes `band.conf` (`DIM` from `--dim`, `ATOM_NAME` from POSCAR, `BAND = 0 0 0  0.3333 0.3333 0  0.5 0 0  0 0 0`,
     labels Γ K M Γ), then `phonopy -p -s --writefc --config band.conf` → `band.pdf`, `band.yaml`, `FORCE_CONSTANTS`,
     `phonopy.yaml`
   - copies `band.pdf`, `band.yaml`, `phonopy.yaml`, `FORCE_SETS`, `POSCAR`, `FORCE_CONSTANTS` to `FINAL_RESULTS/<name>/`

**Supercell**: default `--dim "4 4 1"` everywhere. Use `"5 5 1"` / `"6 6 1"` when a near-Γ artifact looks finite-size,
and pass the **same** `--dim` to post-processing. Twisted cells use the `phonopy_dim.txt` written by
`twisted/prepare_dft_inputs.py`.

**Band path**: Γ–K–M–Γ in phonopy's standardized 120° primitive cell (`PRIMITIVE_AXES = AUTO`), where
K = (1/3, 1/3, 0). Files made before 2026-09-17 used (2/3, 1/3, 0), which mislabels K; they were regenerated with
`regenerate_band_structures.py`.

## Commands

```bash
cd phonopy
python3 prepare_and_submit.py --monolayer MoS2                       # one monolayer
python3 prepare_and_submit.py --bilayer MoS2_WS2_3R --dim "5 5 1"    # one bilayer
python3 prepare_and_submit.py --bilayer --all --no-submit            # all bilayers, set up only
python3 postprocess_results.py --bilayer MoS2_WS2_3R_staticpoint --dim "5 5 1"
python3 postprocess_results.py --monolayer --all

# batch versions (from workflow/)
python3 phonopy/submit_batch.py --bilayer --batch 3 [--no-submit] [--dry-run]
python3 phonopy/postprocess_batch.py --bilayer --batch 3

# step by step
python3 phonopy/bilayer/prepare_staticpoint.py MoS2_WS2_3R --dim "4 4 1" [--no-displacements]
python3 phonopy/bilayer/setup_displacements.py MoS2_WS2_3R_staticpoint [--no-submit] [--dry-run]
```

Notes:
- `--dry-run` on `prepare_and_submit.py` / `submit_batch.py` still writes the staticpoint inputs (POSCAR, INCAR, KPOINTS,
  POTCAR, bat); it skips displacements and submission. Remove the dir afterwards if it was only a test.
- Regenerating a staticpoint at a new supercell on top of an old run: delete only `FORCE_CONSTANTS`, `band.yaml`,
  `phonopy.yaml`, `band.pdf`, never `phonopy_disp.yaml` / `POSCAR-*`.
- Twisted cells: check that the number of `POSCAR-XXX` equals the atom count before submitting (see `CLAUDE.md`).

## Stability check and FC corrections

Acceptance rule: **no negative frequency anywhere**. The band path and a 96×96 mesh miss shallow ZA dips that sit
closer to Γ than the first grid point, so check densely (near-Γ scans in several directions out to |q| ≈ 0.08 Å⁻¹ plus
a fine Γ-centred mesh). `scripts/check_phonon_stability.py` only reports band-path minima (−0.10 THz threshold).

A spurious near-Γ ZA dip comes from the FCs violating the rotational sum rules (finite supercell + force noise). It is
not a real instability. Fixes, in this order:

```bash
# 1. invariance projection (nequix uv env; no cutoff; Γ shear/breathing pinned, optical modes move < 0.002 THz)
cd ../nequix && uv run python ../workflow/phonopy/project_invariant_force_constants.py ../workflow/FINAL_RESULTS/<name>

# 2. if projection deepens the dip (seen for tellurides): hiphive fit, λ sweep; cutoff < L/2 of the supercell
python3 phonopy/hiphive_fit_force_constants.py --bilayer <name>_staticpoint [--cutoff 6.32]
```

Projection keeps the raw result in `plain_phonopy/` and writes `invariance_projection.json`; re-running starts from
`plain_phonopy/`. It cannot fix q⁴ (bending-rigidity) errors and needs supercells ≥ ~14 Å. Do not hiphive twisted
cells (the cutoff truncates the interlayer block). A dip that survives both, or that plateaus at a nonzero value across
λ, is treated as a genuine instability. Full protocol: `HANDOFF_lattice_protocol.md` §5–6.

After a projection, rerun `write_phonon_dos.py` for cells that have a `total_dos.dat`.

## Output layout

```
phonopy_bilayer_examples/<name>_staticpoint/
    POSCAR POTCAR KPOINTS INCAR bat SPOSCAR phonopy_disp.yaml POSCAR-001 …
    disp-001/{POSCAR,INCAR,KPOINTS,POTCAR,bat, + VASP outputs}  …
    FORCE_SETS band.conf band.yaml band.pdf FORCE_CONSTANTS phonopy.yaml      (after post-processing)

FINAL_RESULTS/<name>/
    POSCAR phonopy.yaml FORCE_SETS FORCE_CONSTANTS band.yaml band.pdf
    [plain_phonopy/ invariance_projection.json]   (after projection)
```
