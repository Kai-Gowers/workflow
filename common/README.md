# common/

Shared library and resources used by every workflow module.

## Modules

| File | Role |
|---|---|
| `materials_project_api.py` | MP API client with caching (`data/mp_structure_cache.json`, `data/mp_lattice_params_cache.json`), P6₃/mmc validation, lattice parameters (a, c, dz, dMX), per-material overrides from `data/mp_material_overrides.json` |
| `structural_families.py` | material families (TMD, binary / single-element honeycomb, monochalcogenide dimer) and the valid stackings per pair (`3R`/`2H`, `AB`/`BA`, `TM_H`/`TM_H2`) |
| `run_variant.py` | `TWIST_VARIANT` switch: suffixes every generated dir, template dir and job registry (e.g. `FINAL_RESULTS_<variant>/`); use `generated_dir()` / `templates_dir()` / `registry_path()` in new scripts |
| `host_config.py` | detects NERSC Perlmutter vs Andromeda; POTCAR path (`TWIST_HOST`, `TWIST_POTCAR_PATH` overrides) |
| `batches.py` | loader for `data/batches/*.json` |
| `cli_helpers.py` | shared argparse flags (`--no-mp`, `--mp-api-key`, `--mp-refresh`, …) |
| `incar_utils.py` | INCAR customization (SYSTEM line etc.) for relaxation and staticpoint dirs |
| `prepare_staticpoint_impl.py` | shared body of `phonopy/{monolayer,bilayer}/prepare_staticpoint.py` |
| `setup_displacements_impl.py` | shared body of `phonopy/{monolayer,bilayer}/setup_displacements.py` (disp-XXX dirs + `sbatch`) |
| `submit_job_impl.py` | shared body of `relaxation/{monolayer,bilayer}/submit_*_job.py` |
| `interlayer_check.py` | post-relaxation interlayer-gap check (`python3 common/interlayer_check.py bilayer_examples/<m>/CONTCAR`) |
| `isif4_lattice_extract.py` | plateaued in-plane `a` from an ISIF=4 OUTCAR (lattice protocol, `HANDOFF_lattice_protocol.md` §2) |
| `fixed_a_scan.py` | fixed-`a` energy-scan dirs, the fallback when ISIF=4 collapses the vacuum (same protocol) |
| `materials_list.txt` | master list of the 13 monolayer materials used for batches and bilayer combinations |

## VASP templates (gitignored, host-local)

| Directory | Used by |
|---|---|
| `relaxation_templates/` | production relaxations (`INCAR`, `KPOINTS`, `bat`) |
| `staticpoint_templates/` | production phonopy statics |
| `relaxation_templates_twisted/`, `staticpoint_templates_twisted/` | `TWIST_VARIANT=twisted` (moiré cells: looser `EDIFFG`, 5×5×1 static k-mesh) |
| `relaxation_templates_twisted_gridtight/`, `staticpoint_templates_twisted_gridtight/` | `TWIST_VARIANT=twisted_gridtight` (grid-tight statics: `LREAL = .FALSE.`, `ADDGRID`, `EDIFF = 1E-8`) |
| `staticpoint_templates_registry_scan/` | `scripts/registry_gap_scan*.py` (bare-PBE grid-tight single points) |
| `*_templates_bare_pbe/` | retired bare-PBE campaign (`IVDW = 12` line removed) |

They differ between Perlmutter and Andromeda (modules, accounts, MPI layout), so git does not carry them. On a new
host, copy the production templates and apply the one documented change for each variant (see `CLAUDE.md`).
Changing a template affects every later run that uses it: test on one example before a batch. The `bat` file is
copied when a run dir is set up, so edit the template, not existing `disp-XXX/bat` files.
