# relaxation/bilayer/

Builds bilayer structures from relaxed monolayers and sets up / submits their VASP relaxations.
`scripts/batch_management/submit_batch.py --bilayer N` drives these scripts for a whole batch.

## Files

| File | Role |
|---|---|
| `generate_bilayer_combinations.py` | writes `bilayer_combinations.txt`: every compatible pair × its valid stackings |
| `generate_bilayer_poscar.py` | builds one bilayer POSCAR (stacking, lattice, gap); also imported by `twisted/` builders |
| `relaxed_monolayer.py` | loads `monolayer_examples/<mat>/CONTCAR` (POSCAR fallback) |
| `create_bilayer_example.py` | creates `bilayer_examples/<name>/` (POSCAR, POTCAR, INCAR, KPOINTS, bat) |
| `create_all_bilayers.py` | runs `create_bilayer_example` for every line of `bilayer_combinations.txt` |
| `submit_bilayer_job.py` | `sbatch`es existing example dirs (recorded in `data/job_registry.json`) |
| `bilayer_combinations.txt` | generated list (90 lines incl. header) |

Templates come from `common/relaxation_templates/` (host-local).

## Prerequisite: relaxed monolayers

By default a bilayer is stacked from the two relaxed monolayers in `monolayer_examples/<mat>/CONTCAR`. If a monolayer
is not relaxed yet, building its bilayers fails. `--use-templates` builds from ideal template coordinates
(MP / override lattice parameters) instead.

## Naming and stackings

Example dirs are named after the bilayer: `<mat>_bilayer_<stacking>` (homobilayer) or `<mat1>_<mat2>_<stacking>`
(heterobilayer, `mat1` = bottom layer), e.g. `MoS2_bilayer_3R`, `MoS2_WS2_2H`, `MoSe2_GaSe_TM_H`. If the dir already
exists, `create_bilayer_example.py` appends `_1`, `_2`, … (or pass `-n <dirname>`).

Valid stackings per pair (`common/structural_families.py`):

| Pair | Stackings | Geometry |
|---|---|---|
| TMD / TMD | `3R`, `2H` | `3R`: top layer translated by (1/3, 1/3), same orientation; `2H`: top layer rotated 180° |
| honeycomb / honeycomb, monochalcogenide pairs | `AB`, `BA` | registry shifts (1/3, 1/3) / (2/3, 2/3) |
| TMD / honeycomb, monochalcogenide / TMD or honeycomb | `TM_H`, `TM_H2` | registry shifts (1/3, 1/3) / (2/3, 2/3) |

## Lattice constant, gap and cell

- **In-plane `a`**: a per-bilayer entry in `data/bilayer_lattice_overrides.json` wins (ISIF=4 residual-strain
  corrections, about 50 entries; see `HANDOFF_lattice_protocol.md` §2–3). Otherwise the mean of the two relaxed
  monolayers, or the `a` of one layer with `--anchor 1|2`. A `TWIST_VARIANT` reads only
  `data/bilayer_lattice_overrides_<variant>.json`.
- **Starting interlayer gap** (lowest atom of layer 2 above the highest atom of layer 1): the mean of the two
  materials' `dz`, where each `dz` is the per-material value in `data/mp_material_overrides.json`, else 3.5 Å.
- **Cell height**: `c = 20 Å` (`--vacuum` to change).

## Usage

```bash
cd relaxation/bilayer

python3 generate_bilayer_combinations.py              # compatible pairs (≤ 10 % lattice mismatch), P6₃/mmc materials only
python3 generate_bilayer_combinations.py --tolerance 0.13 --verbose

python3 create_bilayer_example.py MoS2_WS2_3R         # one example
python3 create_bilayer_example.py MoS2_MoTe2_2H --anchor 1
python3 create_all_bilayers.py --max 10               # first 10 lines of bilayer_combinations.txt

python3 submit_bilayer_job.py MoS2_WS2_3R [more names] [--dry-run]
```

After the relaxation, check the interlayer gap and the residual stress before phonons:

```bash
python3 common/interlayer_check.py bilayer_examples/<name>/CONTCAR
grep "external pressure" bilayer_examples/<name>/OUTCAR | tail -1
```

Then continue with `HANDOFF_lattice_protocol.md` (§1 onward) and `phonopy/README.md`.
