# relaxation/

VASP structure generation and relaxation submission for monolayers and bilayers. The batch route
(`scripts/batch_management/submit_batch.py`) calls these scripts for you; use them directly for single
materials or debugging.

## Structure

```
relaxation/
├── monolayer/
│   ├── generate_monolayer_poscar.py   POSCAR from MP (with template fallback)
│   ├── validate_structure.py          stoichiometry / geometry checks for MP structures
│   ├── generate_potcar.py             POTCAR from a POSCAR (host-detected potpaw_PBE.64)
│   ├── create_monolayer_example.py    create monolayer_examples/<material>/
│   ├── new_monolayer_relax.py         create + submit (interactive material choice)
│   └── submit_monolayer_job.py        sbatch an existing example
└── bilayer/                           see bilayer/README.md
    ├── generate_bilayer_combinations.py
    ├── generate_bilayer_poscar.py
    ├── relaxed_monolayer.py
    ├── create_bilayer_example.py
    ├── create_all_bilayers.py
    ├── submit_bilayer_job.py
    └── bilayer_combinations.txt       generated list of bilayer names
```

## Output

Each example is a directory under `monolayer_examples/<material>/` or `bilayer_examples/<bilayer>/` (gitignored)
holding `POSCAR`, `POTCAR`, `INCAR`, `KPOINTS`, `bat`, and after the run `CONTCAR`, `OUTCAR`, `vasprun.xml`. Jobs are
recorded in `data/job_registry.json`. With `TWIST_VARIANT=<v>` exported, the dirs become `*_examples_<v>/` and the
templates `common/relaxation_templates_<v>/`.

Templates: `common/relaxation_templates/` (PBE+D3(BJ), `ISIF = 2`, `IBRION = 1`, `NSW = 400`, `EDIFFG = -1E-7`,
Γ 21×21×1). Hitting NSW=400 without "reached required accuracy" is normal for flat vdW layers: keep the CONTCAR
(`HANDOFF_lattice_protocol.md` §0).

## Monolayers

```bash
cd relaxation/monolayer
python3 create_monolayer_example.py -n MoS2                 # create monolayer_examples/MoS2/ (POSCAR + POTCAR + templates)
python3 submit_monolayer_job.py MoS2 [--dry-run]            # submit it (recorded in data/job_registry.json)
python3 new_monolayer_relax.py [-c N] [--no-submit]         # create + submit N examples of RANDOM materials from the list
```

`-n` takes a material name from `common/materials_list.txt`. Any other value is used as the directory name, with a
random material inside. To relax a specific material, use `create_monolayer_example.py -n <material>` or the batch
route.

Structure source: the MP structure is fetched first and validated; if it is missing or invalid, the script falls back
to internal coordinate templates. In-plane `a` and dMX come from `data/mp_material_overrides.json` first, then the MP
cache.

MP flags (`common/cli_helpers.py`): `--no-mp` (template only), `--mp-api-key <key>`, `--mp-refresh`,
`--mp-verbose`, `--strict-validation` (fail instead of falling back). Needs `export MP_API_KEY=...`.

## Bilayers

See [`bilayer/README.md`](bilayer/README.md). Bilayers are built from the relaxed monolayer `CONTCAR`s, so relax the
monolayers first.

## Shared resources

- `common/materials_list.txt`: master materials list
- `common/relaxation_templates/`: VASP templates (host-local)
- `data/mp_material_overrides.json`, `data/bilayer_lattice_overrides.json`: lattice / dz overrides
