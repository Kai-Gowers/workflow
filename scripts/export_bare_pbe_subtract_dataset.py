#!/usr/bin/env python3
"""
Export FINAL_RESULTS_BARE_PBE_SUBTRACT (bare-PBE phonons of the 48 Mo/W TMDs obtained by explicit
D3 subtraction) as a self-contained, model-agnostic bundle, same layout as
scripts/export_shareable_dataset.py produced for the PBE+D3 data (share/tmd48_phonon_dataset_v1),
but with energies and stresses on every displaced supercell.

Bundle layout (share/<name>/), lean by default — final results only:
  README.md                 what this is, how it was made, units, caveats
  materials.csv / .txt      one row / one name per material
  displacements.extxyz      every DFT displaced supercell with bare-PBE energy, forces, stress
  equilibrium.extxyz        the 48 undisplaced supercells with the labels our phonon fine-tune trains on
                            (E, F = -F_D3(eq), sigma = bare unit-cell stress; force constants in materials/)
  split.txt                 the 39/3/6 train/val/holdout material split used for every result we report
  evaluate_phonons.py       reference evaluation script (any ASE calculator -> phonon RMSE)
  requirements.txt, SHA256SUMS
  materials/<name>/         POSCAR, phonopy.yaml, FORCE_SETS (bare, fz-corrected), FORCE_CONSTANTS,
                            band.yaml, band.pdf
and a zip next to it. --full additionally ships the audit trail: PBE+D3 / D3 split of every frame
(*_pbe_d3, *_d3 keys), d3_subtraction.{json,npz}, bare_vs_pbed3.json, hiphive_fit.json,
plain_phonopy/, reference_pbe_d3/, and the PBE+D3 / RMS columns in materials.csv.

Needs simple-dftd3 (nequix uv env):
    cd ../nequix && uv run python ../workflow/scripts/export_bare_pbe_subtract_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import phonopy
import yaml
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read
from ase.io import write as ase_write
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "nequix" / "explicit_dispersion"))
from export_shareable_dataset import BUNDLE_SCRIPT_DIR, TMD_RE, classify, to_ase  # noqa: E402
import d3  # noqa: E402

SOURCE = ROOT / "FINAL_RESULTS_BARE_PBE_SUBTRACT"
REFERENCE = ROOT / "FINAL_RESULTS_HEALTHY"
PER_MATERIAL_FILES = ["POSCAR", "phonopy.yaml", "FORCE_SETS", "FORCE_CONSTANTS", "band.yaml", "band.pdf"]
FULL_EXTRA_FILES = ["d3_subtraction.json", "d3_subtraction.npz", "bare_vs_pbed3.json"]
OPTIONAL_FILES = ["hiphive_fit.json"]
EV_A3_TO_GPA = 160.21766
SPLIT_ROOT = ROOT / "nequix_datasets" / "v4_tmd_only"


def load_split() -> dict[str, str]:
    """material -> train|val|holdout from the v4_tmd_only manifests (the split behind every number we report)."""
    split = {}
    for part in ("train", "val", "holdout"):
        for line in (SPLIT_ROOT / part / "materials.txt").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                split[line] = part
    return split


def staticpoint_dir(name: str) -> Path:
    for d in (ROOT / "phonopy_monolayer_examples" / f"{name}_staticpoint", ROOT / "phonopy_bilayer_examples" / f"{name}_staticpoint"):
        if d.is_dir():
            return d
    sys.exit(f"{name}: no staticpoint directory with vasprun.xml files on this host")


def relaxation_dir(name: str) -> Path | None:
    for d in (ROOT / "monolayer_examples" / name, ROOT / "bilayer_examples" / name):
        if (d / "OUTCAR").exists():
            return d
    return None


def unitcell_energetics(name: str, poscar: Path) -> dict:
    """Relaxed unit cell energy/stress from the relaxation OUTCAR, only if its final geometry is the
    shipped POSCAR (some cells were ISIF=4 refined afterwards; then the OUTCAR is stale -> blank)."""
    blank = dict(unitcell_energy_pbe_d3_eV="", unitcell_energy_d3_eV="", unitcell_energy_bare_eV="",
                 unitcell_stress_pbe_d3_GPa_voigt="", unitcell_stress_d3_GPa_voigt="", unitcell_energetics_note="")
    rd = relaxation_dir(name)
    if rd is None:
        return {**blank, "unitcell_energetics_note": "no relaxation OUTCAR on this host"}
    try:
        out = read(rd / "OUTCAR", index=-1)
    except Exception as e:  # noqa: BLE001
        return {**blank, "unitcell_energetics_note": f"OUTCAR unreadable: {e}"}
    ref = read(poscar)
    if len(out) != len(ref) or np.abs(out.cell.array - ref.cell.array).max() > 1e-3 or \
            np.abs(out.get_scaled_positions() - ref.get_scaled_positions()).max() > 1e-4:
        return {**blank, "unitcell_energetics_note": "relaxation OUTCAR geometry != shipped POSCAR (cell refined afterwards)"}
    e = out.get_potential_energy()
    s = out.get_stress()
    d = d3.d3_efs(ref)
    sd = full_3x3_to_voigt_6_stress(d["stress"])
    fmt = lambda v: " ".join(f"{x:.5f}" for x in v)  # noqa: E731
    return dict(unitcell_energy_pbe_d3_eV=f"{e:.6f}", unitcell_energy_d3_eV=f"{d['energy']:.6f}",
                unitcell_energy_bare_eV=f"{e - d['energy']:.6f}",
                unitcell_stress_pbe_d3_GPa_voigt=fmt(s * EV_A3_TO_GPA), unitcell_stress_d3_GPa_voigt=fmt(sd * EV_A3_TO_GPA),
                unitcell_energetics_note="relaxation OUTCAR, 21x21x1 k-mesh (supercell statics use 7x7x1)")


def readme(n_mat: int, n_frames: int, n_hiphive: int, forced: list[str], full: bool) -> str:
    audit = f"""
## Audit trail (this is the `--full` export)

Every frame also carries the split `energy_pbe_d3` / `energy_d3` (same for forces and stress), and each
`materials/<name>/` has `d3_subtraction.{{json,npz}}` (every D3 quantity used, incl. `f_d3_eq`),
`bare_vs_pbed3.json`, `hiphive_fit.json` where a refit was done, `plain_phonopy/` (the pre-refit result)
and `reference_pbe_d3/` (the PBE+D3 dispersion the bare one was derived from). `materials.csv` has the
PBE+D3 / D3 unit-cell energetics and two RMS columns: `rmse_plain_bare_vs_plain_pbed3_THz` is the pure D3
effect at fixed geometry (plain phonopy both sides, 0.007–0.018 THz, always a softening);
`rmse_vs_pbed3_THz` compares final to shipped reference and for hiphive materials also contains the mismatch
between this refit and the reference's own hiphive step.
""" if full else ""
    per_mat_extra = """
    plain_phonopy/, reference_pbe_d3/, d3_subtraction.*, bare_vs_pbed3.json, hiphive_fit.json  (audit trail)""" if full else ""
    return f"""# 48-material Mo/W TMD phonon dataset — bare PBE by explicit D3 subtraction

Harmonic phonon reference data for the same 48 dynamically stable 2D transition-metal dichalcogenides
as `tmd48_phonon_dataset_v1` (6 monolayers, 12 homobilayers, 30 heterobilayers built from MoS2, MoSe2,
MoTe2, WS2, WSe2, WTe2), with the Grimme D3(BJ) dispersion term **removed analytically** so that every
energy, force, stress and force constant is **bare PBE**. Built {date.today().isoformat()}.

> **Read every number here as bare PBE at the PBE+D3-relaxed geometry.** No structure was re-relaxed
> without D3, so the structures are not stationary points of bare PBE: each carries a residual bare-PBE
> force of 0.10–0.17 eV/Å (`max_abs_F_d3_eq_eV_per_A` in `materials.csv`, mostly on the chalcogen /
> interlayer z coordinate) and a small nonzero stress. For training this is simply a set of labelled
> off-minimum configurations; for "bare-PBE phonons" it is the harmonic curvature at that geometry.

## How bare PBE was obtained

The parent DFT data is VASP PBE + DFT-D3(BJ) (`IVDW = 12`, VASP defaults: s6 = 1.0, s8 = 0.7875,
a1 = 0.4289, a2 = 4.4407, two-body cutoff 50.2022 Å, CN cutoff 21.1671 Å, no three-body term). The same
D3 term was re-evaluated with simple-dftd3 on every structure (checked against VASP's own `Edisp`: max
0.85 meV per supercell) and subtracted: `E = E_pbe_d3 − E_d3`, `F = F_pbe_d3 − F_d3`, `σ = σ_pbe_d3 − σ_d3`.

**Train on the extxyz files, not on `FORCE_SETS`** — our recipe is `equilibrium.extxyz` + `FORCE_CONSTANTS`
(see "Training protocol"); `displacements.extxyz` is an optional alternative. `materials/<name>/FORCE_SETS` is not training data: it is phonopy's
input file holding the same DFT forces, which produced the reference `FORCE_CONSTANTS` / `band.yaml`; keep it
only if you want to regenerate or refit the reference bands. It differs from the frame forces by one constant
per atom (the bare-PBE equilibrium force `F_d3(eq)`, removed there because phonopy's finite differences assume
a force-free undisplaced cell); curvature, and therefore the phonons, are identical. A model trained on the
extxyz is evaluated by running phonopy *with the model as calculator* (`evaluate_phonons.py`), never by
reading FORCE_SETS.

Energies are VASP `e_0_energy` (σ→0 extrapolated; ISMEAR = 0, SIGMA = 0.05). Stresses are in eV/Å³,
ASE sign convention (positive = tensile), Voigt order xx yy zz yz xz xy, for the full 20 Å-vacuum cell.

Force constants: plain phonopy (`FC_SYMMETRY = .TRUE.`) on the bare FORCE_SETS, then a hiphive
rotational-sum-rule constrained fit on {n_hiphive} of the {n_mat} materials (`force_constants_source =
hiphive-refit`: the 20 whose PBE+D3 reference had itself been hiphive-corrected, plus {', '.join(forced)}
where the plain build kept a small flexural dip near Γ). Every material is ≥ 0 THz on Γ–K–M–Γ and on a
40×40×1 mesh. `FORCE_SETS` is always the untouched (subtracted) force data, so you can refit yourself.
{audit}
## Contents

```
materials.csv / materials.txt   per-material table / plain list of the {n_mat} names
displacements.extxyz            {n_frames} displaced supercells (ASE extended XYZ): energy, forces, stress = bare PBE;
                                atoms.info has material, displacement_index, displaced_atom, displacement
equilibrium.extxyz              {n_mat} undisplaced supercells with the training labels of the protocol below
                                (atoms.info: material, split, force_constants = path to the matching FORCE_CONSTANTS)
split.txt                       train / val / holdout membership (39 / 3 / 6), see "Training protocol"
evaluate_phonons.py             benchmark any ASE calculator against band.yaml (unchanged from v1 bundle)
requirements.txt, SHA256SUMS
materials/<name>/
    POSCAR                      PBE+D3-relaxed unit cell (60° hexagonal, 20 Å c)
    phonopy.yaml                unit cell, supercell + primitive matrix, symmetry
    FORCE_SETS                  bare-PBE displaced forces, residual-corrected (see above)
    FORCE_CONSTANTS             bare-PBE force constants (eV/Å²)
    band.yaml / band.pdf        bare-PBE dispersion on Γ–K–M–Γ (THz){per_mat_extra}
```

`materials.csv` also has the relaxed **unit-cell** bare-PBE energy (eV) and stress (GPa, Voigt) from the
relaxation run (21×21×1 k-mesh; the supercell statics used 7×7×1, so do not mix the two in one fit).

## DFT settings of the parent data

VASP 6.5.1, PAW PBE (`Mo_sv`, `W_sv`, `S`, `Se`, `Te`), spin-unpolarised, `ENCUT = 520`, `PREC = Accurate`,
`EDIFF = 1e-6`, `ISMEAR = 0`, `SIGMA = 0.05`, no U, no SOC. Relaxation `ISIF = 2`, `EDIFFG = -1e-7`,
21×21×1 Γ-centred (a few cells ISIF=4-refined in-plane). Phonons: 0.01 Å displacements in 4×4×1
(5×5×1 / 6×6×1 where noted in `supercell`), 7×7×1 Γ-centred, phonopy 4.1.0. q-path in phonopy's
standardised 120° primitive cell: Γ (0,0,0) → K (1/3,1/3,0) → M (1/2,0,0) → Γ.

## Loading

```python
from ase.io import read
frames = read("displacements.extxyz", index=":")
frames[0].get_potential_energy(), frames[0].get_forces(), frames[0].get_stress()   # bare PBE
```

## Training protocol (what we do, so results are comparable)

We fine-tune a pretrained equivariant potential (Nequix `nequix-omat-1`, pretrained on OMat24 = PBE without
D3, so bare PBE is its natural target) with **one training example per material**: the undisplaced phonopy
supercell in `equilibrium.extxyz` plus its force-constant matrix. The labels are the *true bare-PBE values at
the PBE+D3 geometry* — the structure is **not** a bare-PBE stationary point and must not be labelled as one:

| target | value | where |
|---|---|---|
| Hessian (main signal) | bare-PBE force constants, eV/Å² | `materials/<name>/FORCE_CONSTANTS` (phonopy layout `(n, n, 3, 3)`) |
| forces | `−F_D3(eq)`: minus the D3 force on the undisplaced supercell (0.10–0.17 eV/Å, mostly interlayer z) — **not zero** | `equilibrium.extxyz` forces |
| stress | bare unit-cell stress `σ_PBE+D3(OUTCAR) − σ_D3`, eV/Å³, 3×3 — **not zero** (the cell was never relaxed; −0.2…−2.3 GPa in-plane) | `equilibrium.extxyz` stress |
| energy | bare unit-cell energy × n_supercell / n_unitcell, eV | `equilibrium.extxyz` energy |

Loss = 100 · |ΔHessian| + 20 · |ΔF| + 5 · |Δσ| + 20 · |ΔE / atom| (mean absolute errors; these are the Nequix
phonon-fine-tuning defaults). Optimiser: Adam, lr 1e-4, weight decay 1e-3, batch size 2, 150 epochs, EMA 0.999,
gradient clipping at 100. Split (`split.txt`): 39 train / 3 val / 6 holdout, the holdout being heterobilayers whose
pairing never appears in training (WS2_WSe2, MoSe2_WSe2, MoTe2_WS2, both stackings). Report the Γ–K–M–Γ phonon
RMSE on the 6 holdout materials against `band.yaml`, next to the un-fine-tuned model; with this recipe the
fine-tuned model lands near 0.05 THz and the pretrained one near 0.15.

```python
import numpy as np, phonopy
from ase.io import read
rows = read("equilibrium.extxyz", index=":")
for a in rows:                                         # a.get_forces() == -F_D3(eq), a.get_stress(voigt=False) == bare sigma
    ph = phonopy.load(f"materials/{{a.info['material']}}/phonopy.yaml",
                      force_constants_filename=a.info["force_constants"], log_level=0)
    fc = ph.force_constants                            # (n, n, 3, 3), expand with compact_fc_to_full_fc if fc.shape[0] != fc.shape[1]
    hessian = fc.swapaxes(1, 2).reshape(3 * len(a), 3 * len(a))   # (3n, 3n) Cartesian, atom-major
```

If you want PBE+D3 phonons back from a model trained this way, add the D3(BJ) term at inference with the
parameters above: energy, forces, stress **and the D3 Hessian** (analytic second derivatives, or D3 force
constants from the same finite displacements). Adding only D3 forces does not restore the D3 curvature.
`displacements.extxyz` remains available if you prefer to train on forces of displaced frames; its forces are the
true bare forces too (they include `F_D3(eq)`), while `FORCE_SETS` has that constant removed for phonopy.

## Benchmarking a model

`python evaluate_phonons.py --calc "pkg.module:make_calculator" [--relax positions] [--plots]` compares
on exactly the stored q-points; state whether you report `--relax none` (DFT geometry) or `--relax positions`.
A model with *no* dispersion term belongs with this bundle; one that includes D3 belongs with `tmd48_phonon_dataset_v1`.

## Contact

Dataset produced by Kai Gowers (Boston College). Please get in touch before publishing results derived from it.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="tmd48_bare_pbe_subtract_v2")
    ap.add_argument("--out-root", default="share")
    ap.add_argument("--full", action="store_true", help="also ship the audit trail (see module docstring)")
    args = ap.parse_args()
    full = args.full

    materials = sorted(p.name for p in SOURCE.iterdir() if p.is_dir() and TMD_RE.match(p.name))
    if len(materials) != 48:
        sys.exit(f"expected 48 materials in {SOURCE}, found {len(materials)}")
    summary = {r["material"]: r for r in csv.DictReader((SOURCE / "summary.csv").open())}
    split = load_split()
    if sorted(split) != materials:
        sys.exit(f"split manifests under {SPLIT_ROOT} do not cover exactly these 48 materials")

    out = ROOT / args.out_root / args.name
    if out.exists():
        shutil.rmtree(out)
    (out / "materials").mkdir(parents=True)

    rows, full_rows, frames, eq_rows = [], [], [], []
    for name in materials:
        src, ref, dst = SOURCE / name, REFERENCE / name, out / "materials" / name
        dst.mkdir()
        for f in PER_MATERIAL_FILES:
            if not (src / f).exists():
                sys.exit(f"{name}: missing {f}")
            shutil.copy2(src / f, dst / f)
        if full:
            for f in FULL_EXTRA_FILES + OPTIONAL_FILES:
                if (src / f).exists():
                    shutil.copy2(src / f, dst / f)
            shutil.copytree(src / "plain_phonopy", dst / "plain_phonopy")
            (dst / "reference_pbe_d3").mkdir()
            for f in ("band.yaml", "band.pdf"):
                shutil.copy2(ref / f, dst / "reference_pbe_d3" / f)

        # displaced supercells: VASP (PBE+D3) energy/forces/stress + D3 -> bare
        ph = phonopy.load(str(ref / "phonopy.yaml"), force_sets_filename=str(ref / "FORCE_SETS"), log_level=0)
        disps = ph.dataset["first_atoms"]
        vaspruns = sorted(staticpoint_dir(name).glob("disp-*/vasprun.xml"))
        if len(vaspruns) != len(disps):
            sys.exit(f"{name}: {len(vaspruns)} vasprun.xml vs {len(disps)} displacements")
        for i, (disp, sc, vr) in enumerate(zip(disps, ph.supercells_with_displacements, vaspruns)):
            v = read(vr, index=-1)
            atoms = to_ase(sc)
            dfrac = v.get_scaled_positions() - atoms.get_scaled_positions()
            dfrac -= np.round(dfrac)  # minimum image: VASP wraps atoms displaced across a cell boundary
            if np.abs(v.get_forces() - disp["forces"]).max() > 1e-5 or np.abs(dfrac).max() > 1e-5 \
                    or np.abs(v.cell.array - atoms.cell.array).max() > 1e-5:
                sys.exit(f"{name} disp {i}: vasprun does not match FORCE_SETS / phonopy supercell")
            e_ref, f_ref, s_ref = v.get_potential_energy(), v.get_forces(), v.get_stress()
            dd = d3.d3_efs(atoms)
            s_d3 = full_3x3_to_voigt_6_stress(dd["stress"])
            atoms.calc = SinglePointCalculator(atoms, energy=e_ref - dd["energy"], forces=f_ref - dd["forces"], stress=s_ref - s_d3)
            atoms.info.update(
                material=name, displacement_index=i, displaced_atom=int(disp["number"]),
                displacement=np.array(disp["displacement"]), config_type="phonon_displacement",
                functional="PBE (D3(BJ) subtracted)", geometry="PBE+D3 relaxed",
            )
            if full:
                atoms.arrays["forces_pbe_d3"] = f_ref
                atoms.arrays["forces_d3"] = dd["forces"]
                atoms.info.update(energy_pbe_d3=e_ref, energy_d3=dd["energy"], stress_pbe_d3=s_ref, stress_d3=s_d3)
            frames.append(atoms)

        band = yaml.safe_load((src / "band.yaml").read_text())
        freqs = np.array([[b["frequency"] for b in q["band"]] for q in band["phonon"]])
        kind, stacking, layers = classify(name)
        dim = ph.supercell_matrix.diagonal()
        s = summary[name]
        info = json.loads((src / "d3_subtraction.json").read_text())
        uc = unitcell_energetics(name, src / "POSCAR")
        if not uc["unitcell_energy_bare_eV"]:
            sys.exit(f"{name}: no unit-cell energetics ({uc['unitcell_energetics_note']}) — needed for equilibrium.extxyz")

        # equilibrium row = exactly what our fine-tune trains on (see README "Training protocol")
        eq = to_ase(ph.supercell)
        f_d3_eq = d3.d3_efs(eq)["forces"]
        if abs(np.abs(f_d3_eq).max() - info["max_abs_F_d3_eq_eV_per_A"]) > 1e-3:
            sys.exit(f"{name}: F_D3(eq) differs from d3_subtraction.json")
        s_bare_voigt = (np.array(uc["unitcell_stress_pbe_d3_GPa_voigt"].split(), float)
                        - np.array(uc["unitcell_stress_d3_GPa_voigt"].split(), float)) / EV_A3_TO_GPA
        eq.calc = SinglePointCalculator(
            eq, energy=float(uc["unitcell_energy_bare_eV"]) * len(ph.supercell) / len(ph.unitcell),
            forces=-f_d3_eq, stress=voigt_6_to_full_3x3_stress(s_bare_voigt))
        eq.info.update(material=name, split=split[name], config_type="equilibrium",
                       force_constants=f"materials/{name}/FORCE_CONSTANTS",
                       supercell_matrix=np.array(ph.supercell_matrix).reshape(-1),
                       functional="PBE (D3(BJ) subtracted)", geometry="PBE+D3 relaxed",
                       note="forces = -F_D3(eq); stress = bare unit-cell stress (21x21x1); energy = bare E_unitcell * n_sc/n_uc")
        eq_rows.append(eq)

        row = dict(
            material=name, split=split[name], kind=kind, stacking=stacking, layers=layers,
            formula_unitcell=to_ase(ph.unitcell).get_chemical_formula(), n_atoms_unitcell=len(ph.unitcell),
            supercell=f"{dim[0]}x{dim[1]}x{dim[2]}", n_atoms_supercell=len(ph.supercell), n_displacements=len(disps),
            n_qpoints=freqs.shape[0], n_bands=freqs.shape[1],
            min_freq_THz=f"{freqs.min():.4f}", max_freq_THz=f"{freqs.max():.4f}",
            force_constants_source="hiphive-refit" if s["hiphive_applied"] == "True" else "phonopy",
            hiphive_applied=s["hiphive_applied"], hiphive_reason=s.get("hiphive_reason", ""),
            reference_pbe_d3_was_hiphive=s["hiphive_required"],
            min_freq_plain_THz=f"{float(s['min_freq_plain_THz']):.4f}",
            mesh40_min_THz=f"{float(s['mesh40_min_THz']):.4f}",
            rmse_plain_bare_vs_plain_pbed3_THz=f"{float(s['rmse_plain_bare_vs_plain_pbed3_THz']):.4f}",
            rmse_vs_pbed3_THz=f"{float(s['rmse_vs_pbed3_THz']):.4f}",
            max_abs_F_d3_eq_eV_per_A=f"{info['max_abs_F_d3_eq_eV_per_A']:.4f}",
            E_d3_eq_supercell_eV=f"{info['E_d3_eq_eV']:.4f}",
            **uc,
        )
        full_rows.append(dict(row))
        if not full:
            keep = ["material", "split", "kind", "stacking", "layers", "formula_unitcell", "n_atoms_unitcell", "supercell",
                    "n_atoms_supercell", "n_displacements", "n_qpoints", "n_bands", "min_freq_THz", "max_freq_THz",
                    "force_constants_source", "max_abs_F_d3_eq_eV_per_A"]
            row = {k: row[k] for k in keep}
            row["unitcell_energy_bare_eV"] = uc["unitcell_energy_bare_eV"]
            row["unitcell_stress_bare_GPa_voigt"] = " ".join(
                f"{a - b:.5f}" for a, b in zip(map(float, uc["unitcell_stress_pbe_d3_GPa_voigt"].split()),
                                               map(float, uc["unitcell_stress_d3_GPa_voigt"].split()))) if uc["unitcell_stress_pbe_d3_GPa_voigt"] else ""
        rows.append(row)
        print(f"{name:<20} {kind:<14} {rows[-1]['supercell']} {len(disps):>2} disp  fc={rows[-1]['force_constants_source']:<14} "
              f"unitcell E: {'yes' if rows[-1]['unitcell_energy_bare_eV'] else 'no'}", flush=True)

    with (out / "materials.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out / "materials.txt").write_text("\n".join(materials) + "\n")
    ase_write(str(out / "displacements.extxyz"), frames, format="extxyz")
    ase_write(str(out / "equilibrium.extxyz"), eq_rows, format="extxyz")
    (out / "split.txt").write_text("".join(f"{part}\n" + "".join(f"  {m}\n" for m in materials if split[m] == part)
                                           for part in ("train", "val", "holdout")))
    for f in ("evaluate_phonons.py", "requirements.txt"):
        shutil.copy2(BUNDLE_SCRIPT_DIR / f, out / f)
    forced = [r["material"] for r in full_rows if r["hiphive_applied"] == "True" and r["reference_pbe_d3_was_hiphive"] != "True"]
    n_h = sum(r["hiphive_applied"] == "True" for r in full_rows)
    (out / "README.md").write_text(readme(len(rows), len(frames), n_h, forced, full))
    with (out / "SHA256SUMS").open("w") as fh:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, Path(out.name) / p.relative_to(out))
    n_uc = sum(bool(r["unitcell_energy_bare_eV"]) for r in rows)
    print("variant:", "full (audit trail included)" if full else "lean (final results only)")
    print(f"\n{len(rows)} materials, {len(frames)} displaced supercells, {n_h} hiphive-refit, unit-cell energetics for {n_uc}/48")
    print(f"bundle: {out}\nzip:    {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
