#!/usr/bin/env python3
"""Model side (nequix uv env, GPU): relax a bilayer cell with the production model and write its Gamma force constants.

  uv run python ../workflow/raman/model_gamma.py --source builder MoS2_twist_m2_near0 [...]      (run from nequix/)

Per cell -> raman/runs/<name>__<source>__<geom>__<model tag>/
  input.vasp          the structure as read
  relaxed.vasp        the geometry the force constants belong to (= input.vasp for --geom fixed)
  gamma_fc.npz        fc_gamma (n, n, 3, 3) eV/A^2 = analytic Hessian of the periodic cell (model + D3), unsymmetrized;
                      symbols, positions, cell, masses (phonopy's), model path + sha256
  relax.json          relaxation + mode-following log
  supercell_check.json (--check-supercell k) Phi_G from the k x k x 1 supercell Hessian folded to Gamma vs the direct one

Relaxation = the production twisted recipe (nequix/sbatch/perlmutter/submit_twisted_small_angle_tight.sh): positions-only
BFGS (cell fixed) to fmax 1e-4 eV/A, then mode-following: while a non-acoustic Gamma mode is below -0.005 THz, displace
0.3 A (largest atom) along the softest one and re-relax at fmax 2e-5, at most 5 rounds. The Gamma check uses the exact
Gamma force constants of the cell (no supercell needed at q = 0).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import raman_common as rc  # noqa: E402

DEFAULT_MODEL = "checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx"


def model_tag(model: str) -> str:
    stem = Path(model).stem.replace("nequix-healthy-2d-", "")
    return {"pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20": "v7_cotrain_regonly_mae"}.get(stem, stem)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_calc(model_path: Path):
    from nequix.calculator import NequixCalculator

    sys.path.insert(0, str(rc.NEQUIX_ROOT / "explicit_dispersion"))
    from d3 import NequixD3Calculator

    return NequixD3Calculator(NequixCalculator(model_path=str(model_path), backend="jax", use_kernel=False))


def phonopy_masses(symbols) -> np.ndarray:
    from phonopy.structure.atoms import PhonopyAtoms

    return np.asarray(PhonopyAtoms(symbols=list(symbols), cell=np.eye(3) * 10, scaled_positions=np.zeros((len(symbols), 3))).masses)


def gamma_check(atoms, calc, masses):
    """Exact Gamma modes of the cell from the model Hessian (ASR-symmetrized). Returns (fc_raw, freqs, evecs,
    acoustic indices)."""
    a = atoms.copy()
    a.pbc = True
    fc = np.asarray(calc.get_hessian(a), dtype=np.float64)
    fcs, _ = rc.asr_symmetrize(fc)
    gm = rc.gamma_modes(fcs, masses)
    ac = np.argsort(np.abs(gm.freqs_thz))[:3]
    return fc, gm, ac


LBFGS_ABOVE_ATOMS = 1100   # every run up to m7 (1014 atoms) used BFGS; larger cells use L-BFGS (see choose_optimizer)


def choose_optimizer(n_atoms: int, requested: str) -> str:
    """ASE BFGS keeps a dense (3n)^2 Hessian and diagonalizes it every step: fine to ~1000 atoms, hopeless at
    5000+. L-BFGS (memory 100) must reach the same minimum at the same fmax (checked on m7, README)."""
    if requested != "auto":
        return requested
    return "lbfgs" if n_atoms > LBFGS_ABOVE_ATOMS else "bfgs"


def relax_positions_opt(atoms, calc, fmax: float, max_steps: int, optimizer: str):
    """eval_twisted_phonons.relax_positions (positions only, cell fixed, maxstep 0.1 A) with a choice of optimizer;
    it is called unchanged for optimizer='bfgs'."""
    sys.path.insert(0, str(rc.NEQUIX_ROOT / "scripts"))
    from eval_twisted_phonons import layer_slide, relax_positions, surface_gap

    if optimizer not in ("bfgs", "lbfgs"):
        raise ValueError(f"optimizer must be 'bfgs' or 'lbfgs', got {optimizer!r}")
    if optimizer == "bfgs":
        relaxed, info = relax_positions(atoms, calc, fmax=fmax, max_steps=max_steps)
        info["optimizer"] = "bfgs"
        return relaxed, info
    from ase.optimize import LBFGS
    from ase.units import GPa

    atoms = atoms.copy()
    atoms.pbc = True
    pos0 = atoms.get_positions().copy()
    z0 = pos0[:, 2].copy()
    atoms.calc = calc
    info = {"optimizer": "lbfgs", "rattle_A": 0.0, "fmax0": float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
            "gap0_A": surface_gap(atoms)}
    opt = LBFGS(atoms, logfile=None, maxstep=0.1, memory=100)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))
    forces = atoms.get_forces()
    stress = atoms.get_stress(voigt=True)
    info.update({"steps": int(opt.get_number_of_steps()), "converged": converged,
                 "fmax_final": float(np.linalg.norm(forces, axis=1).max()),
                 "stress_inplane_GPa": float(np.mean(stress[:2]) / GPa),
                 "max_disp_A": float(np.linalg.norm(atoms.get_positions() - pos0, axis=1).max()),
                 "layer_slide_A": layer_slide(pos0, atoms.get_positions(), z0), "gap_A": surface_gap(atoms),
                 "energy_per_atom_eV": float(atoms.get_potential_energy() / len(atoms))})
    atoms.calc = None
    return atoms, info


def relax(atoms, calc, masses, args, log):
    sys.path.insert(0, str(rc.NEQUIX_ROOT / "scripts"))
    from eval_twisted_phonons import displace_along_mode

    t0 = time.time()
    optimizer = choose_optimizer(len(atoms), args.optimizer)
    log["optimizer"] = optimizer
    relaxed, info = relax_positions_opt(atoms, calc, fmax=args.fmax, max_steps=args.max_steps, optimizer=optimizer)
    log["relax"] = [info]
    rounds = []
    for k in range(args.max_follow + 1):
        fc, gm, ac = gamma_check(relaxed, calc, masses)
        opt = np.setdiff1d(np.arange(len(gm.freqs_thz)), ac)
        f_opt = gm.freqs_thz[opt]
        n_bad = int((f_opt < -args.follow_threshold).sum())
        rounds.append({"round": k, "lowest_optical_thz": np.sort(f_opt)[:6].tolist(),
                       "acoustic_thz": gm.freqs_thz[ac].tolist(), "n_below_threshold": n_bad})
        if n_bad == 0 or k == args.max_follow:
            break
        soft = opt[np.argmin(f_opt)]
        pattern = gm.evecs[:, soft].reshape(-1, 3) / np.sqrt(masses)[:, None]   # mass-weighted -> displacement
        print(f"  follow round {k + 1}: softest optical {gm.freqs_thz[soft]:.4f} THz, kick {args.follow_amplitude} A",
              flush=True)
        relaxed, info = relax_positions_opt(displace_along_mode(relaxed, pattern, args.follow_amplitude), calc,
                                            fmax=args.fmax * args.follow_fmax_factor, max_steps=args.max_steps,
                                            optimizer=optimizer)
        log["relax"].append(info)
    log["follow"] = rounds
    log["n_follow_rounds"] = len(rounds) - 1
    log["converged"] = bool(all(r["converged"] for r in log["relax"]))
    log["clean"] = rounds[-1]["n_below_threshold"] == 0
    log["seconds"] = time.time() - t0
    return relaxed, fc


def supercell_check(atoms, calc, fc_direct, k):
    from ase.build import make_supercell

    sc = make_supercell(atoms, np.diag([k, k, 1]))
    sc.pbc = True
    fc_sc = np.asarray(calc.get_hessian(sc), dtype=np.float64)
    folded = rc.gamma_fc_fold_supercell(fc_sc, sc.get_positions(), atoms.get_positions(), atoms.cell[:])
    d = folded - fc_direct
    return {"k": k, "max_abs_diff_eVA2": float(np.abs(d).max()), "rms_diff_eVA2": float(np.sqrt(np.mean(d ** 2))),
            "max_abs_fc_eVA2": float(np.abs(fc_direct).max()), "folded": folded}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--source", choices=sorted(rc.SOURCES), required=True)
    ap.add_argument("--geom", choices=["relax", "fixed"], default="relax")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="relative to nequix/ or absolute")
    ap.add_argument("--fmax", type=float, default=1e-4)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--max-follow", type=int, default=5)
    ap.add_argument("--follow-threshold", type=float, default=0.005)
    ap.add_argument("--follow-fmax-factor", type=float, default=0.2)
    ap.add_argument("--follow-amplitude", type=float, default=0.3)
    ap.add_argument("--check-supercell", type=int, default=0, help="also fold the k x k x 1 supercell Hessian (k >= 2)")
    ap.add_argument("--force", action="store_true", help="recompute even if gamma_fc.npz exists")
    ap.add_argument("--optimizer", choices=["auto", "bfgs", "lbfgs"], default="auto",
                    help=f"auto: BFGS up to {LBFGS_ABOVE_ATOMS} atoms, L-BFGS above")
    ap.add_argument("--tag-suffix", default="", help="appended to the run dir (method checks; compare.py skips them)")
    args = ap.parse_args()

    from ase.io import read, write

    mpath = Path(args.model) if Path(args.model).is_absolute() else rc.NEQUIX_ROOT / args.model
    calc = make_calc(mpath)
    msha = sha256(mpath)
    for name in args.names:
        src = rc.SOURCES[args.source] / name / "POSCAR"
        suffix = f"__{args.tag_suffix}" if args.tag_suffix else ""
        out = rc.RUNS / f"{name}__{args.source}__{args.geom}__{model_tag(str(mpath))}{suffix}"
        if (out / "gamma_fc.npz").exists() and not args.force:
            print(f"== {out.name}: exists, skipping (use --force)")
            continue
        out.mkdir(parents=True, exist_ok=True)
        atoms = read(src, format="vasp")
        atoms.pbc = True
        write(out / "input.vasp", atoms, format="vasp", direct=True, sort=False)
        masses = phonopy_masses(atoms.get_chemical_symbols())
        print(f"== {out.name}: {len(atoms)} atoms", flush=True)
        log = {"name": name, "source": args.source, "source_poscar": str(src), "geom": args.geom, "model": str(mpath),
               "model_sha256": msha, "settings": {k: getattr(args, k) for k in
                                                  ("fmax", "max_steps", "max_follow", "follow_threshold",
                                                   "follow_fmax_factor", "follow_amplitude", "optimizer")}}
        if args.geom == "relax":
            relaxed, fc = relax(atoms, calc, masses, args, log)
            print(f"  relaxed: {log['n_follow_rounds']} follow round(s), converged={log['converged']}, "
                  f"clean={log['clean']}, lowest optical {log['follow'][-1]['lowest_optical_thz'][:3]} THz "
                  f"({log['seconds']:.0f} s)", flush=True)
        else:
            relaxed = atoms.copy()
            fc, _, _ = gamma_check(relaxed, calc, masses)
        relaxed.calc = calc
        f = relaxed.get_forces()
        log["max_force_final_eVA"] = float(np.linalg.norm(f, axis=1).max())
        relaxed.calc = None
        write(out / "relaxed.vasp", relaxed, format="vasp", direct=True, sort=False)
        np.savez(out / "gamma_fc.npz", fc_gamma=fc, symbols=np.array(relaxed.get_chemical_symbols()),
                 positions=relaxed.get_positions(), cell=relaxed.cell[:], masses=masses,
                 model=str(mpath), model_sha256=msha)
        if args.check_supercell >= 2:
            chk = supercell_check(relaxed, calc, fc, args.check_supercell)
            np.save(out / f"gamma_fc_folded_k{args.check_supercell}.npy", chk.pop("folded"))
            rc.write_json(out / "supercell_check.json", chk)
            print(f"  supercell check k={chk['k']}: max |folded - direct| = {chk['max_abs_diff_eVA2']:.2e} eV/A^2 "
                  f"(max |Phi| {chk['max_abs_fc_eVA2']:.2f})", flush=True)
        rc.write_json(out / "relax.json", log)


if __name__ == "__main__":
    main()
