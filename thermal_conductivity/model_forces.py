#!/usr/bin/env python3
"""Stages 1 and 3 (nequix uv env, GPU): everything that needs the MLIP.

  relax   <tag_dir>   positions-only model relaxation of input/POSCAR (cell fixed)  -> <tag>/relaxed/{POSCAR,relax.json}
  forces  <tag_dir>   forces on every FC3 displaced supercell (keyed by phono3py disp_id) and, for --fc2 model,
                      the analytic Hessian of the perfect FC2 supercell                 -> <tag>/fc3/forces_fc3.npz, fc2_model_raw.npy
  fdcheck <tag_dir>   analytic Hessian (incl. D3) vs central finite differences of the wrapped forces -> <tag>/fdcheck.json

Run from nequix/:
  uv run python ../workflow/thermal_conductivity/model_forces.py relax ../workflow/thermal_conductivity/runs/<run_id>/<tag>

The calculator is always the full energy surface used for both FC2 and FC3: NequixCalculator, wrapped in
explicit_dispersion.d3.NequixD3Calculator when params.d3 (forces = F_nequix + F_D3, Hessian = H_nequix + analytic H_D3).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import EV_A3_TO_GPA, NEQUIX_ROOT, git_info, positions_digest, read_json, sha256, tag_dir, write_json  # noqa: E402


def make_calc(params: dict):
    from nequix.calculator import NequixCalculator

    if params["model_is_path"]:
        calc = NequixCalculator(model_path=params["model"], backend="jax", use_kernel=False)
    else:
        calc = NequixCalculator(model_name=params["model"], backend="jax", use_kernel=False)
    if params["d3"]:
        sys.path.insert(0, str(NEQUIX_ROOT / "explicit_dispersion"))
        from d3 import NequixD3Calculator

        calc = NequixD3Calculator(calc)
    return calc


def model_provenance(params: dict) -> dict:
    import jax

    out = {"model": params["model"], "d3": params["d3"], "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
           "jax": jax.__version__, "nequix_git": git_info(NEQUIX_ROOT)}
    if params["model_is_path"]:
        out["model_sha256"] = sha256(Path(params["model"]))
    return out


def cmd_relax(td: Path, params: dict) -> None:
    from ase.io import read, write

    sys.path.insert(0, str(NEQUIX_ROOT / "scripts"))
    from eval_twisted_phonons import displace_along_mode, phonopy_bands, relax_positions

    atoms = read(td.parent / "input" / "POSCAR", format="vasp")
    calc = make_calc(params)
    t0 = time.time()
    if params["relax"]:
        relaxed, info = relax_positions(atoms, calc, fmax=params["fmax"], max_steps=params["max_steps"])
        if not info["converged"]:
            print(f"WARNING: relaxation not converged in {params['max_steps']} steps (fmax {info['fmax_final']:.2e})")
        # mode-following (same logic as nequix/scripts/eval_twisted_phonons.evaluate_structure): Gamma modes of the
        # FC2 supercell after the ASR; kick along the softest imaginary one and re-relax with a tighter fmax
        max_follow = int(params.get("max_follow", 0))
        follow = []
        if max_follow > 0:
            thr = params["follow_threshold"]
            n_follow = 0
            while True:
                g_after, softest = phonopy_bands(relaxed, calc, params["k2"])[4:7:2]
                follow.append({"round": n_follow, "gamma_lowest_THz": [float(x) for x in g_after[:6]],
                               "n_below_threshold": int((g_after < -thr).sum())})
                if (g_after < -thr).sum() == 0 or n_follow >= max_follow:
                    break
                n_follow += 1
                print(f"follow round {n_follow}: softest Gamma {g_after[0]:.4f} THz; kick {params['follow_amplitude']} A")
                start = displace_along_mode(relaxed, softest, params["follow_amplitude"])
                relaxed, info = relax_positions(start, calc, fmax=params["fmax"] * params["follow_fmax_factor"],
                                                max_steps=params["max_steps"])
                if not info["converged"]:
                    print(f"WARNING: follow-round relaxation not converged (fmax {info['fmax_final']:.2e})")
            info["n_follow_rounds"] = n_follow
            info["follow"] = follow
            print(f"mode-following: {n_follow} round(s); lowest Gamma {follow[-1]['gamma_lowest_THz'][:4]} THz")
    else:
        relaxed, info = atoms.copy(), {"note": "no relaxation (diagnostic run)"}
    relaxed.calc = calc
    f = relaxed.get_forces()
    s = relaxed.get_stress(voigt=False) * EV_A3_TO_GPA
    info.update({
        "max_force_eVA": float(np.linalg.norm(f, axis=1).max()),
        "stress_GPa_ase_sign": s.tolist(),
        "stress_inplane_GPa": float(0.5 * (s[0, 0] + s[1, 1])),
        "seconds": time.time() - t0,
        "provenance": model_provenance(params),
    })
    relaxed.calc = None
    out = td / "relaxed"
    out.mkdir(exist_ok=True)
    write(out / "POSCAR", relaxed, format="vasp", direct=True, sort=False)
    write_json(out / "relax.json", info)
    print(f"relax: steps={info.get('steps')} max|F|={info['max_force_eVA']:.2e} eV/A "
          f"sigma_inplane={info['stress_inplane_GPa']:+.3f} GPa ({info['seconds']:.0f} s)")


def cmd_forces(td: Path, params: dict, checkpoint_every: int) -> None:
    from ase.io import read

    fdir = td / "fc3"
    calc = make_calc(params)
    t0 = time.time()

    if params["fc2"] == "model":
        out2 = fdir / "fc2_model_raw.npy"
        if not out2.exists():
            sc = read(fdir / "phonon_supercell.extxyz")
            h = np.asarray(calc.get_hessian(sc))
            assert h.shape == (len(sc), len(sc), 3, 3), h.shape
            np.save(out2, h)
            write_json(fdir / "fc2_model_raw.json", {"digest": positions_digest(sc.get_positions()), "n": len(sc),
                                                      "seconds": time.time() - t0, "provenance": model_provenance(params)})
            print(f"FC2: analytic Hessian on {len(sc)} atoms ({time.time()-t0:.0f} s)")

    frames = read(fdir / "supercells.extxyz", index=":")
    ids = np.array([int(a.info["disp_id"]) for a in frames])
    part = fdir / "forces_fc3.partial.npz"
    done: dict[int, np.ndarray] = {}
    if part.exists():
        z = np.load(part)
        done = {int(i): f for i, f in zip(z["ids"], z["forces"])}
        print(f"resuming: {len(done)}/{len(frames)} done")
    t1 = time.time()
    for n, a in enumerate(frames):
        i = int(a.info["disp_id"])
        if i in done:
            continue
        a.calc = calc
        done[i] = np.asarray(a.get_forces(), dtype=float)
        a.calc = None
        if len(done) % checkpoint_every == 0:
            np.savez(part, ids=np.array(list(done)), forces=np.array(list(done.values())))
            rate = (time.time() - t1) / max(1, n + 1)
            print(f"  {len(done)}/{len(frames)}  ({rate:.3f} s/supercell)", flush=True)
    forces = np.array([done[i] for i in ids])
    digests = np.array([positions_digest(a.get_positions()) for a in frames])  # of the positions actually evaluated
    np.savez(fdir / "forces_fc3.npz", ids=ids, forces=forces, digests=digests)
    if part.exists():
        part.unlink()
    write_json(fdir / "forces_fc3.json", {"n_supercells": len(frames), "seconds": time.time() - t0,
                                          "provenance": model_provenance(params)})
    print(f"FC3 forces: {len(frames)} supercells x {len(frames[0])} atoms ({time.time()-t0:.0f} s)")


def cmd_fdcheck(td: Path, params: dict, deltas: list[float], n_rows: int) -> None:
    """Central finite differences of the wrapped forces vs the analytic Hessian, on the FC2 supercell."""
    from ase.io import read

    fdir = td / "fc3"
    sc = read(fdir / "phonon_supercell.extxyz")
    calc = make_calc(params)
    h = np.asarray(calc.get_hessian(sc))
    rows = list(range(min(n_rows, len(sc))))
    res = {"rows_atoms": rows, "hessian_rms": float(np.sqrt(np.mean(h[rows] ** 2))), "deltas": {}}
    for d in deltas:
        fd = np.zeros((len(rows), len(sc), 3, 3))
        for r, i in enumerate(rows):
            for c in range(3):
                fs = []
                for sgn in (+1, -1):
                    a = sc.copy()
                    p = a.get_positions()
                    p[i, c] += sgn * d
                    a.set_positions(p)
                    a.calc = calc
                    fs.append(a.get_forces())
                fd[r, :, c, :] = -(fs[0] - fs[1]) / (2 * d)  # Phi_{i c, j b} = -dF_jb/du_ic
        diff = fd - h[rows]
        res["deltas"][str(d)] = {"max_abs_eVA2": float(np.abs(diff).max()), "rms_eVA2": float(np.sqrt(np.mean(diff ** 2))),
                                 "rel_rms": float(np.sqrt(np.mean(diff ** 2)) / res["hessian_rms"])}
        print(f"delta {d:.4f} A: max|FD-analytic| {res['deltas'][str(d)]['max_abs_eVA2']:.2e} eV/A^2, "
              f"rel rms {res['deltas'][str(d)]['rel_rms']:.2e}")
    res["provenance"] = model_provenance(params)
    write_json(td / "fdcheck.json", res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["relax", "forces", "fdcheck"])
    ap.add_argument("tag_dirs", nargs="+")
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.002, 0.005, 0.01])
    ap.add_argument("--fd-rows", type=int, default=6, help="number of supercell atoms whose Hessian rows are checked")
    args = ap.parse_args()
    for t in args.tag_dirs:
        td = tag_dir(t)
        params = read_json(td / "params.json")
        print(f"== {args.cmd} {td.parent.name}/{td.name}", flush=True)
        if args.cmd == "relax":
            cmd_relax(td, params)
        elif args.cmd == "forces":
            cmd_forces(td, params, args.checkpoint_every)
        else:
            cmd_fdcheck(td, params, args.deltas, args.fd_rows)


if __name__ == "__main__":
    main()
