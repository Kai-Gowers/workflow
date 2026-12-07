#!/usr/bin/env python3
"""Stage 0 (workflow conda env, light): pick cells from a read-only source and write a run configuration.

Creates
  runs/<run_id>/input/{POSCAR,meta.json}       run_id = <name>__<source>[__rep<N>]
  runs/<run_id>/<tag>/params.json              tag    = <model_tag>[__<variant>]
Every later stage reads only params.json + files inside runs/<run_id>/, so a run is reproducible from these two files.

Sources (read only):
  builder  twisted/structures/<name>/{POSCAR,twist.json}       any angle; the kappa(theta) scan source
  dft      FINAL_RESULTS_TWISTED/<name>/{POSCAR,FORCE_CONSTANTS} DFT-relaxed cells (+ DFT FC2 for --fc2 dft diagnostics)
  healthy  FINAL_RESULTS_HEALTHY/<name>/POSCAR                  untwisted 3R / 2H endpoints (theta = 0 / 60 deg)

Examples
  python3 thermal_conductivity/build_cells.py --source healthy MoS2_bilayer_3R
  python3 thermal_conductivity/build_cells.py --source dft MoS2_twist_m1_near0 --mesh 8 --temperatures 300
  python3 thermal_conductivity/build_cells.py --source builder MoS2_twist_m{1,2,3,4,5}_near0
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import (  # noqa: E402
    DEFAULT_MODEL, NEQUIX_ROOT, RUNS, SOURCES, WORKFLOW_ROOT, git_info, material_of, read_json, thickness_reference,
    write_json,
)

FC2_TARGET_A = 25.0      # same rule as nequix/scripts/eval_twisted_phonons.default_k / twist.json
FC2_MAX_ATOMS = 900
FC3_TARGET_A = 12.0      # FC3 supercell edge (convergence knob)
MESH_LENGTH_A = 100.0    # q-mesh n = ceil(L / a)


def model_tag(model: str, d3: bool) -> str:
    stem = Path(model).stem.replace("nequix-healthy-2d-", "")
    return stem + ("_d3" if d3 else "")


def resolve_d3(model: str, choice: str) -> bool:
    """Guard: bare-PBE (baresub) models need explicit D3; models whose training targets
    already contain dispersion implicitly (nequix-omat-1 and the other upstream aliases) must not get it (double counting)."""
    baresub = "baresub" in Path(model).name
    if choice == "auto":
        return baresub
    want = choice == "on"
    if baresub and not want:
        sys.exit(f"refusing: {model} is a bare-PBE (baresub) model and needs --d3 on (or auto)")
    if not baresub and want:
        sys.exit(f"refusing: {model} is not a baresub model; adding D3 would double count dispersion")
    return want


def default_k(a: float, natoms: int, target: float, max_atoms: int | None = None) -> int:
    k = max(1, math.ceil(target / a))
    while max_atoms and k > 1 and natoms * k * k > max_atoms:
        k -= 1
    return k


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="nequix .nqx path (relative to nequix/ or absolute) or alias")
    ap.add_argument("--d3", choices=["auto", "on", "off"], default="auto", help="auto = on for baresub models only")
    ap.add_argument("--variant", default="", help="suffix for the tag, e.g. amp0.01 (checks use this)")
    ap.add_argument("--repeat", type=int, default=1, help="in-plane N x N repeat of the input cell (cell-representation check)")
    ap.add_argument("--no-relax", action="store_true", help="keep the input geometry (run labelled 'diagnostic')")
    ap.add_argument("--fmax", type=float, default=1e-4, help="positions-only relaxation threshold, eV/A")
    ap.add_argument("--max-steps", type=int, default=3000)
    # mode-following (production twisted recipe, 2026-12-06 tight variant): after the relaxation, if a Gamma mode of the
    # FC2 supercell is below -follow_threshold, kick along it and re-relax at fmax*follow_fmax_factor, up to max_follow rounds
    ap.add_argument("--max-follow", type=int, default=5, help="mode-following rounds (0 = plain relaxation, the pre-2026-12 behaviour)")
    ap.add_argument("--follow-threshold", type=float, default=0.005, help="THz")
    ap.add_argument("--follow-fmax-factor", type=float, default=0.2)
    ap.add_argument("--follow-amplitude", type=float, default=0.3, help="A, largest atomic displacement of the kick")
    ap.add_argument("--fc2", choices=["model", "dft"], default="model")
    ap.add_argument("--k2", type=int, default=None, help="FC2 supercell diag(k2,k2,1)")
    ap.add_argument("--k3", type=int, default=None, help="FC3 supercell diag(k3,k3,1)")
    ap.add_argument("--fc3-length", type=float, default=FC3_TARGET_A, help="default k3 = ceil(L/a)")
    ap.add_argument("--amplitude", type=float, default=0.03, help="FC3 displacement, A")
    ap.add_argument("--cutoff", type=float, default=6.0, help="phono3py cutoff_pair_distance, A (<=0: no cutoff)")
    ap.add_argument("--mesh", type=int, default=None, help="q-mesh n x n x 1 (default ceil(mesh_length / a))")
    ap.add_argument("--mesh-length", type=float, default=MESH_LENGTH_A)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[100, 200, 300, 400, 500])
    ap.add_argument("--no-isotope", action="store_true")
    ap.add_argument("--boundary-mfp", type=float, default=None, help="boundary scattering mean free path, micrometre")
    ap.add_argument("--transport", choices=["auto", "lbte", "rta"], default="auto",
                    help="auto = direct LBTE when the estimated collision matrix (all T) fits in --lbte-max-gb, else RTA. "
                         "LBTE runs also report the RTA kappa. (3R check: LBTE is +26 %% over RTA, so RTA-only is a fallback)")
    ap.add_argument("--lbte", action="store_const", const="lbte", dest="transport", help="alias for --transport lbte")
    ap.add_argument("--lbte-max-gb", type=float, default=24.0, help="memory budget for the LBTE collision matrix")
    ap.add_argument("--wigner", action="store_true", help="Wigner transport (SMM19): populations + coherences")
    ap.add_argument("--fc2-variants", nargs="+", choices=["raw", "projected"], default=["projected"],
                    help="FC2 used for kappa; give both for the raw-vs-projected comparison")
    ap.add_argument("--stress-threshold-gpa", type=float, default=0.3,
                    help="above this residual in-plane model stress the Huang (zero-stress) conditions are dropped")
    ap.add_argument("--allow-imaginary", action="store_true", help="compute kappa anyway; result flagged invalid")
    ap.add_argument("--force", action="store_true", help="overwrite an existing params.json")
    args = ap.parse_args()

    from ase.build import make_supercell
    from ase.io import read, write

    d3 = resolve_d3(args.model, args.d3)
    mtag = model_tag(args.model, d3)
    tag = mtag + (f"__{args.variant}" if args.variant else "")

    for name in args.names:
        src = SOURCES[args.source] / name
        poscar = src / "POSCAR"
        if not poscar.exists():
            sys.exit(f"missing {poscar}")
        twist_json = None
        for cand in (src / "twist.json", SOURCES["builder"] / name / "twist.json"):
            if cand.exists():
                twist_json = read_json(cand)
                break
        atoms = read(poscar, format="vasp")
        n0 = len(atoms)
        if args.repeat > 1:
            atoms = make_supercell(atoms, np.diag([args.repeat, args.repeat, 1]))

        run_id = f"{name}__{args.source}" + (f"__rep{args.repeat}" if args.repeat > 1 else "")
        rdir = RUNS / run_id
        inp = rdir / "input"
        inp.mkdir(parents=True, exist_ok=True)
        tmp = inp / "POSCAR.new"
        write(tmp, atoms, format="vasp", direct=True, sort=False)
        if (inp / "POSCAR").exists() and (inp / "POSCAR").read_text() != tmp.read_text():
            tmp.unlink()
            sys.exit(f"{inp/'POSCAR'} exists and differs from {poscar}; remove {rdir} first")
        tmp.replace(inp / "POSCAR")

        a = float(np.linalg.norm(atoms.cell[0]))
        material = material_of(name, twist_json)
        tref, t_eff = thickness_reference(material)

        dft_dim = None
        if args.fc2 == "dft":
            if args.source != "dft" or args.repeat != 1:
                sys.exit("--fc2 dft needs --source dft and --repeat 1 (DFT FC2 is tied to the DFT cell)")
            dft_dim = read_json_yaml_dim(src / "phonopy.yaml")
        if args.k2:
            k2 = args.k2
        elif dft_dim:
            k2 = dft_dim
        elif twist_json and args.repeat == 1:
            k2 = twist_json["phonopy_k_recommended"]
        else:
            k2 = default_k(a, len(atoms), FC2_TARGET_A, FC2_MAX_ATOMS)
        if dft_dim and k2 != dft_dim:
            sys.exit(f"--k2 {k2} != DFT phonopy dim {dft_dim}")
        k3 = args.k3 or default_k(a, len(atoms), args.fc3_length)
        mesh = args.mesh or max(1, math.ceil(args.mesh_length / a))
        b = 2 * np.pi * np.linalg.norm(np.linalg.inv(atoms.cell[:]).T[0])

        rel_src = poscar.relative_to(WORKFLOW_ROOT)
        meta = {
            "name": name, "source": args.source, "source_poscar": str(rel_src), "repeat": args.repeat,
            "n_atoms_source": n0, "n_atoms": len(atoms), "a_cell_A": a, "material": material,
            "theta_deg": (twist_json or {}).get("theta_deg", {"3R": 0.0, "2H": 60.0}.get(name.split("_")[-1])),
            "twist_json": twist_json, "thickness_ref": str(tref.relative_to(WORKFLOW_ROOT)), "thickness_A": t_eff,
            "source_git": git_info(WORKFLOW_ROOT, rel_src),
        }
        write_json(inp / "meta.json", meta)

        model = args.model
        mpath = Path(model) if Path(model).is_absolute() else NEQUIX_ROOT / model
        params = {
            "run_id": run_id, "tag": tag, "model": str(mpath) if mpath.exists() else model, "model_is_path": mpath.exists(),
            "d3": d3, "relax": not args.no_relax, "fmax": args.fmax, "max_steps": args.max_steps,
            "max_follow": args.max_follow, "follow_threshold": args.follow_threshold,
            "follow_fmax_factor": args.follow_fmax_factor, "follow_amplitude": args.follow_amplitude,
            "fc2": args.fc2, "k2": int(k2), "k3": int(k3), "amplitude": args.amplitude,
            "cutoff_pair_distance": args.cutoff if args.cutoff > 0 else None,
            "mesh": [int(mesh), int(mesh), 1], "dq_invA": float(b / mesh), "temperatures": args.temperatures,
            "isotope": not args.no_isotope, "boundary_mfp_um": args.boundary_mfp, "transport": args.transport,
            "lbte_max_gb": args.lbte_max_gb,
            "wigner": args.wigner, "fc2_variants": args.fc2_variants, "stress_threshold_gpa": args.stress_threshold_gpa,
            "allow_imaginary": args.allow_imaginary,
            "dft_fc2_dir": str(src.relative_to(WORKFLOW_ROOT)) if args.fc2 == "dft" else None,
        }
        pfile = rdir / tag / "params.json"
        if pfile.exists() and not args.force and read_json(pfile) != params:
            sys.exit(f"{pfile} exists with different settings; use another --variant or --force")
        write_json(pfile, params)
        print(f"{rdir.relative_to(RUNS.parent)}/{tag}: {len(atoms)} atoms, a={a:.3f} A, k2={k2} ({len(atoms)*k2*k2} at), "
              f"k3={k3} ({len(atoms)*k3*k3} at), mesh={mesh}x{mesh}x1 (dq={b/mesh:.4f} 1/A), t={t_eff:.3f} A")


def read_json_yaml_dim(path: Path) -> int:
    import yaml

    sm = np.array(yaml.safe_load(path.read_text())["supercell_matrix"])
    if not (sm[0, 0] == sm[1, 1] and sm[2, 2] == 1 and np.count_nonzero(sm - np.diag(np.diag(sm))) == 0):
        raise ValueError(f"non-diagonal or anisotropic DFT supercell in {path}")
    return int(sm[0, 0])


if __name__ == "__main__":
    main()
