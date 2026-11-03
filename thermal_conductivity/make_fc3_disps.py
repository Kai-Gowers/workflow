#!/usr/bin/env python3
"""Stage 2 (workflow conda env with phono3py): FC3 displacements on the model-relaxed cell, plus a cost estimate.

Writes <tag>/fc3/:
  phono3py_disp.yaml       phono3py dataset (displacement ids, pairs, 'included' flags, both supercell matrices)
  supercells.extxyz        every displaced FC3 supercell that phono3py wants forces for; info: disp_id, first, second
  phonon_supercell.extxyz  the perfect FC2 supercell (the model Hessian is evaluated on exactly this atom order)
  estimate.json            displacement counts, FC2/FC3 memory, irreducible q-points, LBTE collision-matrix size

  python3 thermal_conductivity/make_fc3_disps.py runs/<run_id>/<tag> [--estimate-only]

primitive_matrix is forced to 'P' (identity): phono3py >= 4 defaults to 'auto', which re-expresses the 60 deg
hexagonal cells in a 120 deg primitive and would change atom/q-point conventions between stages.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import positions_digest, read_json, tag_dir, write_json  # noqa: E402


def build_phono3py(td: Path, params: dict, poscar: Path | None = None):
    from phono3py import Phono3py
    from phonopy.interface.calculator import read_crystal_structure

    unitcell, _ = read_crystal_structure(str(poscar or td / "relaxed" / "POSCAR"))
    k2, k3 = params["k2"], params["k3"]
    return Phono3py(unitcell, supercell_matrix=np.diag([k3, k3, 1]), phonon_supercell_matrix=np.diag([k2, k2, 1]),
                    primitive_matrix="P", is_symmetry=True, log_level=0)


def id_order(dataset: dict) -> list[tuple[int, int, int | None, bool]]:
    """(disp_id, first_atom, second_atom|None, included) in phono3py's supercells_with_displacements order."""
    out = []
    for f in dataset["first_atoms"]:
        out.append((int(f["id"]), int(f["number"]), None, True))
        for s in f["second_atoms"]:
            out.append((int(s["id"]), int(f["number"]), int(s["number"]), bool(s.get("included", True))))
    return out


def to_ase(pa):
    from ase import Atoms

    return Atoms(symbols=pa.symbols, cell=pa.cell, scaled_positions=pa.scaled_positions, pbc=True)


def estimate(ph3, params: dict) -> dict:
    from phonopy.phonon.grid import get_ir_grid_points

    order = id_order(ph3.dataset)
    n_inc = sum(1 for o in order if o[3])
    Np, Ns, Ns2 = len(ph3.primitive), len(ph3.supercell), len(ph3.phonon_supercell)
    nb = 3 * Np
    ph3.mesh_numbers = params["mesh"]
    ir_gp, _ir_w, _ = get_ir_grid_points(ph3.grid)
    n_ir, n_q = len(ir_gp), int(np.prod(params["mesh"]))
    nT = len(params["temperatures"])
    gb = 1024 ** 3
    return {
        "spacegroup": ph3.symmetry.dataset.international, "n_symops": len(ph3.symmetry.symmetry_operations["rotations"]),
        "n_primitive": Np, "n_bands": nb, "n_fc3_supercell": Ns, "n_fc2_supercell": Ns2,
        "n_displacements_total": len(order), "n_supercells_to_compute": n_inc,
        "fc3_compact_GB": Np * Ns * Ns * 27 * 8 / gb, "fc2_full_GB": Ns2 * Ns2 * 9 * 8 / gb,
        "mesh": params["mesh"], "n_q": n_q, "n_ir_q": int(n_ir),
        "rta_work_units": float(n_ir) * n_q * nb ** 3,  # relative cost: ir points x triplets (<= n_q) x bands^3
        "lbte_collision_GB_per_T": (n_ir * nb * 3) ** 2 * 8 / gb, "lbte_collision_GB_all_T": nT * (n_ir * nb * 3) ** 2 * 8 / gb,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag_dirs", nargs="+")
    ap.add_argument("--estimate-only", action="store_true", help="print/write the estimate, no supercells")
    ap.add_argument("--from-input", action="store_true",
                    help="estimate on input/POSCAR (before the model relaxation exists); implies --estimate-only")
    args = ap.parse_args()
    from ase.io import write

    for t in args.tag_dirs:
        td = tag_dir(t)
        params = read_json(td / "params.json")
        poscar = td.parent / "input" / "POSCAR" if args.from_input else td / "relaxed" / "POSCAR"
        if not poscar.exists():
            sys.exit(f"{poscar} missing: run model_forces.py relax first (or --from-input for an estimate)")
        ph3 = build_phono3py(td, params, poscar)
        ph3.generate_displacements(distance=params["amplitude"], cutoff_pair_distance=params["cutoff_pair_distance"])
        est = estimate(ph3, params)
        print(f"== {td.parent.name}/{td.name}: {est['spacegroup']} ({est['n_symops']} ops), "
              f"{est['n_supercells_to_compute']} supercells x {est['n_fc3_supercell']} at; FC3 {est['fc3_compact_GB']:.2f} GB; "
              f"FC2 {est['n_fc2_supercell']} at; mesh {est['mesh']} -> {est['n_ir_q']} ir q; "
              f"LBTE collision {est['lbte_collision_GB_per_T']:.2f} GB/T")
        fdir = td / "fc3"
        fdir.mkdir(exist_ok=True)
        write_json(fdir / ("estimate_input.json" if args.from_input else "estimate.json"), est)
        if args.estimate_only or args.from_input:
            continue

        # phono3py numbers first-atom displacements 1..N1, then the pairs; supercells_with_displacements[k] has id k+1
        order = sorted(id_order(ph3.dataset))
        scs = ph3.supercells_with_displacements
        ids = [o[0] for o in order]
        assert ids == list(range(1, len(scs) + 1)), "unexpected phono3py displacement ids"
        perfect = ph3.supercell
        for i, first, second, inc in order[:: max(1, len(order) // 200)]:  # spot-check that id i displaces its atoms
            sc = scs[i - 1]
            if sc is None:
                continue
            d = sc.scaled_positions - perfect.scaled_positions
            d -= np.round(d)
            moved = set(np.where(np.linalg.norm(d @ perfect.cell, axis=1) > 1e-6)[0].tolist())
            assert moved <= {first, second if second is not None else first}, f"disp_id {i} moves {moved}"
        frames = []
        for (i, first, second, inc), sc in zip(order, scs):
            assert (sc is None) == (not inc), f"disp_id {i}: included={inc} but supercell is {sc}"
            if sc is None:
                continue
            a = to_ase(sc)
            a.info.update({"disp_id": i, "first": first, "second": -1 if second is None else second})
            frames.append(a)
        write(fdir / "supercells.extxyz", frames, format="extxyz")
        sc2 = to_ase(ph3.phonon_supercell)
        write(fdir / "phonon_supercell.extxyz", sc2, format="extxyz")
        ph3.save(str(fdir / "phono3py_disp.yaml"))
        write_json(fdir / "displacements.json", {"n_total": len(order), "n_included": len(frames),
                                                  "phonon_supercell_digest": positions_digest(sc2.get_positions())})
        print(f"   wrote {len(frames)} supercells + phonon supercell ({len(sc2)} at) to {fdir}")


if __name__ == "__main__":
    main()
