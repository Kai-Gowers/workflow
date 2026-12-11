#!/usr/bin/env python3
"""Bulk 2H-MoS2 kappa(T), in-plane and through-plane (kappa_zz), as a setup sanity check against the literature
(started 2026-12-11; PI's validation request). Same model, D3 wrapper, FC3 amplitude / pair cutoff and force-handoff
checks as the bilayer pipeline, but a 3D-periodic cell (no vacuum: kappa_cell is physical, no sheet normalisation).

Reference: Eriksson et al., ACS Nano 17, 25565 (2023) (twist/ACSPaper.pdf), Fig. 2c bulk MoS2, read off a log plot
(+-~20 %): in-plane ~200 / 80-90 / 25-30 W/mK at 100 / 300 / 900 K, through-plane ~3-4 at 300 K (NEP Green-Kubo MD,
classical, all-order anharmonic); experiment (Kim, Nature 2021) in-plane ~70-100, through-plane ~4-5 at 300 K. Their
own phono3py number is LBTE, 6x6x3 supercell, 30x30x10 mesh (SI).

Stages (each skips if its output exists; run_id MoS2_bulk_2H__healthy, tag <model_tag>__bulk):
  build   (workflow conda env)  bulk cell from FINAL_RESULTS_HEALTHY/MoS2_bilayer_2H: c = 2 x the bilayer metal-metal dz
  relax   (nequix uv env, GPU)  full cell relaxation with FixSymmetry (FrechetCellFilter), then positions-only polish
  disps   (conda)               phono3py FC3 displacements, supercell diag(k3) and FC2 supercell diag(k2)
  forces  (uv, GPU)             = model_forces.py forces (FC3 forces + analytic Hessian of the FC2 supercell)
  kappa   (conda, CPU node)     every entry of params.kappa_runs (mesh, LBTE or RTA, isotope) -> results/.../
  report  (conda)               table vs the reference values

  python3 thermal_conductivity/bulk_kappa.py build
  sbatch --job-name=kforces-MoS2_bulk_2H thermal_conductivity/sbatch/bulk_gpu_perlmutter.sbatch <tag_dir>
  sbatch --dependency=afterok:<id> --export=ALL,KAPPA_SCRIPT="thermal_conductivity/bulk_kappa.py kappa" \\
         thermal_conductivity/sbatch/kappa_cpu_perlmutter.sbatch <tag_dir>
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import (  # noqa: E402
    DEFAULT_MODEL, EV_A3_TO_GPA, NEQUIX_ROOT, RUNS, SOURCES, WORKFLOW_ROOT, git_info, interlayer_metal_dz, positions_digest,
    read_json, results_dir, tag_dir, write_json,
)

NAME = "MoS2_bulk_2H"
SRC = "MoS2_bilayer_2H"
TEMPS = [100, 200, 300, 400, 500, 700, 900]
KAPPA_RUNS = [  # label, mesh, transport, isotope
    ("m30x10_lbte", [30, 30, 10], "lbte", True),       # Eriksson's phono3py mesh
    ("m30x10_lbte_noiso", [30, 30, 10], "lbte", False),
    ("m40x12_lbte", [40, 40, 12], "lbte", True),
    ("m48x16_rta", [48, 48, 16], "rta", True),
    ("m64x20_rta", [64, 64, 20], "rta", True),
]
REFERENCE = {  # Eriksson 2023 Fig. 2c, read off the log plot (+-~20 %), W/mK
    "Eriksson_NEP_GK_inplane": {100: 200.0, 300: 85.0, 900: 27.5},
    "Eriksson_NEP_GK_through": {300: 3.5},
    "expt_Kim2021_inplane": {300: 85.0},
    "expt_Kim2021_through": {300: 4.5},
}


# ----------------------------------------------------------------------------------------------------------- build
def cmd_build(args) -> None:
    from ase.io import read, write

    from build_cells import model_tag, resolve_d3

    bil = read(SOURCES["healthy"] / SRC / "POSCAR", format="vasp")
    sym, pos = bil.get_chemical_symbols(), bil.get_positions()
    dz = interlayer_metal_dz(sym, pos)
    bulk = bil.copy()
    cell = bulk.cell[:].copy()
    cell[2] = [0.0, 0.0, 2.0 * dz]  # two layers per period; the AA' interface repeats across the boundary
    p = bulk.get_positions()
    p[:, 2] -= p[:, 2].min() - 0.25 * dz
    bulk.set_cell(cell)
    bulk.set_positions(p)
    bulk.wrap()
    import spglib
    from ase.spacegroup.symmetrize import refine_symmetry

    # the two bilayer interfaces differ by ~0.003 A (bilayer layers not exactly equivalent) -> idealise to P6_3/mmc
    refine_symmetry(bulk, symprec=1e-2)
    sg = spglib.get_spacegroup((bulk.cell[:], bulk.get_scaled_positions(), bulk.numbers), symprec=1e-5)
    print(f"bulk from {SRC}: dz {dz:.4f} A -> c {2*dz:.4f} A, spacegroup {sg}")
    if "194" not in sg:
        sys.exit(f"expected P6_3/mmc (194) for bulk 2H, got {sg}: check the 2H bilayer stacking")

    d3 = resolve_d3(args.model, "auto")
    tag = model_tag(args.model, d3) + "__bulk"
    rdir = RUNS / f"{NAME}__healthy"
    (rdir / "input").mkdir(parents=True, exist_ok=True)
    write(rdir / "input" / "POSCAR", bulk, format="vasp", direct=True, sort=False)
    src_rel = (SOURCES["healthy"] / SRC / "POSCAR").relative_to(WORKFLOW_ROOT)
    write_json(rdir / "input" / "meta.json", {
        "name": NAME, "source": "healthy", "source_poscar": str(src_rel), "spacegroup_built": sg, "bilayer_metal_dz_A": dz,
        "material": "MoS2", "bulk": True, "source_git": git_info(WORKFLOW_ROOT, src_rel)})
    mpath = Path(args.model) if Path(args.model).is_absolute() else NEQUIX_ROOT / args.model
    params = {
        "run_id": rdir.name, "tag": tag, "bulk": True, "model": str(mpath) if mpath.exists() else args.model,
        "model_is_path": mpath.exists(), "d3": d3, "fc2": "model",
        "cell_fmax": 2e-4, "fmax": 1e-4, "max_steps": 3000,
        "k2": [8, 8, 3], "k3": [4, 4, 2], "amplitude": 0.03, "cutoff_pair_distance": 6.0,
        "mesh": KAPPA_RUNS[0][1], "temperatures": TEMPS,
        "kappa_runs": [{"label": l, "mesh": m, "transport": t, "isotope": i} for l, m, t, i in KAPPA_RUNS],
    }
    write_json(rdir / tag / "params.json", params)
    print(f"{rdir / tag}")


# ----------------------------------------------------------------------------------------------------------- relax
def cmd_relax(td: Path, params: dict) -> None:
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import BFGS

    from model_forces import make_calc, model_provenance

    atoms = read(td.parent / "input" / "POSCAR", format="vasp")
    cell0 = atoms.cell.cellpar()
    calc = make_calc(params)
    t0 = time.time()
    a = atoms.copy()
    a.calc = calc
    a.set_constraint(FixSymmetry(a, symprec=1e-3))
    opt = BFGS(FrechetCellFilter(a), logfile=None, maxstep=0.05)
    conv = bool(opt.run(fmax=params["cell_fmax"], steps=params["max_steps"]))
    steps = int(opt.get_number_of_steps())
    a.set_constraint()
    a.calc = None
    relaxed = a.copy()  # positions-only polish at the relaxed cell
    relaxed.calc = calc
    opt2 = BFGS(relaxed, logfile=None, maxstep=0.05)
    info = {"polish_converged": bool(opt2.run(fmax=params["fmax"], steps=params["max_steps"])),
            "polish_steps": int(opt2.get_number_of_steps())}
    f, s = relaxed.get_forces(), relaxed.get_stress(voigt=False) * EV_A3_TO_GPA
    import spglib

    sg = spglib.get_spacegroup((relaxed.cell[:], relaxed.get_scaled_positions(), relaxed.numbers), symprec=1e-3)
    info.update({
        "cell_relax_converged": conv, "cell_relax_steps": steps, "cellpar_input": cell0.tolist(),
        "cellpar_relaxed": relaxed.cell.cellpar().tolist(), "spacegroup_relaxed": sg,
        "max_force_eVA": float(np.linalg.norm(f, axis=1).max()), "stress_GPa_ase_sign": s.tolist(),
        "stress_inplane_GPa": float(0.5 * (s[0, 0] + s[1, 1])), "stress_zz_GPa": float(s[2, 2]),
        "seconds": time.time() - t0, "provenance": model_provenance(params),
    })
    relaxed.calc = None
    (td / "relaxed").mkdir(exist_ok=True)
    write(td / "relaxed" / "POSCAR", relaxed, format="vasp", direct=True, sort=False)
    write_json(td / "relaxed" / "relax.json", info)
    cp = relaxed.cell.cellpar()
    print(f"relax: a {cell0[0]:.4f} -> {cp[0]:.4f} A, c {cell0[2]:.4f} -> {cp[2]:.4f} A, {sg}, max|F| "
          f"{info['max_force_eVA']:.1e}, sigma_xx {s[0,0]:+.3f} sigma_zz {s[2,2]:+.3f} GPa ({info['seconds']:.0f} s)")


# ----------------------------------------------------------------------------------------------------------- disps
def build_ph3(td: Path, params: dict):
    from phono3py import Phono3py
    from phonopy.interface.calculator import read_crystal_structure

    unitcell, _ = read_crystal_structure(str(td / "relaxed" / "POSCAR"))
    return Phono3py(unitcell, supercell_matrix=np.diag(params["k3"]), phonon_supercell_matrix=np.diag(params["k2"]),
                    primitive_matrix="P", is_symmetry=True, log_level=0)


def cmd_disps(td: Path, params: dict) -> None:
    from ase.io import write

    from make_fc3_disps import estimate, id_order, to_ase

    ph3 = build_ph3(td, params)
    ph3.generate_displacements(distance=params["amplitude"], cutoff_pair_distance=params["cutoff_pair_distance"])
    ests = {}
    for r in params["kappa_runs"]:
        e = estimate(ph3, {**params, "mesh": r["mesh"]})
        ests[r["label"]] = e
    fdir = td / "fc3"
    fdir.mkdir(exist_ok=True)
    write_json(fdir / "estimate.json", ests)
    e0 = next(iter(ests.values()))
    print(f"{e0['spacegroup']}: {e0['n_supercells_to_compute']} supercells x {e0['n_fc3_supercell']} at, FC2 "
          f"{e0['n_fc2_supercell']} at; " + ", ".join(f"{k}: {v['n_ir_q']} ir q, LBTE {v['lbte_collision_GB_per_T']:.1f} GB/T"
                                                     for k, v in ests.items()))
    order = sorted(id_order(ph3.dataset))
    scs = ph3.supercells_with_displacements
    assert [o[0] for o in order] == list(range(1, len(scs) + 1)), "unexpected phono3py displacement ids"
    frames = []
    for (i, first, second, inc), sc in zip(order, scs):
        assert (sc is None) == (not inc)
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
    print(f"wrote {len(frames)} supercells + phonon supercell ({len(sc2)} at)")


# ----------------------------------------------------------------------------------------------------------- kappa
def cmd_kappa(td: Path, params: dict, only: list[str] | None) -> None:
    import phono3py
    import phonopy
    from phonopy import Phonopy

    from run_kappa import fc2_raw, fc3_residuals, kappa_arrays, load_ph3, set_checked_forces

    out = results_dir(td)
    out.mkdir(parents=True, exist_ok=True)
    ph3 = load_ph3(td)
    handoff = set_checked_forces(ph3, td)
    ph3.produce_fc3(symmetrize_fc3r=False, is_compact_fc=True, fc_calculator="traditional")
    res_raw = fc3_residuals(np.asarray(ph3.fc3))
    ph3.produce_fc3(symmetrize_fc3r=True, is_compact_fc=True, fc_calculator="traditional")
    res_sym = fc3_residuals(np.asarray(ph3.fc3))
    fc, src = fc2_raw(ph3, td, params)
    ph = Phonopy(ph3.unitcell, supercell_matrix=ph3.phonon_supercell_matrix, primitive_matrix="P", log_level=0)
    asr_in = float(np.abs(fc.sum(axis=1)).max())
    ph.force_constants = fc
    ph.symmetrize_force_constants()
    fc2 = np.array(ph.force_constants)
    ph.run_qpoints([[0, 0, 0]])
    gamma = np.sort(ph.qpoints.frequencies[0])
    ph.run_mesh([24, 24, 8], with_eigenvectors=False)
    fmin = float(ph.mesh.frequencies.min())
    near = []  # near-Gamma lines along x (in-plane) and z
    for direc in ([1, 0, 0], [0, 0, 1]):
        qs = np.outer(np.linspace(0.002, 0.08, 20), direc)
        ph.run_qpoints(qs)
        near.append(float(ph.qpoints.frequencies.min()))
    fc2_info = {"source": src, "asr_residual_input_eVA2": asr_in, "gamma_THz": gamma.tolist(), "mesh24x8_min_THz": fmin,
                "near_gamma_min_THz_x_z": near}
    print(f"FC3 transl {res_raw['translational_max']:.1e}->{res_sym['translational_max']:.1e}; FC2 Γ {np.round(gamma, 3)}, "
          f"mesh min {fmin:+.4f}, near-Γ x/z {near[0]:+.4f}/{near[1]:+.4f} THz")
    imag = min(fmin, *near) < -1e-3

    ph3.fc2 = fc2
    relax = read_json(td / "relaxed" / "relax.json")
    summary_rows = []
    for r in params["kappa_runs"]:
        if only and r["label"] not in only:
            continue
        f = out / f"kappa_{r['label']}.json"
        if f.exists():
            print(f"skip {r['label']} (done)")
            continue
        t0 = time.time()
        ph3.mesh_numbers = r["mesh"]
        ph3.init_phph_interaction()
        kdir = td / "kappa"
        kdir.mkdir(exist_ok=True)
        cwd = os.getcwd()
        os.chdir(kdir)
        try:
            ph3.run_thermal_conductivity(is_LBTE=r["transport"] == "lbte", temperatures=params["temperatures"],
                                         is_isotope=r["isotope"], write_kappa=True, output_filename=r["label"], log_level=0)
        finally:
            os.chdir(cwd)
        arr = kappa_arrays(ph3.thermal_conductivity)
        res = {}
        for name, a in arr.items():  # (nT, 6): xx yy zz yz xz xy
            res[name] = {"xx": a[:, 0].tolist(), "yy": a[:, 1].tolist(), "zz": a[:, 2].tolist(),
                         "inplane": (0.5 * (a[:, 0] + a[:, 1])).tolist()}
        entry = {"run": r, "status": "invalid" if imag else "ran", "seconds": time.time() - t0, "kappa_WmK": res,
                 "temperatures_K": params["temperatures"]}
        write_json(f, entry)
        iT = params["temperatures"].index(300)
        k = res["kappa"]
        msg = f"{r['label']}: 300 K in-plane {k['inplane'][iT]:.2f}, zz {k['zz'][iT]:.3f} W/mK"
        if "kappa_RTA" in res:
            msg += f" (RTA {res['kappa_RTA']['inplane'][iT]:.2f} / {res['kappa_RTA']['zz'][iT]:.3f})"
        print(msg + f" [{entry['status']}] ({entry['seconds']:.0f} s)", flush=True)
    write_json(out / "bulk_setup.json", {
        "params": params, "meta": read_json(td.parent / "input" / "meta.json"), "relax": relax, "fc2": fc2_info,
        "fc3_residuals": {"unsymmetrized": res_raw, "symmetrized": res_sym}, "force_handoff": handoff,
        "estimate": read_json(td / "fc3" / "estimate.json"),
        "versions": {"phono3py": phono3py.__version__, "phonopy": phonopy.__version__}, "workflow_git": git_info(WORKFLOW_ROOT),
        "reference": REFERENCE})
    cmd_report(td)


# ----------------------------------------------------------------------------------------------------------- report
def cmd_report(td: Path) -> None:
    out = results_dir(td)
    runs = sorted(out.glob("kappa_*.json"))
    if not runs:
        print("no kappa results yet")
        return
    lines = ["| run | T (K) | in-plane | in-plane RTA | κ_zz | κ_zz RTA | status |", "|---|---|---|---|---|---|---|"]
    rows = []
    for f in runs:
        e = read_json(f)
        lab, T = e["run"]["label"], e["temperatures_K"]
        k, kr = e["kappa_WmK"]["kappa"], e["kappa_WmK"].get("kappa_RTA")
        for j, t in enumerate(T):
            rows.append([lab, t, k["inplane"][j], kr["inplane"][j] if kr else None, k["zz"][j], kr["zz"][j] if kr else None])
            if t in (100, 300, 900):
                g = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
                lines.append(f"| {lab} | {t} | {g(rows[-1][2])} | {g(rows[-1][3])} | {g(rows[-1][4], 2)} | "
                             f"{g(rows[-1][5], 2)} | {e['status']} |")
    ref = ["| reference | T (K) | in-plane | κ_zz |", "|---|---|---|---|"]
    for t in (100, 300, 900):
        ref.append(f"| Eriksson 2023 NEP Green–Kubo (Fig. 2c, ±20 %) | {t} | {REFERENCE['Eriksson_NEP_GK_inplane'].get(t, '-')} | "
                   f"{REFERENCE['Eriksson_NEP_GK_through'].get(t, '-')} |")
    ref.append(f"| experiment (Kim 2021, via Eriksson) | 300 | ~70–100 | ~4–5 |")
    txt = (f"# Bulk 2H-MoS2 κ (W/mK), {td.name}\n\nMLIP FC2 + FC3, 3-phonon (+ isotope unless _noiso).\n\n" + "\n".join(lines)
           + "\n\n" + "\n".join(ref) + "\n")
    (out / "report.md").write_text(txt)
    with open(out / "kappa_T.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "T_K", "kappa_inplane", "kappa_inplane_RTA", "kappa_zz", "kappa_zz_RTA"])
        w.writerows(rows)
    plot(out, rows)
    print(txt)


def plot(out: Path, rows: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    for lab in dict.fromkeys(r[0] for r in rows):
        rr = [r for r in rows if r[0] == lab]
        T = [r[1] for r in rr]
        axs[0].plot(T, [r[2] for r in rr], "o-", ms=3, label=lab)
        axs[1].plot(T, [r[4] for r in rr], "o-", ms=3, label=lab)
    for i, (key, kx) in enumerate((("Eriksson_NEP_GK_inplane", "expt_Kim2021_inplane"), ("Eriksson_NEP_GK_through", "expt_Kim2021_through"))):
        d = REFERENCE[key]
        axs[i].errorbar(list(d), list(d.values()), yerr=[0.2 * v for v in d.values()], fmt="ks", ms=5, label="Eriksson GK (±20 %)")
        axs[i].plot(list(REFERENCE[kx]), list(REFERENCE[kx].values()), "r*", ms=9, label="expt")
    for ax, t in zip(axs, ("in-plane κ", "through-plane κ_zz")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("T (K)")
        ax.set_ylabel(f"{t} (W/mK)")
    axs[0].legend(fontsize=6)
    fig.suptitle("bulk 2H-MoS2", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "kappa_T.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "relax", "disps", "forces", "kappa", "report"])
    ap.add_argument("tag_dir", nargs="?")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", nargs="+", default=None, help="kappa: subset of run labels")
    args = ap.parse_args()
    if args.cmd == "build":
        return cmd_build(args)
    td = tag_dir(args.tag_dir)
    params = read_json(td / "params.json")
    if args.cmd == "relax":
        cmd_relax(td, params)
    elif args.cmd == "disps":
        cmd_disps(td, params)
    elif args.cmd == "forces":
        from model_forces import cmd_forces

        cmd_forces(td, params, 500)
    elif args.cmd == "kappa":
        cmd_kappa(td, params, args.only)
    else:
        cmd_report(td)


if __name__ == "__main__":
    main()
