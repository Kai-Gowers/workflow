#!/usr/bin/env python3
"""Stage 4 (workflow conda env with phono3py): FC3 + FC2 -> lattice thermal conductivity.

  python3 thermal_conductivity/run_kappa.py runs/<run_id>/<tag>

Steps
  1. Load fc3/phono3py_disp.yaml, check the force handoff: disp_ids (npz == extxyz == phono3py order), positions of every
     evaluated supercell vs phono3py's (1e-6 A), position digests (npz == extxyz read-back). Shapes alone are not trusted.
  2. FC3: produce_fc3 without and with symmetrization (compact); translational / permutation residuals of both.
  3. FC2 (raw): model analytic Hessian on the perfect phonon supercell, or the DFT FORCE_CONSTANTS (diagnostic).
     FC2 (projected): phonopy/project_invariant_force_constants.project() (imported, unchanged). The Huang (zero-stress)
     conditions are dropped when the residual in-plane model stress exceeds params.stress_threshold_gpa.
     Raw and projected are both kept and compared (Gamma modes, near-Gamma ZA on G-M / G-K, mesh minimum, band RMSE).
  4. Imaginary-mode gate per FC2 variant: any frequency < -1e-3 THz (near-Gamma scans + the kappa mesh) -> status
     'invalid'; kappa is then skipped unless params.allow_imaginary (still flagged invalid).
  5. phono3py transport: params.transport auto (default) = direct LBTE if fc3/estimate.json's collision matrix (all T)
     fits params.lbte_max_gb, else RTA; LBTE runs also store the RTA kappa. Optional Wigner/SMM19 (params.wigner),
     isotope scattering, params.temperatures.

Outputs (tracked) results/<run_id>/<tag>/: kappa.json, kappa_T.csv, kappa_cumulative_<T>K.csv, fc2_check.json, kappa_T.png.
Large files (fc3.hdf5, kappa-*.hdf5) stay in runs/.

Units: phono3py's kappa is normalised by the vacuum-padded cell volume. Reported:
  kappa_cell   W/(m K)  as phono3py gives it (depends on the vacuum; do not compare across cells)
  kappa_sheet  nW/K     = kappa_cell * h, h = V / A   (PRIMARY: convention-free sheet thermal conductance)
  kappa_2D     W/(m K)  = kappa_sheet / t, t = fixed per-material thickness from the untwisted 3R bilayer (meta.json)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tc_common import (  # noqa: E402
    WORKFLOW_ROOT, git_info, positions_digest, read_json, results_dir, tag_dir, write_json,
)

sys.path.insert(0, str(WORKFLOW_ROOT / "phonopy"))
warnings.filterwarnings("ignore")
IMAG_TOL_THZ = 1e-3


def load_ph3(td: Path):
    import phono3py

    ph3 = phono3py.load(str(td / "fc3" / "phono3py_disp.yaml"), primitive_matrix="P", produce_fc=False, log_level=0)
    assert np.allclose(ph3.primitive_matrix, np.eye(3)), ph3.primitive_matrix
    return ph3


def set_checked_forces(ph3, td: Path) -> dict:
    from ase.io import read

    fdir = td / "fc3"
    z = np.load(fdir / "forces_fc3.npz")
    frames = read(fdir / "supercells.extxyz", index=":")
    ids_x = np.array([int(a.info["disp_id"]) for a in frames])
    assert np.array_equal(z["ids"], ids_x), "disp_id order differs between forces_fc3.npz and supercells.extxyz"
    dig_x = np.array([positions_digest(a.get_positions()) for a in frames])
    assert np.array_equal(z["digests"], dig_x), "position digests differ (forces were computed on other supercells)"
    scs = ph3.supercells_with_displacements
    n_total, Ns = len(scs), len(ph3.supercell)
    included = {i + 1 for i, sc in enumerate(scs) if sc is not None}
    assert set(ids_x.tolist()) == included, "evaluated disp_ids != phono3py's included set"
    max_dpos = 0.0
    forces = np.zeros((n_total, Ns, 3))
    for i, a, f in zip(ids_x, frames, z["forces"]):
        ref = scs[i - 1]
        d = a.get_scaled_positions(wrap=False) - ref.scaled_positions
        d -= np.round(d)
        max_dpos = max(max_dpos, float(np.abs(d @ ref.cell).max()))
        forces[i - 1] = f
    assert max_dpos < 1e-6, f"supercell positions differ from phono3py's by {max_dpos} A"
    ph3.forces = forces
    return {"n_total": n_total, "n_evaluated": len(ids_x), "max_position_mismatch_A": max_dpos}


def fc3_residuals(fc3: np.ndarray) -> dict:
    """Compact fc3 (Np, Ns, Ns, 3, 3, 3): translational sum over the last atom, j<->k permutation."""
    return {"translational_max": float(np.abs(fc3.sum(axis=2)).max()),
            "permutation_jk_max": float(np.abs(fc3 - fc3.transpose(0, 2, 1, 3, 5, 4)).max()),
            "rms": float(np.sqrt(np.mean(fc3 ** 2)))}


def fc2_raw(ph3, td: Path, params: dict) -> tuple[np.ndarray, dict]:
    from ase.io import read
    from phonopy.file_IO import parse_FORCE_CONSTANTS
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc

    sc2 = read(td / "fc3" / "phonon_supercell.extxyz")
    ref = ph3.phonon_supercell
    d = sc2.get_scaled_positions(wrap=False) - ref.scaled_positions
    d -= np.round(d)
    assert np.abs(d @ ref.cell).max() < 1e-6, "phonon supercell differs from phono3py's"
    if params["fc2"] == "model":
        meta2 = read_json(td / "fc3" / "fc2_model_raw.json")
        assert meta2["digest"] == positions_digest(sc2.get_positions()), "Hessian was computed on another supercell"
        fc = np.load(td / "fc3" / "fc2_model_raw.npy")
        src = "model analytic Hessian"
    else:
        ddir = WORKFLOW_ROOT / params["dft_fc2_dir"]
        f = ddir / "plain_phonopy" / "FORCE_CONSTANTS"
        f = f if f.exists() else ddir / "FORCE_CONSTANTS"
        fc = parse_FORCE_CONSTANTS(str(f))
        if fc.shape[0] != fc.shape[1]:
            fc = compact_fc_to_full_fc(ph3.phonon_primitive, fc)
        src = str(f.relative_to(WORKFLOW_ROOT))
        # DFT FCs belong to the DFT geometry; with a model relaxation the cell differs slightly (diagnostic only)
    n = len(sc2)
    assert fc.shape == (n, n, 3, 3), fc.shape
    return fc, {"source": src}


def fc2_variants(ph3, fc_raw: np.ndarray, params: dict, relax: dict) -> tuple[dict, dict]:
    from phonopy import Phonopy
    from project_invariant_force_constants import evaluate, project

    ph = Phonopy(ph3.unitcell, supercell_matrix=ph3.phonon_supercell_matrix, primitive_matrix="P", log_level=0)
    sigma = abs(relax.get("stress_inplane_GPa", 0.0))
    huang = sigma <= params["stress_threshold_gpa"]
    t0 = time.time()
    # 'raw' = phonopy's translational + permutation symmetrization of the input FC2, as for every DFT FC2 and in
    # eval_twisted_phonons. Needed first: project() pins the rigid-layer Gamma block sums, so an ASR violation in its
    # input (float32 model Hessian: Gamma acoustics at +-0.002 THz) would survive the projection.
    asr_in = float(np.abs(fc_raw.sum(axis=1)).max())
    ph.force_constants = fc_raw.copy()
    ph.symmetrize_force_constants()
    fc_sym = np.array(ph.force_constants)
    fc_in, fc_proj, info = project(ph, fc_sym, use_huang=huang)
    mesh = params["mesh"][0]
    ev = {"raw": evaluate(ph, fc_in, info, mesh), "projected": evaluate(ph, fc_proj, info, mesh)}
    check = {
        "huang_applied": huang, "stress_inplane_GPa": relax.get("stress_inplane_GPa"),
        "stress_threshold_GPa": params["stress_threshold_gpa"], "seconds": time.time() - t0,
        "asr_residual_input_eVA2": asr_in, "asr_residual_raw_eVA2": float(np.abs(fc_in.sum(axis=1)).max()),
        "raw_definition": "input FC2 after phonopy symmetrize_force_constants (translational + permutation)",
        **{k: v for k, v in info.items() if k not in ("layer_p", "layer_s", "p2s")}, **ev,
    }
    for name, r in ev.items():
        r["min_freq_THz"] = float(min(r["GM"]["min"], r["GK"]["min"], r["mesh_min"]))
        r["imaginary"] = r["min_freq_THz"] < -IMAG_TOL_THZ
    return {"raw": fc_in, "projected": fc_proj}, check


def kappa_arrays(tc) -> dict:
    out = {}
    for name in ("kappa", "kappa_RTA", "kappa_intra", "kappa_inter", "kappa_intra_exact", "kappa_intra_RTA"):
        try:
            v = getattr(tc, name)
        except AttributeError:
            continue
        if v is not None:
            out[name] = np.asarray(v)[0]  # first (only) sigma: tetrahedron method -> (nT, 6)
    return out


def cumulative(tc, iT: int) -> tuple[np.ndarray, np.ndarray, float]:
    """In-plane mode kappa summed over ir points, cumulative vs frequency at temperature index iT."""
    mk = np.asarray(tc.mode_kappa)[0, iT]  # (n_ir, nb, 6)
    f = np.asarray(tc.frequencies)  # (n_ir, nb)
    k = 0.5 * (mk[..., 0] + mk[..., 1])
    o = np.argsort(f.ravel())
    return f.ravel()[o], np.cumsum(k.ravel()[o]), float(k.sum())


def resolve_transport(params: dict, td: Path) -> tuple[bool, str]:
    """-> (is_LBTE, reason). Old params.json files carry a boolean 'lbte' instead of 'transport'."""
    mode = params.get("transport") or ("lbte" if params.get("lbte") else "rta")
    if mode != "auto":
        return mode == "lbte", f"requested {mode}"
    est = read_json(td / "fc3" / "estimate.json")
    gb, budget = est["lbte_collision_GB_all_T"], params.get("lbte_max_gb", 24.0)
    if gb <= budget:
        return True, f"auto: collision matrix {gb:.2f} GB <= {budget} GB"
    return False, f"auto: collision matrix {gb:.2f} GB > {budget} GB -> RTA fallback"


def ir_grid_points_bzg(ph3) -> np.ndarray:
    """Irreducible grid points in BZ-grid indexing, exactly as phono3py's RTA loop chooses them (is_kappa_star)."""
    from phonopy.phonon.grid import get_ir_grid_points

    bz = ph3.phph_interaction.bz_grid
    ir_grg, _, _ = get_ir_grid_points(bz)
    return np.array(bz.grg2bzg[ir_grg], dtype="int64")


def parts_dir(td: Path, variant: str) -> Path:
    return td / "kappa" / f"gamma_parts_{variant}"


def run_part(ph3, fc, variant: str, params: dict, td: Path, part: tuple[int, int]) -> dict:
    """RTA gamma (incl. isotope) at the strided slice part[0]::part[1] (1-based) of the ir grid points, written as
    per-grid-point kappa-m*-g<gp>.<variant>.hdf5 files; --assemble reads them back. Bounds the wall time per job
    and keeps finished grid points if a job dies."""
    i, n = part
    ph3.fc2 = fc
    ph3.mesh_numbers = params["mesh"]
    t0 = time.time()
    ph3.init_phph_interaction()
    ir = ir_grid_points_bzg(ph3)
    gps = ir[i - 1::n]
    pdir = parts_dir(td, variant)
    pdir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(pdir)
    try:
        ph3.run_thermal_conductivity(
            is_LBTE=False, temperatures=params["temperatures"], is_isotope=params["isotope"],
            boundary_mfp=params["boundary_mfp_um"], grid_points=gps, write_gamma=True, write_kappa=False,
            output_filename=variant, log_level=0,
        )
    finally:
        os.chdir(cwd)
    info = {"part": i, "n_parts": n, "grid_points": gps.tolist(), "n_ir_total": int(len(ir)),
            "mesh": list(params["mesh"]), "seconds": time.time() - t0, "host": os.uname().nodename}
    write_json(pdir / f"part_{i:03d}_of_{n:03d}.json", info)
    return info


def check_parts(ph3, td: Path, variant: str, params: dict) -> dict:
    """Every ir grid point covered by exactly one finished part (same mesh) and its gamma file present."""
    import glob

    ir = ir_grid_points_bzg(ph3)
    pdir = parts_dir(td, variant)
    markers = sorted(glob.glob(str(pdir / "part_*_of_*.json")))
    if not markers:
        raise SystemExit(f"no finished parts in {pdir}")
    infos = [read_json(Path(m)) for m in markers]
    ns = {d["n_parts"] for d in infos}
    if len(ns) != 1:
        raise SystemExit(f"{pdir}: parts from different splits {sorted(ns)}")
    n = ns.pop()
    done = sorted(d["part"] for d in infos)
    if done != list(range(1, n + 1)):
        raise SystemExit(f"{pdir}: missing parts {sorted(set(range(1, n + 1)) - set(done))} of {n}")
    covered = np.sort(np.concatenate([d["grid_points"] for d in infos]))
    assert all(list(d["mesh"]) == list(params["mesh"]) for d in infos), "parts computed on another mesh"
    assert np.array_equal(covered, np.sort(ir)), "parts do not cover the ir grid points exactly once"
    m = "".join(str(x) for x in params["mesh"])
    missing = [g for g in ir if not (pdir / f"kappa-m{m}-g{g}.{variant}.hdf5").exists()]
    assert not missing, f"gamma files missing for grid points {missing[:10]}"
    return {"n_parts": n, "n_ir": int(len(ir)), "part_seconds_sum": float(sum(d["seconds"] for d in infos)),
            "part_seconds_max": float(max(d["seconds"] for d in infos))}


def run_one(ph3, fc, variant: str, params: dict, kdir: Path, is_lbte: bool, assemble_td: Path | None = None) -> dict:
    """assemble_td: check the --part slices of that tag dir and assemble kappa from their gamma files (RTA only)
    instead of computing gamma."""
    ph3.fc2 = fc
    ph3.mesh_numbers = params["mesh"]
    t0 = time.time()
    ph3.init_phph_interaction()
    read_dir, parts = None, None
    if assemble_td is not None:
        parts = check_parts(ph3, assemble_td, variant, params)
        read_dir = parts_dir(assemble_td, variant)
        print(f"   {variant}: assembling {parts['n_ir']} ir grid points from {parts['n_parts']} parts", flush=True)
    cwd = os.getcwd()
    kdir.mkdir(parents=True, exist_ok=True)
    os.chdir(read_dir or kdir)
    try:
        ph3.run_thermal_conductivity(
            is_LBTE=is_lbte, temperatures=params["temperatures"], is_isotope=params["isotope"],
            boundary_mfp=params["boundary_mfp_um"], transport_type="SMM19" if params["wigner"] else None,
            write_kappa=True, output_filename=variant, log_level=0,
            read_gamma=read_dir is not None, input_filename=variant if read_dir is not None else None,
        )
        if read_dir is not None:  # move the assembled full-mesh file next to the unsplit runs' output
            m = "".join(str(x) for x in params["mesh"])
            f = Path(f"kappa-m{m}.{variant}.hdf5")
            if f.exists():
                os.replace(f, kdir / f.name)
    finally:
        os.chdir(cwd)
    tc = ph3.thermal_conductivity
    return {"tc": tc, "arrays": kappa_arrays(tc), "seconds": time.time() - t0, "parts": parts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag_dirs", nargs="+")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--part", metavar="I/N", help="RTA only: compute gamma at the I-th (1-based) strided slice of N of "
                   "the ir grid points into kappa/gamma_parts_<variant>/ and stop (no results written)")
    g.add_argument("--assemble", action="store_true", help="RTA only: check all --part slices are present and "
                   "compute kappa from their gamma files; writes the usual results")
    args = ap.parse_args()
    part = None
    if args.part:
        i, n = (int(x) for x in args.part.split("/"))
        if not 1 <= i <= n:
            ap.error(f"--part {args.part}: need 1 <= I <= N")
        part = (i, n)
    import phono3py
    import phonopy

    for t in args.tag_dirs:
        td = tag_dir(t)
        params = read_json(td / "params.json")
        meta = read_json(td.parent / "input" / "meta.json")
        relax = read_json(td / "relaxed" / "relax.json")
        out = results_dir(td)
        out.mkdir(parents=True, exist_ok=True)
        print(f"== kappa {td.parent.name}/{td.name}", flush=True)

        ph3 = load_ph3(td)
        handoff = set_checked_forces(ph3, td)
        ph3.produce_fc3(symmetrize_fc3r=False, is_compact_fc=True, fc_calculator="traditional")
        res_raw = fc3_residuals(np.asarray(ph3.fc3))
        ph3.produce_fc3(symmetrize_fc3r=True, is_compact_fc=True, fc_calculator="traditional")
        res_sym = fc3_residuals(np.asarray(ph3.fc3))
        print(f"   FC3: transl {res_raw['translational_max']:.2e} -> {res_sym['translational_max']:.2e}, "
              f"perm {res_raw['permutation_jk_max']:.2e} -> {res_sym['permutation_jk_max']:.2e} (rms {res_sym['rms']:.3f})")

        fc_raw, fc2_src = fc2_raw(ph3, td, params)
        fcs, check = fc2_variants(ph3, fc_raw, params, relax)
        check["fc2_source"] = fc2_src
        if part is None:  # parts run concurrently: leave results/ to the unsplit run or --assemble
            write_json(out / "fc2_check.json", check)
        for v in ("raw", "projected"):
            r = check[v]
            print(f"   FC2 {v:9s}: Γ6 {np.round(r['gamma6'], 3)}  min {r['min_freq_THz']:+.4f} THz "
                  f"(G-M {r['GM']['min']:+.4f}, G-K {r['GK']['min']:+.4f}, mesh {r['mesh_min']:+.4f})")

        cell = np.asarray(ph3.unitcell.cell)
        area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
        h = float(abs(np.linalg.det(cell)) / area)
        t_eff = float(meta["thickness_A"])
        T = np.asarray(params["temperatures"], float)
        iT = int(np.argmin(np.abs(T - 300.0)))

        is_lbte, transport_reason = resolve_transport(params, td)
        print(f"   transport: {'LBTE' if is_lbte else 'RTA'} ({transport_reason})")
        if (part or args.assemble) and is_lbte:
            raise SystemExit("--part/--assemble support RTA only (LBTE needs the full collision matrix in one run)")
        results, rows = {}, []
        for variant in params["fc2_variants"]:
            r = check[variant]
            status = "diagnostic" if (not params["relax"] or params["fc2"] == "dft") else "ran"
            entry = {"fc2_variant": variant, "min_freq_THz": r["min_freq_THz"]}
            if r["imaginary"]:
                status = "invalid"
                entry["invalid_reason"] = f"imaginary frequency {r['min_freq_THz']:+.4f} THz < -{IMAG_TOL_THZ} THz"
                if not params["allow_imaginary"]:
                    entry["status"] = status
                    results[variant] = entry
                    print(f"   {variant}: INVALID ({entry['invalid_reason']}), kappa skipped")
                    continue
            if part is not None:
                info = run_part(ph3, fcs[variant], variant, params, td, part)
                print(f"   {variant}: part {part[0]}/{part[1]}: gamma at {len(info['grid_points'])} of "
                      f"{info['n_ir_total']} ir grid points ({info['seconds']:.0f} s)", flush=True)
                continue
            k = run_one(ph3, fcs[variant], variant, params, td / "kappa", is_lbte,
                        assemble_td=td if args.assemble else None)
            if k["parts"] is not None:
                entry["assembled_from_parts"] = k["parts"]
            arrs = k["arrays"]
            kap = arrs["kappa"]
            inpl = 0.5 * (kap[:, 0] + kap[:, 1])
            entry.update({
                "status": status, "seconds": k["seconds"],
                "kappa_cell_WmK": {name: a.tolist() for name, a in arrs.items()},
                "kappa_cell_inplane_WmK": inpl.tolist(),
                "kappa_sheet_nWK": (inpl * h * 0.1).tolist(),
                "kappa_2D_WmK": (inpl * h / t_eff).tolist(),
                "anisotropy_xx_minus_yy_rel": float(abs(kap[iT, 0] - kap[iT, 1]) / max(abs(inpl[iT]), 1e-30)),
            })
            for name in ("kappa_RTA", "kappa_intra", "kappa_inter"):
                if name in arrs:
                    a = arrs[name]
                    entry[f"{name}_sheet_nWK"] = (0.5 * (a[:, 0] + a[:, 1]) * h * 0.1).tolist()
            try:  # the Wigner (SMM19) solver exposes mode_kappa_matrix instead of mode_kappa: no cumulative then
                fq, cum, ktot = cumulative(k["tc"], iT)
            except AttributeError:
                fq = None
            if fq is not None:
                n_q = int(np.prod(params["mesh"]))  # phono3py: kappa = sum(mode_kappa) / N_q
                entry["mode_kappa_sum_over_kappa"] = float(ktot / n_q / inpl[iT]) if inpl[iT] else None
                with open(out / f"kappa_cumulative_{int(T[iT])}K_{variant}.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["freq_THz", "cumulative_fraction"])
                    step = max(1, len(fq) // 400)
                    for x, y in zip(fq[::step], cum[::step] / cum[-1]):
                        w.writerow([f"{x:.4f}", f"{y:.5f}"])
            results[variant] = entry
            for j, Tj in enumerate(T):
                rows.append([variant, Tj, kap[j, 0], kap[j, 1], inpl[j], inpl[j] * h * 0.1, inpl[j] * h / t_eff])
            print(f"   {variant}: kappa_sheet({T[iT]:.0f} K) = {inpl[iT]*h*0.1:.3f} nW/K, kappa_2D(t={t_eff:.2f} A) = "
                  f"{inpl[iT]*h/t_eff:.2f} W/mK [{status}] ({k['seconds']:.0f} s)")

        if part is not None:
            continue
        with open(out / "kappa_T.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["fc2_variant", "T_K", "kappa_cell_xx", "kappa_cell_yy", "kappa_cell_inplane", "kappa_sheet_nWK", "kappa_2D_WmK"])
            for r in rows:
                w.writerow([r[0], f"{r[1]:.1f}"] + [f"{x:.6g}" for x in r[2:7]])

        summary = {
            "label": f"MLIP FC3 / {params['fc2']} FC2 / {'LBTE' if is_lbte else 'RTA'}"
                     + (" + Wigner coherences" if params["wigner"] else "") + " / 3-phonon + isotope",
            "transport": "LBTE" if is_lbte else "RTA", "transport_reason": transport_reason,
            "run_id": td.parent.name, "tag": td.name, "meta": meta, "params": params, "relax": relax,
            "h_A": h, "area_A2": area, "thickness_A": t_eff, "temperatures_K": T.tolist(),
            "fc3_residuals": {"unsymmetrized": res_raw, "symmetrized": res_sym}, "force_handoff": handoff,
            "estimate": read_json(td / "fc3" / "estimate.json") if (td / "fc3" / "estimate.json").exists() else None,
            "results": results,
            "versions": {"phono3py": phono3py.__version__, "phonopy": phonopy.__version__, "numpy": np.__version__},
            "workflow_git": git_info(WORKFLOW_ROOT),
            "limitations": "3-phonon scattering only, 0 K force constants (no 4-phonon, no temperature renormalisation, "
                           "no thermal expansion); fixed in-plane cell; MLIP FC3 not validated against DFT. "
                           "Status levels: ran < converged < validated (see README).",
        }
        write_json(out / "kappa.json", summary)
        plot(out, T, results)


def plot(out: Path, T: np.ndarray, results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for v, e in results.items():
        if "kappa_sheet_nWK" in e:
            ax.plot(T, e["kappa_sheet_nWK"], "o-", label=f"{v} FC2 [{e['status']}]")
    ax.set_xlabel("T (K)")
    ax.set_ylabel("sheet conductance κ·h (nW/K)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.set_title(out.parent.name, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "kappa_T.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
