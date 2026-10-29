#!/usr/bin/env python3
"""Sanity-check and summarise the bare-PBE registry x gap scan (scripts/registry_gap_scan.py).

Per bilayer, reads every finished config of bilayer_examples_registry_scan/<name>/ (vasprun.xml -> E, F, sigma;
OSZICAR -> SCF iterations) and reports

  * convergence: every config reached SCF convergence below NELM
  * the dz=0 stacking-fault energy grid E(u,v) - E(0,0) and its C3 symmetry residual (E(u,v) == E(-v, u-v))
  * the rigid-shift sliding curvature K_shear at (0,0) from a two-shell Fourier fit of the GSFE to the dz=0
    energies AND the summed top-layer in-plane forces (-dE/dr); also the curvature at the energy minimum
  * the breathing curve E(dz) at (0,0) (bare PBE has no minimum; with the D3 term from --model-csv it must sit near dz=0)
  * optional join with nequix/scripts/model_registry_landscape.py results.csv (same tags): per-config bare
    energy / top-layer force / stress errors of the fine-tuned model, K_shear(DFT fit) vs ft_Kshear_eq, and
    K_shear(DFT bare fit + D3) vs the reference Gamma shear frequency (mu (2 pi nu)^2) from --gamma-csv.

Writes <out>/dft_configs.csv (one row per config) and <out>/dft_summary.csv (one row per bilayer); prints the report.
Read-only on the run dirs. One-off analysis; the label builder is a separate step.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry_gap_scan import OUT_ROOT, PILOT, RESULTS, read_poscar, split_layers, tag, tmd_bilayers  # noqa: E402

EV_A3_TO_GPA = 160.21766208
AMU_THZ2_TO_EV_A2 = 1.66053907e-27 * (2 * np.pi * 1e12) ** 2 * 1e-20 / 1.602176634e-19  # K = mu (2 pi nu)^2


def scf_iterations(oszicar: Path):
    n = 0
    for line in oszicar.read_text().splitlines():
        m = re.match(r"\s*(DAV|RMM):\s+(\d+)", line)
        if m:
            n = int(m.group(2))
    return n


def nelm(incar: Path):
    m = re.search(r"NELM\s*=\s*(\d+)", incar.read_text())
    return int(m.group(1)) if m else 60


def load_scan(name):
    out = OUT_ROOT / name
    meta = json.loads((out / "scan.json").read_text())
    _, cell, species, counts, pos = read_poscar(RESULTS / name / "POSCAR")
    top, gap = split_layers(pos)
    rows = []
    for c in meta["configs"]:
        d = out / c
        vr = d / "vasprun.xml"
        if not vr.exists() or "</modeling>" not in vr.read_text()[-2000:]:
            continue
        a = read(vr, index=-1)
        f = a.get_forces()
        s = a.get_stress() * EV_A3_TO_GPA
        m = re.match(r"u([\d.]+)_v([\d.]+)_dz([+-][\d.]+)", c)
        u, v, dz = map(float, m.groups())
        ft = f[top].sum(axis=0)
        rows.append(dict(material=name, tag=c, u=u, v=v, dz_A=dz, gap_A=gap + dz,
                         E_eV=float(a.get_potential_energy()), Fmax_eV_A=float(np.abs(f).max()),
                         Ftop_x=float(ft[0]), Ftop_y=float(ft[1]), Ftop_z=float(ft[2]),
                         sxx_GPa=float(s[0]), syy_GPa=float(s[1]), szz_GPa=float(s[2]), sxy_GPa=float(s[5]),
                         scf_iter=scf_iterations(d / "OSZICAR"), nelm=nelm(d / "INCAR")))
    e0 = next((r["E_eV"] for r in rows if r["tag"] == tag(0.0, 0.0, 0.0)), None)
    for r in rows:
        r["Erel_meV"] = (r["E_eV"] - e0) * 1e3 if e0 is not None else float("nan")
    masses = a.get_masses()
    mu = masses[top].sum() * masses[~top].sum() / masses.sum()
    return meta, cell, top, gap, mu, rows


def gsfe_fit(cell, grid0, n_shells=2):
    """E(r) = c + sum_G [a_G cos(G.r) + b_G sin(G.r)] over the n_shells shortest reciprocal-lattice stars (half of
    each +-G pair), fit jointly to energies (meV) and top-layer in-plane forces (-dE/dr, meV/A).
    Returns the fit, the 2x2 curvature (eV/A^2) at r=0 and at the fitted minimum, and the energy residuals."""
    a1, a2 = cell[0][:2], cell[1][:2]
    A = np.array([a1, a2])
    B = 2 * np.pi * np.linalg.inv(A).T  # rows b1, b2 with a_i.b_j = 2 pi delta_ij
    gs = {}
    for h in range(-4, 5):
        for k in range(-4, 5):
            if (h, k) == (0, 0):
                continue
            g = h * B[0] + k * B[1]
            gs[(h, k)] = g
    lengths = sorted({round(np.linalg.norm(g), 6) for g in gs.values()})
    keep = []
    for L in lengths[:n_shells]:
        star = [hk for hk, g in gs.items() if abs(np.linalg.norm(g) - L) < 1e-5]
        half = []
        for hk in star:
            if (-hk[0], -hk[1]) not in half:
                half.append(hk)
        keep += half
    G = np.array([gs[hk] for hk in keep])  # (m, 2)
    r = np.array([r_["u"] * a1 + r_["v"] * a2 for r_ in grid0])  # (n, 2)
    E = np.array([r_["Erel_meV"] for r_ in grid0])
    F = np.array([[r_["Ftop_x"], r_["Ftop_y"]] for r_ in grid0]) * 1e3  # meV/A
    ph = r @ G.T  # (n, m)
    # energy rows
    Xe = np.hstack([np.ones((len(r), 1)), np.cos(ph), np.sin(ph)])
    # force rows: F = -dE/dr = sum_G [a_G G sin(G.r) - b_G G cos(G.r)]
    Xf_x = np.hstack([np.zeros((len(r), 1)), G[:, 0] * np.sin(ph), -G[:, 0] * np.cos(ph)])
    Xf_y = np.hstack([np.zeros((len(r), 1)), G[:, 1] * np.sin(ph), -G[:, 1] * np.cos(ph)])
    X = np.vstack([Xe, Xf_x, Xf_y])
    y = np.concatenate([E, F[:, 0], F[:, 1]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    m = len(keep)
    c0, acos, bsin = coef[0], coef[1:1 + m], coef[1 + m:]

    def energy(p):
        p = np.atleast_2d(p)
        ph_ = p @ G.T
        return c0 + np.cos(ph_) @ acos + np.sin(ph_) @ bsin

    def hessian(p):
        ph_ = G @ p
        # The basis already holds one real cos/sin pair per +-G star member, so no factor 2 here.
        # (Until 2026-10-29 this returned 2x the curvature of energy(); every K_shear fit in the 2026-10-28 outputs
        # and README was inflated by exactly 2. Verified against a finite difference of energy().)
        w = -(acos * np.cos(ph_) + bsin * np.sin(ph_))
        return np.einsum("m,mi,mj->ij", w, G, G) * 1e-3

    e_res = Xe @ coef - E
    f_res = np.stack([Xf_x @ coef - F[:, 0], Xf_y @ coef - F[:, 1]], axis=1)
    # minimum of the fit: start from the grid minimum, Newton steps
    p = r[int(E.argmin())].copy()
    for _ in range(50):
        ph_ = G @ p
        grad = (-(acos * np.sin(ph_)) + bsin * np.cos(ph_)) @ G * 1e-3
        h = hessian(p)
        if np.linalg.eigvalsh(h).min() <= 0:
            break
        p = p - np.linalg.solve(h, grad)
    return dict(K0=hessian(np.zeros(2)), Kmin=hessian(p), rmin=p, Emin=float(energy(p)[0]),
                e_rms=float(np.sqrt(np.mean(e_res ** 2))), f_rms=float(np.sqrt(np.mean(f_res ** 2))),
                n_terms=1 + 2 * m, energy=energy)


def c3_residual(cell, grid0):
    """max |E(r) - E(R120 r)| on the dz=0 grid (C3 about a common vertical axis); works for 60 or 120 deg cells."""
    A = np.array([cell[0][:2], cell[1][:2]])
    R = np.array([[-0.5, -np.sqrt(3) / 2], [np.sqrt(3) / 2, -0.5]])
    e = {(round(r["u"], 3), round(r["v"], 3)): r["Erel_meV"] for r in grid0}
    res = []
    for (u, v), val in e.items():
        rc = R @ (u * A[0] + v * A[1])
        fu, fv = np.linalg.solve(A.T, rc) % 1.0
        key = (round(fu, 3) % 1.0, round(fv, 3) % 1.0)
        key = (0.0 if abs(key[0] - 1) < 1e-6 else key[0], 0.0 if abs(key[1] - 1) < 1e-6 else key[1])
        if key in e:
            res.append(abs(e[key] - val))
    return max(res) if res else float("nan")


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--materials", nargs="+")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--model-csv", help="nequix model_registry_landscape results.csv (ft_/d3_/base_/ftd3_ columns)")
    ap.add_argument("--gamma-csv", help="nequix eval_gamma_interlayer_modes results.csv (dft_shear1/2, dft_breathing)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = PILOT if args.pilot else tmd_bilayers() if args.all else args.materials
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = {}
    if args.model_csv:
        for r in read_csv(args.model_csv):
            model[(r["material"], r["tag"])] = r
    gamma = {r["material"]: r for r in read_csv(args.gamma_csv)} if args.gamma_csv else {}

    all_rows, summary = [], []
    for name in names:
        if not (OUT_ROOT / name / "scan.json").exists():
            print(f"{name}: not built"); continue
        meta, cell, top, gap, mu, rows = load_scan(name)
        if len(rows) != len(meta["configs"]):
            print(f"{name}: {len(rows)}/{len(meta['configs'])} finished, skipping"); continue
        grid0 = [r for r in rows if r["dz_A"] == 0.0]
        bre = sorted([r for r in rows if r["u"] == 0.0 and r["v"] == 0.0], key=lambda r: r["dz_A"])
        at_eq = next(r for r in rows if r["tag"] == tag(0.0, 0.0, 0.0))
        unconv = [r["tag"] for r in rows if r["scf_iter"] >= r["nelm"]]
        fit = gsfe_fit(cell, grid0)
        s = dict(material=name, gap_dft_A=gap, mu_amu=mu, n_configs=len(rows), n_unconverged=len(unconv),
                 max_scf_iter=max(r["scf_iter"] for r in rows),
                 Ftop_inplane_eq_eV_A=float(np.hypot(at_eq["Ftop_x"], at_eq["Ftop_y"])),
                 Ftop_z_eq_eV_A=at_eq["Ftop_z"], sxx_eq_GPa=at_eq["sxx_GPa"], szz_eq_GPa=at_eq["szz_GPa"],
                 corrugation_meV=float(max(r["Erel_meV"] for r in grid0) - min(r["Erel_meV"] for r in grid0)),
                 Emax_registry=max(grid0, key=lambda r: r["Erel_meV"])["tag"],
                 Emin_registry=min(grid0, key=lambda r: r["Erel_meV"])["tag"],
                 c3_residual_meV=c3_residual(cell, grid0),
                 Kshear_fit0=float(0.5 * np.trace(fit["K0"])), Kshear_fit0_min_eig=float(np.linalg.eigvalsh(fit["K0"]).min()),
                 Kshear_fitmin=float(0.5 * np.trace(fit["Kmin"])), rmin_A=float(np.linalg.norm(fit["rmin"])),
                 Emin_fit_meV=fit["Emin"], gsfe_fit_e_rms_meV=fit["e_rms"], gsfe_fit_f_rms_meV_A=fit["f_rms"])
        # breathing (bare)
        dzs = np.array([r["dz_A"] for r in bre]); eb = np.array([r["Erel_meV"] for r in bre])
        s["breathing_bare_monotonic"] = bool(np.all(np.diff(eb) < 0))
        s["breathing_bare_E(+1.0)_meV"] = float(eb[dzs == 1.0][0]) if (dzs == 1.0).any() else float("nan")
        # central-difference curvature of the bare curve at dz=0 from +-0.15
        if {-0.15, 0.0, 0.15} <= set(np.round(dzs, 3)):
            e = {round(d, 3): v for d, v in zip(dzs, eb)}
            s["Kzz_bare_fd_eV_A2"] = float((e[0.15] - 2 * e[0.0] + e[-0.15]) / 0.15 ** 2 * 1e-3)
        if model:
            m_eq = model[(name, tag(0.0, 0.0, 0.0))]
            # model vs DFT on the bare landscape (ft_* is the bare fine-tuned model; D3 identical on both sides)
            de = np.array([float(model[(name, r["tag"])]["ft_Erel_meV"]) - r["Erel_meV"] for r in rows])
            de0 = np.array([float(model[(name, r["tag"])]["ft_Erel_meV"]) - r["Erel_meV"] for r in grid0])
            dfx = np.array([[float(model[(name, r["tag"])][f"ft_Ftop_{c}"]) - r[f"Ftop_{c}"] for c in "xyz"] for r in rows])
            dbase = np.array([float(model[(name, r["tag"])]["base_Erel_meV"]) - r["Erel_meV"] for r in rows])
            s.update(ft_Erel_rms_meV=float(np.sqrt(np.mean(de ** 2))), ft_Erel_rms_dz0_meV=float(np.sqrt(np.mean(de0 ** 2))),
                     base_Erel_rms_meV=float(np.sqrt(np.mean(dbase ** 2))),
                     ft_Ftop_rms_eV_A=float(np.sqrt(np.mean(dfx ** 2))),
                     ft_Ftop_z_eq=float(m_eq["ft_Ftop_z"]), ft_sxx_eq_GPa=float(m_eq["ft_sxx_GPa"]),
                     ft_Kshear_eq=0.5 * (float(m_eq["ft_Kxx"]) + float(m_eq["ft_Kyy"])),
                     d3_Kshear_eq=0.5 * (float(m_eq["d3_Kxx"]) + float(m_eq["d3_Kyy"])),
                     base_Kshear_eq=0.5 * (float(m_eq["base_Kxx"]) + float(m_eq["base_Kyy"])),
                     d3_Kzz_eq=float(m_eq["d3_Kzz"]), ft_Kzz_eq=float(m_eq["ft_Kzz"]))
            s["Kshear_dft_plus_d3"] = s["Kshear_fit0"] + s["d3_Kshear_eq"]
            s["Kshear_ftd3"] = s["ft_Kshear_eq"] + s["d3_Kshear_eq"]
            # breathing with D3 added to the DFT curve
            ebd = eb + np.array([float(model[(name, r["tag"])]["d3_Erel_meV"]) for r in bre])
            i = int(ebd.argmin())
            if 0 < i < len(dzs) - 1:
                c = np.polyfit(dzs[i - 1:i + 2], ebd[i - 1:i + 2], 2)
                s["dz_min_dft_plus_d3_A"] = float(-c[1] / (2 * c[0])); s["Kzz_fit_dft_plus_d3"] = float(2 * c[0] * 1e-3)
            s["dz_min_ftd3_A"] = float("nan")
            ebm = np.array([float(model[(name, r["tag"])]["ftd3_Erel_meV"]) for r in bre])
            j = int(ebm.argmin())
            if 0 < j < len(dzs) - 1:
                c = np.polyfit(dzs[j - 1:j + 2], ebm[j - 1:j + 2], 2)
                s["dz_min_ftd3_A"] = float(-c[1] / (2 * c[0]))
        if name in gamma:
            nu = 0.5 * (float(gamma[name]["dft_shear1"]) + float(gamma[name]["dft_shear2"]))
            s["dft_gamma_shear_THz"] = nu
            s["Kshear_from_gamma"] = AMU_THZ2_TO_EV_A2 * mu * nu ** 2
            s["dft_gamma_breathing_THz"] = float(gamma[name]["dft_breathing"])
            s["Kzz_from_gamma"] = AMU_THZ2_TO_EV_A2 * mu * float(gamma[name]["dft_breathing"]) ** 2
            if "Kshear_dft_plus_d3" in s:
                s["gamma_shear_from_scan_THz"] = float(np.sqrt(max(s["Kshear_dft_plus_d3"], 0) / (AMU_THZ2_TO_EV_A2 * mu)))
                s["gamma_shear_from_model_THz"] = float(np.sqrt(max(s["Kshear_ftd3"], 0) / (AMU_THZ2_TO_EV_A2 * mu)))
        summary.append(s)
        all_rows += rows

        # ---- report
        print(f"\n=== {name}  gap {gap:.3f} A  mu {mu:.1f} amu  {len(rows)} configs, max SCF iter {s['max_scf_iter']}"
              + (f"  UNCONVERGED {unconv}" if unconv else ""))
        print(f"  (0,0,0): |F_top,inplane| {s['Ftop_inplane_eq_eV_A']:.4f} eV/A, F_top,z {s['Ftop_z_eq_eV_A']:+.4f}, "
              f"sxx {s['sxx_eq_GPa']:+.3f} GPa" + (f" (model ft {s['ft_sxx_eq_GPa']:+.3f})" if model else ""))
        print(f"  dz=0 GSFE grid, E-E0 (meV):  corrugation {s['corrugation_meV']:.1f}, min at {s['Emin_registry']}, "
              f"max at {s['Emax_registry']}, C3 residual {s['c3_residual_meV']:.2f} meV")
        grid = {(round(r["u"], 3), round(r["v"], 3)): r["Erel_meV"] for r in grid0}
        us = sorted({k[0] for k in grid})
        print("        v=" + "".join(f"{v:>9.2f}" for v in us))
        for u in us:
            print(f"   u={u:.2f}  " + "".join(f"{grid[(u, v)]:>9.1f}" for v in us))
        print(f"  Fourier fit ({fit['n_terms']} terms): E rms {fit['e_rms']:.2f} meV, F rms {fit['f_rms']:.2f} meV/A; "
              f"K_shear(0,0) {s['Kshear_fit0']:.4f} eV/A^2 (min eig {s['Kshear_fit0_min_eig']:.4f}); "
              f"fit minimum at |r| {s['rmin_A']:.3f} A, E {s['Emin_fit_meV']:.1f} meV, K_shear there {s['Kshear_fitmin']:.4f}")
        print("  breathing (0,0) bare E-E0 (meV): " + "  ".join(f"dz{d:+.2f}:{v:+.1f}" for d, v in zip(dzs, eb))
              + ("  [monotonic]" if s["breathing_bare_monotonic"] else "  [NOT monotonic]"))
        if model:
            print(f"  + D3: breathing min at dz {s.get('dz_min_dft_plus_d3_A', float('nan')):+.3f} A "
                  f"(model ft+D3 {s['dz_min_ftd3_A']:+.3f}); Kzz DFT+D3 {s.get('Kzz_fit_dft_plus_d3', float('nan')):.3f} "
                  f"vs model {s['ft_Kzz_eq'] + s['d3_Kzz_eq']:.3f}" + (f" vs Gamma-breathing {s['Kzz_from_gamma']:.3f}" if name in gamma else ""))
            print(f"  K_shear eV/A^2: DFT bare fit {s['Kshear_fit0']:.4f} + D3 {s['d3_Kshear_eq']:.4f} = {s['Kshear_dft_plus_d3']:.4f}"
                  + (f"  vs Gamma-shear mu(2pi nu)^2 {s['Kshear_from_gamma']:.4f} (nu {s['dft_gamma_shear_THz']:.3f} THz)" if name in gamma else "")
                  + f"\n                  model ft {s['ft_Kshear_eq']:.4f} + D3 = {s['Kshear_ftd3']:.4f}  (omat-1 bare {s['base_Kshear_eq']:.4f})"
                  + (f"  -> Gamma shear: scan {s['gamma_shear_from_scan_THz']:.3f} / model {s['gamma_shear_from_model_THz']:.3f} THz" if name in gamma else ""))
            print(f"  model-vs-DFT bare landscape: ft E_rel rms {s['ft_Erel_rms_meV']:.1f} meV (dz=0 grid {s['ft_Erel_rms_dz0_meV']:.1f}; "
                  f"omat-1 {s['base_Erel_rms_meV']:.1f}), top-layer force rms {s['ft_Ftop_rms_eV_A']:.3f} eV/A")
            print("  per-registry (dz=0) ft - DFT E_rel (meV):")
            for u in us:
                print(f"   u={u:.2f}  " + "".join(f"{float(model[(name, tag(u, v, 0.0))]['ft_Erel_meV']) - grid[(u, v)]:>9.1f}" for v in us))

    keys = []
    for r in all_rows:
        keys += [k for k in r if k not in keys]
    with open(out / "dft_configs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(all_rows)
    keys = []
    for r in summary:
        keys += [k for k in r if k not in keys]
    with open(out / "dft_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(summary)
    print(f"\nwrote {out / 'dft_configs.csv'} and {out / 'dft_summary.csv'}")


if __name__ == "__main__":
    main()
