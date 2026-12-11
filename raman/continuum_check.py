#!/usr/bin/env python3
"""Continuum relaxation check (2026-12-10): how much AB/BA domain area SHOULD a near-0° twisted MoS2 bilayer have,
given only the stacking-energy landscape (GSFE) and the monolayer in-plane stiffness we measured on 2026-12-09
(raman/results/reconstruction_check_MoS2.json)? An independent reference for the atomistic model's relaxed cells.

Model (standard Nam-Koshino / Carr et al. continuum relaxation, in-plane only, no rippling):
  local stacking shift  delta(r) = delta0(r) + u(r),  delta0(r) = 2 sin(theta/2) z x r  (rigid symmetric twist)
  u = relative in-plane displacement (top - bottom), each layer moves +-u/2
  E/A = < V(delta(r)) >  +  1/2 * sum_layers-equivalent elastic energy of u  (lambda = C12, mu = C66, 2D, N/m)
V(delta) = C3-symmetric Fourier fit (3 star shells, cos + sin) to the gap-relaxed PBE+D3 GSFE (model or DFT table).
Solved on an N x N grid over the moire cell, elastic energy spectrally, L-BFGS (jax gradient, float64).

Output metric = same as the atomistic registry check ($SCRATCH/claude_scratch/registry_fraction/regfrac.py):
share of area (= share of top Mo) whose local shift is within 0.3 / 0.5 A of AB (top Mo over bottom S) or
BA (over hollow), and within 0.5 A of AA (Mo over Mo). The atomistic numbers for the model's relaxed cells
are recomputed here too (input.vasp = rigid, relaxed.vasp = model-relaxed).

Run:  cd nequix && .venv/bin/python ../workflow/raman/continuum_check.py [--n 128] [--out ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECON = HERE / "results" / "reconstruction_check_MoS2.json"
RUNS = HERE / "runs"
A_LAT = 3.153986                     # A, scan6 MoS2_3R
A1 = np.array([A_LAT, 0.0]); A2 = np.array([A_LAT / 2, A_LAT * np.sqrt(3) / 2])
ACELL = A_LAT ** 2 * np.sqrt(3) / 2  # A^2
NM_TO_MEVA2 = 62.4151                # 1 N/m = 1 J/m^2 = 62.415 meV/A^2
# scan6 convention: shift (u,v) of the top layer in units of a1,a2; (0,0) = AB (top Mo over bottom S),
# (1/3,1/3) = BA (top Mo over hollow), (2/3,2/3) = AA (Mo over Mo)
MINIMA = [np.zeros(2), (A1 + A2) / 3]
AA = 2 * (A1 + A2) / 3
CELLS = {"m8": 3.89, "m9": 3.48, "m11": 2.88, "m13": 2.45, "m16": 2.00}


# ---------------------------------------------------------------- GSFE fit
def _stars():
    """Integer (h,k) reciprocal vectors grouped into C3 stars, 3 shells (|G| = 1, sqrt3, 2 in units of |b1|)."""
    B = 2 * np.pi * np.linalg.inv(np.array([A1, A2])).T  # rows b1, b2
    R = np.array([[np.cos(2 * np.pi / 3), -np.sin(2 * np.pi / 3)], [np.sin(2 * np.pi / 3), np.cos(2 * np.pi / 3)]])
    seen, stars = set(), []
    hk = sorted(((h, k) for h in range(-3, 4) for k in range(-3, 4) if (h, k) != (0, 0)),
                key=lambda t: np.linalg.norm(t[0] * B[0] + t[1] * B[1]))
    for h, k in hk:
        g = h * B[0] + k * B[1]
        if np.linalg.norm(g) > 2.01 * np.linalg.norm(B[0]) or (h, k) in seen:
            continue
        star = []
        for _ in range(3):
            c = np.linalg.solve(B.T, g); key = tuple(int(round(x)) for x in c)
            star.append(g.copy()); seen.add(key); g = R @ g
        stars.append(np.array(star))
    return stars  # 6 stars (each shell has a star and its inverse; sin terms distinguish them)


def fit_gsfe(table):
    """table {"u,v": meV/cell} -> (coef, stars, rmse). Basis: const + per star sum cos(G.d) (sin is captured
    by the inverse star's cos/sin pair -> use cos and sin of one star per +-pair)."""
    stars = _stars()
    pts = np.array([[float(x) for x in k.split(",")] for k in table]); E = np.array(list(table.values()))
    D = pts[:, :1] * A1 + pts[:, 1:] * A2
    cols, used = [np.ones(len(D))], []
    for s in stars:
        if any(np.allclose(np.sort(-s, 0), np.sort(t, 0)) for t in used):
            continue
        used.append(s)
        cols += [np.cos(D @ s.T).sum(1), np.sin(D @ s.T).sum(1)]
    X = np.array(cols).T
    coef, *_ = np.linalg.lstsq(X, E, rcond=None)
    rmse = float(np.sqrt(np.mean((X @ coef - E) ** 2)))
    return coef, used, rmse


def make_V(coef, stars, xp=np):
    def V(d):  # d (..., 2) A -> meV/cell
        out = coef[0] + 0 * d[..., 0]
        for i, s in enumerate(stars):
            ph = d @ s.T
            out = out + coef[1 + 2 * i] * xp.cos(ph).sum(-1) + coef[2 + 2 * i] * xp.sin(ph).sum(-1)
        return out
    return V


# ---------------------------------------------------------------- registry metric
def _images():
    return np.array([i * A1 + j * A2 for i in (-1, 0, 1, 2) for j in (-1, 0, 1, 2)])


def dist_to(d, site):
    """min |d - site - lattice| for d (..., 2)."""
    f = np.linalg.solve(np.array([A1, A2]).T, (d - site).reshape(-1, 2).T).T
    f -= np.floor(f)
    r = f[:, :1] * A1 + f[:, 1:] * A2
    return np.linalg.norm(r[:, None, :] - _images()[None], axis=-1).min(1).reshape(d.shape[:-1])


def shares(d):
    dm = np.minimum(dist_to(d, MINIMA[0]), dist_to(d, MINIMA[1]))
    return {"ABBA_0.3": float(np.mean(dm < 0.3)), "ABBA_0.5": float(np.mean(dm < 0.5)),
            "AA_0.5": float(np.mean(dist_to(d, AA) < 0.5))}


# ---------------------------------------------------------------- continuum solve
def relax(theta_deg, V_coef, stars, lam, mu, n=128):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    jax.config.update("jax_enable_x64", True)
    th = np.radians(theta_deg)
    M = 2 * np.sin(th / 2) * np.array([[0.0, -1.0], [1.0, 0.0]])
    L = np.linalg.solve(M, np.array([A1, A2]).T).T          # moire vectors (rows): M L_i = a_i
    f = (np.arange(n) + 0.5) / n
    F1, F2 = np.meshgrid(f, f, indexing="ij")
    R = F1[..., None] * L[0] + F2[..., None] * L[1]
    d0 = R @ M.T                                             # rigid local shift
    G = 2 * np.pi * np.linalg.inv(L).T                       # moire reciprocal rows
    k = np.fft.fftfreq(n, 1.0 / n)
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    Q = K1[..., None] * G[0] + K2[..., None] * G[1]          # (n,n,2)
    q2 = (Q ** 2).sum(-1); qn = np.where(q2[..., None] > 0, Q / np.sqrt(np.maximum(q2, 1e-30))[..., None], 0)
    V = make_V(jnp.asarray(V_coef), [jnp.asarray(s) for s in stars], xp=jnp)
    lam_, mu_ = lam * NM_TO_MEVA2, mu * NM_TO_MEVA2
    d0j, Qn, Q2 = jnp.asarray(d0), jnp.asarray(qn), jnp.asarray(q2)

    def energy(x):  # meV/A^2
        u = x.reshape(n, n, 2)
        ev = jnp.mean(V(d0j + u)) / ACELL
        uq = jnp.fft.fft2(u, axes=(0, 1)) / n ** 2
        uL = (uq * Qn).sum(-1)
        uT2 = (jnp.abs(uq) ** 2).sum(-1) - jnp.abs(uL) ** 2
        el = jnp.sum(Q2 * ((lam_ + 2 * mu_) / 2 * jnp.abs(uL) ** 2 + mu_ / 2 * uT2))
        return ev + 0.5 * el

    fg = jax.jit(jax.value_and_grad(energy))
    res = minimize(lambda x: tuple(np.asarray(v) for v in fg(jnp.asarray(x))), np.zeros(n * n * 2),
                   jac=True, method="L-BFGS-B", options=dict(maxiter=20000, gtol=1e-12, ftol=1e-15))
    u = res.x.reshape(n, n, 2)
    e_rigid = float(energy(jnp.zeros(n * n * 2)))
    return dict(theta=theta_deg, moire_A=float(np.linalg.norm(L[0])), n=n, converged=bool(res.success),
                iters=int(res.nit), E_rigid_meV_A2=e_rigid, E_relaxed_meV_A2=float(res.fun),
                max_u_A=float(np.abs(u).max()), rigid=shares(d0), relaxed=shares(d0 + u))


# ---------------------------------------------------------------- atomistic (model) cells
def atomistic(path):
    from ase.io import read
    a = read(path); pos = a.positions; sym = np.array(a.get_chemical_symbols())
    cell = a.cell[:2, :2]; inv = np.linalg.inv(cell)

    def mic(dv):
        fr = dv @ inv; fr -= np.round(fr); return fr @ cell
    z = pos[:, 2]; Mo = np.where(sym == "Mo")[0]; S = np.where(sym == "S")[0]; zc = np.median(z[Mo])
    bM, tM = Mo[z[Mo] < zc], Mo[z[Mo] >= zc]; bS = S[z[S] < zc]
    hol = []
    for i in bM:
        dv = mic(pos[bS, :2] - pos[i, :2]); r = np.linalg.norm(dv, axis=1)
        hol += [pos[i, :2] - dv[j] for j in np.argsort(r)[:6]]
    hol = np.array(hol)
    md = lambda P, p: np.linalg.norm(mic(P - p), axis=1).min()
    dAA = np.array([md(pos[bM, :2], pos[t, :2]) for t in tM])
    dm = np.array([min(md(pos[bS, :2], pos[t, :2]), md(hol, pos[t, :2])) for t in tM])
    return {"ABBA_0.3": float(np.mean(dm < 0.3)), "ABBA_0.5": float(np.mean(dm < 0.5)),
            "AA_0.5": float(np.mean(dAA < 0.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--extra-angles", default="1.0,1.5,5.0,7.0")
    ap.add_argument("--out", default=str(HERE / "results" / "continuum_check_MoS2.json"))
    args = ap.parse_args()
    rc = json.loads(RECON.read_text())
    out = {"inputs": {}, "continuum": {}, "atomistic_model": {}}
    fits = {}
    for src in ("model", "dft"):
        coef, stars, rmse = fit_gsfe(rc["gsfe"]["d3_relaxed_gap"][src])
        fits[src] = (coef, stars)
        el = rc["elastic"][src]
        out["inputs"][src] = dict(gsfe_fit_rmse_meV=rmse, lam_C12=el["C12"], mu_C66=el["C66"],
                                  V_AA=float(make_V(coef, stars)(AA)), V_SP=float(make_V(coef, stars)((A1 + A2) / 6)),
                                  V_BA=float(make_V(coef, stars)(MINIMA[1])))
        print(f"[{src}] GSFE fit rmse {rmse:.2f} meV/cell; AA {out['inputs'][src]['V_AA']:.1f}, "
              f"SP {out['inputs'][src]['V_SP']:.1f}, BA {out['inputs'][src]['V_BA']:.2f}; "
              f"lam {el['C12']:.1f} mu {el['C66']:.1f} N/m")
    angles = dict(CELLS); angles.update({f"x{t}": float(t) for t in args.extra_angles.split(",") if t})
    for src in ("model", "dft"):
        el = rc["elastic"][src]
        for name, th in sorted(angles.items(), key=lambda t: -t[1]):
            r = relax(th, *fits[src], el["C12"], el["C66"], n=args.n)
            out["continuum"].setdefault(src, {})[name] = r
            print(f"[{src}] {name:4s} {th:5.2f} deg L={r['moire_A']:6.1f} A  conv={r['converged']} "
                  f"AB/BA<0.5: rigid {r['rigid']['ABBA_0.5']*100:5.1f}% -> {r['relaxed']['ABBA_0.5']*100:5.1f}%  "
                  f"(<0.3: {r['rigid']['ABBA_0.3']*100:4.1f} -> {r['relaxed']['ABBA_0.3']*100:4.1f})  "
                  f"AA<0.5: {r['rigid']['AA_0.5']*100:4.1f} -> {r['relaxed']['AA_0.5']*100:4.1f}  "
                  f"max|u| {r['max_u_A']:.2f} A")
    for name in CELLS:
        d = next(RUNS.glob(f"MoS2_twist_{name}_near0__builder__relax__v7_cotrain_regonly_mae"), None)
        if d is None or not (d / "relaxed.vasp").exists():
            continue
        out["atomistic_model"][name] = {"rigid": atomistic(d / "input.vasp"), "relaxed": atomistic(d / "relaxed.vasp")}
        a = out["atomistic_model"][name]
        print(f"[atomistic model] {name:4s} AB/BA<0.5: {a['rigid']['ABBA_0.5']*100:5.1f}% -> "
              f"{a['relaxed']['ABBA_0.5']*100:5.1f}%  (<0.3: {a['rigid']['ABBA_0.3']*100:4.1f} -> "
              f"{a['relaxed']['ABBA_0.3']*100:4.1f})  AA: {a['rigid']['AA_0.5']*100:4.1f} -> {a['relaxed']['AA_0.5']*100:4.1f}")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
