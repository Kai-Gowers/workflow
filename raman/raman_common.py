"""Gamma-point phonon analysis of (twisted) TMD bilayers for Raman: shared, environment-neutral code.

Everything here works on the *Gamma force-constant matrix* Phi_G (n, n, 3, 3), eV/A^2:
the second derivative of the energy of the periodic cell with respect to moving atom i *together with all its
periodic images*, i.e. Phi_G[i, j] = sum over the images j' of j of Phi[i, j'].
  - model: the analytic Hessian of the periodic cell (NequixD3Calculator.get_hessian on the cell itself) IS Phi_G;
  - DFT:   Phi_G[i, j] = sqrt(m_i m_j) D(q=0)[i, j], with D the phonopy dynamical matrix built from the supercell FCs.
Gamma frequencies and eigenvectors follow exactly from Phi_G (no supercell truncation is involved at q = 0).

Pure numpy + phonopy + spglib (both installed in the nequix uv env). Nothing here writes files.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RAMAN_ROOT = Path(__file__).resolve().parent
WORKFLOW_ROOT = RAMAN_ROOT.parent
TWIST_ROOT = WORKFLOW_ROOT.parent
NEQUIX_ROOT = TWIST_ROOT / "nequix"
RUNS = RAMAN_ROOT / "runs"
RESULTS = RAMAN_ROOT / "results"

SOURCES = {
    "builder": WORKFLOW_ROOT / "twisted" / "structures",   # as-built moire cells (+ twist.json)
    "dft": WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED",         # DFT-relaxed moire cells + DFT FCs
    "healthy": WORKFLOW_ROOT / "FINAL_RESULTS_HEALTHY",     # untwisted 2H / 3R bilayers + DFT FCs
}

METALS = ("Mo", "W")
CHALCOGENS = ("S", "Se", "Te")


def units():
    """(DefaultToTHz, THzToCm) from phonopy itself, so the numbers match phonopy's own output exactly."""
    try:
        from phonopy.physical_units import get_physical_units

        u = get_physical_units()
        return float(u.DefaultToTHz), float(u.THzToCm)
    except ImportError:  # older phonopy
        from phonopy.units import THzToCm, VaspToTHz

        return float(VaspToTHz), float(THzToCm)


# ----------------------------------------------------------------------------------------------------------------
# Gamma force constants
# ----------------------------------------------------------------------------------------------------------------

def to_matrix(fc: np.ndarray) -> np.ndarray:
    """(n, n, 3, 3) -> (3n, 3n), index 3*i + alpha."""
    n = fc.shape[0]
    assert fc.shape == (n, n, 3, 3), fc.shape
    return fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)


def to_tensor(m: np.ndarray) -> np.ndarray:
    n = m.shape[0] // 3
    return m.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)


def asr_symmetrize(fc: np.ndarray, tol: float = 1e-12, max_iter: int = 200) -> tuple[np.ndarray, dict]:
    """Closest (alternating-projection) Gamma FC that is symmetric, Phi[i,j] = Phi[j,i]^T, and satisfies the
    translational acoustic sum rule sum_j Phi[i,j] = 0 for every i. Both are linear subspaces, so alternating
    orthogonal projections converge to the projection onto their intersection (von Neumann)."""
    n = fc.shape[0]
    m = to_matrix(np.asarray(fc, float)).copy()
    asym0 = float(np.abs(m - m.T).max())
    t = np.zeros((3 * n, 3))  # columns: uniform translations
    for a in range(3):
        t[a::3, a] = 1.0
    asr0 = float(np.abs(m @ t).max())
    it = 0
    for it in range(1, max_iter + 1):
        m = 0.5 * (m + m.T)
        # orthogonal projection of every row onto {rows r : r . t_a = 0}: subtract the mean over atoms per column-
        # direction (row-wise ASR), i.e. M <- M - (M t) t^T / n
        m = m - (m @ t) @ t.T / n
        err = max(np.abs(m - m.T).max(), np.abs(m @ t).max())
        if err < tol * max(1.0, np.abs(m).max()):
            break
    m = 0.5 * (m + m.T)
    info = {"asym_max_in": asym0, "asr_max_in": asr0, "iterations": it,
            "asym_max_out": float(np.abs(m - m.T).max()), "asr_max_out": float(np.abs(m @ t).max()),
            "change_max": float(np.abs(m - to_matrix(np.asarray(fc, float))).max())}
    return to_tensor(m), info


def gamma_fc_from_phonopy(ph) -> np.ndarray:
    """Phi_G from a phonopy object holding supercell force constants (primitive = the cell to analyse)."""
    ph.dynamical_matrix.run([0.0, 0.0, 0.0])
    d = np.asarray(ph.dynamical_matrix.dynamical_matrix)
    if np.abs(d.imag).max() > 1e-8 * max(1.0, np.abs(d.real).max()):
        raise ValueError(f"D(Gamma) has an imaginary part {np.abs(d.imag).max():.2e}")
    mass = np.repeat(np.asarray(ph.primitive.masses, float), 3)
    return to_tensor(d.real * np.sqrt(np.outer(mass, mass)))


def gamma_fc_by_image_sum(fc_super: np.ndarray, s2p: np.ndarray, p2s: np.ndarray) -> np.ndarray:
    """Independent route to Phi_G from full supercell FCs (n_s, n_s, 3, 3): Phi_G[i, j] = sum_{j' -> j} Phi[p2s[i], j'].
    s2p: supercell atom -> its primitive-representative supercell index (phonopy's s2p_map); p2s: primitive -> supercell.
    Used only to cross-check gamma_fc_from_phonopy."""
    p2s = np.asarray(p2s)
    s2p = np.asarray(s2p)
    idx = {int(s): k for k, s in enumerate(p2s)}
    n = len(p2s)
    out = np.zeros((n, n, 3, 3))
    for k, i_s in enumerate(p2s):
        for jp in range(fc_super.shape[1]):
            out[k, idx[int(s2p[jp])]] += fc_super[i_s, jp]
    return out


def gamma_fc_fold_supercell(fc_super: np.ndarray, sc_positions: np.ndarray, uc_positions: np.ndarray,
                            uc_cell: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Phi_G from the Hessian of an explicit k x k x 1 supercell of the unit cell (model check): every supercell atom
    is mapped to the unit-cell atom it is a lattice translate of. Row atoms = the supercell atoms that coincide with
    the unit-cell atoms (the first unit-cell copy)."""
    inv = np.linalg.inv(uc_cell)
    fu = uc_positions @ inv
    fs = sc_positions @ inv
    mapping = np.full(len(sc_positions), -1)
    home = np.full(len(uc_positions), -1)
    for js, f in enumerate(fs):
        d = f[None, :] - fu
        d -= np.round(d)
        dist = np.linalg.norm(d @ uc_cell, axis=1)
        k = int(np.argmin(dist))
        if dist[k] > tol:
            raise ValueError(f"supercell atom {js} is not a lattice translate of any unit-cell atom ({dist[k]:.2e} A)")
        mapping[js] = k
        if np.linalg.norm(sc_positions[js] - uc_positions[k]) < tol:
            home[k] = js
    if (home < 0).any():
        raise ValueError("unit-cell atoms not found at their own positions in the supercell")
    n = len(uc_positions)
    out = np.zeros((n, n, 3, 3))
    for k in range(n):
        for js in range(len(sc_positions)):
            out[k, mapping[js]] += fc_super[home[k], js]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Gamma modes
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class GammaModes:
    freqs_thz: np.ndarray      # (3n,), signed: negative = imaginary
    evecs: np.ndarray          # (3n, 3n) columns = orthonormal mass-weighted eigenvectors (index 3*i + alpha)
    masses: np.ndarray         # (n,)
    groups: list = field(default_factory=list)   # degenerate sets (lists of mode indices)


def gamma_modes(fc_gamma: np.ndarray, masses: np.ndarray, degeneracy_tol_thz: float = 1e-3) -> GammaModes:
    to_thz, _ = units()
    m = np.repeat(np.asarray(masses, float), 3)
    d = to_matrix(fc_gamma) / np.sqrt(np.outer(m, m))
    d = 0.5 * (d + d.T)
    w2, v = np.linalg.eigh(d)
    f = np.sign(w2) * np.sqrt(np.abs(w2)) * to_thz
    return GammaModes(freqs_thz=f, evecs=v, masses=np.asarray(masses, float),
                      groups=degenerate_groups(f, degeneracy_tol_thz))


def degenerate_groups(freqs: np.ndarray, tol: float) -> list[list[int]]:
    """Consecutive (sorted) modes closer than tol THz form one group (chained)."""
    order = np.argsort(freqs)
    groups, cur = [], [int(order[0])]
    for a, b in zip(order[:-1], order[1:]):
        if freqs[b] - freqs[a] <= tol:
            cur.append(int(b))
        else:
            groups.append(cur)
            cur = [int(b)]
    groups.append(cur)
    return groups


# ----------------------------------------------------------------------------------------------------------------
# Structure decomposition and mode-character basis
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class Decomposition:
    layer: np.ndarray       # (n,) 0 = lower layer, 1 = upper layer
    site: np.ndarray        # (n,) 'M', 'Xb' (chalcogen below its metal plane), 'Xt' (above)
    z_metal: tuple          # metal-plane z of each layer (A)
    species: tuple          # (metal, chalcogen) of each layer


def decompose(symbols, positions, cell, max_plane_spread: float | None = 0.5, mm_cutoff: float = 4.2,
              mx_cutoff: float = 3.2, min_vacuum: float = 3.0) -> Decomposition:
    """Split a TMD bilayer into layers and sublattices by bonding, so it also works for rippled sheets.
    - the slab must not wrap across the c boundary (a vacuum gap >= min_vacuum must separate it from its image);
    - layers = the two connected components of the metal graph (M-M < mm_cutoff: ~3.2 A in-layer, >= ~6 A between);
    - each chalcogen belongs to the layer of its bonded metals (M-X < mx_cutoff), and is Xb/Xt from the sign of z
      relative to those metals (local plane, so a ripple larger than the M-X height does not mislabel it);
    - each layer is MX2 (n_Xb = n_Xt = n_M).
    max_plane_spread (A) is an optional extra guard on the global z spread of each metal plane (None = off);
    for flat cells the result equals the old z-split assignment."""
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    symbols = np.asarray(symbols)
    pos = np.asarray(positions, float)
    cell = np.asarray(cell, float)
    z = pos[:, 2]
    c = float(np.linalg.norm(cell[2]))
    zf = np.sort(np.mod(z, c))
    gaps = np.diff(np.concatenate([zf, [zf[0] + c]]))
    vac = float(gaps.max())
    if vac < min_vacuum or abs((z.max() - z.min()) - (c - vac)) > 1e-6:
        raise ValueError(f"atoms span {z.max() - z.min():.2f} A of c = {c:.2f} A (vacuum {vac:.2f} A): "
                         f"bilayer wraps across the cell?")
    is_m = np.isin(symbols, METALS)
    is_x = np.isin(symbols, CHALCOGENS)
    if not (is_m | is_x).all():
        raise ValueError(f"unexpected species {set(symbols[~(is_m | is_x)])}")
    pbc = [True, True, False]
    im = np.where(is_m)[0]
    i, j = neighbor_list("ij", Atoms(symbols[im].tolist(), positions=pos[im], cell=cell, pbc=pbc), mm_cutoff)
    ncomp, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(im), len(im))),
                                      directed=False)
    if ncomp != 2:
        raise ValueError(f"metal graph (cutoff {mm_cutoff} A) has {ncomp} components, expected 2 layers")
    if np.mean(z[im][lab == 0]) > np.mean(z[im][lab == 1]):
        lab = 1 - lab
    layer = np.full(len(z), -1)
    layer[im] = lab
    planes = []
    for L in (0, 1):
        zz = z[im][lab == L]
        if max_plane_spread is not None and zz.max() - zz.min() > max_plane_spread:
            raise ValueError(f"metal plane of layer {L} is not flat ({zz.max() - zz.min():.3f} A)")
        planes.append(float(zz.mean()))
    i, j, D = neighbor_list("ijD", Atoms(symbols.tolist(), positions=pos, cell=cell, pbc=pbc), mx_cutoff)
    keep = is_x[i] & is_m[j]
    i, j, D = i[keep], j[keep], D[keep]
    site = np.where(is_m, "M", "").astype(object)
    for x in np.where(is_x)[0]:
        sel = i == x
        if not sel.any():
            raise ValueError(f"chalcogen {x} has no metal within {mx_cutoff} A")
        Ls = set(layer[j[sel]].tolist())
        if len(Ls) != 1:
            raise ValueError(f"chalcogen {x} bonds to metals of both layers")
        layer[x] = Ls.pop()
        site[x] = "Xb" if D[sel, 2].mean() > 0 else "Xt"     # D = r_M - r_X: metals above -> X below its plane
    site = site.astype(str)
    species = []
    for L in (0, 1):
        sm = set(symbols[(layer == L) & is_m])
        sx = set(symbols[(layer == L) & is_x])
        if len(sm) != 1 or len(sx) != 1:
            raise ValueError(f"layer {L} is not a single MX2: metals {sm}, chalcogens {sx}")
        n_m = int(((layer == L) & is_m).sum())
        n_b = int(((layer == L) & (site == "Xb")).sum())
        n_t = int(((layer == L) & (site == "Xt")).sum())
        if not (n_b == n_t == n_m):
            raise ValueError(f"layer {L}: n_M={n_m}, n_Xb={n_b}, n_Xt={n_t} (expected equal)")
        species.append((sm.pop(), sx.pop()))
    return Decomposition(layer=layer, site=site, z_metal=tuple(planes), species=tuple(species))


def _mw(u: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Displacement pattern (n, 3) -> normalized mass-weighted vector (3n,)."""
    w = (np.sqrt(masses)[:, None] * u).reshape(-1)
    nrm = np.linalg.norm(w)
    if nrm == 0:
        raise ValueError("zero pattern")
    return w / nrm


# monolayer (D3h) Gamma patterns, per layer. Each is fixed by symmetry + centre-of-mass orthogonality:
#   T      rigid translation of the layer (x, y, z)
#   E'     in-plane, M against both X (IR+Raman in the monolayer; bulk E2g^1 ~ 383 cm-1)
#   E''    in-plane, Xt against Xb, M at rest (bulk E1g ~ 286 cm-1)
#   A1'    out-of-plane, Xt against Xb, M at rest (bulk A1g ~ 408 cm-1)
#   A2''   out-of-plane, M against both X (IR; bulk A2u ~ 470 cm-1)
MONO_LABELS = ("T", "E'", "E''", "A1'", "A2''")
_INPLANE = {"T": None, "E'": True, "E''": True, "A1'": False, "A2''": False}


def layer_patterns(dec: Decomposition, masses: np.ndarray) -> dict[tuple[int, str], np.ndarray]:
    """{(layer, label): (n_vectors, 3n) orthonormal mass-weighted basis}; T has 3 vectors (x, y, z), the in-plane
    optical labels 2 (x, y), the out-of-plane ones 1 (z). Together: 9 vectors per layer = the layer's
    sublattice-uniform subspace (3 sublattices x 3 directions)."""
    n = len(masses)
    out = {}
    for L in (0, 1):
        inL = dec.layer == L
        mM = masses[inL & (dec.site == "M")]
        mX = masses[inL & (dec.site != "M")]
        assert np.allclose(mM, mM[0]) and np.allclose(mX, mX[0])
        r = mM[0] / (2.0 * mX[0])   # X amplitude that keeps the layer's centre of mass fixed when M moves by 1
        amp = {
            "T": np.where(inL, 1.0, 0.0),
            "E'": np.where(inL & (dec.site == "M"), 1.0, np.where(inL, -r, 0.0)),
            "E''": np.where(inL & (dec.site == "Xt"), 1.0, np.where(inL & (dec.site == "Xb"), -1.0, 0.0)),
        }
        amp["A1'"] = amp["E''"]
        amp["A2''"] = amp["E'"]
        for lab in MONO_LABELS:
            dirs = (0, 1, 2) if lab == "T" else ((0, 1) if _INPLANE[lab] else (2,))
            vecs = []
            for a in dirs:
                u = np.zeros((n, 3))
                u[:, a] = amp[lab]
                vecs.append(_mw(u, masses))
            out[(L, lab)] = np.array(vecs)
    return out


def bilayer_rigid_patterns(dec: Decomposition, masses: np.ndarray) -> dict[str, np.ndarray]:
    """Rigid-layer basis: 'acoustic' (both layers together, x/y/z), 'shear' (layers against each other in-plane,
    x/y; total centre of mass fixed), 'breathing' (against each other along z)."""
    n = len(masses)
    M = [masses[dec.layer == L].sum() for L in (0, 1)]
    out = {"acoustic": [], "shear": [], "breathing": []}
    for a in range(3):
        u_ac = np.zeros((n, 3))
        u_ac[:, a] = 1.0
        u_rel = np.zeros((n, 3))
        u_rel[:, a] = np.where(dec.layer == 0, M[1], -M[0])   # sum_i m_i u_i = M0 M1 - M1 M0 = 0
        out["acoustic"].append(_mw(u_ac, masses))
        out["shear" if a < 2 else "breathing"].append(_mw(u_rel, masses))
    return {k: np.array(v) for k, v in out.items()}


def character(gm: GammaModes, dec: Decomposition) -> list[dict]:
    """Per degenerate group: weights (sum over the group's modes, divided by the group size, so every weight is a
    fraction in [0, 1] of the group's total motion) on
      - acoustic / shear / breathing (rigid-layer basis),
      - each monolayer label per layer and summed over layers,
      - 'gamma_like' = the whole sublattice-uniform subspace (18 vectors), 'folded' = 1 - gamma_like
        (motion that is not uniform over the moire cell: zone-folded monolayer modes from q != 0),
      - Davydov phase: weight on (P_L0 +- P_L1)/sqrt(2) built from the same pattern in both layers.
    """
    pats = layer_patterns(dec, gm.masses)
    rig = bilayer_rigid_patterns(dec, gm.masses)
    out = []
    for grp in gm.groups:
        e = gm.evecs[:, grp]                      # (3n, g)
        g = len(grp)
        w = lambda B: float((np.abs(B @ e) ** 2).sum() / g)  # noqa: E731
        row = {"modes": grp, "freqs_thz": [float(gm.freqs_thz[i]) for i in grp]}
        row.update({k: w(B) for k, B in rig.items()})
        tot = 0.0
        for lab in MONO_LABELS:
            per = [w(pats[(L, lab)]) for L in (0, 1)]
            row[f"{lab}@L0"], row[f"{lab}@L1"] = per
            row[lab] = per[0] + per[1]
            tot += per[0] + per[1]
            if lab != "T":
                sym = (pats[(0, lab)] + pats[(1, lab)]) / np.sqrt(2.0)
                asy = (pats[(0, lab)] - pats[(1, lab)]) / np.sqrt(2.0)
                row[f"{lab}+"] = w(sym)
                row[f"{lab}-"] = w(asy)
        row["gamma_like"] = tot
        row["folded"] = 1.0 - tot
        out.append(row)
    return out


def dominant_label(row: dict) -> str:
    """Human label for a group from its weights (descriptive only; Raman activity comes from the irreps)."""
    cands = {"acoustic": row["acoustic"], "shear": row["shear"], "breathing": row["breathing"],
             "folded": row["folded"]}
    for lab in MONO_LABELS[1:]:
        cands[lab] = row[lab]
    best = max(cands, key=cands.get)
    return f"{best} ({cands[best]:.2f})"


# ----------------------------------------------------------------------------------------------------------------
# Symmetry: irreducible representations and Raman activity
# ----------------------------------------------------------------------------------------------------------------

# Raman-active irreps (Raman tensor = symmetric rank-2 tensor ~ x^2, y^2, z^2, xy, xz, yz), standard tables.
RAMAN_ACTIVE = {
    "1": {"A"},
    "2": {"A", "B"},
    "3": {"A", "E", "E1", "E2", "1E", "2E"},
    "32": {"A1", "E"},
    "3m": {"A1", "E"},
    "-3m": {"A1g", "Eg"},
    "-6m2": {"A1'", "E'", "E''"},
}
ALL_IRREPS = {
    "32": {"A1", "A2", "E"},
    "3m": {"A1", "A2", "E"},
    "-3m": {"A1g", "A2g", "Eg", "A1u", "A2u", "Eu"},
}


# Character tables of the point groups that occur here, by rotation class (trace, det) of the 3x3 rotation matrix
# (trace and determinant are basis invariant). Real representations: the complex pair of C3 is the real 2D 'E'.
_CLASS_CHARS = {
    "1": {"A": {(3, 1): 1}},
    "2": {"A": {(3, 1): 1, (-1, 1): 1}, "B": {(3, 1): 1, (-1, 1): -1}},
    "3": {"A": {(3, 1): 1, (0, 1): 1}, "E": {(3, 1): 2, (0, 1): -1}},
    "32": {"A1": {(3, 1): 1, (0, 1): 1, (-1, 1): 1}, "A2": {(3, 1): 1, (0, 1): 1, (-1, 1): -1},
           "E": {(3, 1): 2, (0, 1): -1, (-1, 1): 0}},
    "3m": {"A1": {(3, 1): 1, (0, 1): 1, (1, -1): 1}, "A2": {(3, 1): 1, (0, 1): 1, (1, -1): -1},
           "E": {(3, 1): 2, (0, 1): -1, (1, -1): 0}},
    # D3d (untwisted 2H bilayer): E, C3, C2', i, S6, sigma_d
    "-3m": {lab: dict(zip([(3, 1), (0, 1), (-1, 1), (-3, -1), (0, -1), (1, -1)], ch)) for lab, ch in {
        "A1g": (1, 1, 1, 1, 1, 1), "A2g": (1, 1, -1, 1, 1, -1), "Eg": (2, -1, 0, 2, -1, 0),
        "A1u": (1, 1, 1, -1, -1, -1), "A2u": (1, 1, -1, -1, -1, 1), "Eu": (2, -1, 0, -2, 1, 0)}.items()},
}
_DIM = {"A": 1, "B": 1, "A1": 1, "A2": 1, "E": 2, "A1g": 1, "A2g": 1, "Eg": 2, "A1u": 1, "A2u": 1, "Eu": 2}


def reduce_characters(pointgroup: str, rotations, chars) -> dict[str, int]:
    """Multiplicity of each irrep in a (possibly reducible) set: n_G = <chi, chi_G> / <chi_G, chi_G> with
    <a, b> = sum_g a(g) b(g). For a complex-irreducible G <chi_G, chi_G> = |G|; for the real 2D 'E' of C3 (a complex
    pair) it is 2|G|, which the general formula handles. Raises unless the result is a non-negative integer
    decomposition (= the set is a valid representation)."""
    if pointgroup not in _CLASS_CHARS:
        raise KeyError(f"no character table for point group {pointgroup}")
    keys = [(int(round(np.trace(r))), int(round(np.linalg.det(r)))) for r in rotations]
    chars = np.asarray(chars)
    if np.abs(chars.imag).max() > 1e-6:
        raise ValueError(f"complex characters {chars}")
    out = {}
    for lab, tab in _CLASS_CHARS[pointgroup].items():
        n = sum(chars[k].real * tab[key] for k, key in enumerate(keys)) / sum(tab[key] ** 2 for key in keys)
        if abs(n - round(n)) > 1e-3 or round(n) < 0:
            raise ValueError(f"non-integer multiplicity {n:.4f} of {lab} in {pointgroup} (chars {np.round(chars, 3)})")
        if round(n):
            out[lab] = int(round(n))
    return out


def space_group_ops(symbols, positions, cell, symprec: float):
    """spglib operations of the cell as (cartesian rotation R_c, atom permutation perm) with g(r_i) = r_perm[i] (mod
    lattice). Raises if an operation does not map the structure onto itself within 2*symprec."""
    import spglib

    cell = np.asarray(cell, float)
    frac = np.asarray(positions, float) @ np.linalg.inv(cell)
    nums = [__import__("ase").data.atomic_numbers[s] for s in symbols]
    ds = spglib.get_symmetry((cell, frac, nums), symprec=symprec)
    lat = cell.T
    ops = []
    for R, t in zip(ds["rotations"], ds["translations"]):
        new = frac @ R.T + t
        perm = np.empty(len(frac), dtype=int)
        for i, f in enumerate(new):
            d = f - frac
            d -= np.round(d)
            dist = np.linalg.norm(d @ cell, axis=1)
            j = int(np.argmin(dist))
            if dist[j] > 2 * symprec or nums[j] != nums[i]:
                raise ValueError(f"operation does not map atom {i} onto an atom ({dist[j]:.2e} A)")
            perm[i] = j
        if len(set(perm)) != len(perm):
            raise ValueError("operation is not a permutation")
        ops.append((lat @ R @ np.linalg.inv(lat), perm))
    return ops


def symmetrize_by_ops(fc: np.ndarray, ops) -> np.ndarray:
    """Group average Phi' = (1/|G|) sum_g g.Phi with (g.Phi)[perm i, perm j] = R_c Phi[i, j] R_c^T (valid for the
    Gamma FC, whose image sums are invariant under the lattice translations in the operations)."""
    out = np.zeros_like(fc)
    for Rc, perm in ops:
        g = np.einsum("ab,ijbc,dc->ijad", Rc, fc, Rc)
        tmp = np.empty_like(fc)
        tmp[np.ix_(perm, perm)] = g
        out += tmp
    return out / len(ops)


def phonopy_unitcell(symbols, positions, cell, symprec: float):
    """Phonopy object whose supercell = primitive = the cell itself (so its force constants ARE Phi_G)."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    u = PhonopyAtoms(symbols=list(symbols), cell=np.asarray(cell), positions=np.asarray(positions))
    return Phonopy(u, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3), symprec=symprec, log_level=0)


def mode_characters(evecs_set: np.ndarray, ops) -> np.ndarray:
    """Characters chi(g) = tr(E^T D(g) E) of the space spanned by the (mass-weighted, orthonormal) columns of
    evecs_set (3n, k), for Gamma operations (R_c, perm): (D u)[perm[i]] = R_c u[i]. Mass weighting commutes with D
    because perm only maps atoms onto atoms of the same species."""
    n = evecs_set.shape[0] // 3
    out = []
    for R, perm in ops:
        tot = 0.0
        for c in range(evecs_set.shape[1]):
            u = evecs_set[:, c].reshape(n, 3)
            du = np.empty_like(u)
            du[perm] = u @ R.T
            tot += float(np.dot(evecs_set[:, c], du.ravel()))
        out.append(tot)
    return np.array(out)


def split_by_irreps(evecs_set: np.ndarray, ops, pointgroup: str, components: dict[str, int], tol: float = 1e-6):
    """Split a set holding several irreps (an accidental degeneracy) into irrep subspaces with the projectors
    P_G = chi_G(e) / <chi_G, chi_G> * sum_g chi_G(g) D(g) (the normalisation also covers the real 2D E of C3).
    Returns [(label, vectors (3n, n_G * dim_G))], orthonormal and together spanning the set. Raises if a projector
    is not idempotent within the set or the ranks do not match the decomposition."""
    n = evecs_set.shape[0] // 3
    k = evecs_set.shape[1]
    dv = []                                      # D(g) applied to every column
    for R, perm in ops:
        u = evecs_set.T.reshape(k, n, 3)
        du = np.empty_like(u)
        du[:, perm] = u @ R.T
        dv.append(du.reshape(k, 3 * n).T)
    keys = [(int(round(np.trace(R))), int(round(np.linalg.det(R)))) for R, _ in ops]
    out, total = [], 0
    for lab, mult in components.items():
        tab = _CLASS_CHARS[pointgroup][lab]
        chi = np.array([tab[key] for key in keys], float)
        coef = tab[(3, 1)] / float((chi ** 2).sum())
        m = coef * sum(c * (evecs_set.T @ d) for c, d in zip(chi, dv))     # (k, k) projector in the set basis
        m = 0.5 * (m + m.T)
        w, v = np.linalg.eigh(m)
        if np.abs(w * (1.0 - w)).max() > tol:
            raise ValueError(f"projector of {lab} is not idempotent in the set (eigenvalues {np.round(w, 6)})")
        sel = v[:, w > 0.5]
        if sel.shape[1] != mult * _DIM[lab]:
            raise ValueError(f"{lab}: projector rank {sel.shape[1]} != {mult} x {_DIM[lab]}")
        out.append((lab, evecs_set @ sel))
        total += sel.shape[1]
    if total != k:
        raise ValueError(f"irrep subspaces span {total} of {k} modes")
    return out


def irreps(symbols, positions, cell, fc_gamma: np.ndarray, symprec: float, degeneracy_tol_thz: float,
           masses=None) -> dict:
    """Irreps at Gamma, using the symmetry found at `symprec`. Returns the point group, and per degenerate set its
    frequencies, phonopy's label (None if phonopy cannot assign one) and the decomposition into irreps.
    Every set is decomposed twice: from phonopy's characters and from our own (mode_characters on the spglib
    operations); the two must agree. If phonopy's irreps code fails (it cannot name the rotations of some
    settings, e.g. P312), our own decomposition is used alone ("source": "own")."""
    ph = phonopy_unitcell(symbols, positions, cell, symprec)
    ph.force_constants = np.asarray(fc_gamma)
    pg = ph.symmetry.dataset.pointgroup if hasattr(ph.symmetry.dataset, "pointgroup") else ph.symmetry.dataset["pointgroup"]
    sg = ph.symmetry.dataset.international if hasattr(ph.symmetry.dataset, "international") else ph.symmetry.dataset["international"]
    pg = str(pg)
    m = np.asarray(ph.primitive.masses if masses is None else masses)
    gm = gamma_modes(np.asarray(fc_gamma), m, degeneracy_tol_thz)
    order = np.argsort(gm.freqs_thz, kind="stable")
    f_sorted = gm.freqs_thz[order]
    ops = space_group_ops(symbols, positions, cell, symprec)
    rots_c = [R for R, _ in ops]

    def own(s):   # s = indices in ascending-frequency order
        return reduce_characters(pg, rots_c, mode_characters(gm.evecs[:, order[s]], ops))

    try:
        ph.set_irreps([0.0, 0.0, 0.0], degeneracy_tolerance=degeneracy_tol_thz)
    except RuntimeError as e:
        source, err = "own", str(e)
    else:
        source, err = "phonopy", None
    out_sets = []
    if source == "phonopy":
        ir = ph.irreps
        labels = list(ir._ir_labels) if ir._ir_labels is not None else [None] * len(ir._degenerate_sets)
        sets = [[int(i) for i in s] for s in ir._degenerate_sets]
        for s, lab, ch in zip(sets, labels, ir.characters):
            comp = reduce_characters(pg, ir.conventional_rotations, ch)
            if lab is not None and comp != {lab: 1}:   # cross-check phonopy's own assignment
                raise ValueError(f"phonopy label {lab} but character reduction gives {comp}")
            if own(s) != comp:
                raise ValueError(f"phonopy characters give {comp}, own characters {own(s)}")
            out_sets.append({"modes": s, "freqs_thz": [float(ir.frequencies[i]) for i in s], "label": lab,
                             "components": comp})
    else:
        for s in degenerate_groups(f_sorted, degeneracy_tol_thz):
            s = sorted(int(i) for i in s)     # (argsort may permute exact ties inside a set)
            out_sets.append({"modes": s, "freqs_thz": [float(f_sorted[i]) for i in s],
                             "label": None, "components": own(s)})
    for o in out_sets:
        if sum(_DIM[k] * v for k, v in o["components"].items()) != len(o["modes"]):
            raise ValueError(f"irreps {o['components']} do not add up to the set size {len(o['modes'])}")
    return {"pointgroup": pg, "spacegroup": str(sg), "symprec": symprec, "sets": out_sets, "source": source,
            "phonopy_error": err}


def raman_active(pointgroup: str, label: str | None) -> bool | None:
    if label is None:
        return None
    if pointgroup not in RAMAN_ACTIVE:
        raise KeyError(f"no Raman table for point group {pointgroup}")
    return label in RAMAN_ACTIVE[pointgroup]


def raman_components(pointgroup: str, components: dict[str, int]) -> dict[str, bool]:
    """{irrep: Raman active} for every irrep present in a set (a set can hold an accidental A2 + E)."""
    return {k: raman_active(pointgroup, k) for k in components}


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=1, default=default) + "\n")
