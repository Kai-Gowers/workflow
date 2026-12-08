"""Correctness tests for raman_common (run from nequix/: uv run --no-sync python -m pytest ../workflow/raman/tests -q).

Synthetic tests check the linear algebra; reference tests check against phonopy itself on the DFT force constants in
FINAL_RESULTS_HEALTHY / FINAL_RESULTS_TWISTED (read only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raman_common as rc  # noqa: E402

DFT_CASES = [("healthy", "MoS2_bilayer_2H"), ("healthy", "MoS2_bilayer_3R"),
             ("dft", "MoS2_twist_m1_near0"), ("dft", "MoS2_WS2_twist_m1_near0"), ("dft", "MoS2_twist_m2_near0")]


def load_dft(source, name):
    import phonopy

    d = rc.SOURCES[source] / name
    return phonopy.load(str(d / "phonopy.yaml"), force_constants_filename=str(d / "FORCE_CONSTANTS"),
                        primitive_matrix="P", symprec=1e-3, log_level=0)


def full_fc(ph):
    from phonopy.harmonic.force_constants import compact_fc_to_full_fc

    fc = ph.force_constants
    if fc.shape[0] == fc.shape[1]:
        return np.array(fc)
    return compact_fc_to_full_fc(ph.primitive, fc)


# ------------------------------------------------------------------------------------------------ synthetic

def random_fc(n, seed=0, asr=True):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3 * n, 3 * n))
    m = a @ a.T / (3 * n)
    fc = rc.to_tensor(m)
    if asr:
        fc, _ = rc.asr_symmetrize(fc)
    return fc


def test_matrix_tensor_roundtrip():
    rng = np.random.default_rng(1)
    fc = rng.normal(size=(5, 5, 3, 3))
    assert np.array_equal(rc.to_tensor(rc.to_matrix(fc)), fc)
    m = rc.to_matrix(fc)
    assert m[3 * 2 + 1, 3 * 4 + 0] == fc[2, 4, 1, 0]


def test_asr_symmetrize_properties():
    rng = np.random.default_rng(2)
    fc = rng.normal(size=(7, 7, 3, 3))           # neither symmetric nor ASR
    out, info = rc.asr_symmetrize(fc)
    m = rc.to_matrix(out)
    assert np.abs(m - m.T).max() < 1e-10
    assert np.abs(out.sum(axis=1)).max() < 1e-10   # sum_j Phi[i, j] = 0
    out2, info2 = rc.asr_symmetrize(out)           # idempotent
    assert np.abs(out2 - out).max() < 1e-10 and info2["change_max"] < 1e-10


def test_asr_projection_is_orthogonal():
    """The result must be the closest valid FC: (input - output) orthogonal to every valid FC."""
    rng = np.random.default_rng(3)
    fc = rng.normal(size=(4, 4, 3, 3))
    out, _ = rc.asr_symmetrize(fc)
    diff = rc.to_matrix(fc - out)
    for s in range(5):
        v = rc.to_matrix(random_fc(4, seed=10 + s))
        assert abs((diff * v).sum()) < 1e-9


def test_gamma_modes_units_and_acoustic():
    fc = random_fc(6, seed=4)
    masses = np.array([95.95, 32.06, 32.06, 95.95, 32.06, 32.06])
    gm = rc.gamma_modes(fc, masses)
    assert np.allclose(gm.evecs.T @ gm.evecs, np.eye(18), atol=1e-12)
    assert np.sum(np.abs(gm.freqs_thz) < 1e-5) == 3        # 3 acoustic zeros from the ASR
    # eigen-equation in the original units
    to_thz, _ = rc.units()
    m = np.repeat(masses, 3)
    d = rc.to_matrix(fc) / np.sqrt(np.outer(m, m))
    k = int(np.argmax(gm.freqs_thz))
    lam = (gm.freqs_thz[k] / to_thz) ** 2
    assert np.allclose(d @ gm.evecs[:, k], lam * gm.evecs[:, k], atol=1e-10)


def test_degenerate_groups():
    f = np.array([3.0, 1.0, 1.0005, 2.0, 1.0009, 5.0])
    assert rc.degenerate_groups(f, 1e-3) == [[1, 2, 4], [3], [0], [5]]


# ------------------------------------------------------------------------------------------------ reference data

@pytest.mark.parametrize("source,name", DFT_CASES)
def test_gamma_fc_two_routes_and_phonopy_freqs(source, name):
    ph = load_dft(source, name)
    g1 = rc.gamma_fc_from_phonopy(ph)
    g2 = rc.gamma_fc_by_image_sum(full_fc(ph), ph.primitive.s2p_map, ph.primitive.p2s_map)
    assert np.abs(g1 - g2).max() < 1e-8 * max(1.0, np.abs(g1).max())
    # an explicit supercell fold (the route used for the model check) must agree too
    g3 = rc.gamma_fc_fold_supercell(full_fc(ph), ph.supercell.positions, ph.primitive.positions, ph.primitive.cell)
    assert np.abs(g1 - g3).max() < 1e-8 * max(1.0, np.abs(g1).max())
    # my eigen-solver reproduces phonopy's own Gamma frequencies (no ASR applied: same input)
    gm = rc.gamma_modes(g1, ph.primitive.masses)
    ph.run_qpoints([[0, 0, 0]])
    f_ph = np.sort(ph.get_qpoints_dict()["frequencies"][0])
    assert np.abs(np.sort(gm.freqs_thz) - f_ph).max() < 1e-6


@pytest.mark.parametrize("source,name", DFT_CASES)
def test_basis_orthonormal_and_complete(source, name):
    ph = load_dft(source, name)
    dec = rc.decompose(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell)
    masses = np.asarray(ph.primitive.masses)
    pats = rc.layer_patterns(dec, masses)
    B = np.vstack([pats[k] for k in sorted(pats)])
    assert B.shape[0] == 18
    assert np.allclose(B @ B.T, np.eye(18), atol=1e-12)
    rig = rc.bilayer_rigid_patterns(dec, masses)
    R = np.vstack([rig[k] for k in ("acoustic", "shear", "breathing")])
    assert R.shape[0] == 6 and np.allclose(R @ R.T, np.eye(6), atol=1e-12)
    # rigid basis spans exactly the two layer translations
    T = np.vstack([pats[(0, "T")], pats[(1, "T")]])
    P_T = T.T @ T
    assert np.allclose(P_T @ R.T, R.T, atol=1e-12)
    # weights: every group sums to 1 over the exhaustive categories; each basis vector is fully distributed
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    gm = rc.gamma_modes(fc, masses)
    rows = rc.character(gm, dec)
    for r in rows:
        tot = r["acoustic"] + r["shear"] + r["breathing"] + r["E'"] + r["E''"] + r["A1'"] + r["A2''"] + r["folded"]
        assert abs(tot - 1.0) < 1e-10
        assert -1e-12 <= r["folded"] <= 1 + 1e-12
        for lab in ("E'", "E''", "A1'", "A2''"):
            assert abs(r[f"{lab}+"] + r[f"{lab}-"] - r[lab]) < 1e-10
    sizes = np.array([len(r["modes"]) for r in rows])
    assert abs((sizes * np.array([r["shear"] for r in rows])).sum() - 2.0) < 1e-10
    assert abs((sizes * np.array([r["breathing"] for r in rows])).sum() - 1.0) < 1e-10
    assert abs((sizes * np.array([r["A1'"] for r in rows])).sum() - 2.0) < 1e-10


@pytest.mark.parametrize("source,name,n", [("healthy", "MoS2_bilayer_2H", 6), ("healthy", "MoS2_bilayer_3R", 6),
                                           ("dft", "MoS2_twist_m1_near0", 42), ("dft", "MoS2_twist_m2_near0", 114),
                                           ("dft", "MoS2_WS2_twist_m1_near0", 42)])
def test_decompose_counts(source, name, n):
    ph = load_dft(source, name)
    dec = rc.decompose(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell)
    assert len(dec.layer) == n
    assert (dec.layer == 0).sum() == (dec.layer == 1).sum() == n // 2
    for L in (0, 1):
        assert ((dec.layer == L) & (dec.site == "M")).sum() == n // 6
    assert dec.z_metal[1] - dec.z_metal[0] > 5.0          # MoS2 interlayer metal spacing ~ 6 A
    if "WS2" in name:
        assert dec.species == (("Mo", "S"), ("W", "S")) or dec.species == (("W", "S"), ("Mo", "S"))


def test_2h_bilayer_known_modes():
    """Untwisted 2H MoS2 bilayer (D3d): textbook assignments must come out."""
    ph = load_dft("healthy", "MoS2_bilayer_2H")
    dec = rc.decompose(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell)
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    gm = rc.gamma_modes(fc, ph.primitive.masses)
    rows = rc.character(gm, dec)
    ir = rc.irreps(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell, fc, 1e-3, 1e-3)
    assert ir["pointgroup"] == "-3m"
    by_f = {round(s["freqs_thz"][0], 3): s["label"] for s in ir["sets"]}
    shear = max(rows, key=lambda r: r["shear"])
    breath = max(rows, key=lambda r: r["breathing"])
    assert len(shear["modes"]) == 2 and shear["shear"] > 0.99
    assert len(breath["modes"]) == 1 and breath["breathing"] > 0.99
    assert by_f[round(shear["freqs_thz"][0], 3)] == "Eg"
    assert by_f[round(breath["freqs_thz"][0], 3)] == "A1g"
    # the in-phase out-of-plane chalcogen mode (bulk A1g ~ 405 cm-1) is A1g and Raman active; out-of-phase is A2u
    a1 = sorted([r for r in rows if r["A1'"] > 0.9], key=lambda r: r["freqs_thz"][0])
    assert len(a1) == 2
    labs = {by_f[round(r["freqs_thz"][0], 3)] for r in a1}
    assert labs == {"A1g", "A2u"}
    for r in a1:
        lab = by_f[round(r["freqs_thz"][0], 3)]
        # 2H: inversion maps Xt(L0) -> Xb(L1) and u -> -u, so gerade needs u(Xb,L1) = -u(Xt,L0); with the A1' pattern
        # (Xt +1, Xb -1) in each layer that is the same coefficient in both layers -> A1g = A1'+ (derivation in README)
        assert (r["A1'+"] > 0.9) == (lab == "A1g")
    assert all(r["folded"] < 1e-10 for r in rows)          # primitive cell: nothing is folded


def test_twisted_m1_symmetry_and_rigid_modes():
    ph = load_dft("dft", "MoS2_twist_m1_near0")
    dec = rc.decompose(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell)
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    gm = rc.gamma_modes(fc, ph.primitive.masses)
    rows = rc.character(gm, dec)
    ir = rc.irreps(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell, fc, 1e-3, 1e-3)
    assert ir["pointgroup"] == "32"
    assert {s["label"] for s in ir["sets"] if s["label"]} <= rc.ALL_IRREPS["32"]
    breath = max(rows, key=lambda r: r["breathing"])
    assert breath["breathing"] > 0.95 and len(breath["modes"]) == 1
    assert any(r["folded"] > 0.5 for r in rows)            # the moire cell must contain zone-folded modes


@pytest.mark.parametrize("source,name,pg", [("dft", "MoS2_twist_m2_near0", "32"), ("dft", "MoS2_WS2_twist_m1_near0", "3"),
                                            ("healthy", "MoS2_bilayer_3R", "3m"), ("dft", "MoS2_twist_m1_near0", "32")])
def test_irreps_character_reduction(source, name, pg):
    """Every set decomposes into integer irreps; phonopy's labels (checked inside rc.irreps) agree with the reduction;
    the mode count per irrep matches the mechanical representation (Gamma_mech = sum over orbits)."""
    ph = load_dft(source, name)
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    ir = rc.irreps(ph.primitive.symbols, ph.primitive.positions, ph.primitive.cell, fc, 1e-3, 1e-3)
    assert ir["pointgroup"] == pg
    total = {}
    for s in ir["sets"]:
        for k, v in s["components"].items():
            total[k] = total.get(k, 0) + v
    assert sum(rc._DIM[k] * v for k, v in total.items()) == 3 * len(ph.primitive)
    # independent count: characters of the full mechanical representation chi(g) = (#atoms fixed by g) * tr(R_cart)
    import spglib
    cell = (ph.primitive.cell, ph.primitive.scaled_positions, ph.primitive.numbers)
    ds = spglib.get_symmetry(cell, symprec=1e-3)
    rots, chars = [], []
    lat = ph.primitive.cell.T
    for R, t in zip(ds["rotations"], ds["translations"]):
        new = ph.primitive.scaled_positions @ R.T + t
        d = new - ph.primitive.scaled_positions
        d -= np.round(d)
        fixed = int((np.linalg.norm(d @ ph.primitive.cell, axis=1) < 1e-2).sum())
        rots.append(R)
        chars.append(fixed * np.trace(lat @ R @ np.linalg.inv(lat)))
    assert rc.reduce_characters(pg, rots, np.array(chars, complex)) == total


def test_reduce_characters_d3_example():
    rots = [np.eye(3), *[np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])] * 2, *[np.diag([1, -1, -1])] * 3]
    assert rc.reduce_characters("32", rots, np.array([3, 0, 0, -1, -1, -1], complex)) == {"A2": 1, "E": 1}
    with pytest.raises(ValueError):
        rc.reduce_characters("32", rots, np.array([2, 0, 0, 0, 0, 0], complex))
    # C3: real E has <chi_E, chi_E> = 2|G|; the acoustic set (x, y, z) = A + E
    rots3 = [np.eye(3), np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]]), np.array([[-1, 1, 0], [-1, 0, 0], [0, 0, 1]])]
    assert rc.reduce_characters("3", rots3, np.array([3, 0, 0], complex)) == {"A": 1, "E": 1}


@pytest.mark.parametrize("source,name", [("dft", "MoS2_twist_m2_near0"), ("healthy", "MoS2_bilayer_2H"),
                                         ("dft", "MoS2_WS2_twist_m1_near0")])
def test_symmetrize_by_ops(source, name):
    ph = load_dft(source, name)
    p = ph.primitive
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    ops = rc.space_group_ops(p.symbols, p.positions, p.cell, 1e-3)
    assert len(ops) == {"MoS2_twist_m2_near0": 6, "MoS2_bilayer_2H": 12, "MoS2_WS2_twist_m1_near0": 3}[name]
    sym = rc.symmetrize_by_ops(fc, ops)
    # DFT FCs are already symmetric (phonopy FC_SYMMETRY + space-group symmetrization) -> tiny change
    assert np.abs(sym - fc).max() < 1e-3 * np.abs(fc).max()
    # result is invariant under every operation, idempotent, and keeps the ASR
    for Rc, perm in ops:
        g = np.einsum("ab,ijbc,dc->ijad", Rc, sym, Rc)
        t = np.empty_like(sym)
        t[np.ix_(perm, perm)] = g
        assert np.abs(t - sym).max() < 1e-10
    assert np.abs(rc.symmetrize_by_ops(sym, ops) - sym).max() < 1e-10
    assert np.abs(sym.sum(axis=1)).max() < 1e-9
    # breaking the symmetry by noise and re-symmetrizing restores exact degeneracies
    rng = np.random.default_rng(0)
    noisy = fc + 1e-3 * rc.to_tensor((lambda a: a + a.T)(rng.normal(size=(3 * len(p), 3 * len(p)))))
    noisy, _ = rc.asr_symmetrize(noisy)
    ir = rc.irreps(p.symbols, p.positions, p.cell, rc.symmetrize_by_ops(noisy, ops), 1e-3, 1e-4)
    assert all(s["components"] for s in ir["sets"])


@pytest.mark.parametrize("source,name", [("dft", "MoS2_twist_m1_near0"), ("healthy", "MoS2_bilayer_2H"),
                                         ("dft", "MoS2_WS2_twist_m1_near0")])
def test_irreps_own_fallback_matches_phonopy(source, name, monkeypatch):
    """Our own characters (used alone when phonopy's irreps code fails, e.g. for P312 cells) give the same sets and
    decompositions as phonopy's path (which itself already cross-checks against them set by set)."""
    import phonopy

    ph = load_dft(source, name)
    p = ph.primitive
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    fc, _ = rc.asr_symmetrize(rc.symmetrize_by_ops(fc, rc.space_group_ops(p.symbols, p.positions, p.cell, 1e-3)))
    ref = rc.irreps(p.symbols, p.positions, p.cell, fc, 1e-3, 1e-6)
    assert ref["source"] == "phonopy"

    def boom(*a, **k):
        raise RuntimeError("Rotation symbols not found.")

    monkeypatch.setattr(phonopy.Phonopy, "set_irreps", boom)
    own = rc.irreps(p.symbols, p.positions, p.cell, fc, 1e-3, 1e-6)
    assert own["source"] == "own" and own["pointgroup"] == ref["pointgroup"]
    assert [s["modes"] for s in own["sets"]] == [s["modes"] for s in ref["sets"]]
    assert [s["components"] for s in own["sets"]] == [s["components"] for s in ref["sets"]]


def test_split_by_irreps_recovers_irrep_subspaces():
    """Mix an A1 mode and an E pair of the D3 m1 cell (as an accidental degeneracy would) by a random rotation; the
    projection split must return exactly the original A1 and E subspaces."""
    ph = load_dft("dft", "MoS2_twist_m1_near0")
    p = ph.primitive
    ops = rc.space_group_ops(p.symbols, p.positions, p.cell, 1e-3)
    fc, _ = rc.asr_symmetrize(rc.gamma_fc_from_phonopy(ph))
    fc, _ = rc.asr_symmetrize(rc.symmetrize_by_ops(fc, ops))
    ir = rc.irreps(p.symbols, p.positions, p.cell, fc, 1e-3, 1e-6)
    gm = rc.gamma_modes(fc, np.asarray(p.masses), 1e-6)
    order = np.argsort(gm.freqs_thz, kind="stable")
    a1 = next(s for s in ir["sets"] if s["components"] == {"A1": 1} and s["freqs_thz"][0] > 1.0)
    e = next(s for s in ir["sets"] if s["components"] == {"E": 1} and s["freqs_thz"][0] > 1.0)
    va, ve = gm.evecs[:, order[a1["modes"]]], gm.evecs[:, order[e["modes"]]]
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    mixed = np.hstack([va, ve]) @ q
    parts = dict(rc.split_by_irreps(mixed, ops, "32", {"A1": 1, "E": 1}))
    assert np.allclose(parts["A1"] @ parts["A1"].T, va @ va.T, atol=1e-8)
    assert np.allclose(parts["E"] @ parts["E"].T, ve @ ve.T, atol=1e-8)
