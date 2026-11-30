#!/usr/bin/env python3
"""Registry x gap scan, production design (2026-11-30): C3-irreducible 6x6 registries x a denser gap set.

Thin wrapper around scripts/registry_gap_scan.py (imported, not edited): same POSCAR source (FINAL_RESULTS_HEALTHY,
PBE+D3 equilibrium cells), same host-local templates (common/staticpoint_templates_registry_scan: bare PBE,
grid-tight, ISYM=0, ISIF=2), same resumable one-job-per-bilayer bat and scan.json. Only the configuration list and
the run root differ.

Why a new design (pilot = 4x4 grid x dz {-0.3, 0, +0.3} + breathing, 53 configs, bilayer_examples_registry_scan/):
  * Under the C3 symmetry of the sliding landscape the 4x4 grid has only 5 distinct registries (2/3 of the dz=0
    rows were symmetry copies). The 6x6 grid has 14 orbits: (0,0), (1/3,1/3), (2/3,2/3) + 11 three-fold orbits.
    POSCARs are 60-degree cells, so the C3 action on the fractional shift is (u, v) -> (-u-v, u) (mod 1).
    One representative per orbit (lexicographically smallest grid index).
  * Gap: the pilot v6 model came out with an over-stiff breathing mode, and the DFT side of that comparison was a
    3-point parabola at +-0.15 A that the pilot README calls not diagnostic. Here every registry gets
    dz {-0.3, -0.1, 0, +0.1, +0.3, +0.6} A: +-0.1 pins the gap curvature at every registry, +0.6 covers the opened
    local gap of high-energy (AA-like) moire regions. Breathing tail at (0,0): {-0.5, -0.15, +0.15, +0.5, +1.0}.
  => 14 x 6 + 5 = 89 configs per bilayer (pilot: 53, 37-74 min on 2 nodes -> expect ~1-2.5 h).

Scope: all 42 TMD bilayers (v5/v7 split manifests), the 4 pilot bilayers included so the dataset is uniform. The
6 held-out bilayers are scanned but must stay out of any split-model training set (augmentation/holdout rule);
they are for the all-48 deployment model only.

  python3 scripts/registry_gap_scan6.py --all --dry-run
  python3 scripts/registry_gap_scan6.py --all --submit
  python3 scripts/registry_gap_scan6.py --all --status
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry_gap_scan as rgs  # noqa: E402

GRID = 6
DZ = [-0.3, -0.1, 0.0, 0.1, 0.3, 0.6]
BREATHING = [-0.5, -0.15, 0.15, 0.5, 1.0]
OUT_ROOT = rgs.WORKFLOW_ROOT / "bilayer_examples_registry_scan6"


def c3_orbit_representatives(n):
    """One (i, j) per orbit of (i, j) -> (-i-j, i) mod n on the n x n grid."""
    seen, reps = set(), []
    for i in range(n):
        for j in range(n):
            if (i, j) in seen:
                continue
            orbit, p = [], (i, j)
            while p not in orbit:
                orbit.append(p)
                p = ((-p[0] - p[1]) % n, p[0] % n)
            seen.update(orbit)
            reps.append((min(orbit), len(orbit)))
    return reps


def irreducible_configs(grid, dz_list, breathing):
    out = []
    for (i, j), _ in c3_orbit_representatives(grid):
        for dz in dz_list:
            out.append((i / grid, j / grid, dz))
    for dz in breathing:
        if (0.0, 0.0, dz) not in out:
            out.append((0.0, 0.0, dz))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--materials", nargs="+")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    reps = c3_orbit_representatives(GRID)
    assert len(reps) == 14 and sum(m for _, m in reps) == GRID * GRID, reps
    # route the imported builder to this design (module globals are looked up at call time)
    rgs.OUT_ROOT = OUT_ROOT
    rgs.configs = lambda grid, dz_list, breathing: irreducible_configs(grid, dz_list, breathing)

    names = rgs.PILOT if a.pilot else rgs.tmd_bilayers() if a.all else a.materials
    missing = [n for n in names if not (rgs.RESULTS / n / "POSCAR").exists()]
    if missing:
        sys.exit(f"no FINAL_RESULTS_HEALTHY POSCAR for: {missing}")
    if a.status:
        rgs.status(names)
        return
    print(f"{len(names)} bilayers x {len(irreducible_configs(GRID, DZ, BREATHING))} configs; orbits (rep, size): {reps}")
    for name in names:
        out = rgs.build(name, GRID, DZ, BREATHING, a.dry_run)
        if out is not None and a.submit:
            rgs.submit(out)


if __name__ == "__main__":
    main()
