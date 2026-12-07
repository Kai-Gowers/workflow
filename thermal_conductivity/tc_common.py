"""Shared paths, parameter files and provenance helpers for the thermal-conductivity pipeline.

Pure stdlib + numpy so it imports in both environments (workflow conda env with phono3py, nequix uv env).
Nothing here writes outside workflow/thermal_conductivity/.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

TC_ROOT = Path(__file__).resolve().parent
WORKFLOW_ROOT = TC_ROOT.parent
TWIST_ROOT = WORKFLOW_ROOT.parent
NEQUIX_ROOT = TWIST_ROOT / "nequix"
RUNS = TC_ROOT / "runs"
RESULTS = TC_ROOT / "results"

# Read-only input sources (see README "Inputs").
SOURCES = {
    "builder": WORKFLOW_ROOT / "twisted" / "structures",
    "dft": WORKFLOW_ROOT / "FINAL_RESULTS_TWISTED",
    "healthy": WORKFLOW_ROOT / "FINAL_RESULTS_HEALTHY",
}

# production twisted model since 2026-12-06 (v7_cotrain_regonly_mae); the earlier v5 default was deleted in the 2026-12-06 cleanup
DEFAULT_MODEL = "checkpoints/nequix-healthy-2d-pft-v7-tmd-lrealf-cotrain-registry-only-maeextra-omat-baresub-e20.nqx"  # relative to nequix/
METALS = ("Mo", "W")
EV_A3_TO_GPA = 160.21766208


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def tag_dir(path: str | Path) -> Path:
    """Accept runs/<run_id>/<tag> (absolute or relative to cwd or to TC_ROOT)."""
    p = Path(path)
    for cand in (p, Path.cwd() / p, TC_ROOT / p, RUNS / p):
        if (cand / "params.json").exists():
            return cand.resolve()
    raise FileNotFoundError(f"no params.json under {path} (expected runs/<run_id>/<tag>/)")


def results_dir(td: Path) -> Path:
    td = Path(td).resolve()
    return RESULTS / td.parent.name / td.name


def git_info(repo: Path, rel_path: str | Path | None = None) -> dict:
    """HEAD commit, dirty flag, and the last commit touching rel_path (if given)."""

    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return ""

    out = {"repo": str(repo), "head": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    if rel_path is not None:
        out["path"] = str(rel_path)
        out["path_last_commit"] = run("log", "-1", "--format=%H", "--", str(rel_path))
    return out


def sha256(path: Path, limit_mb: int = 2048) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def positions_digest(pos: np.ndarray) -> str:
    """Rounded-position hash used to check supercell identity across the two environments."""
    return hashlib.sha256(np.round(np.asarray(pos, float), 6).tobytes()).hexdigest()[:16]


def interlayer_metal_dz(symbols, positions) -> float:
    """z distance between the mean metal planes of the two layers (A)."""
    z = np.asarray(positions)[:, 2]
    m = np.array([s in METALS for s in symbols])
    zm = z[m]
    mid = 0.5 * (z.min() + z.max())
    lo, hi = zm[zm < mid], zm[zm >= mid]
    if len(lo) == 0 or len(hi) == 0:
        raise ValueError("could not split metals into two layers")
    return float(hi.mean() - lo.mean())


def material_of(name: str, twist_json: dict | None) -> str:
    """Bilayer material key: 'MoS2' (homobilayer) or 'MoS2_WS2' (heterobilayer)."""
    if twist_json and twist_json.get("material"):
        return twist_json["material"]
    if "_twist_" in name:
        return name.split("_twist_")[0]
    if "_bilayer_" in name:
        return name.split("_bilayer_")[0]
    parts = name.split("_")
    if parts[-1] in ("3R", "2H", "AB", "BA", "TM_H", "TM_H2") and len(parts) >= 3:
        return "_".join(parts[:-1])
    return name


def thickness_reference(material: str) -> tuple[Path, float]:
    """Fixed per-material bilayer thickness t = 2 x interlayer metal-metal z distance of the untwisted 3R
    bilayer (FINAL_RESULTS_HEALTHY), i.e. two bulk-like layer periods. Same t at every twist angle."""
    from ase.io import read

    healthy = SOURCES["healthy"]
    for cand in (f"{material}_bilayer_3R", f"{material}_3R"):
        p = healthy / cand / "POSCAR"
        if p.exists():
            a = read(p, format="vasp")
            return p, 2.0 * interlayer_metal_dz(a.get_chemical_symbols(), a.get_positions())
    raise FileNotFoundError(f"no 3R reference bilayer for {material} in {healthy}")
