#!/usr/bin/env python3
"""Coworker bundle tmd48_bare_pbe_subtract_v4 (2026-11-30): the bare-PBE set behind the v7 default model.

Thin wrapper around scripts/export_bare_pbe_subtract_dataset.py (imported, not edited). Same layout, same 48 names,
same split, same label protocol as v3. What the wrapper changes:
  * README: the auto-generated force-constants paragraph only knows "plain" / "hiphive"; for the 42 bilayers rebuilt
    from the LREAL=.FALSE. references (lrealf promotion 2026-11-29, bare-subtract rebuild a17aec5) the correction is
    invariance projection (28) or hiphive (14 tellurides), per FINAL_RESULTS_BARE_PBE_SUBTRACT/no_dip_correction.csv.
    DFT-settings paragraph gains LREAL / EDIFF; a v4 changelog section is appended.
  * materials.csv: force_constants_source of the 42 from no_dip_correction.csv (summary.csv's hiphive flag is stale for
    them, see that dir's README addendum); SHA256SUMS and the zip are rewritten afterwards.

    cd ../nequix && srun ... uv run python ../workflow/scripts/export_bare_pbe_subtract_dataset_v4.py
"""
import csv
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_bare_pbe_subtract_dataset as e  # noqa: E402

NAME = "tmd48_bare_pbe_subtract_v4"
NODIP = e.SOURCE / "no_dip_correction.csv"
E8_CELLS = ["MoS2_bilayer_3R", "WS2_bilayer_3R", "MoTe2_bilayer_3R", "WTe2_bilayer_2H", "WTe2_bilayer_3R",
            "MoSe2_MoTe2_2H", "MoTe2_WSe2_3R"]
SOURCE_LABEL = {"invariance_projection": "invariance-projection", "hiphive": "hiphive-refit"}


def nodip():
    return {r["material"]: r for r in csv.DictReader(NODIP.open())}


def fc_paragraph(nd):
    n_proj = sum(r["fc_correction"] == "invariance_projection" for r in nd.values())
    n_hip = sum(r["fc_correction"] == "hiphive" for r in nd.values())
    assert len(nd) == 42 and n_proj + n_hip == 42, (len(nd), n_proj, n_hip)
    return f"""Force constants: plain phonopy (`FC_SYMMETRY = .TRUE.`) on the bare FORCE_SETS, then one correction so that
no frequency is negative anywhere (`force_constants_source` in `materials.csv`):

- **42 bilayers** (rebuilt in v4): every plain bare FC kept a shallow near-Γ flexural (ZA) dip (−0.0002…−0.065 THz).
  {n_proj} are cleaned by an **invariance projection** (translational + rotational + Huang sum rules imposed by a
  least-change projection of the full FC matrix, no cutoff; the Γ shear and breathing frequencies are exactly those of
  the plain FC). The {n_hip} tellurides, where the projection deepens the dip, use a **hiphive** rotational-sum-rule
  fit instead, at the cutoff (auto / 6.32 / 6.7 Å) that best preserves the plain Γ shear and breathing modes; this
  costs on average +0.03 THz on the Γ shear and −0.06 THz on the breathing mode relative to the plain FC.
- **6 monolayers** (unchanged from v3): plain phonopy for WS2, WSe2, WTe2; hiphive refit for MoS2, MoSe2, MoTe2.

All 42 bilayers were checked densely: near-Γ scan in 12 directions × 400 points out to |q| = 0.08 plus a 192×192 mesh,
minimum ≥ −1e-5 THz. `FORCE_SETS` is always the untouched (subtracted) force data, so you can refit yourself.
"""


def build_readme(orig_readme):
    nd = nodip()

    def readme(n_mat, n_frames, n_hiphive, forced, full):
        t = orig_readme(n_mat, n_frames, n_hiphive, forced, full)
        i, j = t.index("Force constants: plain phonopy"), t.index("so you can refit yourself.\n")
        t = t[:i] + fc_paragraph(nd) + t[j + len("so you can refit yourself.\n"):]
        old = "Phonons: 0.01 Å displacements in 4×4×1"
        assert old in t
        t = t.replace(old, "Phonon supercell statics: `LREAL = .FALSE.` for the 42 bilayers (v4; see below), `LREAL = Auto` for\n"
                           f"the 6 monolayers, and `EDIFF = 1e-8` for 7 bilayers ({', '.join(E8_CELLS)}).\n"
                           "Phonons: 0.01 Å displacements in 4×4×1")
        old = "fine-tuned model lands near 0.05 THz and the pretrained one near 0.15."
        assert old in t
        t = t.replace(old, "fine-tuned model lands near 0.03 THz (v4 references, DFT geometry, D3 added back at inference\n"
                           "on both sides; 0.05 on the v3 references) and the pretrained one near 0.15.")
        t = t.replace("# 48-material Mo/W TMD phonon dataset — bare PBE by explicit D3 subtraction",
                      "# 48-material Mo/W TMD phonon dataset — bare PBE by explicit D3 subtraction (v4)")
        return t + V4_SECTION.replace("{E8}", ", ".join(E8_CELLS))
    return readme


V4_SECTION = """
## v4 (2026-11-30): the 42 bilayers re-referenced with LREAL = .FALSE.

Same 48 names, same geometries, same split, same labels and training protocol as `tmd48_bare_pbe_subtract_v3`.
What changed:

- **Why.** The v3 bilayer statics used VASP's default real-space projection (`LREAL = Auto`). Comparing against
  small-cell Γ-point phonon probes run with tight settings showed this was the sole cause of a systematic error in the
  interlayer modes: Γ shear modes up to +0.3 THz too stiff (mean |error| vs probe 0.14 THz, breathing 0.10), and
  intralayer optical modes shifted by 0.02–0.16 THz. All 42 bilayer supercell statics were rerun with only
  `LREAL = .FALSE.` changed. Seven cells ({E8}) were
  additionally rerun at `EDIFF = 1e-8`: at 1e-6 a small coherent SCF force error summed over the other layer's atoms
  and softened the interlayer zz block (WS2_bilayer_3R breathing mode 0.75 → 0.96 THz vs probe 0.97).
  After the redo, the PBE+D3 Γ shear / breathing frequencies agree with the probes to 0.020 / 0.017 THz mean |error|.
- **Every file of the 42 bilayers is new**: `materials/<name>/*`, their frames in `displacements.extxyz` (energies,
  forces, stresses from the new statics), their rows in `equilibrium.extxyz` (the force-constant label changed; the
  energy / stress label comes from the unchanged relaxation, and forces = −F_D3(eq) depend only on the geometry, so
  those are as in v3) and `materials.csv`. Geometries (POSCAR, supercells, displacements) are unchanged. The 6
  monolayers are byte-identical to v3.
- **Force-constant correction** changed from "plain or hiphive" to "projection or hiphive" for the bilayers, under a
  stricter no-negative-frequency check; see "How bare PBE was obtained".
- The PBE+D3 parent bundle `tmd48_phonon_dataset_v1` is older still (LREAL = Auto, and the 16 pre-refinement cells).
"""


def main():
    e.readme = build_readme(e.readme)
    sys.argv = [sys.argv[0], "--name", NAME] + sys.argv[1:]
    e.main()

    out = e.ROOT / "share" / NAME
    nd = nodip()
    rows = list(csv.DictReader((out / "materials.csv").open()))
    for r in rows:
        if r["material"] in nd:
            r["force_constants_source"] = SOURCE_LABEL[nd[r["material"]]["fc_correction"]]
    with (out / "materials.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out / "SHA256SUMS").open("w") as fh:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n")
    zip_path = out.with_suffix(".zip")
    zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, Path(out.name) / p.relative_to(out))
    from collections import Counter
    print("force_constants_source:", dict(Counter(r["force_constants_source"] for r in rows)))
    print(f"final zip: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
