#!/usr/bin/env python3
"""Two-step start for heteropolar lrealf_ml relaxations (LDIPOL SCF divergence fix).

graphene_BN_AB (job 63042717) diverged in its very first SCF: LDIPOL/IDIPOL=3 switched on
from random wavefunctions -> dipole correction built from a garbage density -> runaway
("Sub-Space-Matrix is not hermitian", E -> -250 eV, MPI_Abort).

Fix, applied per material dir (campaign-local; shared templates untouched):
  step 1  INCAR.pre : same INCAR, NSW=0, no LDIPOL/IDIPOL, LWAVE/LCHARG=.TRUE.
  step 2  INCAR     : original + ISTART=1, ICHARG=1, DIPOL = slab centre, AMIX=0.2
The bat runs both steps in one job. Failed-run outputs are moved to failed_<jobid>/.

Usage: python3 scripts/lrealf_multilayer/dipole_twostep.py <dir> [<dir> ...]
"""
import re
import shutil
import sys
from pathlib import Path

OUTPUTS = ["CHG", "CHGCAR", "CONTCAR", "DOSCAR", "EIGENVAL", "IBZKPT", "OSZICAR", "OUTCAR",
           "PCDAT", "REPORT", "vaspout.h5", "vasprun.xml", "WAVECAR", "XDATCAR"]


def slab_centre_z(poscar: Path) -> float:
    lines = poscar.read_text().splitlines()
    natoms = sum(int(x) for x in lines[6].split())
    assert lines[7].strip().lower().startswith("d"), "expect Direct coordinates"
    z = [float(lines[8 + i].split()[2]) for i in range(natoms)]
    return 0.5 * (min(z) + max(z))


def set_tag(text, tag, value):
    """Replace/remove `TAG = ...` line; append if missing and value given."""
    pat = re.compile(rf"^\s*{tag}\s*=.*$\n?", re.M)
    if value is None:
        return pat.sub("", text)
    line = f"{tag} = {value}\n"
    return pat.sub(line, text, count=1) if pat.search(text) else text.rstrip("\n") + "\n" + line


def patch(d: Path) -> None:
    incar = (d / "INCAR").read_text()
    if "dipole_twostep" in incar:
        print(f"{d.name}: already patched, skipping")
        return
    # archive failed-run outputs
    present = [f for f in OUTPUTS + [p.name for p in d.glob("slurm-*.out")] if (d / f).exists()]
    if present:
        jid = (d / "latest_job_id").read_text().strip() if (d / "latest_job_id").exists() else "old"
        arch = d / f"failed_{jid}"
        arch.mkdir(exist_ok=True)
        for f in present:
            shutil.move(str(d / f), arch / f)
        shutil.copy(d / "INCAR", arch / "INCAR")

    pre = incar
    for t in ("LDIPOL", "IDIPOL", "DIPOL"):
        pre = set_tag(pre, t, None)
    pre = set_tag(pre, "NSW", "0")
    pre = set_tag(pre, "IBRION", "-1")
    pre = set_tag(pre, "LWAVE", ".TRUE.")
    pre = set_tag(pre, "LCHARG", ".TRUE.")
    pre += "# dipole_twostep step 1: SCF only, no dipole correction -> WAVECAR/CHGCAR\n"
    (d / "INCAR.pre").write_text(pre)

    zc = slab_centre_z(d / "POSCAR")
    main = incar
    main += ("# dipole_twostep step 2: restart from step-1 WAVECAR/CHGCAR, explicit slab centre,\n"
             "# gentler mixing (fix for LDIPOL SCF divergence from random start, job 63042717)\n")
    main = set_tag(main, "ISTART", "1")
    main = set_tag(main, "ICHARG", "1")
    main = set_tag(main, "DIPOL", f"0.5 0.5 {zc:.6f}")
    main = set_tag(main, "AMIX", "0.2")
    (d / "INCAR").write_text(main)

    bat = (d / "bat").read_text()
    srun = re.search(r"^srun .*vasp_std[ \t]*$", bat, re.M).group(0)
    two = (
        "# dipole_twostep: step 1 (no LDIPOL, SCF only) then step 2 (relax with LDIPOL)\n"
        "cp INCAR INCAR.main\n"
        "cp INCAR.pre INCAR\n"
        f"{srun} || {{ cp INCAR.main INCAR; exit 1; }}\n"
        "mkdir -p pre && cp OUTCAR OSZICAR vasprun.xml pre/\n"
        "cp INCAR.main INCAR\n"
        f"{srun}\n"
    )
    (d / "bat").write_text(bat.replace(srun, two))
    print(f"{d.name}: patched (slab centre z = {zc:.6f})")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        patch(Path(arg))
