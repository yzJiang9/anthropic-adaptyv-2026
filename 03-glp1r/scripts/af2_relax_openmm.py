#!/usr/bin/env python
"""Restrained AMBER minimisation of AF2 complexes with OpenMM (CPU platform), applied IDENTICALLY to every structure.

Protocol (fixed in reports/af2_calibration.md P5; AF2's own post-processing recipe, Jumper et al. 2021 / AlphaFold `relax`):
  force field AMBER99SB, vacuum (NoCutoff), hydrogens added with Modeller.addHydrogens (pH 7), harmonic position restraints
  0.5*k*|x-x0|^2 on ALL heavy atoms with k = 10 kcal/mol/A^2, one L-BFGS minimisation (tolerance 10 kJ/mol/nm, max 2000 iterations)  -> output R1
  R2: up to 2 further rounds in which the restraints of every residue (receptor or designed) taking part in a severe overlap
      (heavy-atom pair, vdW overlap > 1.0 A, designed vs receptor; Bondi radii) are released, re-minimising from the current coordinates -> output R2 (final)
No per-structure tuning. Runs under the cluster module OpenMM/7.5.1-foss-2020b (python 3.8, numpy, scipy); no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    import openmm
    from openmm import app, unit
except ImportError:                                  # OpenMM < 7.6
    from simtk import openmm
    from simtk.openmm import app
    from simtk import unit
from scipy.spatial import cKDTree

K_KCAL_PER_A2 = 10.0
K_KJ_PER_NM2 = K_KCAL_PER_A2 * 4.184 * 100.0
TOL = 10.0 * unit.kilojoule_per_mole / unit.nanometer
MAX_ITER = 2000
MAX_RELEASE_ROUNDS = 2
SEVERE_A = 1.0
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}


def heavy_arrays(top, pos_nm: np.ndarray):
    idx, el, nm, chain, res = [], [], [], [], []
    for a in top.atoms():
        if a.element is None or a.element.symbol == "H":
            continue
        idx.append(a.index)
        el.append(a.element.symbol.upper())
        nm.append(a.name)
        chain.append(a.residue.chain.id)
        res.append(a.residue.index)
    return np.array(idx), np.array(el), np.array(nm), np.array(chain), np.array(res), pos_nm[np.array(idx)] * 10.0     # Angstrom


def severe_pairs(top, pos_nm: np.ndarray, receptor="A", designed="B"):
    idx, el, nm, chain, res, xyz = heavy_arrays(top, pos_nm)
    r, d = chain == receptor, chain == designed
    ri, di = np.flatnonzero(r), np.flatnonzero(d)
    t = cKDTree(xyz[ri])
    pairs = t.query_ball_tree(cKDTree(xyz[di]), r=4.0)
    out = []
    for i_local, js in enumerate(pairs):
        for j_local in js:
            i, j = ri[i_local], di[j_local]
            dist = float(np.linalg.norm(xyz[i] - xyz[j]))
            if nm[i] == "SG" and nm[j] == "SG" and dist <= 2.3:
                continue
            ov = RADII.get(el[i], 1.8) + RADII.get(el[j], 1.8) - dist
            if ov > SEVERE_A:
                out.append((int(res[i]), int(res[j]), ov))
    return out


def build_system(top, restrained_res: set[int] | None, ref_pos):
    ff = app.ForceField("amber99sb.xml")
    system = ff.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)
    force = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k", K_KJ_PER_NM2)
    for p in ("x0", "y0", "z0"):
        force.addPerParticleParameter(p)
    n = 0
    for a in top.atoms():
        if a.element is None or a.element.symbol == "H":
            continue
        if restrained_res is not None and a.residue.index not in restrained_res:
            continue
        force.addParticle(a.index, ref_pos[a.index].value_in_unit(unit.nanometer))
        n += 1
    system.addForce(force)
    return system, n


def minimise(top, pos, restrained_res, ref_pos, platform, max_iter):
    system, nres = build_system(top, restrained_res, ref_pos)
    integ = openmm.LangevinIntegrator(0 * unit.kelvin, 0.01 / unit.picosecond, 0.0 * unit.picosecond)
    sim = app.Simulation(top, system, integ, platform)
    sim.context.setPositions(pos)
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    t0 = time.time()
    sim.minimizeEnergy(maxIterations=max_iter, tolerance=TOL)
    st = sim.context.getState(getEnergy=True, getPositions=True)
    return st.getPositions(asNumpy=True), e0, st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole), nres, time.time() - t0


def write_heavy(top, pos, path: Path) -> None:
    m = app.Modeller(top, pos)
    m.delete([a for a in m.topology.atoms() if a.element is not None and a.element.symbol == "H"])
    with open(path, "w") as fh:
        app.PDBFile.writeFile(m.topology, m.positions, fh, keepIds=True)


def relax_one(in_pdb: Path, out_dir: Path, sid: str, platform, max_iter: int, suffix: str = "") -> dict:
    pdb = app.PDBFile(str(in_pdb))
    ff = app.ForceField("amber99sb.xml")
    m = app.Modeller(pdb.topology, pdb.positions)
    m.addHydrogens(ff, pH=7.0)
    top, pos0 = m.topology, m.positions
    ref = pos0                                  # restraint reference = the input (with added hydrogens; only heavy atoms are restrained)
    heavy0 = heavy_arrays(top, np.array(pos0.value_in_unit(unit.nanometer)))
    rec: dict = {"id": sid, "n_atoms_with_h": top.getNumAtoms(), "n_heavy": int(len(heavy0[0])), "platform": platform.getName(), "k_kcal_per_mol_A2": K_KCAL_PER_A2,
                 "max_iterations": max_iter, "rounds": []}
    nm0 = np.array(pos0.value_in_unit(unit.nanometer))
    sp0 = severe_pairs(top, nm0)
    rec["input_severe_own"] = len(sp0)
    t_all = time.time()
    pos, e0, e1, nres, dt = minimise(top, pos0, None, ref, platform, max_iter)
    arr = np.array(pos.value_in_unit(unit.nanometer))
    sp = severe_pairs(top, arr)
    rec["rounds"].append({"round": "R1", "n_restrained": nres, "E_before_kJ": e0, "E_after_kJ": e1, "seconds": round(dt, 1), "severe_own": len(sp)})
    write_heavy(top, pos, out_dir / ("r1" + suffix) / f"{sid}.pdb")
    released: set[int] = set()
    for k in range(1, MAX_RELEASE_ROUNDS + 1):
        if not sp:
            break
        released |= {a for a, b, _ in sp} | {b for a, b, _ in sp}
        keep = {a.residue.index for a in top.atoms()} - released
        pos, e0, e1, nres, dt = minimise(top, pos, keep, ref, platform, max_iter)
        arr = np.array(pos.value_in_unit(unit.nanometer))
        sp = severe_pairs(top, arr)
        rec["rounds"].append({"round": f"R2.{k}", "n_released_residues": len(released), "n_restrained": nres, "E_before_kJ": e0, "E_after_kJ": e1, "seconds": round(dt, 1), "severe_own": len(sp)})
    write_heavy(top, pos, out_dir / ("r2" + suffix) / f"{sid}.pdb")
    heavy1 = heavy_arrays(top, arr)
    d = np.linalg.norm(heavy1[5] - heavy0[5], axis=1)
    lig = heavy0[3] == "B"
    rec["ligand_heavy_rmsd_A"] = float(np.sqrt((d[lig] ** 2).mean()))
    rec["receptor_heavy_rmsd_A"] = float(np.sqrt((d[~lig] ** 2).mean()))
    rec["total_seconds"] = round(time.time() - t_all, 1)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="dir with structures.tsv and in/<id>.pdb; outputs go to r1/, r2/, logs/")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--max-iter", type=int, default=MAX_ITER)
    ap.add_argument("--limit", type=int, default=0, help="test: process at most this many structures")
    ap.add_argument("--platform", default="CPU", help="OpenMM platform: CPU (single precision, default) or Reference (double precision; the pre-declared fallback for structures "
                                                      "whose CPU run ended with a NaN coordinate: same force field, restraints and iteration limits)")
    ap.add_argument("--only", nargs="*", default=None, help="process exactly these ids (instead of the task slice)")
    ap.add_argument("--log-suffix", default="", help="suffix of the log/pdb sub-directories (fallback runs write to logs<suffix>/, r1<suffix>/, r2<suffix>/)")
    a = ap.parse_args()
    work = Path(a.work)
    ids = [l.split("\t")[0] for l in (work / "structures.tsv").read_text().splitlines()[1:]]
    mine = list(a.only) if a.only else ids[a.task::a.n_tasks]
    if a.limit:
        mine = mine[:a.limit]
    for sub in ("r1", "r2", "logs"):
        (work / (sub + a.log_suffix)).mkdir(exist_ok=True)
    nthreads = os.environ.get("SLURM_CPUS_PER_TASK") or str(os.cpu_count() or 1)
    platform = openmm.Platform.getPlatformByName(a.platform)
    if a.platform == "CPU":
        platform.setPropertyDefaultValue("Threads", nthreads)
    print(f"task {a.task}/{a.n_tasks}: {len(mine)} structures; platform {a.platform} threads={nthreads}", flush=True)
    for sid in mine:
        lg = work / ("logs" + a.log_suffix) / f"{sid}.json"
        if lg.exists():
            print(f"skip {sid} (done)", flush=True)
            continue
        try:
            rec = relax_one(work / "in" / f"{sid}.pdb", work, sid, platform, a.max_iter, a.log_suffix)
            rec["status"] = "ok"
        except Exception as e:            # recorded, never a silent zero
            rec = {"id": sid, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        tmp = lg.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, lg)
        print(f"done {sid}: {rec.get('status')} {rec.get('total_seconds')}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
