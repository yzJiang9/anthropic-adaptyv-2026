#!/usr/bin/env python
"""relax_restrained.py - backbone-restrained, implicit-solvent relaxation of a binder + TNF-trimer complex that keeps the pose
(response to the independent review of 2026-10-08, section 2, item 2).  NO PyRosetta / Rosetta (licence unresolved).

TOOLS (offline, cluster modules):  module AlphaFold/2.3.2-foss-2022b-CUDA-12.1.1  = Python 3.10.8 + OpenMM 8.0 (platforms Reference/CPU/CUDA) + PDBFixer 1.8.1.
The CIF input/output side (gemmi, numpy, scipy, pandas) runs in environment/venv_analysis.  The two environments exchange plain PDB files, so this file is
imported by both: the OpenMM functions import openmm lazily, the gemmi functions import gemmi lazily.

PROTOCOL (declared before any structure was relaxed; parameters are recorded in every output .json)
  prep      CIF -> PDB (protein heavy atoms of chains Z, A, B, C; first alt-loc; H removed) + the list of backbone breaks (C(i)-N(i+1) > 1.8 A).
            Breaks are NOT repaired: every bonded term (bond, angle, torsion) that contains atoms of both residues i and i+1 of a break is switched off in the OpenMM
            system, so the minimiser never pulls the two segments together and no charged terminus is invented; the segment ends stay neutral amide / carbonyl
            groups held by the backbone restraints.  Boltz-2 chain breaks therefore stay breaks and are reported, not hidden.
  minimize  PDBFixer adds only missing heavy atoms (OXT at the C-terminus of every chain; no missing residues are ever built), OpenMM Modeller adds hydrogens at a FIXED,
            pH-agnostic protonation (pH 7.0 default states, independent of the pH analysed later): Asp/Glu deprotonated (ASP/GLU), Lys/Arg protonated, His neutral
            (HID or HIE chosen by OpenMM from the better hydrogen bond), Cys neutral (CYX if disulfide-bonded), N-terminus NH3+, C-terminus COO-.
            Force field amber14-all (ff14SB) + implicit solvent OBC2 (GB; no salt term: OpenMM's OBC2 has none), solute dielectric 1, solvent 78.5, cut-off 1.6 nm (no PBC).
            Protocol v1 - stage 1: hydrogens only (all heavy atoms held by k = 1000 kcal/mol/A^2).  Stage 2: backbone N, CA, C, O of ALL chains restrained to the input
            positions with k_bb = 10 kcal/mol/A^2 (the stiffness of the AlphaFold amber relaxation); optional extra CA restraint k_ca (default 0); side chains
            and hydrogens free; L-BFGS (OpenMM LocalEnergyMinimizer, tolerance 10 kJ/mol/nm, <= max_iter steps).  No dynamics.
            A run is 'ok' if the final max force is < 1000 kJ/mol/nm and the final energy lies in (-3e5, 0) kJ/mol.  If not (one of the first 72 structures: AF2 model 1 of
            tnf_9ff188bfa440, whose polar hydrogens collapsed onto an oppositely charged atom during the hydrogen-only stage; energy -8e7 kJ/mol, force 2e9) the structure is re-run
            with protocol v2 = charge ramp: NO hydrogen-only stage; backbone-restrained minimisation with all partial charges (Coulomb and GB) scaled by 0 (1000 steps), 0.25 (500),
            0.5 (500) with ALL heavy atoms additionally restrained at 10 kcal/mol/A^2, then charges 1.0 with the v1 stage-2 restraints (backbone only).  The final energy function and
            restraints are identical to v1; only the path differs.  Both attempts are kept in the record.
  finish    relaxed PDB -> NEW mmCIF structures_relaxed/<design>/<source>_<species>_relaxed.cif (same chain ids and residue numbers as the input, heavy atoms
            + hydrogens; OXT removed so the heavy-atom content equals the input), record sha256 of the input, metrics:
              binder_ca_rmsd_A            binder CA RMSD after superposing the TNF CA atoms (chains A,B,C, residues > 8) of the relaxed onto the input structure
              max_binder_ca_shift_A       largest single binder CA displacement in that superposition
              contacts_retained_frac      fraction of the input binder-TNF residue pairs (min heavy-atom distance <= 4.5 A) that are still <= 4.5 A
              contacts_gained_frac        new pairs / input pairs
              quality before/after        min_cross_chain_heavy_dist_A, n_clash_pairs, worst_overlap_A (scripts/quality/structure_quality.py, heavy atoms only)
            POSE RULE (declared): binder_ca_rmsd_A > 1.0  OR  contacts_retained_frac < 0.80   ->  'pose_unstable_under_relaxation'; the energies / pKa of such a
            relaxed structure are NOT used by ph_multiconf.py.
  run       orchestrates prep -> minimize (module environment, subprocess) -> finish for one or many structures (used by jobs/quality_relax.sbatch).

usage:
  relax_restrained.py run --list LIST.tsv [--task-id N --chunk K] [--platform CPU|CUDA] [--threads 4] [--out-root structures_relaxed]
      LIST columns: design_id<TAB>source<TAB>species<TAB>input_structure_path
  relax_restrained.py prep IN.cif OUT.pdb | minimize IN.pdb OUT.pdb LOG.json [...] | finish ...        (stages, normally called by 'run')
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_ENV = "AlphaFold/2.3.2-foss-2022b-CUDA-12.1.1"
VENV_PY = f"{PROJ}/environment/venv_analysis/bin/python"
CHAIN_ORDER = ("Z", "A", "B", "C")
KCAL_A2_TO_KJ_NM2 = 4.184 * 100.0
POSE_RMSD_MAX = 1.0
POSE_CONTACTS_MIN = 0.80
CONTACT_CUT = 4.5
BB = ("N", "CA", "C", "O")
OK_MAX_FORCE = 1000.0                      # kJ/mol/nm: a converged restrained minimisation ends with forces of order 1e2 (all 72 first-pass runs but one: 50-240)
OK_E_RANGE = (-3.0e5, 0.0)                 # kJ/mol: final potential energy of the 8.5k-atom GB system is about -9e4 ... -1e5; a value far below is a numerical collapse


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------------------ prep (gemmi)
def _pdb_atom_line(serial, name, resname, chain, resnum, xyz, bfac, element):
    nm = f"{name:>4}" if len(name) >= 4 else f" {name:<3}"
    return (f"ATOM  {serial:5d} {nm} {resname:>3} {chain}{resnum:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{bfac:6.2f}          {element:>2}")


def prep_pdb(cif, out_pdb, binder="Z", targets=("A", "B", "C")):
    """CIF -> PDB for OpenMM; returns dict(chains=..., breaks=[(chain, resnum_i, resnum_i1, d)], n_atoms)."""
    import gemmi
    import numpy as np
    st = gemmi.read_structure(cif)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    m = st[0]
    want = [binder] + list(targets)
    lines, serial, breaks, lens = [], 0, [], {}
    for cname in want:
        ch = None
        for c in m:
            if c.name == cname:
                ch = c
                break
        if ch is None:
            raise ValueError(f"chain {cname} not in {cif}")
        prev_c = None
        prev_num = None
        n = 0
        for r in ch:
            if r.het_flag == "H" or r.find_atom("CA", "*") is None:
                continue
            n += 1
            n_atom = r.find_atom("N", "*")
            if prev_c is not None and n_atom is not None:
                d = prev_c.dist(n_atom.pos)
                if d > 1.8:
                    breaks.append((cname, prev_num, r.seqid.num, round(d, 3)))
            for a in r:
                el = a.element.name.upper()
                if el in ("H", "D"):
                    continue
                serial += 1
                lines.append(_pdb_atom_line(serial, a.name, r.name, cname, r.seqid.num, (a.pos.x, a.pos.y, a.pos.z), a.b_iso, el))
            c_atom = r.find_atom("C", "*")
            prev_c = c_atom.pos if c_atom is not None else None
            prev_num = r.seqid.num
        lens[cname] = n
        lines.append("TER")
    lines.append("END")
    with open(out_pdb, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return dict(chains=lens, breaks=breaks, n_atoms=serial)


# ------------------------------------------------------------------------------------------------------------------------------ minimize (openmm)
def zero_bonded_terms_across_breaks(system, top, breaks):
    """Switch off every harmonic bond / angle / periodic torsion that contains atoms of both residues of a backbone break (chain, resnum_i, resnum_i1, ...)."""
    import openmm as mm
    res_of_atom = {}
    for res in top.residues():
        for a in res.atoms():
            res_of_atom[a.index] = (res.chain.id, int(res.id))
    pairs = {frozenset([(b[0], int(b[1])), (b[0], int(b[2]))]) for b in breaks}

    def crosses(atoms):
        rs = list({res_of_atom[x] for x in atoms})
        return any(frozenset([rs[i], rs[j]]) in pairs for i in range(len(rs)) for j in range(i + 1, len(rs)))

    n = dict(bonds=0, angles=0, torsions=0)
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            for k in range(f.getNumBonds()):
                i, j, r0, kk = f.getBondParameters(k)
                if crosses((i, j)):
                    f.setBondParameters(k, i, j, r0, 0.0)
                    n["bonds"] += 1
        elif isinstance(f, mm.HarmonicAngleForce):
            for k in range(f.getNumAngles()):
                i, j, l, th, kk = f.getAngleParameters(k)
                if crosses((i, j, l)):
                    f.setAngleParameters(k, i, j, l, th, 0.0)
                    n["angles"] += 1
        elif isinstance(f, mm.PeriodicTorsionForce):
            for k in range(f.getNumTorsions()):
                i, j, l, m, per, ph, kk = f.getTorsionParameters(k)
                if crosses((i, j, l, m)):
                    f.setTorsionParameters(k, i, j, l, m, per, ph, 0.0)
                    n["torsions"] += 1
    return n


def minimize_pdb(in_pdb, out_pdb, log_json, k_bb=10.0, k_ca=0.0, max_iter=6000, platform="CPU", threads=4, ff_files=("amber14-all.xml", "implicit/obc2.xml"),
                 cutoff_nm=1.6, h_iter=300, breaks=(), charge_ramp=False):
    """Runs in the OpenMM module environment (no gemmi/pandas).  Writes out_pdb (with H, keepIds) and log_json.  `breaks` = [(chain, resnum_i, resnum_i1, d), ...]"""
    import numpy as np
    import openmm as mm
    from openmm import app, unit
    from pdbfixer import PDBFixer
    t0 = time.time()
    info = dict(protocol="v2_charge_ramp" if charge_ramp else "v1_h_stage", openmm=mm.__version__, in_pdb=in_pdb, k_bb_kcal_A2=k_bb, k_ca_kcal_A2=k_ca, max_iter=max_iter, ff=list(ff_files), salt="none (OBC2 has no salt term)",
                cutoff_nm=cutoff_nm, platform_requested=platform, utc_start=utc())
    try:
        import pdbfixer
        info["pdbfixer_file"] = pdbfixer.__file__
    except Exception:
        pass
    fixer = PDBFixer(filename=in_pdb)
    fixer.findMissingResidues()
    fixer.missingResidues = {}                         # never build residues
    fixer.findNonstandardResidues()
    info["nonstandard_residues"] = [(r.name, r.chain.id, r.id) for r, _ in fixer.nonstandardResidues]
    fixer.nonstandardResidues = []
    fixer.findMissingAtoms()
    n_missing = sum(len(v) for v in fixer.missingAtoms.values()) + sum(len(v) for v in fixer.missingTerminals.values())
    info["pdbfixer_missing_heavy_atoms_added"] = int(n_missing)
    info["pdbfixer_missing_terminals_added"] = int(sum(len(v) for v in fixer.missingTerminals.values()))
    fixer.addMissingAtoms()
    modeller = app.Modeller(fixer.topology, fixer.positions)
    ff = app.ForceField(*ff_files)
    # explicit fixed variants for the titratable residues (None = automatic: His neutral at pH 7.0, CYX when disulfide-bonded)
    variants = []
    for res in modeller.topology.residues():
        n = res.name
        variants.append({"ASP": "ASP", "GLU": "GLU", "LYS": "LYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}.get(n))
    modeller.addHydrogens(ff, pH=7.0, variants=variants)
    top, pos = modeller.topology, modeller.positions
    info["n_atoms_with_H"] = top.getNumAtoms()
    info["n_residues"] = top.getNumResidues()
    his = {}
    for res in top.residues():
        if res.name in ("HID", "HIE", "HIP", "HIS"):
            names = {a.name for a in res.atoms()}
            v = "HIP" if ("HD1" in names and "HE2" in names) else ("HID" if "HD1" in names else "HIE")
            his[v] = his.get(v, 0) + 1
    info["his_variants"] = his
    n_cyx = sum(1 for res in top.residues() if res.name == "CYX")
    info["cyx_residues"] = n_cyx
    system = ff.createSystem(top, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=cutoff_nm * unit.nanometer, constraints=None, rigidWater=False,
                             soluteDielectric=1.0, solventDielectric=78.5)
    gb_base = []
    if charge_ramp:
        nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
        nb.addGlobalParameter("qscale", 1.0)
        for i in range(nb.getNumParticles()):
            q, sig, eps = nb.getParticleParameters(i)
            nb.setParticleParameters(i, 0.0, sig, eps)
            nb.addParticleParameterOffset("qscale", i, q.value_in_unit(unit.elementary_charge), 0.0, 0.0)
        for k in range(nb.getNumExceptions()):
            p1, p2, cp, sig, eps = nb.getExceptionParameters(k)
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, eps)
            nb.addExceptionParameterOffset("qscale", k, cp.value_in_unit(unit.elementary_charge ** 2), 0.0, 0.0)
        for g in [f for f in system.getForces() if isinstance(f, mm.GBSAOBCForce)]:
            gb_base.append((g, [g.getParticleParameters(i) for i in range(g.getNumParticles())]))
    info["breaks_not_repaired"] = [list(b) for b in breaks]
    info["bonded_terms_switched_off_at_breaks"] = zero_bonded_terms_across_breaks(system, top, breaks) if breaks else dict(bonds=0, angles=0, torsions=0)
    # restraints on the INPUT positions (heavy atoms present in the input = all heavy atoms except OXT and hydrogens)
    pos_nm = np.array(pos.value_in_unit(unit.nanometer))
    heavy = [a.index for a in top.atoms() if a.element is not None and a.element.symbol != "H"]
    bb_idx = [a.index for a in top.atoms() if a.name in BB]
    ca_idx = [a.index for a in top.atoms() if a.name == "CA"]
    # three restraint sets with global stiffness parameters, so that a stage only changes the global k values
    f_all = mm.CustomExternalForce("0.5*k_all*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    f_bb = mm.CustomExternalForce("0.5*k_bb*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    f_ca = mm.CustomExternalForce("0.5*k_ca*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for f, nm in ((f_all, "k_all"), (f_bb, "k_bb"), (f_ca, "k_ca")):
        f.addGlobalParameter(nm, 0.0)
        for p in ("x0", "y0", "z0"):
            f.addPerParticleParameter(p)
    for i in heavy:
        f_all.addParticle(i, [float(v) for v in pos_nm[i]])
    for i in bb_idx:
        f_bb.addParticle(i, [float(v) for v in pos_nm[i]])
    for i in ca_idx:
        f_ca.addParticle(i, [float(v) for v in pos_nm[i]])
    for f in (f_all, f_bb, f_ca):
        system.addForce(f)
    integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    props = {}
    plat = mm.Platform.getPlatformByName(platform)
    if platform == "CPU":
        props["Threads"] = str(threads)
    elif platform == "CUDA":
        props["Precision"] = "mixed"
    sim = app.Simulation(top, system, integ, plat, props)
    sim.context.setPositions(pos)
    info["platform_used"] = sim.context.getPlatform().getName()

    def energy(groups=None):
        st = sim.context.getState(getEnergy=True)
        return st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    def set_k(k_all=0.0, kbb=0.0, kca=0.0):
        sim.context.setParameter("k_all", k_all * KCAL_A2_TO_KJ_NM2)
        sim.context.setParameter("k_bb", kbb * KCAL_A2_TO_KJ_NM2)
        sim.context.setParameter("k_ca", kca * KCAL_A2_TO_KJ_NM2)

    def set_lambda(lam):
        sim.context.setParameter("qscale", lam)
        for g, base in gb_base:
            for i, (q, r, sc) in enumerate(base):
                g.setParticleParameters(i, q * lam, r, sc)
            g.updateParametersInContext(sim.context)

    tol = 10.0 * unit.kilojoule_per_mole / unit.nanometer
    info["E_start_kJ"] = energy()
    t1 = time.time()
    if charge_ramp:
        set_k(10.0, k_bb, k_ca)                          # all heavy atoms held at 10 kcal/mol/A^2 while the charges are ramped (side chains move only as far as the overlaps force them)
        ramp = []
        for lam, its in ((0.0, 1000), (0.25, 500), (0.5, 500)):
            set_lambda(lam)
            sim.minimizeEnergy(tolerance=tol, maxIterations=its)
            ramp.append((lam, round(energy(), 1)))
        set_lambda(1.0)
        info["charge_ramp_energies_kJ"] = ramp
        info["E_after_H_stage_kJ"] = None
    else:
        set_k(1000.0, 0.0, 0.0)
        sim.minimizeEnergy(tolerance=tol, maxIterations=h_iter)
        info["E_after_H_stage_kJ"] = energy()
    info["seconds_stage1"] = round(time.time() - t1, 1)
    set_k(0.0, k_bb, k_ca)
    t2 = time.time()
    e_prev = energy()
    n_calls = 0
    # up to 3 calls so that max_iter bounds the total effort; stop when the energy change of a call is < 1 kJ/mol
    per_call = max(1, max_iter // 3)
    for n_calls in range(1, 4):
        sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=per_call)
        e = energy()
        if abs(e - e_prev) < 1.0:
            break
        e_prev = e
    info["E_final_kJ"] = energy()
    info["minimize_calls"] = n_calls
    info["seconds_stage2"] = round(time.time() - t2, 1)
    stt = sim.context.getState(getPositions=True, getForces=True)
    final = stt.getPositions()
    f = np.array(stt.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
    info["max_force_kJ_mol_nm"] = float(np.abs(f).max())
    info["minimization_ok"] = bool(info["max_force_kJ_mol_nm"] < OK_MAX_FORCE and OK_E_RANGE[0] < info["E_final_kJ"] < OK_E_RANGE[1])
    fin = np.array(final.value_in_unit(unit.nanometer))
    d = np.linalg.norm(fin - pos_nm, axis=1) * 10.0
    info["max_heavy_displacement_A"] = float(d[heavy].max())
    info["rms_heavy_displacement_A"] = float(np.sqrt((d[heavy] ** 2).mean()))
    info["rms_backbone_displacement_A"] = float(np.sqrt((d[bb_idx] ** 2).mean()))
    info["max_backbone_displacement_A"] = float(d[bb_idx].max())
    with open(out_pdb, "w") as fh:
        app.PDBFile.writeFile(top, final, fh, keepIds=True)
    info["seconds_total"] = round(time.time() - t0, 1)
    info["utc_end"] = utc()
    with open(log_json, "w") as fh:
        json.dump(info, fh, indent=1)
    return info


# ------------------------------------------------------------------------------------------------------------------------------ finish (gemmi)
def parse_pdb_atoms(path):
    """minimal fixed-column PDB parser -> list of dict (chain, resnum, resname, name, element, xyz, b); TER ignored."""
    out = []
    for ln in open(path):
        if ln.startswith(("ATOM", "HETATM")):
            el = ln[76:78].strip() if len(ln) >= 78 else ""
            name = ln[12:16].strip()
            if not el:
                el = name.lstrip("0123456789")[:1]
            out.append(dict(chain=ln[21], resnum=int(ln[22:26]), resname=ln[17:20].strip(), name=name, element=el.upper(),
                            xyz=(float(ln[30:38]), float(ln[38:46]), float(ln[46:54])), b=float(ln[60:66]) if len(ln) >= 66 and ln[60:66].strip() else 0.0))
    return out


def residue_pair_contacts(atoms, binder="Z", targets=("A", "B", "C"), cut=CONTACT_CUT):
    """set of (binder resnum, target chain, target resnum) with min heavy-atom distance <= cut"""
    import numpy as np
    from scipy.spatial import cKDTree
    bi = [a for a in atoms if a["chain"] == binder and a["element"] != "H"]
    ti = [a for a in atoms if a["chain"] in targets and a["element"] != "H"]
    xb = np.array([a["xyz"] for a in bi])
    xt = np.array([a["xyz"] for a in ti])
    tt = cKDTree(xt)
    out = set()
    for k, nb in enumerate(cKDTree(xb).query_ball_tree(tt, cut)):
        for j in nb:
            out.add((bi[k]["resnum"], ti[j]["chain"], ti[j]["resnum"]))
    return out


def kabsch(P, Q):
    import numpy as np
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, Qc - Pc @ R


def pose_metrics(in_atoms, out_atoms, binder="Z", targets=("A", "B", "C"), tail_max=8):
    """binder CA RMSD / max shift after superposing the TNF CA atoms of the relaxed structure onto the input; contact retention."""
    import numpy as np

    def ca(atoms, chains, min_res=0):
        return {(a["chain"], a["resnum"]): np.array(a["xyz"]) for a in atoms if a["name"] == "CA" and a["chain"] in chains and a["resnum"] > min_res}

    tin, tout = ca(in_atoms, targets, tail_max), ca(out_atoms, targets, tail_max)
    keys = sorted(set(tin) & set(tout))
    P = np.array([tout[k] for k in keys])
    Q = np.array([tin[k] for k in keys])
    R, t = kabsch(P, Q)
    bin_in, bout = ca(in_atoms, (binder,)), ca(out_atoms, (binder,))
    bk = sorted(set(bin_in) & set(bout))
    B_in = np.array([bin_in[k] for k in bk])
    B_out = np.array([bout[k] for k in bk]) @ R + t
    dd = np.linalg.norm(B_out - B_in, axis=1)
    c_in, c_out = residue_pair_contacts(in_atoms, binder, targets), residue_pair_contacts(out_atoms, binder, targets)
    kept = len(c_in & c_out)
    return dict(binder_ca_rmsd_A=round(float(np.sqrt((dd ** 2).mean())), 3), max_binder_ca_shift_A=round(float(dd.max()), 3),
                target_ca_rmsd_after_fit_A=round(float(np.sqrt(((P @ R + t - Q) ** 2).sum(1).mean())), 3),
                n_contacts_input=len(c_in), n_contacts_relaxed=len(c_out),
                contacts_retained_frac=round(kept / len(c_in), 4) if c_in else float("nan"), contacts_gained_frac=round(len(c_out - c_in) / len(c_in), 4) if c_in else float("nan"))


def write_relaxed_cif(relaxed_pdb, input_cif, out_cif, drop_oxt=True):
    """relaxed PDB (with H) -> mmCIF with the chain ids / residue numbers of the input; B-factors of heavy atoms are copied from the input."""
    import gemmi
    atoms = parse_pdb_atoms(relaxed_pdb)
    src = gemmi.read_structure(input_cif)
    src.remove_hydrogens()
    bmap = {}
    for ch in src[0]:
        for r in ch:
            for a in r:
                bmap[(ch.name, r.seqid.num, a.name)] = a.b_iso
    order = [c.name for c in src[0]]
    by_chain = {}                                      # chain -> ordered dict resnum -> (resname, [atoms])
    n_oxt = 0
    for a in atoms:
        if drop_oxt and a["name"] in ("OXT", "O''"):
            n_oxt += 1
            continue
        res = by_chain.setdefault(a["chain"], {})
        res.setdefault(a["resnum"], (a["resname"], []))[1].append(a)
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    model = gemmi.Model("1")
    n_written = 0
    for cname in order + [c for c in by_chain if c not in order]:
        if cname not in by_chain:
            continue
        ch = gemmi.Chain(cname)
        for resnum, (resname, ats) in by_chain[cname].items():
            r = gemmi.Residue()
            r.name = resname
            r.seqid = gemmi.SeqId(resnum, " ")
            for a in ats:
                at = gemmi.Atom()
                at.name = a["name"]
                el = a["element"]
                at.element = gemmi.Element(el.capitalize() if len(el) > 1 else el)
                at.pos = gemmi.Position(*a["xyz"])
                at.b_iso = bmap.get((cname, resnum, a["name"]), 0.0)
                at.occ = 1.0
                r.add_atom(at)
                n_written += 1
            ch.add_residue(r)
        model.add_chain(ch)
    st.add_model(model)
    set_label_seq_ids(st)
    st.make_mmcif_document().write_file(out_cif)
    return dict(n_oxt_dropped=n_oxt, n_atoms_written=n_written)


def set_label_seq_ids(st):
    """entities + label_seq_id (= position in the chain sequence; equals the mature residue number for the contiguous AF2 / Boltz numbering, like the input CIFs)"""
    st.setup_entities()
    names = {ch.name: [r.name for r in ch] for ch in st[0]}
    for ent in st.entities:
        sub = ent.subchains[0]
        cname = sub[:-2] if sub.endswith("xp") else sub[0]
        ent.full_sequence = names[cname]
    st.assign_label_seq_id()


def finish(relaxed_pdb, input_cif, out_cif, prep_info, min_info, design_id, source, species, binder="Z", targets=("A", "B", "C")):
    sys.path.insert(0, HERE)
    import structure_quality as sq
    t0 = time.time()
    w = write_relaxed_cif(relaxed_pdb, input_cif, out_cif)
    import gemmi
    # atoms of the input / relaxed structure straight from the CIFs (heavy atoms)
    def atoms_of(path):
        st = gemmi.read_structure(path)
        out = []
        for ch in st[0]:
            for r in ch:
                for a in r:
                    el = a.element.name.upper()
                    if el in ("H", "D"):
                        continue
                    out.append(dict(chain=ch.name, resnum=r.seqid.num, resname=r.name, name=a.name, element=el, xyz=(a.pos.x, a.pos.y, a.pos.z)))
        return out
    a_in, a_out = atoms_of(input_cif), atoms_of(out_cif)
    pm = pose_metrics(a_in, a_out, binder, targets)
    q_in = sq.analyze_structure(input_cif, binder, targets)
    q_out = sq.analyze_structure(out_cif, binder, targets)
    unstable = (pm["binder_ca_rmsd_A"] > POSE_RMSD_MAX) or not (pm["contacts_retained_frac"] >= POSE_CONTACTS_MIN)       # NaN (no input contacts) counts as unstable
    rec = dict(design_id=design_id, source=source, species=species, input_structure=os.path.relpath(input_cif, PROJ) if input_cif.startswith(PROJ) else input_cif,
               input_sha256=sha256(input_cif), relaxed_structure=os.path.relpath(out_cif, PROJ), relaxed_sha256=sha256(out_cif),
               pose_status="pose_unstable_under_relaxation" if unstable else "pose_kept", utc=utc(), prep=prep_info, minimize=min_info, **pm,
               **{f"in_{k}": q_in.get(k) for k in ("min_cross_chain_heavy_dist_A", "min_dist_excl_tail_A", "n_clash_pairs", "worst_overlap_A", "n_peptide_breaks", "max_cn_A", "severity", "gate_pass")},
               **{f"out_{k}": q_out.get(k) for k in ("min_cross_chain_heavy_dist_A", "min_dist_excl_tail_A", "n_clash_pairs", "worst_overlap_A", "n_peptide_breaks", "max_cn_A", "severity", "gate_pass")},
               n_oxt_dropped=w["n_oxt_dropped"], pose_rule=f"binder_ca_rmsd_A > {POSE_RMSD_MAX} or contacts_retained_frac < {POSE_CONTACTS_MIN} -> pose_unstable_under_relaxation",
               seconds_finish=round(time.time() - t0, 1))
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ run (orchestrator)
def run_minimize_subprocess(in_pdb, out_pdb, log_json, args, breaks_json=None, ramp=False):
    cmd = (f"if ! type module >/dev/null 2>&1; then source /etc/profile.d/z01_lmodinit.sh 2>/dev/null; fi; module load {MODULE_ENV} >/dev/null 2>&1 || exit 97; "
           f"export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
           f"python {os.path.abspath(__file__)} minimize {in_pdb} {out_pdb} {log_json} --k-bb {args.k_bb} --k-ca {args.k_ca} --max-iter {args.max_iter} "
           f"--platform {args.platform} --threads {args.threads}" + (f" --breaks {breaks_json}" if breaks_json else "") + (" --charge-ramp" if ramp else ""))
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    return p.returncode, p.stdout[-2000:], p.stderr[-3000:]


def record_ok(rec):
    """a stored relaxation record counts as done only if the minimisation converged (also for records written before 'minimization_ok' existed)"""
    m = rec.get("minimize", {})
    return rec.get("status") == "ok" and m.get("max_force_kJ_mol_nm", 1e99) < OK_MAX_FORCE and OK_E_RANGE[0] < m.get("E_final_kJ", 1e99) < OK_E_RANGE[1]


def relax_one(design_id, source, species, cif, out_root, args):
    outdir = os.path.join(out_root, design_id)
    os.makedirs(outdir, exist_ok=True)
    stem = f"{source}_{species}"
    out_cif = os.path.join(outdir, f"{stem}_relaxed.cif")
    out_json = os.path.join(outdir, f"{stem}_relaxed.json")
    if os.path.exists(out_json) and not args.force:
        try:
            old = json.load(open(out_json))
            if old.get("input_sha256") == sha256(cif) and record_ok(old):
                return old
        except Exception:
            pass
    wd = os.path.join(PROJ, "work/quality/relax_tmp", design_id)
    os.makedirs(wd, exist_ok=True)
    in_pdb, out_pdb, log = (os.path.join(wd, f"{stem}.in.pdb"), os.path.join(wd, f"{stem}.out.pdb"), os.path.join(wd, f"{stem}.min.json"))
    prep_info = prep_pdb(cif, in_pdb)
    brk = os.path.join(wd, f"{stem}.breaks.json")
    json.dump(prep_info["breaks"], open(brk, "w"))
    attempts = []
    ramp = bool(getattr(args, "charge_ramp", False))
    for attempt in range(2):
        rc, so, se = run_minimize_subprocess(in_pdb, out_pdb, log, args, brk if prep_info["breaks"] else None, ramp=ramp)
        if rc != 0 or not os.path.exists(out_pdb):
            rec = dict(design_id=design_id, source=source, species=species, input_structure=cif, status="minimize_failed", rc=rc, stderr=se[-1500:], attempts=attempts, utc=utc())
            json.dump(rec, open(out_json + ".FAILED", "w"), indent=1)
            return rec
        min_info = json.load(open(log))
        attempts.append({k: min_info.get(k) for k in ("protocol", "E_start_kJ", "E_final_kJ", "max_force_kJ_mol_nm", "minimization_ok", "max_heavy_displacement_A", "seconds_total")})
        if min_info.get("minimization_ok") or ramp:
            break
        ramp = True                                        # first pass diverged / did not converge -> protocol v2 (charge ramp)
        try:
            os.remove(out_pdb)
        except OSError:
            pass
    rec = finish(out_pdb, cif, out_cif, prep_info, min_info, design_id, source, species)
    rec["status"] = "ok" if min_info.get("minimization_ok") else "minimization_not_converged"
    rec["attempts"] = attempts
    rec["protocol"] = min_info.get("protocol")
    json.dump(rec, open(out_json, "w"), indent=1, default=str)
    if not args.keep_tmp:
        for p in (in_pdb, out_pdb):
            try:
                os.remove(p)
            except OSError:
                pass
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--list", required=True)
    r.add_argument("--task-id", type=int, default=0)
    r.add_argument("--chunk", type=int, default=0, help="structures per task (0 = all)")
    r.add_argument("--out-root", default=f"{PROJ}/structures_relaxed")
    r.add_argument("--force", action="store_true")
    r.add_argument("--keep-tmp", action="store_true")
    for p in (r,):
        p.add_argument("--k-bb", type=float, default=10.0)
        p.add_argument("--k-ca", type=float, default=0.0)
        p.add_argument("--max-iter", type=int, default=6000)
        p.add_argument("--platform", default="CPU")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--charge-ramp", action="store_true", help="force protocol v2 for every structure (default: v1, automatic v2 fallback when v1 does not converge)")
    pp = sub.add_parser("prep")
    pp.add_argument("cif")
    pp.add_argument("pdb")
    mn = sub.add_parser("minimize")
    mn.add_argument("in_pdb")
    mn.add_argument("out_pdb")
    mn.add_argument("log_json")
    mn.add_argument("--k-bb", type=float, default=10.0)
    mn.add_argument("--k-ca", type=float, default=0.0)
    mn.add_argument("--max-iter", type=int, default=6000)
    mn.add_argument("--platform", default="CPU")
    mn.add_argument("--threads", type=int, default=4)
    mn.add_argument("--charge-ramp", action="store_true", help="protocol v2 (charge ramp, no hydrogen-only stage)")
    mn.add_argument("--breaks", default=None, help="JSON list of [chain, resnum_i, resnum_i1, distance] backbone breaks (bonded terms across them are switched off)")
    a = ap.parse_args()
    if a.cmd == "prep":
        print(json.dumps(prep_pdb(a.cif, a.pdb)))
    elif a.cmd == "minimize":
        brk = json.load(open(a.breaks)) if a.breaks else []
        info = minimize_pdb(a.in_pdb, a.out_pdb, a.log_json, a.k_bb, a.k_ca, a.max_iter, a.platform, a.threads, breaks=brk, charge_ramp=a.charge_ramp)
        print(json.dumps({k: info[k] for k in ("protocol", "platform_used", "E_start_kJ", "E_final_kJ", "max_force_kJ_mol_nm", "minimization_ok", "max_heavy_displacement_A", "rms_backbone_displacement_A", "seconds_total")}))
    else:
        rows = [ln.rstrip("\n").split("\t") for ln in open(a.list) if ln.strip() and not ln.startswith("#")]
        if a.chunk:
            rows = rows[a.task_id * a.chunk:(a.task_id + 1) * a.chunk]
        for rw in rows:
            d, s, sp, cif = rw[:4]
            t0 = time.time()
            rec = relax_one(d, s, sp, cif, a.out_root, a)
            if rec.get("status") == "ok" or "pose_status" in rec:
                print(f"{d} {s} {sp}: {rec['pose_status']} binder_ca_rmsd {rec['binder_ca_rmsd_A']} retained {rec['contacts_retained_frac']} "
                      f"min_dist {rec['in_min_cross_chain_heavy_dist_A']}->{rec['out_min_cross_chain_heavy_dist_A']} clash {rec['in_n_clash_pairs']}->{rec['out_n_clash_pairs']} "
                      f"({time.time() - t0:.0f} s)", flush=True)
            else:
                print(f"{d} {s} {sp}: FAILED {rec.get('status')} {rec.get('stderr', '')[-300:]}", flush=True)


if __name__ == "__main__":
    main()
