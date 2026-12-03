#!/usr/bin/env python
"""apbs_linkage.py - physics-based pH linkage of a protein-protein complex (PROPKA pKa + linearised Poisson-Boltzmann, APBS).

Question answered (sign convention used EVERYWHERE): DDG_el = DG_bind(pH_low) - DG_bind(pH_ref); POSITIVE = binding WEAKER at the low pH
(= the wanted direction for the TNF project: bind at pH 7.4, no binding at pH 6.0).  Default pH list: 7.4 6.0 (first = reference).

THREE estimates of the same quantity are produced for every complex (all UNCALIBRATED, rigid structure, no relaxation, no conformational response):
  P  ("PROPKA linkage")  existing proton-linkage estimate (scripts/pilot/ph_complex.py definition): sum over titratable groups within 6 A of the
                         partner of  -RT ln10 [log10(1+10^(pKa_c-pH)) - log10(1+10^(pKa_f-pH))] evaluated at the two pH values; pKa_c = PROPKA on the
                         complex, pKa_f = PROPKA on the partner cut from the SAME coordinates.  No PB.
  A  ("crisp states")    thermodynamic cycle  free(equilibrium) -> free(states of the complex) -> complex.
                         states s_c(pH) of every His/Asp/Glu/N-terminus/C-terminus are crisp (protonated iff pH < pKa_complex, PROPKA);
                         DG_A(pH) = [G_PB(complex) - G_PB(binder) - G_PB(target)] evaluated with IDENTICAL charges s_c(pH) in the three systems
                                    + sum over sites whose complex state differs from the preferred free state of
                                      RT ln10 |pH - pKa_free|  (proton-linkage cost of forcing the free partner into the complex state).
  B  ("fractional")      same cycle, mean-field: PB with PROPKA-pKa-weighted fractional charges theta_c = 1/(1+10^(pH-pKa_c)) on the same sites, same
                         charges in the three systems, plus sum_i RT [theta_c ln(theta_c/theta_f) + (1-theta_c) ln((1-theta_c)/(1-theta_f))]
                         (free energy of holding the free partner at occupancy theta_c instead of its equilibrium theta_f = 1/(1+10^(pH-pKa_free))).
Fixed-charge assumptions: Lys/Arg charged, Tyr/Cys neutral, PARSE force field charges and radii (PDB2PQR 3.7.1), His neutral = 0.5 HID + 0.5 HIE.
Groups whose PROPKA pKa says Lys/Arg/Tyr/Cys would be in the other state at the pH are reported as 'unmodelled_state_flags'.

Per-residue attribution is EXACT in the linear PB model: with K = M_complex - M_binder (+) M_target (Green's matrices of the three systems) and charge
vectors q_ref, q_low:  DDG_PB = sum_i dq_i * 0.5*(phi^K_i(q_ref) + phi^K_i(q_low)),  phi^K = phi_complex - phi_own-partner (potential at atom i, from APBS
`write atompot`), so each titrating site gets its own term (cross terms between two titrating sites are split half/half).  The residual between this sum and the
APBS energy-based DDG_PB is reported as attribution_closure (numerical interpolation error).  Linkage terms are added per site analytically.

APBS: module APBS/1.4.2.1-1-linux64 (APBS/3.4.1.Linux needs glibc>=2.30, nodes have 2.28: binary does not start - verified in
targets/ph/electrostatics/apbs_availability_check.txt) with a libreadline.so.6 -> libreadline.so.7 soname shim in work/ph/apbs_shim (LD_LIBRARY_PATH of the
child process only).  Input per run: mg-auto, lpbe, bcfl sdh, pdie (--pdie, default 4.0; 2.0 and 8.0 as sensitivity), sdie 78.54, srfm smol (probe 1.4 A, swin 0.3, sdens 10), chgm spl2, 0.150 M 1:1 salt
(ion radius 2.0 A), T 298.15 K.  The fine grid (fglen = extent of the COMPLEX + pad, centred on the complex bounding box) is IDENTICAL for the complex, the binder
alone and the target alone, so grid self-energy artefacts cancel in G_c - G_b - G_t (standard APBS binding-energy procedure).

Deterministic: no random numbers; PROPKA 3.5.1, PDB2PQR 3.7.1 (--noopt --nodebump to keep one common atomic model for all protonation states), APBS 1.4.2.
Usage:
  apbs_linkage.py --cif X.cif --binder-chain Z --target-chains A,B,C --pH 7.4 6.0 --out DIR [--id NAME] [--nproc 4] [--dime auto|129|161|193]
                  [--methods A,B] [--keep-work] [--no-pdb2pqr-check]
  apbs_linkage.py --list LIST.tsv --task-id N [--chunk K] --out-root ROOT      (batch; LIST columns: id<TAB>path<TAB>binder_chains<TAB>target_chains[<TAB>pdie<TAB>out_root<TAB>grid_shift x,y,z<TAB>dime])
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import gemmi
from scipy.spatial import cKDTree

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
VENV_BIN = f"{PROJ}/environment/venv_analysis/bin"
PDB2PQR = f"{VENV_BIN}/pdb2pqr"
PROPKA = f"{VENV_BIN}/propka3"
APBS_ROOT = "/vast/palmer/apps/avx2/software/APBS/1.4.2.1-1-linux64"
SHIM = f"{PROJ}/work/ph/apbs_shim"

R_KCAL = 0.0019872041
TEMP = 298.15
RT = R_KCAL * TEMP                     # kcal/mol (0.5925)
LN10 = math.log(10.0)
KJ2KCAL = 1.0 / 4.184
CONTACT_SHELL = 6.0                    # A, definition of the existing PROPKA-linkage estimate
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}
TITRATABLE_P = {"ASP", "GLU", "HIS", "CYS", "TYR", "LYS", "ARG", "N+", "C-"}
MODEL_PKA = {"C-": 3.20, "ASP": 3.80, "GLU": 4.50, "HIS": 6.50, "N+": 8.00}
NT_ATOMS = {"N", "CA", "H", "H1", "H2", "H3", "HA", "HA2", "HA3"}
CT_ATOMS = {"C", "O", "OXT", "HO", "HXT", "CA"}
BB_ATOMS = {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HA", "HA2", "HA3", "HO", "HXT"}
SITE_RES = {"HIS", "ASP", "GLU"}


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------- structure preparation
def prepare_structure(path, binder_chains, target_chains, wd):
    """Cut protein-only, hydrogen-free, first-altloc coordinates of the requested chains and write complex/binder/target PDB files
    with IDENTICAL coordinates.  Residues are renumbered 1..N per chain (a gap of +1 is inserted at backbone breaks); returns the map."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    want = list(binder_chains) + list(target_chains)
    if len(set(want)) != len(want):
        raise ValueError("binder and target chain lists overlap or repeat")
    resmap = {}                      # (chain, newnum) -> dict(orig_chain, orig_num, icode, name)
    chains_out = {}
    uniq_out = {}                    # same residues numbered 1..N over the WHOLE complex (PDB2PQR may re-label chains at breaks)
    uid2key = {}
    uid = 0
    warnings = []
    long_bonds = []
    for cname in want:
        ch = None
        for c in model:
            if c.name == cname:
                ch = c if ch is None else ch
        if ch is None:
            raise ValueError(f"chain {cname!r} not found in {path}; chains: {[c.name for c in model]}")
        newch = gemmi.Chain(cname)
        uch = gemmi.Chain(cname)
        prev_c = None
        prev_orig = None
        num = 0
        for r in ch:
            name = r.name
            if name == "MSE":
                name = "MET"
            if name not in AA3:
                continue
            if r.het_flag == "H" and r.name != "MSE":
                warnings.append(f"{cname}{r.seqid.num}{r.name}: HETATM amino-acid residue (adduct/modified) skipped")
                continue
            if r.find_atom("CA", "*") is None:
                warnings.append(f"{cname}{r.seqid.num}{r.name}: no CA, dropped")
                continue
            r2 = gemmi.Residue()
            r2.name = name
            n_atom = r.find_atom("N", "*")
            if prev_c is not None and n_atom is not None:
                dcn = prev_c.dist(n_atom.pos)
                if dcn > 1.8:
                    long_bonds.append(f"{cname}{r.seqid.num}:{dcn:.2f}")
            # numbering: keep the source numbering gaps visible (a jump >1 in the source numbering becomes +2), never reuse numbers
            if prev_orig is None:
                num = 1
            else:
                delta = r.seqid.num - prev_orig
                icode = (r.seqid.icode or " ").strip()
                num += 1 if (delta <= 1 or icode) else 2
            prev_orig = r.seqid.num
            r2.seqid = gemmi.SeqId(num, " ")
            uid += 1
            r2u = gemmi.Residue()
            r2u.name = name
            r2u.seqid = gemmi.SeqId(uid, " ")
            uid2key[uid] = (cname, num)
            for a in r:
                if r.name == "MSE" and a.name == "SE":
                    a2 = gemmi.Atom(a)
                    a2.name = "SD"
                    a2.element = gemmi.Element("S")
                    r2.add_atom(a2)
                    r2u.add_atom(a2)
                else:
                    r2.add_atom(a)
                    r2u.add_atom(a)
            uch.add_residue(r2u)
            c_atom = r.find_atom("C", "*")
            prev_c = c_atom.pos if c_atom is not None else None
            newch.add_residue(r2)
            resmap[(cname, num)] = dict(orig_chain=cname, orig_num=r.seqid.num, icode=(r.seqid.icode or " ").strip(), name=name)
        if len(newch) == 0:
            raise ValueError(f"chain {cname} has no amino-acid residues")
        chains_out[cname] = newch
        uniq_out[cname] = uch

    def write(names, p, src=None):
        src = src or chains_out
        s = gemmi.Structure()
        s.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
        m = gemmi.Model("1")
        for n in names:
            m.add_chain(src[n])
        s.add_model(m)
        s.setup_entities()
        s.write_pdb(p)
        return p

    paths = dict(complex=write(want, os.path.join(wd, "complex.pdb")),
                 complex_uniq=write(want, os.path.join(wd, "complex_uniq.pdb"), uniq_out),
                 binder=write(list(binder_chains), os.path.join(wd, "binder.pdb")),
                 target=write(list(target_chains), os.path.join(wd, "target.pdb")))
    if long_bonds:
        warnings.append(f"{len(long_bonds)} backbone C-N distances > 1.8 A (unphysical/broken bonds): {long_bonds[:8]}")
    return paths, resmap, warnings, uid2key


# ----------------------------------------------------------------------------------------------------------------- PROPKA / PDB2PQR
def run(cmd, cwd, log):
    with open(log, "w") as fh:
        p = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return p.returncode


def run_propka(pdb, wd):
    base = os.path.basename(pdb)
    rc = run([PROPKA, base], wd, os.path.join(wd, base[:-4] + ".propka.log"))
    pka = os.path.join(wd, base[:-4] + ".pka")
    if rc != 0 or not os.path.exists(pka):
        raise RuntimeError(f"PROPKA failed for {pdb}")
    out = {}
    on = False
    for ln in open(pka):
        if ln.startswith("SUMMARY OF THIS PREDICTION"):
            on = True
            continue
        if on:
            t = ln.split()
            if len(t) >= 5 and t[0] in TITRATABLE_P and re.fullmatch(r"-?\d+", t[1]) and len(t[2]) == 1:
                try:
                    out[(t[0], int(t[1]), t[2])] = float(t[3])
                except ValueError:
                    pass
    return out


def write_renamed(src, dst, mapping):
    with open(src) as fi, open(dst, "w") as fo:
        for ln in fi:
            if ln.startswith(("ATOM", "HETATM")):
                rn = ln[17:20]
                ln = ln[:17] + mapping.get(rn, rn) + ln[20:]
            fo.write(ln)


def run_pdb2pqr(pdb, pqr, extra, wd):
    cmd = [PDB2PQR, "--ff", "PARSE", "--keep-chain", "--drop-water"] + extra + [pdb, pqr]
    rc = run(cmd, wd, pqr[:-4] + ".log")
    if rc != 0 or not os.path.exists(pqr):
        raise RuntimeError(f"pdb2pqr failed: {' '.join(cmd)}")
    return " ".join(cmd)


def parse_pqr(path, uid2key=None):
    """atoms as (chain, resnum, resname, atomname, xyz, q, r); with uid2key the globally unique residue number is translated back to (chain, local number)
    (PDB2PQR may re-label chains at chain breaks, the residue number is the reliable key)."""
    out = []
    for ln in open(path):
        if ln.startswith(("ATOM", "HETATM")):
            ch, num = ln[21], int(ln[22:26])
            if uid2key is not None:
                ch, num = uid2key[num]
            out.append((ch, num, ln[17:20].strip(), ln[12:16].strip(),
                        np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]), float(ln[54:62]), float(ln[62:70])))
    return out


def build_model(wd, resmap, uid2key, chain_order, nproc, log):
    """Common atomic model for all protonation states.  Runs PDB2PQR (PARSE, --noopt --nodebump) three times on the complex with forced residue states:
       P  = HIP/ASH/GLH, charged N-terminus, neutral C-terminus  (all sites protonated)
       D1 = HID, ASP, GLU, neutral N-terminus, charged C-terminus (all sites deprotonated, His tautomer HID)
       D2 = same with HIE.   neutral His charge = 0.5 (HID) + 0.5 (HIE).
    Every atom whose charge/presence differs between forms belongs to a titratable site (His/Asp/Glu side chain, N- or C-terminus)."""
    cplx = paths_complex_uniq = os.path.join(wd, "complex_uniq.pdb")
    forms = {}
    cmds = []
    fallbacks = []
    specs = {"P": ({"HIS": "HIP", "ASP": "ASH", "GLU": "GLH"}, "--neutralc"),
             "D1": ({"HIS": "HID"}, "--neutraln"),
             "D2": ({"HIS": "HIE"}, "--neutraln")}
    jobs = []
    for tag, (rename, term) in specs.items():
        pin = os.path.join(wd, f"form_{tag}_in.pdb")
        write_renamed(cplx, pin, rename)
        jobs.append((tag, pin, os.path.join(wd, f"form_{tag}.pqr"), term))

    def run_form(job):
        tag, pin, pqr, term = job
        try:
            return run_pdb2pqr(pin, pqr, ["--noopt", "--nodebump", term], wd)
        except RuntimeError:
            # PDB2PQR cannot neutralise a terminal PRO (non-integer residue charge): fall back to the default (charged) terminus for ALL chains in this form,
            # i.e. that terminus is then a fixed charge (not a titratable site) in this complex
            fallbacks.append(f"{tag}: pdb2pqr failed with {term}; terminus kept in its default charged state (not a titratable site)")
            return run_pdb2pqr(pin, pqr, ["--noopt", "--nodebump"], wd)
    with ThreadPoolExecutor(max_workers=min(3, nproc)) as ex:
        futs = {j[0]: ex.submit(run_form, j) for j in jobs}
        for tag, f in futs.items():
            cmds.append(f.result())
    for tag, _, pqr, _ in jobs:
        forms[tag] = parse_pqr(pqr, uid2key)
    first = {}
    last = {}
    for (ch, n) in resmap:
        first[ch] = min(first.get(ch, 10 ** 9), n)
        last[ch] = max(last.get(ch, -1), n)
    # group atoms by residue, preserving the file order of form P (then atoms only present elsewhere)
    res_atoms = {}
    order = []
    for tag in ("P", "D1", "D2"):
        for (ch, num, rn, name, xyz, q, r) in forms[tag]:
            key = (ch, num)
            if key not in res_atoms:
                res_atoms[key] = {}
                order.append(key)
            res_atoms[key].setdefault(name, {})[tag] = (xyz, q, r)
    # terminal-type residues (chain ends AND fragment ends where PDB2PQR placed termini): variable N-terminal / C-terminal marker atoms
    res_nt, res_ct = {}, {}
    for key, d in res_atoms.items():
        for name, f in d.items():
            qs = [f[t][1] if t in f else None for t in ("P", "D1", "D2")]
            var = any(v is None for v in qs) or max(abs(qs[0] - qs[1]), abs(qs[0] - qs[2])) > 1e-6
            if var and name in ("H1", "H2", "H3"):
                res_nt[key] = True
            if var and name in ("OXT", "HO", "HXT"):
                res_ct[key] = True
    atoms = []                 # dict per atom
    sites = {}                 # (group, chain, resnum) -> index
    site_list = []
    n_fixed_mismatch = 0
    weird = []
    chain_rank = {c: i for i, c in enumerate(chain_order)}
    order.sort(key=lambda k: (chain_rank[k[0]], k[1]))
    for key in order:
        ch, num = key
        base = resmap[key]["name"]
        for name, f in res_atoms[key].items():
            qs = {t: f[t][1] if t in f else None for t in ("P", "D1", "D2")}
            variable = any(v is None for v in qs.values()) or max(abs(qs["P"] - qs["D1"]), abs(qs["P"] - qs["D2"])) > 1e-6
            rad = max(f[t][2] for t in f)
            if not variable:
                xyz = f["P"][0]
                if max(np.linalg.norm(f[t][0] - xyz) for t in f) > 0.05:
                    n_fixed_mismatch += 1
                atoms.append(dict(chain=ch, num=num, res=base, name=name, xyz=xyz, r=rad, q=qs["P"], site=-1, qP=0.0, qD=0.0))
                continue
            if name in NT_ATOMS and res_nt.get(key, False):
                grp = "N+"
            elif name in CT_ATOMS and res_ct.get(key, False):
                grp = "C-"
            elif base in SITE_RES and name not in BB_ATOMS:
                grp = base
            else:
                grp = None
            if grp is None:
                weird.append(f"{ch}{num}{base}:{name}")
                atoms.append(dict(chain=ch, num=num, res=base, name=name, xyz=f["P"][0] if "P" in f else f["D1"][0], r=rad,
                                  q=qs["P"] if qs["P"] is not None else 0.0, site=-1, qP=0.0, qD=0.0))
                continue
            skey = (grp, ch, num)
            if skey not in sites:
                sites[skey] = len(site_list)
                site_list.append(dict(group=grp, chain=ch, num=num, res=base))
            si = sites[skey]
            qP = qs["P"] or 0.0
            if grp == "HIS":
                qD = 0.5 * (qs["D1"] or 0.0) + 0.5 * (qs["D2"] or 0.0)
            else:
                qD = qs["D1"] or 0.0
            # coordinates: P if present else D1/D2; if both exist and disagree -> two entries
            dtag = "D1" if "D1" in f else "D2"
            if "P" in f and dtag in f and np.linalg.norm(f["P"][0] - f[dtag][0]) > 0.05:
                atoms.append(dict(chain=ch, num=num, res=base, name=name, xyz=f["P"][0], r=f["P"][2], q=0.0, site=si, qP=qP, qD=0.0))
                atoms.append(dict(chain=ch, num=num, res=base, name=name, xyz=f[dtag][0], r=f[dtag][2], q=0.0, site=si, qP=0.0, qD=qD))
            else:
                xyz = f["P"][0] if "P" in f else f[dtag][0]
                atoms.append(dict(chain=ch, num=num, res=base, name=name, xyz=xyz, r=rad, q=0.0, site=si, qP=qP, qD=qD))
    model = dict(
        chain=np.array([a["chain"] for a in atoms]), num=np.array([a["num"] for a in atoms]), res=np.array([a["res"] for a in atoms]),
        name=np.array([a["name"] for a in atoms]), xyz=np.array([a["xyz"] for a in atoms]), r=np.array([a["r"] for a in atoms]),
        q_fixed=np.array([a["q"] for a in atoms]), site=np.array([a["site"] for a in atoms], dtype=int),
        qP=np.array([a["qP"] for a in atoms]), qD=np.array([a["qD"] for a in atoms]))
    log(f"model: {len(atoms)} atoms, {len(site_list)} titratable sites (HIS/ASP/GLU/N+/C-); fixed-atom coordinate mismatches between forms: {n_fixed_mismatch}; unclassified variable atoms: {len(weird)} {weird[:5]}")
    return model, site_list, dict(pdb2pqr_cmds=cmds, n_unclassified=len(weird), unclassified=weird[:20], n_fixed_coord_mismatch=n_fixed_mismatch, terminus_fallbacks=fallbacks)


def charges(model, theta):
    """theta: per-site protonated fraction (array over sites)."""
    q = model["q_fixed"].copy()
    s = model["site"]
    m = s >= 0
    th = theta[s[m]]
    q[m] = th * model["qP"][m] + (1.0 - th) * model["qD"][m]
    return q


# ----------------------------------------------------------------------------------------------------------------- APBS
def apbs_env():
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{APBS_ROOT}/lib:{SHIM}:" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = "1"
    return env


def write_pqr(path, model, idx, q):
    with open(path, "w") as fh:
        for k, i in enumerate(idx, start=1):
            x, y, z = model["xyz"][i]
            fh.write(f"ATOM  {k:5d} {model['name'][i]:<4s} {model['res'][i]:3s} {model['chain'][i]:1s} {int(model['num'][i]):4d}    "
                     f"{x:8.3f} {y:8.3f} {z:8.3f} {q[i]:8.4f} {model['r'][i]:7.4f}\n")


def apbs_input(pqr, stem, grid):
    cx, cy, cz = grid["center"]
    d = grid["dime"]
    return f"""read
    mol pqr {os.path.basename(pqr)}
end
elec name {stem}
    mg-auto
    dime {d} {d} {d}
    cglen {grid['cglen']:.1f} {grid['cglen']:.1f} {grid['cglen']:.1f}
    fglen {grid['fglen']:.1f} {grid['fglen']:.1f} {grid['fglen']:.1f}
    cgcent {cx:.3f} {cy:.3f} {cz:.3f}
    fgcent {cx:.3f} {cy:.3f} {cz:.3f}
    mol 1
    lpbe
    bcfl sdh
    pdie {grid['pdie']:.1f}
    sdie 78.54
    srfm smol
    chgm spl2
    srad 1.4
    swin 0.3
    sdens 10.0
    ion charge 1 conc 0.150 radius 2.0
    ion charge -1 conc 0.150 radius 2.0
    temp 298.15
    calcenergy total
    calcforce no
    write atompot flat {stem}_atompot
end
print elecEnergy {stem} end
quit
"""


def run_apbs_job(wd, stem, grid, keep):
    inp = os.path.join(wd, stem + ".in")
    t0 = time.time()
    with open(os.path.join(wd, stem + ".log"), "w") as fh:
        p = subprocess.run(["nice", "-n", "10", f"{APBS_ROOT}/bin/apbs", os.path.basename(inp)], cwd=wd, env=apbs_env(),
                           stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    e = None
    for ln in open(os.path.join(wd, stem + ".log")):
        m = re.search(r"Global net ELEC energy =\s+([-+0-9.eE]+) kJ/mol", ln)
        if m:
            e = float(m.group(1))
    ap = os.path.join(wd, stem + "_atompot.txt")
    if p.returncode != 0 or e is None or not os.path.exists(ap):
        raise RuntimeError(f"APBS failed for {stem} (rc={p.returncode}); see {wd}/{stem}.log")
    phi = np.array([float(l) for l in open(ap) if l.strip() and not l.startswith("#")])
    if not keep:
        os.remove(ap)
    return dict(stem=stem, E_kJ=e, phi=phi, seconds=dt)


VALID_DIME = [65, 97, 129, 161, 193, 225, 257]


def choose_grid(model, pad, dime_opt, max_spacing, max_dime):
    xyz = model["xyz"]
    lo, hi = xyz.min(0), xyz.max(0)
    ext = float((hi - lo).max())
    fglen = math.ceil(ext + pad)
    if dime_opt == "auto":
        need = fglen / max_spacing + 1
        dime = next((d for d in VALID_DIME if d >= need), VALID_DIME[-1])
        dime = min(dime, max_dime)
    else:
        dime = int(dime_opt)
    return dict(center=[float(x) for x in (hi + lo) / 2], extent_A=ext, fglen=float(fglen), cglen=float(math.ceil(1.7 * fglen)),
                dime=dime, spacing_A=fglen / (dime - 1))


# ----------------------------------------------------------------------------------------------------------------- analysis helpers
def contacts_and_his(model, binder_chains, target_chains):
    heavy = np.array([not n.startswith("H") for n in model["name"]])
    isb = np.isin(model["chain"], list(binder_chains))
    xb = model["xyz"][heavy & isb]
    xt = model["xyz"][heavy & ~isb]
    tree_t = cKDTree(xt)
    tree_b = cKDTree(xb)
    out = dict(binder_his=[], interface_his=[], interface_his_dist={})
    resb = [(c, n) for c, n, r in sorted(set(zip(model["chain"][isb], model["num"][isb], model["res"][isb])), key=lambda t: (t[0], t[1])) if r == "HIS"]
    for (c, n) in resb:
        m = heavy & (model["chain"] == c) & (model["num"] == n) & ~np.isin(model["name"], list(BB_ATOMS))
        pts = model["xyz"][m]
        d = tree_t.query(pts)[0].min() if len(pts) else 99.0
        out["binder_his"].append(f"{c}{n}")
        if d <= 5.0:
            out["interface_his"].append(f"H{n}")
            out["interface_his_dist"][f"H{n}"] = round(float(d), 2)
    return out, tree_b, tree_t, heavy, isb


def shell_flags(model, heavy, isb, shell=CONTACT_SHELL):
    """for each residue (chain,num): min distance of any heavy atom to the other partner."""
    res = {}
    xb = model["xyz"][heavy & isb]
    xt = model["xyz"][heavy & ~isb]
    tb, tt = cKDTree(xb), cKDTree(xt)
    for i in np.where(heavy)[0]:
        k = (model["chain"][i], int(model["num"][i]))
        d = (tt if isb[i] else tb).query(model["xyz"][i])[0]
        if d < res.get(k, 1e9):
            res[k] = float(d)
    return res


def linkage_term(pka_c, pka_f, ph_ref, ph_low):
    def lr(ph):
        return math.log10((1 + 10 ** (pka_c - ph)) / (1 + 10 ** (pka_f - ph)))
    return -RT * LN10 * (lr(ph_low) - lr(ph_ref))


def theta(pka, ph):
    return 1.0 / (1.0 + 10.0 ** (ph - pka))


def penalty_A(pka_c, pka_f, ph):
    sc = 1 if ph < pka_c else 0
    sf = 1 if ph < pka_f else 0
    return RT * LN10 * abs(ph - pka_f) if sc != sf else 0.0


def penalty_B(pka_c, pka_f, ph):
    tc, tf = theta(pka_c, ph), theta(pka_f, ph)
    eps = 1e-12
    tc = min(max(tc, eps), 1 - eps)
    tf = min(max(tf, eps), 1 - eps)
    return RT * (tc * math.log(tc / tf) + (1 - tc) * math.log((1 - tc) / (1 - tf)))


# ----------------------------------------------------------------------------------------------------------------- main per-complex routine
def score_complex(cif, binder_chains, target_chains, out, cid=None, phs=(7.4, 6.0), nproc=4, dime="auto", methods=("A", "B"),
                  keep_work=False, pdb2pqr_check=True, pad=30.0, max_spacing=0.70, max_dime=193, grid_shift=(0.0, 0.0, 0.0), quiet=False, pdie=4.0, freeze=()):
    t_start = time.time()
    cid = cid or os.path.splitext(os.path.basename(cif))[0]
    out = os.path.abspath(out)
    cif = os.path.abspath(cif)
    os.makedirs(out, exist_ok=True)
    wd = os.path.join(out, "work")
    os.makedirs(wd, exist_ok=True)
    logf = open(os.path.join(out, "run.log"), "w")

    def log(msg):
        line = f"[{utc()}] {msg}"
        logf.write(line + "\n")
        logf.flush()
        if not quiet:
            print(line, flush=True)

    ph_ref, ph_low = float(phs[0]), float(phs[1])
    timings = {}
    log(f"complex {cid}: {cif}  binder={binder_chains} target={target_chains} pH {list(phs)}")
    t0 = time.time()
    paths, resmap, warns, uid2key = prepare_structure(cif, binder_chains, target_chains, wd)
    chain_order = list(binder_chains) + list(target_chains)
    # ---- PROPKA on the three systems (+ optional pdb2pqr --with-ph consistency check on the complex)
    with ThreadPoolExecutor(max_workers=max(1, min(nproc, 5))) as ex:
        f_pk = {k: ex.submit(run_propka, paths[k], wd) for k in ("complex", "binder", "target")}
        f_chk = {}
        if pdb2pqr_check:
            for ph in phs:
                f_chk[ph] = ex.submit(run_pdb2pqr, paths["complex_uniq"], os.path.join(wd, f"check_pH{ph}.pqr"),
                                      ["--with-ph", str(ph), "--titration-state-method", "propka"], wd)
        pk = {k: f.result() for k, f in f_pk.items()}
        chk_err = {}
        for ph, f in f_chk.items():
            try:
                f.result()
            except Exception as e:       # the consistency check must never abort the scoring (e.g. PDB2PQR non-integer-charge refusal)
                chk_err[ph] = str(e)[-200:]
    timings["propka_pdb2pqr_check_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    model, site_list, minfo = build_model(wd, resmap, uid2key, chain_order, nproc, log)
    timings["model_build_s"] = round(time.time() - t0, 1)
    isb_atom = np.isin(model["chain"], list(binder_chains))
    idx_all = np.arange(len(model["xyz"]))
    idx = dict(c=idx_all, b=idx_all[isb_atom], t=idx_all[~isb_atom])
    # ---- sites: pKa_c, pKa_f
    ns = len(site_list)
    pka_c = np.zeros(ns)
    pka_f = np.zeros(ns)
    missing_pka = []
    for k, s in enumerate(site_list):
        grp = s["group"]
        num = s["num"]
        ch = s["chain"]
        side = "binder" if ch in binder_chains else "target"
        s["side"] = side
        key = (grp, num, ch)
        c = pk["complex"].get(key)
        f = pk["binder" if side == "binder" else "target"].get(key)
        if c is None or f is None:
            missing_pka.append(f"{grp}{num}{ch}")
        pka_c[k] = c if c is not None else (f if f is not None else MODEL_PKA[grp])
        pka_f[k] = f if f is not None else pka_c[k]
        s["pka_complex"] = float(pka_c[k])
        s["pka_free"] = float(pka_f[k])
        o = resmap[(ch, num)]
        s["label"] = (("Nterm" if grp == "N+" else "Cterm") + f"{num}{ch}") if grp in ("N+", "C-") else f"{ {'HIS': 'H', 'ASP': 'D', 'GLU': 'E'}[grp] }{num}{ch}"
        s["orig"] = f"{o['orig_chain']}:{o['orig_num']}{o['icode']}"
    if missing_pka:
        log(f"WARNING: PROPKA group missing for {len(missing_pka)} sites (model/complex pKa substituted): {missing_pka[:10]}")
    # ---- charge vectors
    qv = {}
    th_state = {}
    for m in methods:
        for ph in phs:
            if m == "A":
                th = (ph < pka_c).astype(float)
            else:
                th = np.array([theta(p, ph) for p in pka_c])
            th_state[(m, ph)] = th
            qv[(m, ph)] = charges(model, th)
    grid = choose_grid(model, pad, dime, max_spacing, max_dime)
    shift = np.array(grid_shift, float)
    grid["center"] = [float(x) for x in (np.array(grid["center"]) + shift)]
    grid["pdie"] = float(pdie)
    grid["grid_shift_A"] = [float(x) for x in shift]
    log(f"grid: dime {grid['dime']}^3, fglen {grid['fglen']} A, cglen {grid['cglen']} A, spacing {grid['spacing_A']:.3f} A, centre {[round(x, 2) for x in grid['center']]} (shift {[float(x) for x in shift]}), pdie {pdie}")
    # ---- APBS runs
    t0 = time.time()
    jobs = []
    for m in methods:
        for ph in phs:
            for s in ("c", "b", "t"):
                stem = f"{s}_{m}_{ph}"
                pqr = os.path.join(wd, stem + ".pqr")
                write_pqr(pqr, model, idx[s], qv[(m, ph)])
                with open(os.path.join(wd, stem + ".in"), "w") as fh:
                    fh.write(apbs_input(pqr, stem, grid))
                jobs.append(stem)
    res = {}
    with ThreadPoolExecutor(max_workers=max(1, nproc)) as ex:
        futs = {j: ex.submit(run_apbs_job, wd, j, grid, keep_work) for j in jobs}
        for j, f in futs.items():
            res[j] = f.result()
    timings["apbs_wall_s"] = round(time.time() - t0, 1)
    timings["apbs_cpu_s_sum"] = round(sum(r["seconds"] for r in res.values()), 1)
    log(f"APBS: {len(jobs)} runs, wall {timings['apbs_wall_s']} s, summed {timings['apbs_cpu_s_sum']} s")
    # ---- energies
    summary = dict(id=cid, cif=cif, cif_sha256=sha256(cif) if os.path.exists(cif) else None, binder_chains=list(binder_chains), target_chains=list(target_chains),
                   pH=list(phs), created_utc=utc(), n_residues=dict(binder=int(sum(1 for k in resmap if k[0] in binder_chains)),
                                                                       target=int(sum(1 for k in resmap if k[0] not in binder_chains))),
                   grid=grid, warnings=warns, model=minfo)
    G = {}
    for m in methods:
        for ph in phs:
            Gc, Gb, Gt = (res[f"{s}_{m}_{ph}"]["E_kJ"] * KJ2KCAL for s in ("c", "b", "t"))
            G[(m, ph)] = dict(G_complex=Gc, G_binder=Gb, G_target=Gt, dG_PB=Gc - Gb - Gt)
    # ---- linkage penalties per site
    pen = {}
    for m in methods:
        for ph in phs:
            fn = penalty_A if m == "A" else penalty_B
            pen[(m, ph)] = np.array([fn(pka_c[k], pka_f[k], ph) for k in range(ns)])
    meth_out = {}
    for m in methods:
        mo = {}
        for ph in phs:
            g = G[(m, ph)]
            mo[f"pH{ph}"] = dict(dG_PB_kcal=round(g["dG_PB"], 4), linkage_penalty_kcal=round(float(pen[(m, ph)].sum()), 4),
                                 dG_el_total_kcal=round(g["dG_PB"] + float(pen[(m, ph)].sum()), 4),
                                 G_complex_kcal=round(g["G_complex"], 3), G_binder_kcal=round(g["G_binder"], 3), G_target_kcal=round(g["G_target"], 3))
        dd_pb = G[(m, ph_low)]["dG_PB"] - G[(m, ph_ref)]["dG_PB"]
        dd_link = float(pen[(m, ph_low)].sum() - pen[(m, ph_ref)].sum())
        mo["ddg_low_vs_ref_kcal"] = round(dd_pb + dd_link, 4)
        mo["ddg_PB_part_kcal"] = round(dd_pb, 4)
        mo["ddg_linkage_part_kcal"] = round(dd_link, 4)
        meth_out[m] = mo
    summary["methods"] = meth_out
    # ---- per-site attribution (exact in linear PB)
    sites_out = {}
    for m in methods:
        dq = qv[(m, ph_low)] - qv[(m, ph_ref)]
        phiK = {}
        for ph in (ph_ref, ph_low):
            pc = res[f"c_{m}_{ph}"]["phi"]
            pb = res[f"b_{m}_{ph}"]["phi"]
            pt = res[f"t_{m}_{ph}"]["phi"]
            k = pc.copy()
            k[idx["b"]] -= pb
            k[idx["t"]] -= pt
            phiK[ph] = k
        contrib_atom = RT * dq * 0.5 * (phiK[ph_ref] + phiK[ph_low])      # phi in kT/e
        per_site_pb = np.zeros(ns)
        for i in np.where(model["site"] >= 0)[0]:
            per_site_pb[model["site"][i]] += contrib_atom[i]
        per_site_link = pen[(m, ph_low)] - pen[(m, ph_ref)]
        closure = float(per_site_pb.sum() - meth_out[m]["ddg_PB_part_kcal"])
        meth_out[m]["attribution_PB_sum_kcal"] = round(float(per_site_pb.sum()), 4)
        meth_out[m]["attribution_closure_kcal"] = round(closure, 4)
        sites_out[m] = (per_site_pb, per_site_link)
    # ---- optional exact check of the attribution: hold one site at its reference-pH state in the low-pH calculation (Method A) and recompute
    freeze_out = {}
    if freeze and "A" in methods:
        by_label = {s["label"]: k for k, s in enumerate(site_list)}
        for lab in freeze:
            k = by_label.get(lab)
            if k is None:
                freeze_out[lab] = "site not found"
                continue
            th = th_state[("A", ph_low)].copy()
            th[k] = th_state[("A", ph_ref)][k]
            q = charges(model, th)
            stems = []
            for sname in ("c", "b", "t"):
                stem = f"frz_{lab}_{sname}"
                pqr = os.path.join(wd, stem + ".pqr")
                write_pqr(pqr, model, idx[sname], q)
                with open(os.path.join(wd, stem + ".in"), "w") as fh:
                    fh.write(apbs_input(pqr, stem, grid))
                stems.append(stem)
            with ThreadPoolExecutor(max_workers=max(1, nproc)) as ex:
                rr = [f.result() for f in [ex.submit(run_apbs_job, wd, st, grid, False) for st in stems]]
            Gc2, Gb2, Gt2 = (r["E_kJ"] * KJ2KCAL for r in rr)
            ddg_pb_frozen = (Gc2 - Gb2 - Gt2) - G[("A", ph_ref)]["dG_PB"]
            exact = meth_out["A"]["ddg_PB_part_kcal"] - ddg_pb_frozen
            freeze_out[lab] = dict(exact_PB_contribution_kcal=round(exact, 4), attribution_PB_kcal=round(float(sites_out["A"][0][k]), 4),
                                   ddg_PB_with_site_frozen_kcal=round(ddg_pb_frozen, 4))
            log(f"freeze test {lab}: exact PB contribution {exact:+.3f} vs attribution {sites_out['A'][0][k]:+.3f} kcal/mol")
    # ---- Method P (existing PROPKA linkage) and structure annotations
    info, _, _, heavy, isb_h = contacts_and_his(model, binder_chains, target_chains)
    shell = shell_flags(model, heavy, isb_h)
    P_rows = []
    for key, c in pk["complex"].items():
        grp, num, ch = key
        if grp not in TITRATABLE_P:
            continue
        side = "binder" if ch in binder_chains else "target"
        f = pk["binder" if side == "binder" else "target"].get(key)
        if f is None:
            continue
        d = shell.get((ch, num))
        if d is None or d > CONTACT_SHELL:
            continue
        P_rows.append(dict(side=side, chain=ch, resnum=num, group=grp, pka_complex=c, pka_free=f, delta_pka=round(c - f, 2),
                           min_dist_to_partner=round(d, 2), ddg=round(linkage_term(c, f, ph_ref, ph_low), 3)))
    P_total = round(sum(r["ddg"] for r in P_rows), 3)
    summary["method_P_propka_linkage"] = dict(ddg_low_vs_ref_kcal=P_total, n_groups_in_6A_shell=len(P_rows),
                                              definition="scripts/pilot/ph_complex.py: groups within 6 A of the partner, independent-site linkage, positive = weaker at low pH", groups=P_rows)
    summary["binder_his"] = info["binder_his"]
    summary["interface_his_5A"] = info["interface_his"]
    summary["interface_his_dist_A"] = info["interface_his_dist"]
    # ---- site table
    srows = []
    for k, s in enumerate(site_list):
        o = resmap[(s["chain"], s["num"])]
        d = shell.get((s["chain"], s["num"]))
        row = dict(label=s["label"], group=s["group"], side=s["side"], chain=s["chain"], resnum=s["num"], orig=s["orig"], resname=s["res"],
                   pka_complex=round(s["pka_complex"], 2), pka_free=round(s["pka_free"], 2), delta_pka=round(s["pka_complex"] - s["pka_free"], 2),
                   min_dist_to_partner_A=None if d is None else round(d, 2))
        for m in methods:
            row[f"theta_{m}_ref"] = round(float(th_state[(m, ph_ref)][k]), 3)
            row[f"theta_{m}_low"] = round(float(th_state[(m, ph_low)][k]), 3)
            pb, lk = sites_out[m][0][k], sites_out[m][1][k]
            row[f"{m}_PB"] = round(float(pb), 4)
            row[f"{m}_linkage"] = round(float(lk), 4)
            row[f"{m}_total"] = round(float(pb + lk), 4)
        srows.append(row)
    summary["sites"] = [r for r in srows if any(abs(r.get(f"{m}_total", 0)) > 0.005 or abs(r.get(f"theta_{m}_low", 0) - r.get(f"theta_{m}_ref", 0)) > 0.01 for m in methods)]
    summary["n_sites_total"] = len(srows)
    summary["attribution_freeze_test_A"] = freeze_out
    # unmodelled state flags (Lys/Arg/Tyr/Cys with anomalous pKa near the pH window)
    flags = []
    for (grp, num, ch), c in pk["complex"].items():
        for ph in phs:
            if grp in ("LYS", "ARG") and c < ph:
                flags.append(f"{grp}{num}{ch} pKa {c:.2f} < pH {ph}: would be neutral (modelled charged)")
            if grp in ("TYR", "CYS") and c < ph:
                flags.append(f"{grp}{num}{ch} pKa {c:.2f} < pH {ph}: would be anionic (modelled neutral)")
    summary["unmodelled_state_flags"] = sorted(set(flags))
    # pdb2pqr consistency check of the crisp states
    if pdb2pqr_check:
        chk = {}
        for ph in phs:
            if ph in chk_err or not os.path.exists(os.path.join(wd, f"check_pH{ph}.pqr")):
                chk[f"pH{ph}"] = dict(failed=chk_err.get(ph, "no output"))
                continue
            names = {}
            for (ch, num, rn, name, xyz, q, r) in parse_pqr(os.path.join(wd, f"check_pH{ph}.pqr"), uid2key):
                names[(ch, num)] = rn
            mism = []
            ntot = 0
            for k, s in enumerate(site_list):
                if s["group"] not in SITE_RES:
                    continue
                rn = names.get((s["chain"], s["num"]))
                prot = None
                if s["group"] == "HIS":
                    prot = (rn == "HIP")
                elif s["group"] == "ASP":
                    prot = (rn == "ASH")
                elif s["group"] == "GLU":
                    prot = (rn == "GLH")
                ntot += 1
                mine = bool(th_state[("A", ph)][k] > 0.5) if "A" in methods else bool(ph < pka_c[k])
                if prot != mine:
                    mism.append(f"{s['label']}: pdb2pqr {rn} vs crisp {'prot' if mine else 'deprot'} (pKa_c {s['pka_complex']:.2f})")
            chk[f"pH{ph}"] = dict(n_sites_compared=ntot, n_mismatch=len(mism), mismatches=mism[:20])
        summary["pdb2pqr_with_ph_state_check"] = chk
    # ---- top contributors (by method A total, then B)
    def top(side, m, n=4):
        rows = [r for r in srows if r["side"] == side and f"{m}_total" in r]
        rows = sorted(rows, key=lambda r: -abs(r[f"{m}_total"]))[:n]
        return [(f"{r['label']}", r[f"{m}_total"]) for r in rows if abs(r[f"{m}_total"]) >= 0.005]
    summary["top_contributors"] = {m: dict(target=top("target", m), binder=top("binder", m)) for m in methods}
    summary["timings_s"] = dict(timings, total_s=round(time.time() - t_start, 1))
    summary["tool_versions"] = dict(apbs="1.4.2 (module APBS/1.4.2.1-1-linux64)", pdb2pqr="3.7.1", propka="3.5.1", force_field="PARSE",
                                    gemmi=gemmi.__version__, numpy=np.__version__)
    summary["parameters"] = dict(pdie=float(pdie), sdie=78.54, ionic_strength_M=0.150, ion_radius_A=2.0, equation="lpbe", bcfl="sdh", srfm="smol", srad=1.4, swin=0.3,
                                 sdens=10.0, chgm="spl2", temp_K=TEMP, grid_pad_A=pad, sign="positive = binding weaker at low pH")
    summary["residue_map_note"] = "residues renumbered 1..N per chain (gaps +1); orig field in 'sites' gives the source chain:number"
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(out, "sites.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(srows)
    rec = record_row(summary, methods)
    with open(os.path.join(out, "record.tsv"), "w") as fh:
        fh.write("\t".join(rec.keys()) + "\n" + "\t".join(str(v) for v in rec.values()) + "\n")
    if not keep_work:
        for f in glob.glob(os.path.join(wd, "*.pqr")) + glob.glob(os.path.join(wd, "*_in.pdb")) + glob.glob(os.path.join(wd, "*.in")):
            os.remove(f)
    log(f"done in {summary['timings_s']['total_s']} s: " + ", ".join(f"{m}: {meth_out[m]['ddg_low_vs_ref_kcal']:+.2f}" for m in methods) + f", P: {P_total:+.2f} kcal/mol")
    logf.close()
    return summary


RECORD_FIELDS = ["id", "pH_ref", "pH_low", "ddg_A_kcal", "ddg_A_PB", "ddg_A_link", "ddg_B_kcal", "ddg_B_PB", "ddg_B_link", "ddg_P_propka_kcal",
                 "dG_A_ref", "dG_A_low", "dG_B_ref", "dG_B_low", "closure_A", "closure_B", "n_binder_his", "interface_his", "top_target_A", "top_binder_A",
                 "n_pdb2pqr_state_mismatch", "grid_spacing_A", "seconds"]


def record_row(s, methods):
    ph = s["pH"]
    M = s["methods"]

    def g(m, k, default=""):
        return M.get(m, {}).get(k, default)

    def dg(m, i):
        return M.get(m, {}).get(f"pH{ph[i]}", {}).get("dG_el_total_kcal", "")

    def tops(side, m="A"):
        t = s["top_contributors"].get(m, {}).get(side, [])
        return ";".join(f"{a}:{b:+.2f}" for a, b in t)
    mm = sum(v.get("n_mismatch", 0) for v in s.get("pdb2pqr_with_ph_state_check", {}).values()) if "pdb2pqr_with_ph_state_check" in s else ""
    return dict(id=s["id"], pH_ref=ph[0], pH_low=ph[1], ddg_A_kcal=g("A", "ddg_low_vs_ref_kcal"), ddg_A_PB=g("A", "ddg_PB_part_kcal"),
                ddg_A_link=g("A", "ddg_linkage_part_kcal"), ddg_B_kcal=g("B", "ddg_low_vs_ref_kcal"), ddg_B_PB=g("B", "ddg_PB_part_kcal"),
                ddg_B_link=g("B", "ddg_linkage_part_kcal"), ddg_P_propka_kcal=s["method_P_propka_linkage"]["ddg_low_vs_ref_kcal"],
                dG_A_ref=dg("A", 0), dG_A_low=dg("A", 1), dG_B_ref=dg("B", 0), dG_B_low=dg("B", 1),
                closure_A=g("A", "attribution_closure_kcal"), closure_B=g("B", "attribution_closure_kcal"),
                n_binder_his=len(s["binder_his"]), interface_his=",".join(s["interface_his_5A"]), top_target_A=tops("target"), top_binder_A=tops("binder"),
                n_pdb2pqr_state_mismatch=mm, grid_spacing_A=round(s["grid"]["spacing_A"], 3), seconds=s["timings_s"]["total_s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cif")
    ap.add_argument("--binder-chain", default="Z", help="comma list")
    ap.add_argument("--target-chains", default="A,B,C", help="comma list")
    ap.add_argument("--pH", nargs="+", type=float, default=[7.4, 6.0])
    ap.add_argument("--out")
    ap.add_argument("--id")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--dime", default="auto")
    ap.add_argument("--max-dime", type=int, default=193)
    ap.add_argument("--pad", type=float, default=30.0)
    ap.add_argument("--methods", default="A,B", help="A,B | A | B | P (P = PROPKA linkage only, no PB; ~3 s per complex)")
    ap.add_argument("--freeze", default="", help="comma list of site labels (e.g. E29Z,E146A): exact neutralisation test of the attribution (Method A)")
    ap.add_argument("--pdie", type=float, default=4.0, help="solute dielectric (default 4.0, declared a priori; 2 and 8 are run as sensitivity)")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--no-pdb2pqr-check", action="store_true")
    ap.add_argument("--grid-shift", default="0,0,0", help="x,y,z shift of the grid centre in A (numerical-noise test)")
    ap.add_argument("--list")
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--out-root")
    a = ap.parse_args()
    methods = tuple(m for m in a.methods.split(",") if m in ("A", "B"))      # "--methods P" (or empty) = PROPKA-linkage only, no APBS
    shift = tuple(float(x) for x in a.grid_shift.split(","))
    if a.list:
        rows = [ln.rstrip("\n").split("\t") for ln in open(a.list) if ln.strip() and not ln.startswith("#")]
        lo = a.task_id * a.chunk
        for r in rows[lo:lo + a.chunk]:
            cid, path = r[0], r[1]
            bch = (r[2] if len(r) > 2 and r[2] else "Z").split(",")
            tch = (r[3] if len(r) > 3 and r[3] else "A,B,C").split(",")
            # optional per-line overrides: col5 pdie, col6 out-root, col7 grid shift "x,y,z", col8 dime
            pdie = float(r[4]) if len(r) > 4 and r[4] else a.pdie
            root = r[5] if len(r) > 5 and r[5] else a.out_root
            gshift = tuple(float(x) for x in r[6].split(",")) if len(r) > 6 and r[6] else shift
            dime = r[7] if len(r) > 7 and r[7] else a.dime
            outd = os.path.join(root, cid)
            if os.path.exists(os.path.join(outd, "record.tsv")):
                print("skip (done):", cid)
                continue
            try:
                score_complex(path, bch, tch, outd, cid=cid, phs=a.pH, nproc=a.nproc, dime=dime, methods=methods, keep_work=a.keep_work,
                              pdb2pqr_check=not a.no_pdb2pqr_check, pad=a.pad, max_dime=a.max_dime, pdie=pdie, grid_shift=gshift,
                              freeze=tuple(x for x in a.freeze.split(',') if x))
            except Exception as e:     # keep going, record the failure
                os.makedirs(outd, exist_ok=True)
                with open(os.path.join(outd, "FAILED.txt"), "w") as fh:
                    fh.write(f"{utc()} {type(e).__name__}: {e}\n")
                print("FAILED", cid, e, file=sys.stderr)
        return
    if not (a.cif and a.out):
        ap.error("--cif and --out are required (or --list/--task-id/--out-root)")
    score_complex(a.cif, a.binder_chain.split(","), a.target_chains.split(","), a.out, cid=a.id, phs=a.pH, nproc=a.nproc, dime=a.dime, methods=methods,
                  keep_work=a.keep_work, pdb2pqr_check=not a.no_pdb2pqr_check, pad=a.pad, max_dime=a.max_dime, grid_shift=shift, pdie=a.pdie, freeze=tuple(x for x in a.freeze.split(',') if x))


if __name__ == "__main__":
    main()
