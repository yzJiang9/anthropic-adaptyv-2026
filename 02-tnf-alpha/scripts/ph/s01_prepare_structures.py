#!/usr/bin/env python
"""TASK I, step 0: inputs for PROPKA / PDB2PQR / APBS.

PRIMARY inputs = the shared prepared trimers written by the structures agent (read-only):
    targets/prepared/human_trimer.pdb   (1TNF chains A-C, protein only, mature numbering, Leu143 -> Asp143 grafted from human wild-type donors)
    targets/prepared/mouse_trimer.pdb   (2TNF chains A-C, protein only, waters/TRS/IPA removed, MATURE numbering)
  They are byte-copied to targets/ph/input/ after checking their sha256 against targets/prepared/prepared_manifest.json.
Independent cross-check: the same structures are cleaned here from targets/raw/{1TNF,2TNF}-assembly1.cif (protein only, altloc A, no waters/ligands)
and compared atom by atom (the mouse after renumbering PDB-auth -> mature).  Also derived here (SENSITIVITY variants, not primary):
    human_trimer_deposited.pdb   1TNF as deposited (Leu143)          = copy of targets/prepared/human_trimer_1TNF_asdeposited.pdb
    human_trimer_mouseD143.pdb   1TNF with Asp143 side chain transplanted from MOUSE 2TNF Asp(auth 143 = mature 142) (my own graft; differs from the
                                 modeled human side chain only in CG/OD1/OD2 of residue 143)
Isolated protomer files (<stem>_chainX.pdb) are cut from the trimer files by text selection of the chain's ATOM records.

Numbering: every analysed file uses MATURE numbering as residue number (human V=1; mouse L=1).  PDB author numbers of the source entries
(1TNF: = mature; 2TNF: human-style, residue 73 skipped) are derived and VERIFIED here.
"""
import os
import sys
import json
import shutil
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *   # noqa

os.makedirs(INP, exist_ok=True)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def kabsch(P, Q):
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = pc - R @ qc
    return R, t, float(np.sqrt(((P - (Q @ R.T + t)) ** 2).sum(1).mean()))


def clean_raw(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    st.remove_empty_chains()
    return st


def atoms_of(st, renumber=None):
    d = {}
    for ch in st[0]:
        for r in ch:
            n = r.seqid.num if renumber is None else renumber(r.seqid.num)
            for a in r:
                d[(ch.name, n, r.name, a.name)] = np.array(a.pos.tolist())
    return d


def compare(A, B, label):
    ka, kb = set(A), set(B)
    common = ka & kb
    dev = {}
    for k in common:
        dd = float(np.linalg.norm(A[k] - B[k]))
        if dd > 0.002:
            dev[(k[0], k[1], k[2])] = max(dev.get((k[0], k[1], k[2]), 0.0), dd)
    log(f"  [{label}] atoms A={len(A)} B={len(B)} only_A={len(ka - kb)} only_B={len(kb - ka)} residues with coordinate differences >0.002 A: "
        f"{ {k: round(v, 2) for k, v in sorted(dev.items())} }")
    return dict(label=label, n_A=len(A), n_B=len(B), only_A=len(ka - kb), only_B=len(kb - ka),
                differing_residues={f"{k[0]}:{k[2]}{k[1]}": round(v, 3) for k, v in sorted(dev.items())})


def chain_residues(st):
    out = {}
    for ch in st[0]:
        out[ch.name] = [(r.seqid.num, r.name) for r in ch if r.het_flag == 'A']
    return out


def check_mature(species, residues_by_chain):
    """file residue numbers must be mature positions: residue letter must equal the official sequence at that position
    (human 1TNF Leu143 is the single allowed exception)."""
    off = OFFICIAL[species]
    bad = []
    for c, res in residues_by_chain.items():
        for n, rn in res:
            if off[n - 1] != THREE2ONE[rn]:
                bad.append((c, n, rn, off[n - 1]))
    return bad


def split_chain_pdb(src, chain, dst, header):
    lines = [f"REMARK   1 {header}"]
    for l in open(src):
        if l.startswith(("ATOM", "HETATM")) and l[21] == chain:
            lines.append(l.rstrip("\n"))
    lines.append("TER")
    lines.append("END")
    with open(dst, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    manifest = {"created_utc": utc_now(), "gemmi_version": gemmi.__version__, "inputs": {}, "checks": [], "outputs": {}}
    # ---------------------------------------------------------------- prepared files
    pm_path = os.path.join(PREPARED, "prepared_manifest.json")
    pm = load_json(pm_path) if os.path.exists(pm_path) else {}
    pm_files = pm.get("files", {})
    manifest["prepared_manifest"] = dict(path=pm_path, sha256=(sha256(pm_path) if os.path.exists(pm_path) else None), generated_utc=pm.get("generated_utc"))
    src = {"human": "human_trimer.pdb", "human_deposited": "human_trimer_1TNF_asdeposited.pdb", "mouse": "mouse_trimer.pdb"}
    dst = {"human": "human_trimer.pdb", "human_deposited": "human_trimer_deposited.pdb", "mouse": "mouse_trimer.pdb"}
    for key, fn in src.items():
        p = os.path.join(PREPARED, fn)
        if not os.path.exists(p):
            raise SystemExit(f"missing prepared file {p}: run the structure preparation stage first")
        sh = sha256(p)
        ok = pm_files.get(fn, {}).get("sha256") == sh
        log(f"prepared {fn}: sha256={sh} matches prepared_manifest.json: {ok}")
        manifest["inputs"][key] = dict(path=p, sha256=sh, bytes=os.path.getsize(p), matches_prepared_manifest=ok)
        shutil.copyfile(p, os.path.join(INP, dst[key]))
        manifest["outputs"][f"targets/ph/input/{dst[key]}"] = sh

    # ---------------------------------------------------------------- own independent cleaning of the raw entries
    raw = {"human": os.path.join(RAW, "1TNF-assembly1.cif"), "mouse": os.path.join(RAW, "2TNF-assembly1.cif")}
    own = {}
    for sp, p in raw.items():
        own[sp] = clean_raw(p)
        manifest["inputs"][f"raw_{sp}"] = dict(path=p, sha256=sha256(p), bytes=os.path.getsize(p))
        log(f"raw {os.path.basename(p)} sha256={sha256(p)}")
    # derive auth -> mature for 2TNF by sequence matching (contiguous modelled stretch) and verify against the closed-form rule
    mouse_auth2mat = {}
    for ch in own["mouse"][0]:
        res = [r for r in ch if r.het_flag == 'A']
        seq = "".join(THREE2ONE[r.name] for r in res)
        s0 = MOUSE_SEQ.find(seq)
        assert s0 >= 0, "2TNF chain sequence is not a contiguous stretch of the official mouse sequence"
        for i, r in enumerate(res):
            mouse_auth2mat[(ch.name, r.seqid.num)] = s0 + i + 1
        assert all(mouse_auth2mat[(ch.name, r.seqid.num)] == mature_from_auth("mouse", r.seqid.num) for r in res), "closed-form 2TNF numbering rule failed"
        log(f"2TNF chain {ch.name}: auth {res[0].seqid.num}-{res[-1].seqid.num} (73 skipped) <-> mature {s0 + 1}-{s0 + len(res)}; sequence identical to official mouse construct; closed-form rule verified")
    # compare prepared vs own
    P_h = atoms_of(gemmi.read_structure(os.path.join(INP, "human_trimer.pdb")))
    P_hd = atoms_of(gemmi.read_structure(os.path.join(INP, "human_trimer_deposited.pdb")))
    P_m = atoms_of(gemmi.read_structure(os.path.join(INP, "mouse_trimer.pdb")))
    O_h = atoms_of(own["human"])
    O_m = atoms_of(own["mouse"], renumber=lambda n: mature_from_auth("mouse", n))
    manifest["checks"].append(compare(P_hd, O_h, "prepared human_trimer_1TNF_asdeposited vs own cleaning of 1TNF-assembly1"))
    manifest["checks"].append(compare(P_h, O_h, "prepared human_trimer (D143 graft) vs own cleaning of 1TNF-assembly1 [expected: only residue 143 side chains differ]"))
    manifest["checks"].append(compare(P_m, O_m, "prepared mouse_trimer vs own cleaning of 2TNF-assembly1 renumbered auth->mature"))
    # file residue numbers == mature positions?
    for key, sp in (("human", "human"), ("human_deposited", "human"), ("mouse", "mouse")):
        st = gemmi.read_structure(os.path.join(INP, dst[key]))
        st.setup_entities()
        bad = check_mature(sp, chain_residues(st))
        log(f"  [{key}] residue numbers == mature positions; mismatching residue letters vs official sequence: {bad}")
        manifest["checks"].append(dict(label=f"{key} residue letters vs official sequence at file residue number", mismatches=[list(b) for b in bad]))

    # ---------------------------------------------------------------- own graft variant: Asp143 side chain from mouse Asp(auth 143)
    hum = own["human"].clone()
    mou = own["mouse"]
    cad_h = {c: {r.seqid.num: np.array(r['CA'][0].pos.tolist()) for r in hum[0][c]} for c in CHAINS}
    cad_m = {c: {r.seqid.num: np.array(r['CA'][0].pos.tolist()) for r in mou[0][c]} for c in CHAINS}
    rn_h = {c: {r.seqid.num: r.name for r in hum[0][c]} for c in CHAINS}
    rn_m = {c: {r.seqid.num: r.name for r in mou[0][c]} for c in CHAINS}
    common = sorted(set(range(9, 72)) | set(range(74, 158)))      # same auth numbers; residues of identical type only
    best = None
    for pm_ in [("A", "B", "C"), ("B", "C", "A"), ("C", "A", "B")]:
        P, Q = [], []
        for hc, mc in zip(CHAINS, pm_):
            for n in common:
                if n in cad_h[hc] and n in cad_m[mc] and rn_h[hc].get(n) == rn_m[mc].get(n):
                    P.append(cad_h[hc][n]); Q.append(cad_m[mc][n])
        R, t, rmsd = kabsch(P, Q)
        if best is None or rmsd < best[0]:
            best = (rmsd, pm_)
    rmsd, pm_ = best
    log(f"  graft variant: chain correspondence human A,B,C <- mouse {pm_} (CA rmsd {rmsd:.2f} A; the 3 cyclic permutations differ by <0.05 A, i.e. the choice is arbitrary)")
    graft_info = {}
    for hc, mc in zip(CHAINS, pm_):
        hres = hum[0][hc]["143"][0]
        mres = mou[0][mc]["143"][0]
        assert hres.name == "LEU" and mres.name == "ASP"
        names = ["N", "CA", "C", "CB"]
        P = np.array([hres[n][0].pos.tolist() for n in names])
        Q = np.array([mres[n][0].pos.tolist() for n in names])
        R2, t2, r_local = kabsch(P, Q)
        new = {n: R2 @ np.array(mres[n][0].pos.tolist()) + t2 for n in ("CG", "OD1", "OD2")}
        cb = np.array(hres["CB"][0].pos.tolist())
        v = new["CG"] - cb
        shift = (cb + v / np.linalg.norm(v) * 1.52) - new["CG"]
        for n in new:
            new[n] = new[n] + shift
        hres.name = "ASP"
        bmean = float(np.mean([x.b_iso for x in hres]))
        for i in range(len(hres) - 1, -1, -1):
            if hres[i].name not in ("N", "CA", "C", "O", "CB"):
                del hres[i]
        for n, el in (("CG", "C"), ("OD1", "O"), ("OD2", "O")):
            a = gemmi.Atom()
            a.name = n; a.element = gemmi.Element(el); a.pos = gemmi.Position(*new[n].tolist()); a.occ = 1.0; a.b_iso = bmean
            hres.add_atom(a)
        close = []
        for ch in hum[0]:
            for r in ch:
                for a in r:
                    if ch.name == hc and r.seqid.num == 143:
                        continue
                    if ch.name == hc and r.seqid.num in (142, 144) and a.name in ("C", "N"):
                        continue
                    for n in ("CG", "OD1", "OD2"):
                        dd = float(np.linalg.norm(new[n] - np.array(a.pos.tolist())))
                        if dd < 3.2:
                            close.append((n, f"{ch.name}:{r.name}{r.seqid.num}:{a.name}", round(dd, 2)))
        graft_info[hc] = dict(template_mouse_chain=mc, local_frame_rmsd_A=round(r_local, 3), contacts_lt_3p2A=sorted(close, key=lambda x: x[2]))
        log(f"  graft chain {hc} <- mouse chain {mc}: local N,CA,C,CB rmsd {r_local:.2f} A; contacts <3.2 A: {sorted(close, key=lambda x: x[2])}")
    for ent in hum.entities:
        if ent.entity_type == gemmi.EntityType.Polymer:
            fs = list(ent.full_sequence); fs[142] = "ASP"; ent.full_sequence = fs
    hum.raw_remarks = ["REMARK   1 SENSITIVITY VARIANT built by scripts/ph/s01_prepare_structures.py at " + utc_now(),
                       "REMARK   2 1TNF with LEU143 -> ASP143; CG/OD1/OD2 transplanted from MOUSE 2TNF Asp(auth 143) via N/CA/C/CB superposition (NOT experimental for human)"]
    pth = os.path.join(INP, "human_trimer_mouseD143.pdb")
    hum.write_pdb(pth)
    manifest["outputs"]["targets/ph/input/human_trimer_mouseD143.pdb"] = sha256(pth)
    manifest["graft_variant"] = dict(chain_correspondence=dict(zip(CHAINS, pm_)), per_chain=graft_info)

    # ---------------------------------------------------------------- isolated protomers + numbering table
    stems = {"human_trimer": ("human", "human"), "human_trimer_deposited": ("human", "human_deposited"),
             "human_trimer_mouseD143": ("human", "human_mouseD143"), "mouse_trimer": ("mouse", "mouse")}
    for stem, (sp, short) in stems.items():
        for c in CHAINS:
            d = os.path.join(INP, f"{short}_chain{c}.pdb")
            split_chain_pdb(os.path.join(INP, stem + ".pdb"), c, d, f"isolated protomer chain {c} of {stem}.pdb (ATOM records only; mature numbering)")
            manifest["outputs"][f"targets/ph/input/{short}_chain{c}.pdb"] = sha256(d)
    rows = ["species\tchain\tmature_position\tauth_resnum\tuniprot_position\tresidue\tresidue_1letter\tofficial_residue_1letter"]
    for sp, key in (("human", "human"), ("mouse", "mouse")):
        st = gemmi.read_structure(os.path.join(INP, dst[key]))
        for ch in st[0]:
            for r in ch:
                if r.het_flag != 'A':
                    continue
                m = r.seqid.num
                rows.append("\t".join([sp, ch.name, str(m), str(pdb_auth_from_mature(sp, m)), str(m + UNIPROT_OFFSET[sp]), r.name,
                                       THREE2ONE[r.name], OFFICIAL[sp][m - 1]]))
    with open(os.path.join(INP, "residue_numbering_ph.tsv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    manifest["numbering_note"] = ("residue numbers inside all analysed PDB files = mature positions; auth_resnum = pdb_auth_from_mature() "
                                  "(human: same; mouse 2TNF: +1 for mature>=73), verified against the raw 2TNF entry")
    dump_json(manifest, os.path.join(INP, "prep_manifest.json"))
    with open(os.path.join(INP, "prep_log.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    log("done")


if __name__ == "__main__":
    main()
