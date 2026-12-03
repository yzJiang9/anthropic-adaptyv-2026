#!/usr/bin/env python
"""Independent re-derivation from RAW Boltz-2 outputs (mmCIF + confidence JSON) of the stored per-structure values, for the sampled cells.
Own code (gemmi, numpy, scipy); does NOT import glp1r_design. Definitions are taken from the preregistration text and reports/geometry_definitions.md.
Not re-derived here (needs the lattice/membrane classifier of the repo): tip containment, membrane-exterior atom count, reversal by vector; those stored values are only
checked for reproducibility by re-running the repo geometry code (verify_repo_geometry.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
SP = ROOT / "data/processed/structures"
RUN = ROOT / "runs/20261016_controls_001/controls"
OUT = ROOT / "tmp/tdep_verify"
BONDI = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
THREE2ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
             "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t minimising |R p + t - q|; returns R, t, rmsd (own implementation, SVD with reflection guard)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=1))))
    return R, t, rmsd


def rot_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class Ref:
    def __init__(self, model: str):
        self.model = model
        d = SP / model
        rm = pd.read_csv(d / "residue_map.tsv", sep="\t", dtype=str, keep_default_na=False)
        self.regions = json.loads((d / "regions.json").read_text())
        st = gemmi.read_structure(str(d / "receptor_only.cif"))
        auth2up = {}
        for _, r in rm.iterrows():
            if r.uniprot_pos != "" and r.has_coords == "true":
                auth2up[(r.auth_asym_id, r.auth_seq_id, r.auth_ins_code.strip())] = int(r.uniprot_pos)
        self.ca = {}
        for ch in st[0]:
            for res in ch:
                key = (ch.name, str(res.seqid.num), res.seqid.icode.strip() if res.seqid.icode.strip() else "")
                if key in auth2up:
                    for a in res:
                        if a.name == "CA":
                            self.ca[auth2up[key]] = np.array([a.pos.x, a.pos.y, a.pos.z])
        self.useq = {int(r.uniprot_pos): r.uniprot_aa for _, r in rm.iterrows() if r.uniprot_pos != ""}
        dom = self.regions["domains"]
        self.rng = {k: v["uniprot_ranges"] for k, v in dom.items()}
        self.core = [int(x) for x in self.regions["tmd_core_alignment_residues"]["uniprot_positions"]]
        self.act = sorted(int(r["uniprot_pos"]) for r in self.regions["contact_sets"]["activation_core"]["receptor_residues"])
        mem = json.loads((d / "membrane.json").read_text())["primary"]
        self.mem_c = np.array(mem["center"], float)
        self.mem_n = np.array(mem["normal"], float)
        self.mem_h = float(mem["half_thickness_A"])

    def domain(self, p: int) -> str | None:
        for k, v in self.rng.items():
            for a, b in v:
                if a <= p <= b:
                    return k
        return None

    def is_tm(self, p: int) -> bool:
        k = self.domain(p)
        return bool(k and k.startswith("TM"))


def arrangement(qca: dict[int, np.ndarray], ref: Ref) -> dict:
    shared = sorted(p for p in qca if p in ref.ca)
    P = np.array([qca[p] for p in shared]); Q = np.array([ref.ca[p] for p in shared])
    out = {"rec_all_rmsd_A": kabsch(P, Q)[2]}
    core = [p for p in ref.core if p in qca and p in ref.ca]
    Rc, tc, rc = kabsch(np.array([qca[p] for p in core]), np.array([ref.ca[p] for p in core]))
    out["rec_core_rmsd_A"] = rc
    tm = [p for p in shared if ref.is_tm(p)]
    X = np.array([qca[p] for p in tm]) @ Rc.T + tc
    out["rec_tm_rmsd_A"] = float(np.sqrt(np.mean(np.sum((X - np.array([ref.ca[p] for p in tm])) ** 2, 1))))
    ecd = [p for p in shared if ref.domain(p) == "ECD"]
    Pe = np.array([qca[p] for p in ecd]) @ Rc.T + tc
    Qe = np.array([ref.ca[p] for p in ecd])
    Re, _, re_ = kabsch(Pe, Qe)
    out["rec_ecd_internal_rmsd_A"] = re_
    out["rec_ecd_shift_A"] = float(np.linalg.norm(Pe.mean(0) - Qe.mean(0)))
    out["rec_ecd_rot_deg"] = rot_angle(Re)
    out["_Rc"], out["_tc"] = Rc, tc
    return out


def heavy(res) -> list:
    return [a for a in res if a.element.name != "H" and a.occ > 0]


def measure(path: str, ref: Ref, L: int, rec_seq: str | None = None) -> dict:
    st = gemmi.read_structure(path)
    mdl = st[0]
    chains = {ch.name: ch for ch in mdl}
    A, B = chains["A"], chains["B"]
    seqA = "".join(THREE2ONE.get(r.name, "X") for r in A)
    seqB = "".join(THREE2ONE.get(r.name, "X") for r in B)
    out = {"chains": sorted(chains), "nA": len(A), "nB": len(B), "seqB": seqB}
    # receptor numbering: residue i (1-based) of chain A = UniProt 23 + i  (409 residues = 24..432); verify with the reference sequence
    ups = [23 + i for i in range(1, len(A) + 1)]
    ok = all(ref.useq.get(u, "?") == s for u, s in zip(ups, seqA) if u in ref.useq)
    mism = [u for u, sq in zip(ups, seqA) if u in ref.useq and ref.useq[u] != sq]
    out["receptor_n_mismatch_vs_canonical"] = len(mism)           # the deposited construct carries the documented natural variant L260F (1 position)
    out["receptor_seq_matches_uniprot"] = bool(len(A) == 409 and mism in ([], [260]))
    qca = {}
    ratoms, rres = [], []
    for u, res in zip(ups, A):
        for a in res:
            if a.name == "CA":
                qca[u] = np.array([a.pos.x, a.pos.y, a.pos.z])
        for a in heavy(res):
            ratoms.append([a.pos.x, a.pos.y, a.pos.z]); rres.append((u, a.element.name))
    ratoms = np.array(ratoms); rpos = np.array([u for u, _ in rres]); rrad = np.array([BONDI.get(e.upper(), 1.80) for _, e in rres])
    # designed atoms: residues 1..L of chain B (cap token / extras beyond L are excluded)
    dres = list(B)[:L]
    datoms, didx, drad = [], [], []
    for i, res in enumerate(dres, start=1):
        for a in heavy(res):
            datoms.append([a.pos.x, a.pos.y, a.pos.z]); didx.append(i); drad.append(BONDI.get(a.element.name.upper(), 1.80))
    datoms = np.array(datoms); didx = np.array(didx); drad = np.array(drad)
    tree = cKDTree(ratoms)
    # contacts (<= 4.5 A)
    contacted_by_tip, contacted_all = set(), set()
    ecd_idx, tm_idx = {}, {}
    for a, di in zip(datoms, didx):
        for j in tree.query_ball_point(a, 4.5):
            u = int(rpos[j])
            contacted_all.add(u)
            if di <= 8:
                contacted_by_tip.add(u)
            dom = ref.domain(u)
            if dom == "ECD":
                ecd_idx.setdefault(u, set()).add(di)
            elif dom and dom.startswith("TM"):
                tm_idx.setdefault(u, set()).add(di)
    act = [p for p in ref.act if p in qca]
    out["tip_n"] = sum(1 for p in act if p in contacted_by_tip)
    out["tip_den"] = len(act)
    out["tip_frac"] = out["tip_n"] / len(act)
    out["n_ecd"] = len(ecd_idx)
    out["n_tmd"] = len(tm_idx)
    out["dual"] = len(ecd_idx) >= 5 and len(tm_idx) >= 5
    # overlap: r_a + r_b - d > 1.0
    n_sev = 0
    for a, r in zip(datoms, drad):
        for j in tree.query_ball_point(a, 2.8):
            d = float(np.linalg.norm(ratoms[j] - a))
            if r + rrad[j] - d > 1.0:
                n_sev += 1
    out["n_severe"] = n_sev
    # order consistency: unique designed residues contacting ECD vs TM
    di_ecd = sorted({i for s in ecd_idx.values() for i in s})
    di_tm = sorted({i for s in tm_idx.values() for i in s})
    out["mean_idx_ecd"] = float(np.mean(di_ecd)) if di_ecd else None
    out["mean_idx_tmd"] = float(np.mean(di_tm)) if di_tm else None
    out["reverse_by_order"] = (out["mean_idx_tmd"] > out["mean_idx_ecd"]) if (di_ecd and di_tm) else None
    # arrangement
    arr = arrangement(qca, ref)
    out.update({k: v for k, v in arr.items() if not k.startswith("_")})
    # tip depth: mean CA of residues 1-3 in the reference frame
    Rc, tc = arr["_Rc"], arr["_tc"]
    ca3 = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in dres[:3] for a in res if a.name == "CA"])
    x = ca3 @ Rc.T + tc
    w = (x - ref.mem_c) @ ref.mem_n
    out["tip_depth_res1to3"] = float(ref.mem_h - w.mean())
    return out


def main() -> int:
    cells = json.loads((OUT / "random_cells.json").read_text())["cells"]
    extra = [{"model": "6X18_active", "arm": "none", "binder": "CTRL-GLP1-7-36NH2", "kind": "targeted"},
             {"model": "6X18_active", "arm": "soft", "binder": "G1R-PEP1-defab2c10f24", "kind": "targeted"},
             {"model": "7KI0_active", "arm": "soft", "binder": "CTRL-GLP1-9-36NH2", "kind": "targeted"}]
    for c in cells:
        c["kind"] = "random"
    cells += extra
    idx = pd.read_csv(RUN / "predictions_index.tsv", sep="\t", low_memory=False)
    pub = pd.read_csv(ROOT / "reports/template_dependence_per_structure.tsv", sep="\t", low_memory=False).set_index("prediction_id")
    refs: dict[str, Ref] = {}
    rows = []
    for c in cells:
        ref = refs.setdefault(c["model"], Ref(c["model"]))
        sub = idx[(idx.receptor_model_id == c["model"]) & (idx.arm == c["arm"]) & (idx.binder_id == c["binder"])]
        assert len(sub) == 25, (c, len(sub))
        for _, r in sub.iterrows():
            L = int(r.binder_length)
            m = measure(r.structure_path, ref, L)
            sp = Path(r.structure_path); conf = json.loads((sp.parent / f"confidence_{sp.stem}.json").read_text())
            s = pub.loc[r.prediction_id]
            row = dict(kind=c["kind"], model=c["model"], arm=c["arm"], binder=c["binder"], prediction_id=r.prediction_id, L=L)
            row.update({f"my_{k}": v for k, v in m.items() if k not in ("chains", "seqB")})
            row["my_seqB_ok"] = m["seqB"][:L] == str(r.binder_sequence) and len(m["seqB"]) in (L, L + 1)
            row["my_nB"] = m["nB"]
            row["my_iptm"] = conf["iptm"]; row["my_ptm"] = conf["ptm"]
            row.update(dict(st_iptm=s.pred_iptm, st_ptm=s.pred_ptm, st_tipfrac=s.geom_tip_contact_fraction, st_tip_n=s.geom_tip_contact_n, st_tip_den=s.geom_tip_contact_denominator,
                            st_class=s.geom_contact_class, st_necd=s.geom_n_ecd_residues_contacted, st_ntmd=s.geom_n_tmd_residues_contacted, st_nsev=s.geom_n_severe_overlaps,
                            st_core=s.geom_align_rmsd_A, st_core_rec=s.rec_core_rmsd_A, st_all=s.rec_all_rmsd_A, st_tm=s.rec_tm_rmsd_A, st_ecdint=s.rec_ecd_internal_rmsd_A,
                            st_ecdshift=s.rec_ecd_shift_A, st_ecdrot=s.rec_ecd_rot_deg, st_depth=s.geom_tip_depth_res1to3_A, st_idx_ecd=s.geom_ecd_mean_design_index,
                            st_idx_tmd=s.geom_tmd_mean_design_index, st_rbo=s.geom_reverse_by_order, st_fwd=s.t_forward, st_contain=s.geom_tip_containment, st_ext=s.geom_mem_atoms_exterior_n,
                            st_pose=s.pose_matched, st_frame=s.frame_valid, st_retained=s.retained, st_seq_ok=s.gate_g1_chain))
            # partial independent retained: own dual, tip fraction, frame; stored containment/forward/exterior
            row["my_frame_valid"] = row["my_rec_core_rmsd_A"] <= 3.0
            row["my_pose_partial"] = bool(m["dual"] and (m["tip_frac"] >= 0.66) and bool(s.t_forward) and bool(s.t_no_exterior) and bool(s.t_tip_contain))
            row["my_retained_partial"] = bool(row["my_pose_partial"] and row["my_frame_valid"])
            rows.append(row)
        print("done cell", c, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "raw_rederivation.tsv", sep="\t", index=False)
    pairs = [("ipTM (raw confidence json)", "my_iptm", "st_iptm", 1e-6), ("pTM (raw confidence json)", "my_ptm", "st_ptm", 1e-6), ("tip contact fraction", "my_tip_frac", "st_tipfrac", 6e-5),
             ("tip contact n", "my_tip_n", "st_tip_n", 0.5), ("tip denominator", "my_tip_den", "st_tip_den", 0.5), ("n ECD residues contacted", "my_n_ecd", "st_necd", 0.5),
             ("n TM residues contacted", "my_n_tmd", "st_ntmd", 0.5), ("n severe overlaps", "my_n_severe", "st_nsev", 0.5), ("core RMSD (geom_align)", "my_rec_core_rmsd_A", "st_core", 0.002),
             ("core RMSD (rec_core)", "my_rec_core_rmsd_A", "st_core_rec", 0.002), ("all-position RMSD", "my_rec_all_rmsd_A", "st_all", 0.002), ("TM1-7 RMSD under core transform", "my_rec_tm_rmsd_A", "st_tm", 0.002),
             ("ECD internal RMSD", "my_rec_ecd_internal_rmsd_A", "st_ecdint", 0.002), ("ECD centroid shift", "my_rec_ecd_shift_A", "st_ecdshift", 0.002), ("ECD rotation (deg)", "my_rec_ecd_rot_deg", "st_ecdrot", 0.02),
             ("tip depth res 1-3", "my_tip_depth_res1to3", "st_depth", 0.01), ("mean design index ECD", "my_mean_idx_ecd", "st_idx_ecd", 0.01), ("mean design index TM", "my_mean_idx_tmd", "st_idx_tmd", 0.01)]
    res = []
    for name, a, b, tol in pairs:
        x = pd.to_numeric(df[a], errors="coerce"); y = pd.to_numeric(df[b], errors="coerce")
        dif = (x - y).abs()
        res.append({"metric": name, "n": int(dif.notna().sum()), "max_abs_diff": float(dif.max()), "tolerance": tol, "n_exceeding": int((dif > tol).sum()), "ok": bool((dif.dropna() <= tol).all())})
    res.append({"metric": "contact class dual", "n": len(df), "n_exceeding": int((df.my_dual != (df.st_class == "dual")).sum()), "ok": bool((df.my_dual == (df.st_class == "dual")).all())})
    nrm = lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else (str(v).lower() == "true")  # noqa: E731
    nb = sum(nrm(x) != nrm(y) for x, y in zip(df.my_reverse_by_order, df.st_rbo))
    res.append({"metric": "reverse_by_order", "n": len(df), "n_exceeding": int(nb), "ok": nb == 0})
    res.append({"metric": "frame_valid (core RMSD <= 3.0)", "n": len(df), "n_exceeding": int((df.my_frame_valid != df.st_frame).sum()), "ok": bool((df.my_frame_valid == df.st_frame).all())})
    res.append({"metric": "chain B sequence == binder sequence (+<=1 cap token)", "n": len(df), "n_exceeding": int((~df.my_seqB_ok).sum()), "ok": bool(df.my_seqB_ok.all())})
    res.append({"metric": "receptor chain A = 409 residues, UniProt match (<=1 documented natural variant)", "n": len(df), "n_exceeding": int((~df.my_receptor_seq_matches_uniprot).sum()), "ok": bool(df.my_receptor_seq_matches_uniprot.all())})
    res.append({"metric": "pose-matched rebuilt (own dual+tip fraction; stored forward/exterior/containment)", "n": len(df), "n_exceeding": int((df.my_pose_partial != df.st_pose).sum()), "ok": bool((df.my_pose_partial == df.st_pose).all())})
    res.append({"metric": "retained rebuilt (partial independent)", "n": len(df), "n_exceeding": int((df.my_retained_partial != df.st_retained).sum()), "ok": bool((df.my_retained_partial == df.st_retained).all())})
    for r in res:
        print(("PASS " if r["ok"] else "FAIL ") + "RAW." + r["metric"], {k: v for k, v in r.items() if k not in ("metric", "ok")})
    (OUT / "raw_check.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
