#!/usr/bin/env python
"""D1 step-1 support: ProteinMPNN position-conditional probabilities and point-mutation scores on the FIXED parent complex
backbone (no new sequence is predicted here; this only reads the parents' existing complexes).

Two stages, like scripts/design/mpnn_redesign.py, because they need different pythons:
  bb    [$TNF_PY]              write N,CA,C,O-only complex backbone PDBs (target chains first, binder last) from the parent CIFs
  score [BindCraft module py]  ColabDesign mk_mpnn_model(weights='soluble', model v_48_020): per-position amino-acid probabilities
                               at the audited positions, plus the MPNN score of every candidate point mutant of the full complex

Outputs: work/redesign/d36/mpnn/<name>.bb.pdb, work/redesign/d36/mpnn/mpnn_position_probs.tsv, mpnn_point_scores.tsv

usage: d36_mpnn_probs.py bb    --out-dir work/redesign/d36/mpnn --designs tnf_db5e518eb906 tnf_53fc93d7102e
       d36_mpnn_probs.py score --out-dir work/redesign/d36/mpnn --positions 10 11 15 22 27 30 38 44
"""
import argparse
import glob
import json
import os
import sys

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
BACKBONE = ("N", "CA", "C", "O")
ONE2THREE = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
             "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
             "Y": "TYR", "V": "VAL"}
THREE2ONE = {v: k for k, v in ONE2THREE.items()}


def stage_bb(a):
    import gemmi
    import pandas as pd
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).set_index("design_id")
    conf = pd.read_csv(f"{PROJ}/tables/ph_multiconf_v2x.tsv", sep="\t")
    os.makedirs(a.out_dir, exist_ok=True)
    manifest = []
    for did in a.designs:
        seq = reg.loc[did, "sequence"]
        cd = conf[(conf.design_id == did) & (~conf.relaxed.astype(bool))]
        for _, cr in cd.iterrows():
            src = str(cr.source)
            if src == "af2_s1_m1":            # technical duplicate of af2_m1 (AF2 dropout off)
                continue
            path = os.path.join(PROJ, cr.structure)
            st = gemmi.read_structure(path)
            st.setup_entities()
            st.remove_hydrogens()
            m = st[0]
            lines, serial, order = [], 1, []

            def emit(chain, num, resname, res):
                nonlocal serial
                have = {at.name: at for at in res}
                if not all(x in have for x in BACKBONE):
                    return False
                for an in BACKBONE:
                    at = have[an]
                    lines.append("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s"
                                 % (serial, f" {an}", resname, chain, num, at.pos.x, at.pos.y, at.pos.z, 1.0, 0.0, an[0]))
                    serial += 1
                return True

            for ch in m:
                if ch.name == "Z":
                    continue
                n = 0
                for r in ch:
                    if emit(ch.name, int(r.seqid.num), r.name.upper(), r):
                        n += 1
                if n:
                    lines.append("TER")
                    order.append(ch.name)
            zch = [c for c in m if c.name == "Z"][0]
            for i, r in enumerate(zch, start=1):
                emit("Z", i, ONE2THREE[seq[i - 1]], r)
            lines.append("TER")
            order.append("Z")
            lines.append("END")
            name = f"{did}__{src}"
            out = os.path.join(a.out_dir, f"{name}.bb.pdb")
            with open(out, "w") as fh:
                fh.write("\n".join(lines) + "\n")
            manifest.append(dict(name=name, design_id=did, source=src, backbone_pdb=out,
                                 chain_order=order, binder_sequence=seq, structure=cr.structure,
                                 structure_sha256=cr.structure_sha256))
            print("wrote", out, order)
    with open(os.path.join(a.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)


def stage_score(a):
    import numpy as np
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants
    aa_order = residue_constants.restype_order
    order_aa = {v: k for k, v in aa_order.items()}

    man = json.load(open(os.path.join(a.out_dir, "manifest.json")))
    model = mk_mpnn_model(backbone_noise=0.0, model_name="v_48_020", weights="soluble", seed=1)
    prob_rows, pt_rows = [], []
    for e in man:
        model.prep_inputs(pdb_filename=e["backbone_pdb"], chain=",".join(e["chain_order"]))
        inp = model._inputs
        L = int(inp["S"].shape[0])
        Lb = int(model._lengths[-1])
        Lt = L - Lb
        got = "".join(order_aa.get(int(x), "X") for x in inp["S"][Lt:])
        assert got == e["binder_sequence"], f"{e['name']}: binder sequence mismatch {got[:20]} vs {e['binder_sequence'][:20]}"
        logits = model.get_unconditional_logits()          # (L, 21) backbone-only, sequence-independent
        p = np.array(logits)[:, :20]
        p = np.exp(p - p.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
        cols = [order_aa[i] for i in range(20)]  # ProteinMPNN/AF2 restype order
        for pos in a.positions:
            g = Lt + pos - 1
            row = dict(name=e["name"], design_id=e["design_id"], source=e["source"], position=pos,
                       parent_aa=e["binder_sequence"][pos - 1], kind="unconditional")
            for j, aa in enumerate(cols):
                row[f"p_{aa}"] = round(float(p[g, j]), 5)
            prob_rows.append(row)
        # full-sequence MPNN score of the parent and of every single point mutant at the audited positions
        tgt_seq = "".join(order_aa.get(int(x), "X") for x in inp["S"][:Lt])
        base = model.score(seq=tgt_seq + e["binder_sequence"])
        base_score = float(base["score"])
        pt_rows.append(dict(name=e["name"], design_id=e["design_id"], source=e["source"], position=0,
                            parent_aa="", new_aa="", mutation="parent", mpnn_score=round(base_score, 5),
                            d_mpnn_score=0.0))
        for pos in a.positions:
            pa = e["binder_sequence"][pos - 1]
            for na in AA20:
                if na == pa or na == "C":
                    continue
                s2 = e["binder_sequence"][:pos - 1] + na + e["binder_sequence"][pos:]
                sc = float(model.score(seq=tgt_seq + s2)["score"])
                pt_rows.append(dict(name=e["name"], design_id=e["design_id"], source=e["source"], position=pos,
                                    parent_aa=pa, new_aa=na, mutation=f"{pa}{pos}{na}",
                                    mpnn_score=round(sc, 5), d_mpnn_score=round(sc - base_score, 5)))
        print("scored", e["name"], flush=True)
    import csv
    for path, rows in [(os.path.join(a.out_dir, "mpnn_position_probs.tsv"), prob_rows),
                       (os.path.join(a.out_dir, "mpnn_point_scores.tsv"), pt_rows)]:
        if not rows:
            continue
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
        print("wrote", path, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bb")
    b.add_argument("--out-dir", default=f"{PROJ}/work/redesign/d36/mpnn")
    b.add_argument("--designs", nargs="+", default=["tnf_db5e518eb906", "tnf_53fc93d7102e"])
    s = sub.add_parser("score")
    s.add_argument("--out-dir", default=f"{PROJ}/work/redesign/d36/mpnn")
    s.add_argument("--positions", nargs="+", type=int, default=[10, 11, 15, 22, 27, 30, 37, 38, 44])
    a = ap.parse_args()
    (stage_bb if a.cmd == "bb" else stage_score)(a)
