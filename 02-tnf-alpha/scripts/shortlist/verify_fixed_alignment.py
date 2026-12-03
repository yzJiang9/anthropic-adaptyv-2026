#!/usr/bin/env python
"""For the (design, hit) pairs where the US-align TM of verify_foldseek_tm.py is more than --min-diff below Foldseek's qTM: re-score FOLDSEEK'S OWN residue pairing with US-align.
Foldseek (alignment-type 1) is run on the single pair (design vs the downloaded hit chain) to obtain its alignment (qaln / taln); the aligned residue pairs are written as two
equal-length PDB files and scored by US-align in fixed-alignment mode (-TMscore 1, normalised by the design length, optimal superposition of the pairs).  If that TM equals Foldseek's qTM,
Foldseek's number is the TM-score of a valid residue pairing and the lower US-align number (default alignment search) is merely a worse alignment.
Downloaded files are untrusted data: read only with gemmi / US-align / Foldseek; run this script with `python -I`.

usage: python -I verify_fixed_alignment.py [--verify work/shortlist/verify_tm/verify_foldseek_tm.tsv] [--run novelty/research_set_v1/shortlist_run] [--min-diff 0.03]
"""
import argparse
import os
import re
import subprocess
import sys

import gemmi
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EGFR, PROJ, SHORT

FOLDSEEK = f"{EGFR}/tools/foldseek_dist/bin/foldseek"
USALIGN = f"{EGFR}/tools/USalign"


def chain_pdb(src, chain, dst):
    st = gemmi.read_structure(src)
    m = st[0]
    names = [c.name for c in m]
    ch = chain if chain in names else names[0]
    for n in names:
        if n != ch:
            m.remove_chain(n)
    st.write_pdb(dst)
    return ch, m[ch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", default=f"{SHORT}/verify_tm/verify_foldseek_tm.tsv")
    ap.add_argument("--run", default=f"{PROJ}/novelty/research_set_v1/shortlist_run")
    ap.add_argument("--min-diff", type=float, default=0.03)
    ap.add_argument("--out", default=f"{SHORT}/verify_tm/verify_fixed_alignment.tsv")
    a = ap.parse_args()
    v = pd.read_csv(a.verify, sep="\t")
    v = v[(v.usalign_status == "ok") & (v.diff_qtm < -a.min_diff)]
    W = f"{a.run}/work"
    wd = f"{SHORT}/verify_tm/fixed_alignment"
    os.makedirs(wd, exist_ok=True)
    rows = []
    for r in v.itertuples():
        q = f"{W}/esm/{r.design_id}.pdb" if r.source == "esm" else f"{W}/struct_in/{r.design_id}.pdb"
        if r.db == "pdb":
            pid, chain = re.match(r"([0-9a-z]{4})-assembly\d+_([A-Za-z0-9]+)", r.foldseek_hit).groups()
            tfile = f"{SHORT}/verify_tm/dl_{pid}/{pid}.pdb"
        else:
            chain, tfile = "A", f"{SHORT}/verify_tm/dl_{r.foldseek_hit}/{r.foldseek_hit}.pdb"
        tag = f"{r.design_id}__{r.source}__{r.foldseek_hit}"
        tchain_pdb = f"{wd}/{tag}__target.pdb"
        ch, tch = chain_pdb(tfile, chain, tchain_pdb)
        for d in ("out", "tmp"):
            subprocess.call(["rm", "-rf", f"{wd}/{tag}.{d}"])
            os.makedirs(f"{wd}/{tag}.{d}")
        outtsv = f"{wd}/{tag}.out/res.tsv"
        subprocess.run([FOLDSEEK, "easy-search", q, tchain_pdb, outtsv, f"{wd}/{tag}.tmp", "--alignment-type", "1", "--exact-tmscore", "1", "--exhaustive-search", "1", "-e", "10", "--threads", "1",
                        "--format-output", "query,target,qtmscore,ttmscore,qstart,tstart,qaln,taln", "-v", "0"], capture_output=True)
        if not os.path.exists(outtsv) or not open(outtsv).read().strip():
            rows.append(dict(design_id=r.design_id, source=r.source, foldseek_hit=r.foldseek_hit, status="foldseek_no_hit"))
            continue
        f = open(outtsv).readline().rstrip("\n").split("\t")
        qtm_pair, qs, ts, qaln, taln = float(f[2]), int(f[4]), int(f[5]), f[6], f[7]
        qch = gemmi.read_structure(q)[0][0]
        qi, ti, pairs = qs - 1, ts - 1, []
        for x, y in zip(qaln, taln):
            if x != "-" and y != "-":
                pairs.append((qi, ti))
            qi += x != "-"
            ti += y != "-"

        def write(chn, idx, path):
            st = gemmi.Structure()
            m = gemmi.Model("1")
            c = gemmi.Chain("A")
            for k, i in enumerate(idx, 1):
                res = chn[i].clone()
                res.seqid = gemmi.SeqId(k, " ")
                c.add_residue(res)
            m.add_chain(c)
            st.add_model(m)
            st.write_pdb(path)
        write(qch, [p[0] for p in pairs], f"{wd}/{tag}__pairs_q.pdb")
        write(tch, [p[1] for p in pairs], f"{wd}/{tag}__pairs_t.pdb")
        txt = subprocess.run([USALIGN, f"{wd}/{tag}__pairs_q.pdb", f"{wd}/{tag}__pairs_t.pdb", "-mol", "prot", "-TMscore", "1", "-u", str(len(qch))], capture_output=True, text=True).stdout
        tm = float(re.search(r"TM-score= ([0-9.]+) \(normalized by user-specified", txt).group(1))
        rm = float(re.search(r"RMSD=\s+([0-9.]+)", txt).group(1))
        rows.append(dict(design_id=r.design_id, source=r.source, db=r.db, foldseek_hit=r.foldseek_hit, foldseek_qtm_table=r.foldseek_qtm, foldseek_qtm_pair_rerun=round(qtm_pair, 4),
                         usalign_default_TM=round(r.usalign_TM_norm_design, 4), usalign_fixed_alignment_TM=tm, n_aligned_pairs=len(pairs), rmsd_A=rm, status="ok"))
        print(f"{r.design_id} {r.source} {r.foldseek_hit}: Foldseek qTM {r.foldseek_qtm:.3f} | US-align default {r.usalign_TM_norm_design:.3f} | US-align on Foldseek's {len(pairs)} residue pairs {tm:.4f} (RMSD {rm} A)", flush=True)
    pd.DataFrame(rows).to_csv(a.out, sep="\t", index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
