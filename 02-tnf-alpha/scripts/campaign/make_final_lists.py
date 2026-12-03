#!/usr/bin/env python
"""Apply the fixed selection rules and write the tiered candidate lists (deterministic; nothing is packaged or submitted).

Tier A  = designs that pass ALL gates under the chosen rules version with G8 strict (best sequence identity <= 30 % AND structural similarity not 'high')
Tier B  = designs that pass all gates except the STRUCTURE axis of G8 (G8 'seqonly'): they would be rejected by the submission form only if the organisers' min_novelty_score is above their level
Near-pass table = designs that fail exactly one gate (any), with the gate named; never part of A or B.
Order inside a tier: total score of the pre-registered ranking (0.40 pH state, 0.35 mouse structural compatibility, 0.25 human strength). Diversity caps are applied by final_select.py
(<= 3 per root lineage, two-root cap, pairwise identity < 0.85, structure-cluster cap) separately for the strict list and for the union list.
usage: make_final_lists.py [--rules v3] [--pool tables/research_set_v2.tsv] [--max-n 20]
Writes tables/final_selection.tsv (A then B, rank 1..n, column tier), tables/final_selection_tierA.tsv, tables/final_selection_log.tsv (gate status of every pool member), tables/near_pass.tsv,
and for comparison tables/final_selection_<rules>_<g8>.tsv for v1, v2, v3 x strict, seqonly.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def run(rules, g8, pool, max_n):
    out, log = f"{PROJ}/tables/final_selection_{rules}_{g8}.tsv", f"{PROJ}/work/_final_{rules}_{g8}_log.tsv"
    r = subprocess.run([PY, f"{PROJ}/scripts/campaign/final_select.py", "--rules", rules, "--g8", g8, "--pool", pool, "--max-n", str(max_n), "--out", out, "--log", log], capture_output=True, text=True)
    if r.returncode != 0: raise SystemExit(r.stderr[-1500:])
    return pd.read_csv(out, sep="\t"), pd.read_csv(log, sep="\t", index_col=0), r.stdout.strip().splitlines()[-2:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rules", default="v3"); ap.add_argument("--pool", default=f"{PROJ}/tables/research_set_v2.tsv"); ap.add_argument("--max-n", type=int, default=20)
    a = ap.parse_args()
    for rv in ("v1", "v2", "v3"):
        for g8 in ("strict", "seqonly"):
            s, lg, msg = run(rv, g8, a.pool, a.max_n)
            print(f"{rv}/{g8}: {len(s)} selected {list(s.design_id)}")
    sa, la, _ = run(a.rules, "strict", a.pool, a.max_n)
    su, lu, _ = run(a.rules, "seqonly", a.pool, a.max_n)
    # ONE greedy pass over the union with the strict-novelty designs first, so that the identity / lineage / cluster caps also hold between Tier A and Tier B (audit M2)
    sys.path.insert(0, f"{PROJ}/scripts/campaign"); import final_select as fs
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    seq = u.sequence.fillna("")
    cl = pd.read_csv(f"{PROJ}/tables/shortlist_structure_clusters.tsv", sep="\t").set_index("design_id").cluster if os.path.exists(f"{PROJ}/tables/shortlist_structure_clusters.tsv") else pd.Series(dtype=object)
    strict_ok = set(la.index[la.G8_novelty == "pass"])
    g = lu.copy(); g["total_tier"] = g.total + [10.0 if d in strict_ok else 0.0 for d in g.index]
    picked, _ = fs.greedy_select(g, seq, cl, a.max_n, total="total_tier")
    A = [d for d in picked if d in strict_ok]; B = [d for d in picked if d not in strict_ok]
    assert set(A) == set(sa.design_id), f"union greedy disagrees with the strict greedy: {A} vs {list(sa.design_id)}"
    rows = []
    for i, d in enumerate(A + B, 1):
        r = lu.loc[d]
        rows.append(dict(rank=i, design_id=d, role=f"selection_rules_{a.rules}", tier="A" if d in A else "B", total=r.total, score_ph=r.score_ph, score_mouse=r.score_mouse, score_human=r.score_human))
    fin = pd.DataFrame(rows)
    fin.to_csv(f"{PROJ}/tables/final_selection.tsv", sep="\t", index=False)
    fin[fin.tier == "A"].to_csv(f"{PROJ}/tables/final_selection_tierA.tsv", sep="\t", index=False)
    lu.to_csv(f"{PROJ}/tables/final_selection_log.tsv", sep="\t")
    near = lu[(lu.n_fail == 1) & ~lu.index.isin(A + B)][["fails", "pendings", "total"]].sort_values("total", ascending=False)
    near.to_csv(f"{PROJ}/tables/near_pass.tsv", sep="\t")
    pend = lu[(lu.n_fail == 0) & ~lu.all_pass][["pendings", "total"]].sort_values("total", ascending=False)
    pend.to_csv(f"{PROJ}/tables/pending_evidence.tsv", sep="\t")
    # ---- sensitivity of the winners to the weakest parts of the pre-registered ranking (audit H1): the SAME gates, different ordering terms
    P = u.get("ph_P_mc_median", pd.Series(np.nan, index=u.index)).reindex(g.index)
    variants = {
        "base (pre-registered formula)": g.total,
        "pH label ignored (all equal)": 0.40 * 0.25 + 0.35 * g.score_mouse + 0.25 * g.score_human,
        "pH continuous: clip((P_median+3)/6, 0, 1)": 0.40 * ((P + 3) / 6).clip(0, 1).fillna(0.25) + 0.35 * g.score_mouse + 0.25 * g.score_human,
        "mouse term removed": 0.40 * g.score_ph + 0.25 * g.score_human,
        "pH first (lexicographic: label, P median, human)": g.score_ph * 100 + P.fillna(-9) + 0.01 * g.score_human,
        "human strength only": g.score_human,
    }
    srows = []
    for name, tot in variants.items():
        gg = lu.copy(); gg["tot_v"] = tot.reindex(gg.index) + [10000.0 if d in strict_ok else 0.0 for d in gg.index]
        pk, _ = fs.greedy_select(gg, seq, cl, a.max_n, total="tot_v")
        srows.append(dict(ordering=name, tierA="; ".join(d for d in pk if d in strict_ok), tierB="; ".join(d for d in pk if d not in strict_ok)))
    pd.DataFrame(srows).to_csv(f"{PROJ}/tables/final_selection_sensitivity.tsv", sep="\t", index=False)
    print(f"\nTier A ({len(A)}): {A}\nTier B ({len(B)}): {B}\nnear-pass (fail exactly one gate; seqonly view): {len(near)}; no failed gate but evidence pending: {len(pend)}")
    print("near-pass by failed gate:", near.fails.value_counts().to_dict())


if __name__ == "__main__":
    main()
