#!/usr/bin/env python
"""NON-ADOPTED proposal: how many same-lineage designs could be submitted if the pairwise-identity cap (0.85 in selection_rules_v1-v3) were relaxed?
Reads tables/final_selection_log.tsv (gate status of every pool member, written by make_final_lists.py) and re-runs final_select.greedy_select over the designs that pass ALL gates
with G8 strict (novelty level >= 3) for several identity caps. Nothing here changes tables/final_selection.tsv; the user decides.
Writes tables/v4_proposal_idcap.tsv (cap, rank, design, total, mutations vs the first pick) and reports/selection_rules_v4_proposal.md.
usage: make_v4_proposal.py [--caps 0.85,0.88,0.90,0.95] [--max-n 20]
"""
import argparse
import os
import sys

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/campaign")
import final_select as fs  # noqa: E402


def diff(al, a, b):
    aln = al.align(a, b)[0]
    (x, y) = aln.aligned
    mm = []
    for (s1, e1), (s2, e2) in zip(x, y):
        for k in range(e1 - s1):
            if a[s1 + k] != b[s2 + k]: mm.append(f"{a[s1 + k]}{s1 + k + 1}{b[s2 + k]}")
    gaps = len(a) + len(b) - 2 * sum(e - s for s, e in x)
    return mm, gaps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--caps", default="0.85,0.88,0.90,0.95"); ap.add_argument("--max-n", type=int, default=20); a = ap.parse_args()
    import subprocess
    r = subprocess.run([f"{PROJ}/environment/venv_analysis/bin/python", f"{PROJ}/scripts/campaign/final_select.py", "--rules", "v3", "--g8", "strict", "--max-n", "20", "--out", f"{PROJ}/work/_v4_strict_sel.tsv", "--log", f"{PROJ}/work/_v4_strict_log.tsv"], capture_output=True, text=True)
    if r.returncode != 0: raise SystemExit(r.stderr[-1500:])
    lg = pd.read_csv(f"{PROJ}/work/_v4_strict_log.tsv", sep="\t", index_col=0)      # gate status with G8 STRICT (sequence <= 30 % AND structure not 'high')
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0)
    seq = u.sequence.fillna("")
    cl = pd.read_csv(f"{PROJ}/tables/shortlist_structure_clusters.tsv", sep="\t").set_index("design_id").cluster if os.path.exists(f"{PROJ}/tables/shortlist_structure_clusters.tsv") else pd.Series(dtype=object)
    strict = lg[(lg.G8_novelty == "pass")]
    n_pass = int(strict.all_pass.sum())
    al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62"); al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    rows = []
    for cap in [float(c) for c in a.caps.split(",")]:
        picked, _ = fs.greedy_select(strict, seq, cl, a.max_n, total="total", id_cap=cap)
        for i, d in enumerate(picked, 1):
            mm, gaps = ("", 0) if i == 1 else diff(al, seq[picked[0]], seq[d])
            rows.append(dict(id_cap=cap, rank=i, design_id=d, total=round(float(strict.at[d, "total"]), 3), score_ph=strict.at[d, "score_ph"], score_mouse=round(float(strict.at[d, "score_mouse"]), 3), score_human=round(float(strict.at[d, "score_human"]), 3),
                             root_id=strict.at[d, "root_id"], diff_vs_first="; ".join(mm) if mm else ("(first pick)" if i == 1 else ""), n_diff=len(mm) if mm else 0, indel_positions=gaps))
    t = pd.DataFrame(rows); t.to_csv(f"{PROJ}/tables/v4_proposal_idcap.tsv", sep="\t", index=False)
    md = ["# PROPOSAL (NOT ADOPTED): relaxing the pairwise-identity cap for same-lineage designs", "",
          "*Status: this is a sensitivity analysis. The adopted rules (selection_rules_v1-v3) keep the cap at 0.85 and `tables/final_selection.tsv` is unchanged by this file.*", "",
          f"Designs that pass ALL gates with G8 strict (novelty level >= 3) in the current pool: **{n_pass}**.", "",
          "| identity cap | designs selected | members (rank order) |", "|---|---|---|"]
    for cap, g in t.groupby("id_cap"):
        md.append(f"| < {cap:.2f} | {len(g)} | {', '.join(g.design_id)} |")
    md += ["", "## Members and how they differ from the first pick", "", t.to_markdown(index=False), "",
           "## Honest reading", "",
           "Members of one lineage that are 88-99 % identical are *point-mutation variants of one design*, not independent designs. Submitting several hedges the parameters the predictors cannot resolve (pH sign, mouse) and gives",
           "the experiment more than one chance on a single scaffold; it does not diversify the scaffold. The organisers' uniqueness / diversity filter and the selection prompt may treat them as near-duplicates; the submission", "methods text must say so."]
    open(f"{PROJ}/reports/selection_rules_v4_proposal.md", "w").write("\n".join(md) + "\n")
    print(t.groupby("id_cap").design_id.apply(list).to_string())


if __name__ == "__main__":
    main()
