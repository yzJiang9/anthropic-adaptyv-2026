"""DRAFT selection of the designs this campaign could contribute, under a maximum pairwise sequence identity (project convention, scripts/pair_identity_reference.py).

NOT the validated export path (glp1r rank / glp1r export, which also enforce the format-unresolved block): a quick, transparent script that answers "which N mutually
dissimilar, evidence-complete, novelty-cleared designs can we pick today?". Eligibility: ledger/rank_autopilot/ranking.parquet rows with rank_status == gated_in, production stage,
rank_evidence_depth == complete (all 96 required prediction rows with geometry), novelty computational_review_cleared (policy glp1r_faq8_2026_10_13, internal assessment, not organiser
approval), optionally Boltz-2 terminal robustness == robust. Selection: lexicographically best-by-rank clique of size N in the graph 'union identity <= max_identity' (depth-first with
pruning), then the best clique of size R among the candidates compatible with all selected for the reserve. Writes reports/draft_final_selection.tsv.

Usage: python scripts/draft_final_selection.py [--n 15] [--reserve 10] [--max-identity 0.40] [--require-robust 1] [--external teammates.csv]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pair_identity_reference import pair_identity  # noqa: E402


def best_clique(compat: np.ndarray, order: list[int], size: int, time_limit_s: float = 120.0) -> list[int]:
    """Exact maximum clique (size first) with ties broken towards better-ranked members, via networkx max_weight_clique with weights BIG + (n - rank index);
    if the maximum exceeds `size` the best-ranked `size` members of that clique are kept (the clique property is hereditary)."""
    import networkx as nx

    n = len(order)
    if n == 0:
        return []
    G = nx.Graph()
    BIG = 10 * (n + 1)
    for k, c in enumerate(order):
        G.add_node(c, w=BIG + (n - k))
    for i, ci in enumerate(order):
        for cj in order[i + 1:]:
            if compat[ci, cj]:
                G.add_edge(ci, cj)
    clique, _w = nx.max_weight_clique(G, weight="w")
    rank_of = {c: k for k, c in enumerate(order)}
    clique = sorted(clique, key=lambda c: rank_of[c])
    return clique[:size]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--reserve", type=int, default=10)
    ap.add_argument("--max-identity", type=float, default=0.40)
    ap.add_argument("--require-robust", type=int, default=1)
    ap.add_argument("--incompatible-pairs", default=None, help="JSON list of [cand_id, cand_id] pairs that must not be selected together (e.g. MMseqs2 local alignments with identity >= 0.40 and coverage >= 0.5)")
    ap.add_argument("--external", default=None, help="CSV/TSV/FASTA-like file with teammate sequences (column 'sequence' or one sequence per line); only used for compatibility, never written out")
    ap.add_argument("--out", default=str(ROOT / "reports" / "draft_final_selection.tsv"))
    a = ap.parse_args()

    r = pd.read_parquet(ROOT / "ledger/rank_autopilot/ranking.parquet")
    c = pd.read_parquet(ROOT / "ledger/candidates.parquet")
    p = pd.read_parquet(ROOT / "ledger/predictions.parquet")
    d = r.merge(c[["cand_id", "sequence", "id_family", "gen_recipe_id", "gen_root_lineage_id", "id_primary_lineage_id", "id_run_stages", "nov_eligibility_review", "dev_n_high"]], on="cand_id", how="left")
    el = d[(d.rank_status == "gated_in") & d.id_run_stages.astype(str).str.contains("prod") & (d.rank_evidence_depth == "complete") & (d.nov_eligibility_review == "computational_review_cleared")]
    n0 = len(el)
    if a.require_robust:
        el = el[el.rev_terminal_robustness == "robust"]
    el = el.sort_values("rank_position").reset_index(drop=True)
    print(f"eligible: {n0} depth-complete and novelty-cleared; after the robustness filter: {len(el)}")
    seqs = el.sequence.tolist()
    n = len(seqs)
    ext: list[str] = []
    if a.external:
        for ln in Path(a.external).read_text().splitlines():
            tok = [t.strip() for t in ln.replace(",", "\t").split("\t") if t.strip()]
            s = max(tok, key=len) if tok else ""
            if s.isalpha() and s.upper() == s and s != "SEQUENCE":
                ext.append(s)
        print(f"external teammate sequences loaded: {len(ext)} (used for compatibility only)")
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = pair_identity(seqs[i], seqs[j])
    ok_ext = np.ones(n, bool)
    for i in range(n):
        if ext and max(pair_identity(seqs[i], e) for e in ext) > a.max_identity:
            ok_ext[i] = False
    compat = (M <= a.max_identity) & ok_ext[:, None] & ok_ext[None, :]
    if a.incompatible_pairs:
        import json as _json
        pos = {cid: i for i, cid in enumerate(el.cand_id)}
        nb = 0
        for x, y in _json.loads(Path(a.incompatible_pairs).read_text()):
            if x in pos and y in pos:
                compat[pos[x], pos[y]] = compat[pos[y], pos[x]] = False
                nb += 1
        print(f'extra incompatible pairs applied: {nb}')
    np.fill_diagonal(compat, False)
    idx = [i for i in range(n) if ok_ext[i]]
    sel = best_clique(compat, idx, a.n)
    print(f"selected {len(sel)} of requested {a.n} (max identity {a.max_identity})")
    rest = [i for i in idx if i not in sel and all(compat[i, j] for j in sel)]
    res = best_clique(compat, rest, a.reserve) if rest else []
    print(f"reserve: {len(res)} of requested {a.reserve}")
    rows = []
    for tag, lst in (("selected", sel), ("reserve", res)):
        for i in lst:
            x = el.loc[i]
            others = [j for j in sel if j != i] + ([k for k in res if k != i] if tag == "reserve" else [])
            mx = max((M[i, j] for j in others), default=0.0)
            pa = p[(p.cand_id == x.cand_id) & (p.status == "ok") & (p.model_id == "6X18_active") & (p.terminal_scenario == "mature") & (p.predictor == "boltz2")].pred_iptm.median()
            pf = p[(p.cand_id == x.cand_id) & (p.status == "ok") & (p.model_id == "6X18_active") & (p.terminal_scenario == "mature") & (p.predictor.astype(str).str.contains("af2"))].pred_iptm.median()
            rows.append({"list": tag, "rank_position": int(x.rank_position), "cand_id": x.cand_id, "length": len(x.sequence), "family": x.id_family, "recipe": str(x.gen_recipe_id)[:28],
                         "boltz2_iptm_6X18_mature": round(float(pa), 3), "af2_iptm_6X18_mature": round(float(pf), 3) if pf == pf else "", "terminal_robustness": x.rev_terminal_robustness,
                         "max_identity_to_others": round(float(mx), 3), "novelty": x.nov_eligibility_review, "sequence": x.sequence})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    print(out.drop(columns=["sequence"]).to_string(index=False))
    allsel = sel + res
    if len(allsel) > 1:
        sub = M[np.ix_(allsel, allsel)]
        print("max pairwise identity among selected+reserve:", round(float(sub[np.triu_indices(len(allsel), 1)].max()), 3))
    print("written", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
