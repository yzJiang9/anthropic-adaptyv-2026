#!/usr/bin/env python
"""Coordinator: merge the per-analysis candidate tables (D1 d36 panel, D2 independent families, D4 probe designs if any) into ONE table with parent, full lineage,
mutation positions (design numbering) and mechanism rationale, plus the novelty / developability / registry facts that exist at the time of the run.

usage: merge_candidates.py [--out tables/redesign_candidates_v1.tsv]
Writes the table atomically (temp + os.replace). Nothing is predicted here; empty cells mean 'not available yet', never a default value.
"""
import argparse
import glob
import os
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
SRC = {"d36": "tables/redesign_candidates_d36.tsv", "indep": "tables/redesign_candidates_indep.tsv", "probe": "tables/redesign_candidates_probe.tsv"}


def diff(a, b):
    """positions where two equal-length sequences differ: list of 'XnY' (design numbering of b); None if lengths differ."""
    if not isinstance(a, str) or not isinstance(b, str) or len(a) != len(b):
        return None
    return [f"{x}{i + 1}{y}" for i, (x, y) in enumerate(zip(a, b)) if x != y]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/redesign_candidates_v1.tsv"); a = ap.parse_args()
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str, low_memory=False).set_index("design_id")
    nov = pd.concat([pd.read_csv(f, sep="\t").assign(_src=f.split("/")[-2]) for f in sorted(glob.glob(f"{PROJ}/novelty/*/novelty_summary.tsv")) if "triage" not in f], ignore_index=True)
    nov = nov[nov.screen_complete == 1].drop_duplicates("design_id", keep="last").set_index("design_id")
    dev = {}
    for f in [f"{PROJ}/tables/shortlist_developability.tsv", f"{PROJ}/tables/d36p1_developability.tsv", f"{PROJ}/work/redesign/indep/developability_indep.tsv"]:
        if os.path.exists(f):
            d = pd.read_csv(f, sep="\t")
            for _, r in d.iterrows():
                dev.setdefault(r["design_id"], r.to_dict())
    frames = []
    for k, rel in SRC.items():
        p = f"{PROJ}/{rel}"
        if os.path.exists(p):
            d = pd.read_csv(p, sep="\t"); d["source_table"] = rel; d["agent_family"] = k; frames.append(d)
    c = pd.concat(frames, ignore_index=True, sort=False).drop_duplicates("design_id", keep="first")

    def chain(d):
        out, seen = [], set()
        while isinstance(d, str) and d in reg.index and d not in seen:
            seen.add(d); r = reg.loc[d]
            note = str(r.get("notes", ""))
            strat = note.split(";")[0].replace("strategy ", "S:").strip() if note.startswith("strategy") else ""
            out.append((d, r.generator, r.run_tag, strat, r.sequence))
            d = r.parent_id if isinstance(r.parent_id, str) and r.parent_id.startswith("tnf_") else None
        return out[::-1]                                                             # root first

    rows = []
    for _, r in c.iterrows():
        ch = chain(r.design_id)
        # lineage text: root > ... > this design, with the number of changed residues relative to the previous step (None if the length changed)
        parts, prev_seq = [], None
        for (d, g, tag, strat, seq) in ch:
            dd = diff(prev_seq, seq) if prev_seq else None
            parts.append(f"{d}[{g}:{tag}{(' ' + strat) if strat else ''}{'; ' + str(len(dd)) + ' changes vs previous step' if dd is not None else ''}]")
            prev_seq = seq
        root = ch[0][0] if ch else r.design_id
        root_seq = ch[0][4] if ch else None
        parent = r.get("parent_id") if isinstance(r.get("parent_id"), str) else None
        pseq = reg.at[parent, "sequence"] if parent in reg.index else None
        dpar = diff(pseq, r.sequence) if pseq else None
        droot = diff(root_seq, r.sequence) if root_seq else None
        n = nov.loc[r.design_id] if r.design_id in nov.index else None
        dv = dev.get(r.design_id, {})
        flags = []
        if n is not None and int(n.novelty_level) < 3:
            flags.append("novelty<3: not submittable under the user's requirement")
        if r.design_id == "tnf_30cc923b454a":
            flags.append("44.6% identity to a known TNF binder")
        rows.append(dict(
            design_id=r.design_id, family=r.get("family"), panel=r.get("panel"), role=r.get("role"), parent_id=parent, root_id=root, sequence=r.sequence, length=len(r.sequence),
            mutations_vs_parent=r.get("mutations"), n_changes_vs_parent_recomputed=len(dpar) if dpar is not None else None,
            changes_vs_parent_recomputed=";".join(dpar) if dpar is not None else None, n_changes_vs_root=len(droot) if droot is not None else None,
            lineage=" > ".join(parts), his_count=r.sequence.count("H"),
            rationale=r.get("rationale"), intended_mechanism=r.get("intended_mechanism"), failure_criterion=r.get("failure_criterion"), structural_evidence=r.get("structural_evidence"),
            pre_registered_utc=r.get("pre_registered_utc"), registry_run_tag=reg.at[r.design_id, "run_tag"] if r.design_id in reg.index else None,
            registry_registered_utc=reg.at[r.design_id, "registered_utc"] if r.design_id in reg.index else None, tags_launched=r.get("tags_launched"),
            novelty_level_local=int(n.novelty_level) if n is not None else None, novelty_structural=str(n.structural_level) if n is not None else None,
            novelty_seq_max_pident=float(n.seq_max_pident) if n is not None else None, novelty_status="screened" if n is not None else "not screened (level inferred from the parent only)",
            dev_max_kd_window19=dv.get("max_kd_window19"), dev_longest_low_complexity_run=dv.get("longest_low_complexity_run"), dev_nglyc_sequon=dv.get("nglyc_sequon"),
            flags="; ".join(flags), source_table=r.source_table))
    out = pd.DataFrame(rows)
    tmp = a.out + ".tmp"; out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)
    print(f"{len(out)} candidates -> {a.out}; families {out.family.value_counts().to_dict()}; roles {out.role.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
