#!/usr/bin/env python
"""Choose generated designs for Boltz-2 full-trimer human+mouse validation.

usage: select_for_boltz.py --tiers tables/wave2_tiers.tsv --out tables/wave2_boltz_queue.tsv [--max 400] [--require-tier2]
Rule (stated, not tuned on results): tier0 pass AND (BoltzGen pass_filters OR the labelled composition waiver); designs that already have a Boltz-2
validation table row are skipped; the run order interleaves (design species, epitope) groups, each ordered by BoltzGen design_to_target_iptm, so that
every hypothesis is tested early. Nothing is silently dropped: the reason for every excluded design is written to <out>.excluded.tsv.
"""
import argparse, glob
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tiers", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=400); ap.add_argument("--require-tier2", action="store_true")
    a = ap.parse_args()
    t = pd.read_csv(a.tiers, sep="\t")
    done = set()
    for f in glob.glob(f"{PROJ}/tables/*_predictions.tsv"):
        if "seed" in f: continue
        done |= set(pd.read_csv(f, sep="\t").design_id)
    import re, os
    for f in glob.glob(f"{PROJ}/boltz_inputs/*/c*/*.yaml"):                      # already written into a queued/submitted chunk (YAML names carry the design id)
        m = re.search(r"((?:tnf|cal)_[0-9a-f]{12})__", os.path.basename(f))
        if m: done.add(m.group(1))
    reason = []
    for r in t.itertuples():
        w = []
        if not r.tier0_pass: w.append("tier0:" + str(r.tier0_fail))
        if not (r.tier1_pass or r.tier1_composition_waiver): w.append("tier1")
        if a.require_tier2 and not r.tier2_pass: w.append("tier2:" + str(r.tier2_failed_criteria))
        if r.design_id in done: w.append("already_validated")
        reason.append(";".join(w))
    t["exclusion"] = reason
    t[t.exclusion != ""][["design_id", "design_species", "epitope_id", "exclusion"]].to_csv(a.out + ".excluded.tsv", sep="\t", index=False)
    ok = t[t.exclusion == ""].copy()
    groups = []
    for _, g in ok.groupby(["design_species", "epitope_id"]):
        groups.append(g.sort_values("design_to_target_iptm", ascending=False).reset_index(drop=True))
    order = []
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g): order.append(g.loc[i])
    if not order:
        open(a.out, "w").write("design_id\tsequence\trank\n")
        print(f"0 designs queued ({len(ok)} eligible of {len(t)})"); return
    q = pd.DataFrame(order).head(a.max).reset_index(drop=True)
    q["rank"] = range(1, len(q) + 1)
    q.to_csv(a.out, sep="\t", index=False)
    print(f"{len(q)} designs queued ({len(ok)} eligible of {len(t)}); by group:", q.groupby(["design_species", "epitope_id"]).size().to_dict())


if __name__ == "__main__":
    main()
