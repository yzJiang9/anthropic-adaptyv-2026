#!/usr/bin/env python
"""D2 step 2: EXECUTE the pre-registered family-selection rule of
reports/redesign_20261010/D2_selection_preregistration.md part 1 (written 2026-10-10T01:46Z,
sha256 ca7ed8e93bf61df6f76f27d642910ffe229bad99b6b489508b08734100f104a3,
stamped in work/redesign/indep/preregistration_stamps.tsv before the Boltz seed jobs were submitted).

Inputs : tables/indep_family_checks.tsv (criteria i, iv, v, vi), tables/indep_family_independence.tsv (criterion iii),
         a novelty_summary.tsv (criterion ii).
Output : work/redesign/indep/selection_ranking_v4.tsv  + the chosen two families on stdout.
Nothing is changed in the rule here; the code only applies it and records every number.

usage: indep_select.py [--novelty novelty/rd4ind/novelty_summary.tsv] [--refs tnf_db5e518eb906,tnf_53fc93d7102e,tnf_d36de8bb58d8]
                       [--boltz-seed-max 4]
--boltz-seed-max: ranking key 3 (Boltz human median ipSAE) is computed over seeds 1..N only, so that all
candidates are compared over the SAME set of seeds (matched comparison); criterion (v) uses the same window.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/redesign")
import indep_common as ic                                  # noqa: E402

WORK = f"{PROJ}/work/redesign/indep"
TM_CUT = 0.50


def boltz_by_seed():
    rows = []
    for f in sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv")):
        b = os.path.basename(f)
        if any(k in b for k in ("cal1", "cal2")):
            continue
        d = pd.read_csv(f, sep="\t")
        m = re.search(r"zseed(\d+)", b)
        d["seed"] = int(m.group(1)) if m else 1
        rows.append(d[["design_id", "species", "seed", "ipsae_binder_to_target", "prediction"]])
    d = pd.concat(rows, ignore_index=True, sort=False)
    d = d[d.design_id.astype(str).str.startswith("tnf_")].drop_duplicates(["design_id", "species", "seed", "prediction"])
    return d.groupby(["design_id", "species", "seed"]).ipsae_binder_to_target.mean().reset_index(name="ipsae")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--novelty", default=f"{PROJ}/novelty/rd4ind/novelty_summary.tsv")
    ap.add_argument("--refs", default="tnf_db5e518eb906,tnf_53fc93d7102e,tnf_d36de8bb58d8")
    ap.add_argument("--boltz-seed-max", type=int, default=4)
    ap.add_argument("--out", default=f"{WORK}/selection_ranking_v4.tsv",
                    help="never overwrite the file that recorded the EXECUTED decision; use a new name for re-runs")
    a = ap.parse_args()
    refs = set(a.refs.split(","))

    chk = pd.read_csv(f"{PROJ}/tables/indep_family_checks.tsv", sep="\t")
    ind = pd.read_csv(f"{PROJ}/tables/indep_family_independence.tsv", sep="\t")
    cand = chk[chk.role == "candidate"].copy()
    bz = boltz_by_seed()

    nov = pd.DataFrame()
    if os.path.exists(a.novelty):
        nov = pd.read_csv(a.novelty, sep="\t", dtype=str).drop_duplicates("design_id").set_index("design_id")

    # ---- criterion (iii): max TM over all structure pairs between a candidate and ANY d36 reference
    def tm_to(did, others):
        m = ind[((ind.design_a == did) & ind.design_b.isin(others)) |
                ((ind.design_b == did) & ind.design_a.isin(others))]
        return (float(m.tm_max.max()) if len(m) else float("nan"), len(m))

    rows = []
    for r in cand.itertuples():
        did = r.design_id
        tm_d36, n_pairs = tm_to(did, refs)
        b_h = bz[(bz.design_id == did) & (bz.species == "human") & (bz.seed <= a.boltz_seed_max)]
        b_m = bz[(bz.design_id == did) & (bz.species == "mouse") & (bz.seed <= a.boltz_seed_max)]
        b_h_all = bz[(bz.design_id == did) & (bz.species == "human")]
        nl = ""
        nov_extra = {}
        if did in getattr(nov, "index", []):
            for c in ("novelty_level_strictest", "structural_level", "seq_max_pident", "seq_max_pident_db",
                      "seq_max_pident_target", "screen_complete", "struct_best_tm", "struct_best_target",
                      "novelty_reason"):
                if c in nov.columns:
                    nov_extra[f"nov_{c}"] = nov.at[did, c]
            nl = nov.at[did, "novelty_level"] if "novelty_level" in nov.columns else ""
        rec = dict(
            design_id=did, length=r.length, epitope_id=r.epitope_id, generator=r.generator,
            parent_id=r.parent_id, de_novo=r.de_novo,
            af2_h_ipsae_min=r.af2_h_ipsae_min, af2_h_ipae_mean=r.af2_h_ipae_mean,
            af2_m_ipsae_min=r.af2_m_ipsae_min,
            crit_i_af2=bool(r.crit_i_af2),
            novelty_level=(float(nl) if str(nl) not in ("", "nan") else np.nan),
            crit_ii_novelty_ge3=(bool(float(nl) >= 3) if str(nl) not in ("", "nan") else None),
            tm_max_to_d36=round(tm_d36, 4) if tm_d36 == tm_d36 else None,
            n_pairs_vs_d36=n_pairs,
            crit_iii_indep_of_d36=(bool(tm_d36 < TM_CUT) if tm_d36 == tm_d36 else None),
            esm_vs_af2_ca_rmsd_min_A=getattr(r, "esm_vs_af2_ca_rmsd_min_A", np.nan),
            esm_mean_plddt=getattr(r, "esm_mean_plddt", np.nan),
            crit_iv_fold=bool(r.crit_iv_fold),
            boltz_h_seeds_used=";".join(str(int(s)) for s in sorted(b_h.seed)),
            boltz_h_n_ge_030=int((b_h.ipsae >= 0.30).sum()),
            boltz_h_median=round(float(b_h.ipsae.median()), 4) if len(b_h) else None,
            boltz_h_min=round(float(b_h.ipsae.min()), 4) if len(b_h) else None,
            boltz_h_seeds_below_030=";".join(str(int(s)) for s in sorted(b_h[b_h.ipsae < 0.30].seed)),
            boltz_m_median=round(float(b_m.ipsae.median()), 4) if len(b_m) else None,
            g3_v4_all_seeds_pass=(bool(len(b_h_all) >= 2 and b_h_all.ipsae.min() >= 0.30
                                       and b_h_all.ipsae.median() >= 0.50) if len(b_h_all) else None),
            g3_v4_n_seeds_all=len(b_h_all),
            crit_v_boltz_human=bool(int((b_h.ipsae >= 0.30).sum()) >= 4),
            crit_vi_developability_ok=bool(r.crit_vi_developability_ok),
        )
        rec.update(nov_extra)
        rows.append(rec)
    t = pd.DataFrame(rows)

    # pose consistency (reported; part of criterion (v) wording, no separate threshold)
    pc = f"{WORK}/pose_consistency_indep.tsv"
    if os.path.exists(pc):
        p = pd.read_csv(pc, sep="\t")
        ph = p[p.species == "human"].set_index("design_id")
        for c in ("rmsd_af2_m1_vs_m2_A", "rmsd_af2_m1_vs_boltz_A", "rmsd_af2_m2_vs_boltz_A"):
            if c in ph.columns:
                t[f"pose_h_{c}"] = [ph[c].get(d, np.nan) for d in t.design_id]

    # ---- hard exclusions: (i), (iii), (vi); (ii)/(iv)/(v) recorded and downgraded
    t["excluded_hard"] = ~(t.crit_i_af2 & t.crit_iii_indep_of_d36.fillna(False) & t.crit_vi_developability_ok)
    t["exclusion_reason"] = [
        ";".join([k for k, v in (("crit_i_af2", r.crit_i_af2),
                                 ("crit_iii_indep_of_d36", bool(r.crit_iii_indep_of_d36)),
                                 ("crit_vi_developability_ok", r.crit_vi_developability_ok)) if not v])
        for r in t.itertuples()]
    t["min_af2_worst"] = t[["af2_h_ipsae_min", "af2_m_ipsae_min"]].min(axis=1)

    # ---- ranking (dictionary order of part 1): novelty desc, min_af2_worst desc, boltz_h_median desc,
    #      esm rmsd asc, design_id asc
    srt = t[~t.excluded_hard].copy()
    srt["nov_key"] = srt.novelty_level.fillna(-1)
    srt = srt.sort_values(["nov_key", "min_af2_worst", "boltz_h_median", "esm_vs_af2_ca_rmsd_min_A", "design_id"],
                          ascending=[False, False, False, True, True]).reset_index(drop=True)
    srt["rank"] = np.arange(1, len(srt) + 1)

    chosen, why = [], []
    for r in srt.itertuples():
        if not chosen:
            chosen.append(r.design_id)
            why.append(f"rank {r.rank}: top of the pre-registered ranking")
            continue
        ok = True
        for c in chosen:
            m = ind[((ind.design_a == r.design_id) & (ind.design_b == c)) |
                    ((ind.design_b == r.design_id) & (ind.design_a == c))]
            tm = float(m.tm_max.max()) if len(m) else float("nan")
            if not (tm == tm) or tm >= TM_CUT:
                ok = False
                why.append(f"rank {r.rank} {r.design_id}: SKIPPED, TM_max to the already chosen {c} = "
                           f"{tm:.4f} >= {TM_CUT}")
                break
        if ok and len(chosen) < 2:
            chosen.append(r.design_id)
            why.append(f"rank {r.rank}: independent of the already chosen family (TM_max < {TM_CUT})")
        if len(chosen) == 2:
            break

    t = t.merge(srt[["design_id", "rank"]], on="design_id", how="left")
    t["chosen"] = t.design_id.isin(chosen)
    t["selection_utc"] = ic.utc()
    t["rule_file"] = "reports/redesign_20261010/D2_selection_preregistration.md (part 1)"
    t["boltz_seed_window"] = f"seeds 1..{a.boltz_seed_max} (matched)"
    t["novelty_file"] = os.path.relpath(a.novelty, PROJ) if os.path.exists(a.novelty) else "MISSING"
    ic.atomic_write_tsv(t.sort_values(["chosen", "rank"], ascending=[False, True]), a.out)

    pd.set_option("display.width", 260)
    cols = ["design_id", "rank", "chosen", "novelty_level", "crit_i_af2", "tm_max_to_d36",
            "crit_iii_indep_of_d36", "min_af2_worst", "boltz_h_median", "boltz_h_n_ge_030", "crit_v_boltz_human",
            "esm_vs_af2_ca_rmsd_min_A", "crit_vi_developability_ok", "excluded_hard", "exclusion_reason"]
    print(t[cols].sort_values(["chosen", "rank"], ascending=[False, True]).to_string(index=False))
    print("\nCHOSEN:", chosen)
    for w in why:
        print("  ", w)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
