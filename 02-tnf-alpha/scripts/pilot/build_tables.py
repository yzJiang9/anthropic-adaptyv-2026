#!/usr/bin/env python
"""Build tables/candidates.csv, tables/prediction_runs.csv and tables/rejection_log.csv from the evidence files.

Every number is read from a file produced by a recorded run; a missing value stays EMPTY (never 0, never 'pass').
Inputs (all optional except the tiers table):
  tables/pilot1_tiers.tsv                 BoltzGen metrics + tier flags (pilot1)
  tables/val*_predictions.tsv             parse_boltz.py output (Boltz-2 full-trimer human/mouse; also variants/seeds/calibration)
  tables/val*_species_pose.tsv            compare_species.py output
  tables/ph_boltz_human_<tag>.tsv         per-design PROPKA linkage on the Boltz-2 human trimer (after_val.py)
  novelty/**/novelty_summary.tsv          novelty assessment output
usage: build_tables.py --out tables
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
BOLTZGEN_VER = "boltzgen 0.3.2"
BOLTZ_VER = "boltz 2.2.1 (boltz2_conf.ckpt)"
PROPKA_VER = "propka 3.5.1"


def load_pred(pattern):
    fr = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f, sep="\t"); d["source_table"] = os.path.basename(f); fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables"); a = ap.parse_args()
    t = pd.read_csv(f"{PROJ}/tables/pilot1_tiers.tsv", sep="\t")
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    preds = load_pred(f"{PROJ}/tables/val*_predictions.tsv")
    pose = load_pred(f"{PROJ}/tables/val*_species_pose.tsv")
    ph = load_pred(f"{PROJ}/tables/ph_boltz_human_*.tsv").drop_duplicates("design_id") if glob.glob(f"{PROJ}/tables/ph_boltz_human_*.tsv") else pd.DataFrame()
    nov = load_pred(f"{PROJ}/novelty/**/novelty_summary.tsv") if glob.glob(f"{PROJ}/novelty/**/novelty_summary.tsv", recursive=True) else pd.DataFrame()

    # ---------------------------------------------------------------- prediction_runs.csv (one row per design / species / model / seed)
    runs = []
    for r in t.to_dict("records"):
        runs.append(dict(design_id=r["design_id"], species="human", model="BoltzGen design + Boltz-2 refold on CROPPED target (frag14)", software=BOLTZGEN_VER,
                         seed="not seedable", target_chains="B,A (+C fragments)", binder_chain="A (BoltzGen file) = Z",
                         iptm=r.get("design_to_target_iptm"), design_ptm=r.get("design_ptm"), min_interaction_pae_A=r.get("min_design_to_target_pae"),
                         complex_refold_rmsd_A=r.get("filter_rmsd"), binder_alone_rmsd_A=r.get("designfolding_filter_rmsd"), n_hotspots_contacted=r.get("n_hotspots_contacted"),
                         delta_sasa_A2=r.get("delta_sasa_refolded"), pass_filters=r.get("pass_filters"), stage="pilot1_generation"))
    if len(preds):
        for r in preds.to_dict("records"):
            runs.append(dict(design_id=r["design_id"], species=r["species"], model="Boltz-2 full trimer, msa empty, forced template", software=BOLTZ_VER, seed=r.get("seed", 1),
                             target_chains="A,B,C", binder_chain="Z", iptm=r.get("iptm"), ptm=r.get("ptm"), ipsae_binder_to_target=r.get("ipsae_binder_to_target"),
                             interface_pae_median_A=r.get("interface_pae_median"), binder_plddt_median=r.get("binder_plddt_median"), groove_pair=r.get("groove_pair"),
                             n_hotspots_contacted=r.get("n_hotspots_contacted"), pose_rmsd_vs_boltzgen_A=r.get("pose_rmsd_vs_boltzgen_refold_A"), stage=r.get("source_table")))
    pr = pd.DataFrame(runs); pr.to_csv(f"{a.out}/prediction_runs.csv", index=False)

    # ---------------------------------------------------------------- candidates.csv
    hum = preds[preds.species == "human"].drop_duplicates("design_id") if len(preds) else pd.DataFrame()
    mou = preds[preds.species == "mouse"].drop_duplicates("design_id") if len(preds) else pd.DataFrame()
    cand = []
    for r in t.to_dict("records"):
        did = r["design_id"]
        h = hum[hum.design_id == did].iloc[0].to_dict() if len(hum) and (hum.design_id == did).any() else {}
        m = mou[mou.design_id == did].iloc[0].to_dict() if len(mou) and (mou.design_id == did).any() else {}
        hs, ms = h.get("ipsae_binder_to_target"), m.get("ipsae_binder_to_target")
        bott = (min(hs, ms) if (pd.notna(hs) and pd.notna(ms)) else None)
        phv = ph[ph.design_id == did].iloc[0]["linkage_ddg_ph6_vs_7p4"] if len(ph) and (ph.design_id == did).any() else None
        reasons = []
        if not r["tier0_pass"]: reasons.append("tier0:" + str(r["tier0_fail"]))
        if not r["tier1_pass"] and not r.get("tier1_composition_waiver"): reasons.append("tier1:BoltzGen pass_filters false")
        if r["tier1_pass"] and not r["tier2_pass"]: reasons.append("tier2:" + str(r["tier2_failed_criteria"]))
        validated = bool(h) and bool(m)
        if validated:
            status = "validated_pilot"
            if bott is not None and bott < 0.25: reasons.append("tier3:cross-species bottleneck ipSAE %.2f < 0.25 (provisional)" % bott)
        elif r["tier0_pass"] and (r["tier1_pass"] or r.get("tier1_composition_waiver")):
            status = "generated_not_validated"
        else:
            status = "rejected_screen"
        flags = []
        if isinstance(r.get("seq_flags"), str): flags.append(r["seq_flags"])
        if r.get("cterm_in_interface") in (True, "True"): flags.append("cterm_in_interface")
        if r.get("chain_map_verified") in (False, "False"): flags.append("refold_target_drifted")
        nf = "not_run"
        if len(nov) and "design_id" in nov.columns and (nov.design_id == did).any():
            nf = "level=%s" % nov[nov.design_id == did].iloc[0].get("novelty_level")
        cand.append(dict(design_id=did, parent_id="", family_id=r["family_id"], sequence=r["sequence"], length=r["length"], molecule_class="single_chain",
                         generator="BoltzGen", generator_version="0.3.2", seed="not seedable", epitope_id=r["epitope_id"],
                         human_support=hs, mouse_support=ms, cross_species_bottleneck=bott, ph_support=phv, folding_support=r.get("design_ptm"),
                         developability_flags=";".join(flags), novelty_flags=nf, status=status, rejection_reason=";".join(reasons),
                         structure_paths=f"designs/{did}/", provenance_path=f"designs/{did}/provenance.json"))
    c = pd.DataFrame(cand)
    c.to_csv(f"{a.out}/candidates.csv", index=False)
    # ---------------------------------------------------------------- rejection_log.csv
    rl = c[c.rejection_reason != ""][["design_id", "status", "rejection_reason"]].copy()
    rl["note"] = "reasons are the failed tier criteria in configs/filters.yaml (version 0.1-pilot); a failed criterion is evidence, not a biological negative"
    rl.to_csv(f"{a.out}/rejection_log.csv", index=False)
    print(f"candidates.csv {len(c)} rows | prediction_runs.csv {len(pr)} rows | rejection_log.csv {len(rl)} rows | status: {c.status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
