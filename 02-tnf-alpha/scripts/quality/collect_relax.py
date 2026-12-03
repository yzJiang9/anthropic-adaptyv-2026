#!/usr/bin/env python
"""collect_relax.py - one table row per restrained relaxation (structures_relaxed/<design>/<source>_<species>_relaxed.json) -> tables/structure_quality_relax.tsv
Columns: what moved (binder CA RMSD after superposing the TNF CA atoms, backbone / heavy-atom displacement), what was kept (fraction of the input binder-TNF residue-pair
contacts <= 4.5 A), what changed in the quality metrics (min cross-chain heavy-atom distance, clash pairs, worst overlap, peptide breaks), the pose status and the OpenMM run data.
'best_af2' marks, for every design and species, the AF2 model (model 1 or 2) with the higher ipSAE (only used to point at the 'best AF2 complex', never to rank designs).
"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import structure_index as si

PROJ = si.PROJ


def main(out=f"{PROJ}/tables/structure_quality_relax.tsv"):
    ids = si.research_ids()
    best = {}
    for r in si.af2_for(ids, ("human", "mouse"), ("fused_template",)):
        if r["canonical"] and r["seed"] == 0:
            k = (r["design_id"], r["species"])
            if k not in best or (r["ipsae"] or 0) > (best[k][1] or 0):
                best[k] = (r["source"], r["ipsae"])
    rows = []
    ids_set = set(ids)                                               # research set of this run (v1 by default; TNF_RESEARCH_IDS=... extends it)
    for js in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.json")):
        j = json.load(open(js))
        if j["design_id"] not in ids_set:
            continue
        m = j.get("minimize", {})
        rows.append(dict(
            design_id=j["design_id"], source=j["source"], species=j["species"], best_af2=bool(best.get((j["design_id"], j["species"]), ("",))[0] == j["source"]),
            input_structure=j["input_structure"], input_sha256=j["input_sha256"], relaxed_structure=j["relaxed_structure"], relaxed_sha256=j["relaxed_sha256"],
            status=j.get("status", ""), protocol=j.get("protocol", m.get("protocol", "v1_h_stage")), n_attempts=len(j.get("attempts", [])), pose_status=j["pose_status"], binder_ca_rmsd_A=j["binder_ca_rmsd_A"], max_binder_ca_shift_A=j["max_binder_ca_shift_A"],
            target_ca_rmsd_after_fit_A=j["target_ca_rmsd_after_fit_A"], n_contacts_input=j["n_contacts_input"], n_contacts_relaxed=j["n_contacts_relaxed"],
            contacts_retained_frac=j["contacts_retained_frac"], contacts_gained_frac=j["contacts_gained_frac"],
            in_min_cross_dist_A=j["in_min_cross_chain_heavy_dist_A"], out_min_cross_dist_A=j["out_min_cross_chain_heavy_dist_A"],
            in_n_clash_pairs=j["in_n_clash_pairs"], out_n_clash_pairs=j["out_n_clash_pairs"], in_worst_overlap_A=j["in_worst_overlap_A"], out_worst_overlap_A=j["out_worst_overlap_A"],
            in_n_peptide_breaks=j["in_n_peptide_breaks"], out_n_peptide_breaks=j["out_n_peptide_breaks"], in_max_cn_A=j["in_max_cn_A"], out_max_cn_A=j["out_max_cn_A"],
            in_severity=j["in_severity"], out_severity=j["out_severity"], out_gate_pass=j["out_gate_pass"],
            rms_backbone_displacement_A=round(m.get("rms_backbone_displacement_A", float("nan")), 3), max_backbone_displacement_A=round(m.get("max_backbone_displacement_A", float("nan")), 3),
            max_heavy_displacement_A=round(m.get("max_heavy_displacement_A", float("nan")), 3), E_start_kJ=round(m.get("E_start_kJ", float("nan")), 1),
            E_final_kJ=round(m.get("E_final_kJ", float("nan")), 1), max_force_kJ_mol_nm=round(m.get("max_force_kJ_mol_nm", float("nan")), 1), minimize_calls=m.get("minimize_calls"),
            n_breaks_not_repaired=len(m.get("breaks_not_repaired", [])), his_variants=json.dumps(m.get("his_variants", {})), platform=m.get("platform_used"), openmm=m.get("openmm"),
            seconds_total=m.get("seconds_total"), utc=j.get("utc")))
    failed = glob.glob(f"{PROJ}/structures_relaxed/*/*.FAILED")
    df = pd.DataFrame(rows)
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} relaxed structures ({len(failed)} failed) -> {out}")
    if len(df):
        print(df.groupby(["source", "species"]).agg(n=("design_id", "size"), kept=("pose_status", lambda x: int((x == "pose_kept").sum())),
                                                  rmsd_med=("binder_ca_rmsd_A", "median"), rmsd_max=("binder_ca_rmsd_A", "max"), retained_min=("contacts_retained_frac", "min"),
                                                  clash_in_med=("in_n_clash_pairs", "median"), clash_out_max=("out_n_clash_pairs", "max"), mind_out_min=("out_min_cross_dist_A", "min")).to_string())
    return df


if __name__ == "__main__":
    main()
