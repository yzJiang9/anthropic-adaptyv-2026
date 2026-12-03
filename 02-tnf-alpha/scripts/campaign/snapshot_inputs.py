#!/usr/bin/env python
"""Save an input snapshot (file hashes, rule versions, effective prediction / selection protocol) BEFORE a round of changes.
usage: snapshot_inputs.py --name redesign_20261010 [--copy-small-mb 60]
Writes reports/<name>/input_manifest.tsv (path, bytes, mtime_utc, sha256), reports/<name>/input_snapshot.json (protocol + rule state + counts) and copies the small decision tables into work/snapshots/<name>/.
The snapshot is descriptive: it does not select, rank or publish anything.
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PATTERNS = [
    "campaign.yaml",
    "reports/selection_rules_v*.md", "reports/g3_seed_calibration_plan.md", "reports/final_report_zh.md", "reports/snapshot_latest.md", "reports/STATUS.md",
    "reports/independent_review_20261009/REVIEW_ZH.md", "reports/independent_review_20261009/summary.json",
    "tables/unified_candidates.tsv", "tables/unified_candidates.version.txt", "tables/research_set_v2.tsv", "tables/designs_registry.tsv",
    "tables/final_selection*.tsv", "tables/near_pass.tsv", "tables/pending_evidence.tsv", "tables/g3_verdict.json", "tables/g3_seed_calibration.tsv", "tables/boltz_seed_qc.tsv",
    "tables/ph_mechanism*.tsv", "tables/ph_multiconf*.tsv", "tables/structure_quality*.tsv", "tables/panel_results.tsv", "tables/shortlist_*.tsv",
    "work/quality/ph_mechanism_rule_v1.txt", "environment/tool_versions.tsv",
    "scripts/quality/*.py", "scripts/quality/propka3_variant", "scripts/ph/apbs_linkage.py", "scripts/campaign/final_select.py", "scripts/campaign/evidence_table.py",
    "scripts/campaign/make_final_lists.py", "scripts/campaign/write_final_report.py", "scripts/campaign/g3_seed_calibration.py", "scripts/validate/af2_multimer_check.py",
    "scripts/campaign/launch_boltz.py", "jobs/boltz_validate.sbatch", "jobs/af2mm_check.sbatch",
    "targets/human.fasta", "targets/mouse.fasta", "targets/prepared/human_trimer.cif", "targets/prepared/mouse_trimer.cif", "targets/prepared/modifications.tsv",
    "novelty/*/novelty_summary.tsv",
]
COPY_SMALL = ["tables/final_selection*.tsv", "tables/near_pass.tsv", "tables/pending_evidence.tsv", "tables/g3_verdict.json", "tables/ph_mechanism*.tsv", "tables/ph_multiconf_summary_v2x.tsv",
              "tables/ph_multiconf_v2x.tsv", "tables/research_set_v2.tsv", "tables/unified_candidates.tsv", "tables/structure_quality_relax_v2x.tsv", "reports/selection_rules_v*.md", "campaign.yaml"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--copy-small-mb", type=float, default=60.0); a = ap.parse_args()
    out_r, out_w = f"{PROJ}/reports/{a.name}", f"{PROJ}/work/snapshots/{a.name}"
    os.makedirs(out_r, exist_ok=True); os.makedirs(out_w, exist_ok=True)
    files = sorted({p for pat in PATTERNS for p in glob.glob(f"{PROJ}/{pat}") if os.path.isfile(p)})
    rows = []
    for p in files:
        st = os.stat(p)
        rows.append(dict(path=os.path.relpath(p, PROJ), bytes=st.st_size, mtime_utc=datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sha256=sha(p)))
    man = pd.DataFrame(rows); man.to_csv(f"{out_r}/input_manifest.tsv", sep="\t", index=False)
    copied = []
    for pat in COPY_SMALL:
        for p in glob.glob(f"{PROJ}/{pat}"):
            if os.path.getsize(p) <= a.copy_small_mb * 1e6:
                dst = f"{out_w}/{os.path.relpath(p, PROJ).replace('/', '__')}"; shutil.copy2(p, dst); copied.append(os.path.relpath(dst, PROJ))
    g3 = json.load(open(f"{PROJ}/tables/g3_verdict.json"))
    u = pd.read_csv(f"{PROJ}/tables/unified_candidates.tsv", sep="\t", index_col=0, low_memory=False)
    rs = pd.read_csv(f"{PROJ}/tables/research_set_v2.tsv", sep="\t", index_col=0)
    mech = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{PROJ}/tables/ph_mechanism*.tsv"))], ignore_index=True).drop_duplicates("design_id", keep="last")
    seeds = u.loc[u.index.intersection(rs.index), "boltz_h_n_runs"].value_counts().sort_index().to_dict()
    snap = dict(
        name=a.name, utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), host=os.uname().nodename,
        n_files_hashed=len(rows), small_files_copied=len(copied), copy_dir=os.path.relpath(out_w, PROJ),
        selection_rules=dict(documents=sorted(os.path.basename(p) for p in glob.glob(f"{PROJ}/reports/selection_rules_v*.md")), executed_by="scripts/campaign/final_select.py --rules v1|v2|v3 (default v1)",
                             g3_verdict_json=g3,
                             g3_effective=("mode 'none' -> v1 criterion AS CODED: boltz_h_ipsae_min over ALL Boltz-2 human seeds present (n_runs>=2) >= 0.30 and boltz_h_ipsae_median >= 0.50; "
                                           "NOT the 'seeds 1-3' wording of selection_rules_v1.md and NOT the 'exclude seed 3' wording of selection_rules_v3.md") if g3.get("mode") == "none" else f"mode {g3.get('mode')}"),
        ph_rule=dict(file="work/quality/ph_mechanism_rule_v1.txt", sha256=sha(f"{PROJ}/work/quality/ph_mechanism_rule_v1.txt") if os.path.exists(f"{PROJ}/work/quality/ph_mechanism_rule_v1.txt") else None,
                     dead_band_kcal=0.30, fractions=0.75, max_conformers=8, conformer_dedup="file sha256 only (AF2 seed-1 reruns with dropout off are NOT detected)"),
        prediction_protocol=dict(
            boltz2="Boltz-2 2.2.1, single sequence (msa empty), forced template, recycling 3, sampling 200 steps, diffusion_samples 1 (jobs/boltz_validate.sbatch defaults), full TNF trimer + binder, seeds 1-6 (seed 3 flagged by QC; verdict mode none)",
            af2="AF2-multimer v3 via BindCraft2 AF2 module (scripts/validate/af2_multimer_check.py v2), fused_template, models 1+2 (the only template-using ones), recycles 3, dropout OFF => seed is inert (seed-1 reruns are technical replicates), chains_template held out",
            relaxation="restrained OpenMM relaxation (scripts/quality/relax_restrained.py), backbone restraints, bonded terms across chain breaks disabled",
            propka="PROPKA 3.5.1 (variant scripts/quality/propka3_variant), complex/binder/target cut from the SAME coordinates, termini on/off, 6 A shell, uncalibrated linkage proxy P",
            targets="human_trimer.cif = 1TNF with Asp143 grafted (carboxylate orientation borrowed), mouse_trimer.cif = 2TNF/7KP7-based; assay constructs Acro TNA-H4211 (human) / TNA-M52H3 (mouse)"),
        counts=dict(unified_designs=int(len(u)), research_set=int(len(rs)), research_set_boltz_h_n_runs=seeds, ph_states_live=mech.state.value_counts().to_dict(),
                    af2_human_joint_strong=int((u.af2_h_joint_strong == True).sum())),
    )
    json.dump(snap, open(f"{out_r}/input_snapshot.json", "w"), indent=1)
    print(f"hashed {len(rows)} files, copied {len(copied)} -> {out_r}/input_snapshot.json, {out_r}/input_manifest.tsv, {out_w}")


if __name__ == "__main__":
    main()
