#!/usr/bin/env python
"""Post-process a Boltz-2 validation run: parse predictions, compare human vs mouse poses, run the PROPKA pH-linkage analysis on the
human full-trimer prediction of every validated design.

usage: after_val.py --tag val1 --designs tables/pilot1_tiers.tsv [--specs configs/specs/pilot]
Outputs: tables/<tag>_predictions.tsv, tables/<tag>_species_pose.tsv, designs/<id>/ph_analysis/ph_mechanism_boltz_human_<tag>.json,
         tables/ph_boltz_human_<tag>.tsv  (design_id, linkage_ddg_ph6_vs_7p4, n_his_binder, n_flags)
"""
import argparse, glob, json, os, re, subprocess, sys
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import make_ph_json as mj

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--designs", required=True); ap.add_argument("--specs", default=f"{PROJ}/configs/specs/pilot")
    a = ap.parse_args()
    val = f"{PROJ}/validation/{a.tag}"
    subprocess.check_call([PY, f"{HERE}/parse_boltz.py", "--val", val, "--designs", a.designs, "--specs", a.specs, "--out", f"{PROJ}/tables/{a.tag}_predictions.tsv"])
    subprocess.check_call([PY, f"{HERE}/compare_species.py", "--val", val, "--out", f"{PROJ}/tables/{a.tag}_species_pose.tsv"])
    d = pd.read_csv(a.designs, sep="\t").set_index("design_id", drop=False)
    rows = []
    for f in sorted(glob.glob(f"{val}/boltz_results_*__human__trimer/predictions/*/*_model_0.cif")):
        name = os.path.basename(f)[:-len("_model_0.cif")]
        m = re.match(r"(?:r\d+__)?(tnf_[0-9a-f]{12})__human__trimer$", name)
        if not m or m.group(1) not in d.index:
            continue
        did = m.group(1); r = d.loc[did]
        if not isinstance(r.get("spec_name"), str):
            continue
        side = json.load(open(next(c for c in (f"{sd}/{r.spec_name}.json" for sd in a.specs.split(",")) if os.path.exists(c))))
        outdir = f"{PROJ}/designs/{did}/ph_analysis"
        os.makedirs(outdir, exist_ok=True)
        try:
            js = mj.build(did, r.sequence, f, side, f"{PROJ}/targets/prepared/human_trimer.cif", workdir=f"{outdir}/work_boltz_human_{a.tag}", boltz_human=True)
        except Exception as e:                                   # keep going: a failed analysis is recorded, not hidden
            rows.append(dict(design_id=did, linkage_ddg_ph6_vs_7p4=None, error=str(e)[:200])); continue
        json.dump(js, open(f"{outdir}/ph_mechanism_boltz_human_{a.tag}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        rows.append(dict(design_id=did, linkage_ddg_ph6_vs_7p4=js["linkage_estimate"]["ddg_ph6_vs_7p4_kcal_mol"], n_his_binder=len(js["binder_his_positions"]),
                         n_flags=len(js["wrong_direction_flags"]), error=""))
    pd.DataFrame(rows).to_csv(f"{PROJ}/tables/ph_boltz_human_{a.tag}.tsv", sep="\t", index=False)
    print(f"pH linkage computed for {sum(1 for r in rows if not r.get('error'))} human trimer predictions; failures: {sum(1 for r in rows if r.get('error'))}")


if __name__ == "__main__":
    main()
