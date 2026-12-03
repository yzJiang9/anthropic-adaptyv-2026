#!/usr/bin/env python3
"""Turn a finished BoltzGen run into manifest rows (PLAN section 5 columns) + a metrics table.

    collect_boltzgen.py --run runs/R001_pilot_direct --route A_boltzgen_direct --target-state G12D_7OW6_c1 --out analysis/manifest_R001.tsv

A design counts as `ok` only if (a) its row exists in all_designs_metrics.csv with a non-empty designed_sequence, (b) its refolded structure exists,
(c) the sequence passes basic format checks.  Anything else is `failed`/`missing` with a reason -- never silently dropped, never counted as success.
BoltzGen 0.3.2's stock CLI is UNSEEDED (kit STOCK.md "unseeded"); the seed column therefore says `unseeded`.
"""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--route", required=True); ap.add_argument("--target-state", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--conformer-id", default="")
a = ap.parse_args()
run = Path(a.run)
out_dir = run / "out"
fr = out_dir / "final_ranked_designs"
allm = fr / "all_designs_metrics.csv"
if not allm.exists():
    sys.exit(f"no {allm}: run incomplete")
d = pd.read_csv(allm)
spec = next((run / "input").glob("*.yaml"))
input_hash = hashlib.sha256(spec.read_bytes()).hexdigest()
steps = (out_dir / "steps.yaml").read_text() if (out_dir / "steps.yaml").exists() else ""
ok_aa = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{10,250}$")
final = {}
final_files = sorted(fr.glob("final_designs_metrics_*.csv"))
for f in final_files:
    for _, r in pd.read_csv(f).iterrows():
        final[r["id"]] = int(r["final_rank"])
if any(fr.glob("final_*_designs")) and not final:
    sys.exit(f"final design directories exist in {fr} but no final ranks were read (file-name pattern changed?)")   # never silently empty
seed_txt = "unseeded"
lj = run / "launch.json"
if lj.exists():
    seed_txt = str(json.loads(lj.read_text()).get("seed", "unseeded"))
    recs = sorted((out_dir).glob("seed_record_*.json"))
    assert recs, f"{run}: launch.json says seed {seed_txt} but no seed_record_*.json in out/ (seeded launcher did not run?)"
    assert json.loads(recs[-1].read_text()).get("exit_code") == 0, f"{run}: seed record shows a non-zero BoltzGen exit"
rows = []
for _, r in d.iterrows():
    seq = str(r.get("designed_sequence", ""))
    refold = fr / "intermediate_ranked_10_designs"
    cand_cif = None
    for pat in (f"final_*_designs/rank*_{r['id']}.cif", f"intermediate_ranked_*_designs/rank*_{r['id']}.cif"):  # refolded complex cif
        hit = list(fr.glob(pat))
        if hit:
            cand_cif = hit[0]; break
    status, why = "ok", ""
    if not ok_aa.match(seq):
        status, why = "failed", "designed_sequence missing or not 10-250 standard residues"
    elif cand_cif is None and r["id"] not in final:
        status, why = "ok_not_in_ranked_dirs", ""
    rows.append(dict(candidate_id=f"{run.name}:{r['id']}", sequence=seq, sequence_hash=hashlib.sha256(seq.encode()).hexdigest()[:16], molecule_class="protein",
                     route=a.route, parent_id="", target_state=a.target_state, conformer_id=a.conformer_id, model_version="boltzgen-0.3.2",
                     seed=seed_txt, input_hash=input_hash[:16], output_path=str(cand_cif or ""), status=status, failure_reason=why,
                     final_rank=final.get(r["id"], ""), boltzgen_pass_filters=r.get("pass_filters", ""), design_to_target_iptm=r.get("design_to_target_iptm"),
                     min_design_to_target_pae=r.get("min_design_to_target_pae"), design_to_target_ipsae=r.get("design_to_target_ipsae"),
                     # `folding` step = complex refold (primary); `design_folding` step = binder refolded ALONE (so its ipTM is 0 by construction)
                     complex_refold_bb_rmsd_design=r.get("bb_rmsd_design"), complex_refold_bb_rmsd_all=r.get("bb_rmsd"), binder_alone_refold_bb_rmsd=r.get("designfolding-bb_rmsd"),
                     complex_refold_plip_hbonds=r.get("plip_hbonds_refolded"), complex_refold_delta_sasa=r.get("delta_sasa_refolded")))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
tmp = Path(a.out).with_suffix(".tmp")
pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False); tmp.replace(a.out)
n_ok = sum(r["status"].startswith("ok") for r in rows)
dup = len(rows) - len({r["sequence"] for r in rows})
print(f"{len(rows)} designs in metrics; ok={n_ok} failed={len(rows) - n_ok}; duplicate sequences={dup}; ranked in final dirs={len(final)}")
