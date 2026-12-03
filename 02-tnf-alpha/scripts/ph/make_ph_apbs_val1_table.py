#!/usr/bin/env python
"""Build tables/ph_apbs_val1.tsv from the per-complex summary.json files written by apbs_linkage.py for the 10 val1 human-trimer predictions
(three solute dielectrics: work/ph/val1/out_pdie{2,4,8}) and compare with tables/ph_boltz_human_val1.tsv (existing PROPKA linkage).
Sign convention: positive = binding weaker at pH 6.0 than at pH 7.4 (wanted).  usage: make_ph_apbs_val1_table.py"""
import csv
import json
import os

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
ROOT = f"{PROJ}/work/ph/val1"
PDIES = [4, 2, 8]            # 4 = a-priori primary
old = {r["design_id"]: r for r in csv.DictReader(open(f"{PROJ}/tables/ph_boltz_human_val1.tsv"), delimiter="\t")}
ids = [ln.split("\t")[0] for ln in open(f"{ROOT}/list.tsv") if ln.strip()]


def fmt(x):
    return "" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def tops(js, m, side, n=3):
    t = js["top_contributors"].get(m, {}).get(side, [])[:n]
    return ";".join(f"{a}:{b:+.2f}" for a, b in t)


rows = []
for d in ids:
    row = dict(design_id=d)
    S = {}
    for p in PDIES:
        f = f"{ROOT}/out_pdie{p}/{d}/summary.json"
        S[p] = json.load(open(f)) if os.path.exists(f) else None
    js = S[4]
    if js is None:
        row["status"] = "missing_pdie4"
        rows.append(row)
        continue
    row["status"] = "ok"
    row["ddg_el_ph6_vs_7p4_kcal_A_pdie4"] = js["methods"]["A"]["ddg_low_vs_ref_kcal"]
    row["ddg_el_ph6_vs_7p4_kcal_B_pdie4"] = js["methods"]["B"]["ddg_low_vs_ref_kcal"]
    row["A_PB_part_pdie4"] = js["methods"]["A"]["ddg_PB_part_kcal"]
    row["A_linkage_part_pdie4"] = js["methods"]["A"]["ddg_linkage_part_kcal"]
    row["B_PB_part_pdie4"] = js["methods"]["B"]["ddg_PB_part_kcal"]
    row["B_linkage_part_pdie4"] = js["methods"]["B"]["ddg_linkage_part_kcal"]
    for p in (2, 8):
        s = S[p]
        row[f"ddg_A_pdie{p}"] = s["methods"]["A"]["ddg_low_vs_ref_kcal"] if s else None
        row[f"ddg_B_pdie{p}"] = s["methods"]["B"]["ddg_low_vs_ref_kcal"] if s else None
    # contribution of the terminal (N+/C-) sites, from the per-site attribution (sites.tsv, pdie 4); "without termini" = total minus these contributions (approximate:
    # cross terms between a terminus and other sites are split half/half in the attribution, so this is not the same as re-running with fixed termini)
    st = list(csv.DictReader(open(f"{ROOT}/out_pdie4/{d}/sites.tsv"), delimiter="\t"))
    for m in ("A", "B"):
        tc = sum(float(r[f"{m}_total"]) for r in st if r["group"] in ("N+", "C-"))
        row[f"termini_contrib_{m}_pdie4"] = round(tc, 3)
        row[f"ddg_{m}_without_termini_pdie4"] = round(js["methods"][m]["ddg_low_vs_ref_kcal"] - tc, 3)
    row["propka_linkage_kcal_this_run"] = js["method_P_propka_linkage"]["ddg_low_vs_ref_kcal"]
    row["propka_linkage_kcal_existing_table"] = float(old[d]["linkage_ddg_ph6_vs_7p4"]) if d in old and old[d]["linkage_ddg_ph6_vs_7p4"] else None
    row["n_binder_his"] = len(js["binder_his"])
    row["interface_his_5A"] = ",".join(js["interface_his_5A"])
    row["top_target_contrib_A"] = tops(js, "A", "target")
    row["top_binder_contrib_A"] = tops(js, "A", "binder")
    row["top_target_contrib_B"] = tops(js, "B", "target")
    row["top_binder_contrib_B"] = tops(js, "B", "binder")
    row["attribution_closure_A_kcal"] = js["methods"]["A"]["attribution_closure_kcal"]
    row["n_pdb2pqr_state_mismatch"] = sum(v.get("n_mismatch", 0) for v in js.get("pdb2pqr_with_ph_state_check", {}).values())
    row["n_broken_backbone_bonds_flag"] = next((w.split(" ")[0] for w in js["warnings"] if "backbone C-N" in w), "0")
    row["seconds_4cpu"] = js["timings_s"]["total_s"]
    rows.append(row)

cols = []
for r in rows:
    for k in r:
        if k not in cols:
            cols.append(k)
out = f"{PROJ}/tables/ph_apbs_val1.tsv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in rows:
        w.writerow({k: fmt(r.get(k)) for k in cols})
print("wrote", out, len(rows), "rows")
