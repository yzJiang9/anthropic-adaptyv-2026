"""Draft final selection of <=20 designs from round-2 ranked candidates + submission CSV (validated). Diversity: <=2 per backbone, 1 per backbone first;
developability filters (no Cys, charge, hydrophobicity); novelty (max identity to UniRef90/PDB < 70%). Writes submission/egfr_submission_DRAFT.csv."""
import json, os, sys, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import make_submission as ms
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
fn = f"{E}/round2/designs/ranked_full.json"
cand = json.load(open(fn)) if os.path.exists(fn) else []
def dev(r):
    pa = ProteinAnalysis(r["seq"]); r["pI"] = round(pa.isoelectric_point(), 2); r["charge74"] = round(pa.charge_at_pH(7.4), 1); r["gravy"] = round(pa.gravy(), 2)
    return "C" not in r["seq"] and abs(r["charge74"]) <= 15 and r["gravy"] <= 0.3 and (r["max_id"] < 0 or r["max_id"] < 70)
cand = [r for r in cand if dev(r)]
print(len(cand), "candidates after developability + novelty filters")
chosen, per = [], {}
for pas in (1, 2):                                     # pass 1: one per backbone; pass 2: a second variant per backbone
    for r in cand:
        if len(chosen) >= 20: break
        if r in chosen or per.get(r["backbone"], 0) >= pas: continue
        if any(len(c["seq"]) == len(r["seq"]) and sum(a != b for a, b in zip(c["seq"], r["seq"])) < 6 for c in chosen if c["backbone"] == r["backbone"]): continue
        chosen.append(r); per[r["backbone"]] = per.get(r["backbone"], 0) + 1
print(len(chosen), "selected from", len(per), "backbones")
sel = []
for i, r in enumerate(chosen, 1):
    sel.append(dict(name=f"egfr_phgate_{i:02d}", sequence=r["seq"], molecule_class="protein", parent_backbone=r["backbone"], origin=r["origin"],
        length=r["length"], ddG_pH_proxy_REU=r["ddG"], dG_prot_REU=r["dG_p"], dG_neutral_REU=r["dG_n"], his_acid_contacts=r["his_acid"], interface_his=r["gate_his"],
        af2_i_ptm_human=r["h_i_ptm"], af2_i_ptm_mouse=r["m_i_ptm"], pI=r["pI"], net_charge_pH7_4=r["charge74"], max_identity_uniref90_pdb=r["max_id"]))
    print(f"  {i:2d} {r['backbone'][5:32]:27s}{r['variant']} {r['origin']} len {r['length']} ddG {r['ddG']:.1f} His-acid {r['his_acid']} i_pTM h/m {r['h_i_ptm']:.2f}/{r['m_i_ptm']:.2f}")
if sel:
    os.makedirs(f"{E}/submission", exist_ok=True)
    json.dump(sel, open(f"{E}/submission/selection_DRAFT.json", "w"), indent=1)
    errs = ms.validate([dict(name=d["name"], sequence=d["sequence"], molecule_class=d["molecule_class"]) for d in sel])
    print("validation:", "OK" if not errs else errs)
    if not errs:
        cols = list(sel[0]); w = csv.DictWriter(open(f"{E}/submission/egfr_submission_DRAFT.csv", "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(sel)
        print("wrote submission/egfr_submission_DRAFT.csv")
