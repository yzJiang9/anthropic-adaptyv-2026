"""Shortlist tier-B/C candidates after the single-relaxation evaluation (round2/tierC/af2/eval_*.csv + af2_*.csv + variants_all.tsv).
Filters: AF2 human i_pTM >= 0.50 and mouse >= 0.40, S_k05 >= 6, >= 2 gate His, no Cys, |net charge pH 7.4| <= 15, GRAVY <= 0.3; one best variant per (parent, source) pair is NOT enforced, but at most 4 per parent.
Writes round2/tierC/short.csv (name,vid + metrics + source) and round2/tierC/short_list.csv (name,vid) for ONLY= use, and round2/tierC/short_boltz.csv (backbone,variant,seq,pdb) for Boltz-2.
usage: python r3c_short.py [max_n=60]"""
import csv, glob, sys, collections
from Bio.SeqUtils.ProtParam import ProteinAnalysis
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; MAXN = int(sys.argv[1]) if len(sys.argv) > 1 else 60
V = {(r["name"], r["vid"]): r for r in csv.DictReader(open(f"{E}/round2/tierC/variants_all.tsv"), delimiter="\t")}
A = {(r["name"], r["vid"]): r for f in glob.glob(f"{E}/round2/tierC/af2/af2*.csv") for r in csv.DictReader(open(f))}
R = {}
for f in glob.glob(f"{E}/round2/tierC/af2/eval_*.csv"):
    for r in csv.DictReader(open(f)): R[(r["name"], r["vid"])] = r
rows = []
for k, r in R.items():
    a = A.get(k); v = V.get(k, {})
    if not a or a["h_i_ptm"] == "" or a["m_i_ptm"] == "": continue
    seq = r["seq"]; pa = ProteinAnalysis(seq)
    if float(a["h_i_ptm"]) < 0.50 or float(a["m_i_ptm"]) < 0.40 or float(r["S_k05"]) < 6 or int(r["n_gate_his"]) < 2: continue
    if "C" in seq or abs(pa.charge_at_pH(7.4)) > 15 or pa.gravy() > 0.3: continue
    rows.append(dict(name=k[0], vid=k[1], source=v.get("source", "?"), seq=seq, h_i_ptm=a["h_i_ptm"], m_i_ptm=a["m_i_ptm"], n_his=r["n_gate_his"], E0=r["E0"], S_k05=r["S_k05"], S_k1=r["S_k1"],
                     Eapp65_k1=r["Eapp65_k1"], neutral_contrib=r.get("neutral_contrib", ""), prot_contrib=r.get("prot_contrib", ""), relaxed=r["relaxed"], meta=v.get("meta", "")))
seen = set(); per = collections.Counter(); out = []
for r in sorted(rows, key=lambda r: -float(r["S_k05"])):
    if r["seq"] in seen or per[r["name"]] >= 4: continue
    seen.add(r["seq"]); per[r["name"]] += 1; out.append(r)
    if len(out) >= MAXN: break
with open(f"{E}/round2/tierC/short.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
with open(f"{E}/round2/tierC/short_list.csv", "w") as fh: fh.write("\n".join(f"{r['name']},{r['vid']}" for r in out) + "\n")
with open(f"{E}/round2/tierC/short_boltz.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["backbone", "variant", "seq", "pdb"])
    for r in out: w.writerow([r["name"], r["vid"], r["seq"], r["relaxed"]])
print(len(rows), "pass the filters;", len(out), "shortlisted from", len(per), "parents;", dict(collections.Counter(r["source"] for r in out)))
for r in out[:15]: print(f"  {r['source'][:10]:10s} {r['name'][-26:]:27s}{r['vid']:6s} nHis {r['n_his']} S_k05 {r['S_k05']:>7s} Eapp65 {r['Eapp65_k1']:>7s} AF2 {r['h_i_ptm']}/{r['m_i_ptm']}")
