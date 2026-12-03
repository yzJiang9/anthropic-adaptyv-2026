"""Merge round-2 results on FULL Domain III (v1-full backbones 'F*' and BindCraft2 backbones 'B*'): AF2 human + mouse, relaxed two-state pH score, glycan core check, novelty. Filter, rank, pick."""
import csv, glob, collections, os, re, json, statistics as st
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
s1 = {}
for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*.csv"):
    if f.endswith("_mouse.csv"): continue
    for r in csv.DictReader(open(f)):
        if r["passed"] == "1": s1[(r["backbone"], r["variant"])] = r
mouse = {}
for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*_mouse.csv"):
    for p in csv.reader(open(f)):
        if len(p) >= 6: mouse[(p[0], p[1])] = dict(m_plddt=float(p[2]), m_i_ptm=float(p[3]), m_i_pae=float(p[4]), m_rmsd=float(p[5]))
ph = {}
for f in glob.glob(f"{E}/round2/designs/phG_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m: ph[(m.group(1), m.group(2))] = r
bb = {}
for f in (f"{E}/round2/sel/backbones_full_sel.csv", f"{E}/round2/sel/backbones_bc2_sel.csv"):
    for r in csv.DictReader(open(f)): bb[r["backbone"]] = r
hits = collections.defaultdict(float)
for fn in (f"{E}/round2/sel/hits_final_uniref90.tsv", f"{E}/round2/sel/hits_final_pdb.tsv"):
    if os.path.exists(fn):
        for l in open(fn):
            q = l.split("\t"); hits[q[0]] = max(hits[q[0]], float(q[2]))
rows = []
for k, r in s1.items():
    if k not in ph or k not in mouse or ph[k]["ddG_pH"] == "": continue
    p, m, b = ph[k], mouse[k], bb.get(k[0], {})
    rows.append(dict(backbone=k[0], variant=k[1], origin="BC2" if k[0].startswith("BC2") else "v1", patch=b.get("patch", "?"), seq=r["seq"], length=len(r["seq"]),
        h_plddt=float(r["plddt"]), h_i_ptm=float(r["i_ptm"]), h_i_pae=float(r["i_pae"]), h_rmsd=float(r["pose_rmsd"]),
        m_i_ptm=m["m_i_ptm"], m_i_pae=m["m_i_pae"], m_rmsd=m["m_rmsd"], gate_his=int(p["n_gate_his"]), his_acid=int(p["his_acid_contacts"]),
        salt=int(p["salt_pH_indep"]), dG_n=float(p["dG_neutral"]), dG_p=float(p["dG_prot"]), ddG=float(p["ddG_pH"]), ddG_mean=float(p["ddG_mean"]), glycan_core=int(b.get("glycan_core", 0) or 0),
        max_id=hits.get(f"{k[0]}|{k[1]}", -1)))
print(len(rows), "variants with AF2 human+mouse and pH score")
def ok(r): return (r["h_i_ptm"] >= 0.65 and r["h_i_pae"] <= 0.30 and r["m_i_ptm"] >= 0.60 and r["m_i_pae"] <= 0.35 and r["h_rmsd"] <= 3.0 and r["m_rmsd"] <= 3.0
                   and r["dG_p"] <= -30 and r["his_acid"] >= 1 and r["ddG"] <= -2 and r["ddG_mean"] <= -1.5 and r["glycan_core"] == 0)
cand = [r for r in rows if ok(r)]
print("pass all filters:", len(cand), "from", len({r['backbone'] for r in cand}), "backbones;", dict(collections.Counter(r["origin"] for r in cand)))
for r in cand: r["score"] = -min(max(0.5 * (r["ddG"] + r["ddG_mean"]), -12), 4) + 1.5 * min(r["his_acid"], 3) - 1.5 * r["salt"] + 10 * (min(r["h_i_ptm"], r["m_i_ptm"]) - 0.6) + 0.05 * (-r["dG_p"])
cand.sort(key=lambda r: -r["score"])
json.dump(cand, open(f"{E}/round2/designs/ranked_full.json", "w"))
print("top 20:")
for r in cand[:20]:
    print(f"  {r['backbone'][5:30]:26s}{r['variant']} {r['origin']} len {r['length']:3d} His {r['gate_his']} His-acid {r['his_acid']} salt {r['salt']} ddG {r['ddG']:6.1f} dG_p {r['dG_p']:6.1f} i_pTM h {r['h_i_ptm']:.2f} m {r['m_i_ptm']:.2f}")
