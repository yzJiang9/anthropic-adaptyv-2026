"""Merge round-2 stage-1 AF2, full-D3 human/mouse co-fold, relaxed two-state pH scores and novelty hits; apply filters; rank."""
import csv, glob, collections, os, re, json, statistics as st
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
s1 = {}
for f in glob.glob(f"{E}/round2/designs/stage1_s*.csv"):
    for r in csv.DictReader(open(f)):
        if r["passed"] == "1": s1[(r["backbone"], r["variant"])] = r
ph = {}
for f in glob.glob(f"{E}/round2/designs/ph3_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"]); ph[(m.group(1), m.group(2))] = r
cf = collections.defaultdict(dict)
for r in csv.DictReader(open(f"{E}/round2/designs/cofold_all.csv")): cf[(r["backbone"], r["variant"])][r["species"]] = r
hits = collections.defaultdict(float)
for fn in (f"{E}/round2/sel/hits_uniref90.tsv", f"{E}/round2/sel/hits_pdb.tsv"):
    if os.path.exists(fn):
        for l in open(fn):
            p = l.split("\t"); q = p[0]
            if q.startswith("r2|"): key = tuple(q.split("|")[1:3]); hits[key] = max(hits[key], float(p[2]))   # max % identity to any natural/PDB protein
rows = []
for k, r in s1.items():
    if k not in ph or "human" not in cf.get(k, {}) or "mouse" not in cf.get(k, {}): continue
    p, h, m = ph[k], cf[k]["human"], cf[k]["mouse"]
    if p["ddG_pH"] == "": continue
    rows.append(dict(backbone=k[0], variant=k[1], patch=k[0].split("_")[1], seq=r["seq"], length=len(r["seq"]),
        af2_i_ptm=float(r["i_ptm"]), h_i_ptm=float(h["i_ptm"]), h_i_pae=float(h["i_pae"]), h_rmsd=float(h["pose_rmsd"]),
        m_i_ptm=float(m["i_ptm"]), m_i_pae=float(m["i_pae"]), m_rmsd=float(m["pose_rmsd"]),
        gate_his=int(p["n_gate_his"]), his_acid=int(p["his_acid_contacts"]), salt=int(p["salt_pH_indep"]),
        dG_n=float(p["dG_neutral"]), dG_p=float(p["dG_prot"]), ddG=float(p["ddG_pH"]), max_id=hits.get(k, -1)))
print(len(rows), "designs with all data")
def passes(r):
    return (r["h_i_ptm"] >= 0.6 and r["h_i_pae"] <= 0.35 and r["m_i_ptm"] >= 0.6 and r["m_i_pae"] <= 0.35 and r["h_rmsd"] <= 4 and r["m_rmsd"] <= 4
            and r["dG_p"] <= -25 and r["his_acid"] >= 1)
ok = [r for r in rows if passes(r)]
print("pass structural/mouse/binding/His-acid filters:", len(ok), "from", len({r['backbone'] for r in ok}), "backbones")
for r in ok:
    r["gate"] = -min(max(r["ddG"], -12), 4) + 1.5 * min(r["his_acid"], 3) - 1.5 * r["salt"]     # higher = more pH-selective (proxy)
    r["species"] = min(r["h_i_ptm"], r["m_i_ptm"])
ok.sort(key=lambda r: -(r["gate"] + 10 * r["species"]))
json.dump(ok, open(f"{E}/round2/designs/ranked.json", "w"))
print("top 15:")
for r in ok[:15]:
    print(f"  {r['backbone'][5:30]:26s} {r['variant']} len {r['length']} gateHis {r['gate_his']} His-acid {r['his_acid']} salt {r['salt']} ddG {r['ddG']:6.1f} dG_p {r['dG_p']:6.1f} dG_n {r['dG_n']:6.1f} i_pTM h {r['h_i_ptm']:.2f} m {r['m_i_ptm']:.2f} maxID {r['max_id']}")
