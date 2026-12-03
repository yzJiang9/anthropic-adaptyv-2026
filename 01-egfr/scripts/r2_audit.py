"""Strict candidate audit table: one row per design, every key column must be present or the design does not pass. Computed directly from the relaxed human complex
(no inherited defaults). usage: python r2_audit.py [out.csv]"""
import sys, os, re, csv, glob, json, collections, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
from r2lib import E, load_complex, ACID_O
import r2_geom as g, r2_ecd as e
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio import Align
HOT = {"P2": {411, 412, 417}, "P3": {352, 364}, "P4": {449, 450, 466}, "P5": {344, 364, 367}, "P6": {364, 367, 369}, "P7": {367, 369, 397}, "P8": {364, 367}, "A": {323, 355, 358}, "B": {355, 357, 358}}
def hot_of(backbone):
    m = re.search(r"(?:egfrF_F|egfrL_F|BC2_)(P\d|LA|LB|LP2|A|B)", backbone)
    if "egfrL_FLA" in backbone: return "A"
    if "egfrL_FLB" in backbone: return "B"
    if "egfrL_FLP2" in backbone: return "P2"
    m = re.search(r"egfrF_FB?(P\d)_", backbone) or re.search(r"BC2_(P\d)\w*?_hm", backbone)
    if m: return m.group(1)
    m = re.search(r"BG_(?:bgen_)?(?:prod)?(A|B|P2)_", backbone)
    if m: return m.group(1)
    m = re.search(r"BC2_L([AB])\w*?_hm", backbone)
    return m.group(1) if m else None
s1, mouse, ph, val = {}, {}, {}, {}
for f in glob.glob(f"{E}/round2/designs/stage1_[FB]*.csv"):
    if f.endswith("_mouse.csv"):
        for p in csv.reader(open(f)):
            if len(p) >= 6: mouse[(p[0], p[1])] = dict(m_plddt=float(p[2]), m_i_ptm=float(p[3]), m_i_pae=float(p[4]), m_rmsd=float(p[5]))
    else:
        for r in csv.DictReader(open(f)):
            if r["passed"] == "1": s1[(r["backbone"], r["variant"])] = r
for f in glob.glob(f"{E}/round2/designs/phG_*.csv"):
    for r in csv.DictReader(open(f)):
        m = re.search(r"/([^/]+?)__(v\d+)_m1_relaxed\.pdb", r["pdb"])
        if m: ph[(m.group(1), m.group(2))] = r
vf = f"{E}/round2/designs/validate_AF2.csv"
if os.path.exists(vf):
    for r in csv.DictReader(open(vf)): val[(r["backbone"], r["variant"])] = r
hits = collections.defaultdict(float)
for fn in (f"{E}/round2/sel/hits_final_uniref90.tsv", f"{E}/round2/sel/hits_final_pdb.tsv", f"{E}/round2/sel/hits_final_tested.tsv"):
    if os.path.exists(fn):
        for l in open(fn): q = l.split("\t"); hits[q[0]] = max(hits[q[0]], float(q[2]))
nov_run = os.path.exists(f"{E}/round2/sel/hits_final_uniref90.tsv")
def build(item):
    k, r = item
    if k not in ph or k not in mouse or ph[k]["ddG_pH"] == "": return None
    rel = f"{E}/round2/relaxed_v2/{k[0]}__{k[1]}_m1_relaxed.pdb"
    if not os.path.exists(rel): return None
    p, m = ph[k], mouse[k]; seq = r["seq"]
    try:
        a = g.analyse(rel, None); b = e.analyse_ecd(rel)
    except Exception as ex: return None
    T, B = load_complex(rel); tres = [x for x in T if x.id[0] == ' ']; d3 = e.d3nums
    tnum = {id(x): d3[i] for i, x in enumerate(tres)} if len(tres) == len(d3) else {}
    pairs = []
    for x in B:
        if x.get_resname() != "HIS": continue
        ring = [at for at in x if at.get_id() in ("ND1", "NE2")]; best = None
        for tr in tres:
            if tr.get_resname() in ACID_O:
                dd = min(np.linalg.norm(u.coord - w.coord) for u in ring for w in tr if w.get_id() in ACID_O[tr.get_resname()])
                if dd < 4.0 and (best is None or dd < best[0]): best = (dd, tnum.get(id(tr)))
        if best: pairs.append(best[1])
    pa = ProteinAnalysis(seq); hs = HOT.get(hot_of(k[0]), set())
    v = val.get(k, {})
    row = dict(backbone=k[0], variant=k[1], origin="BC2" if k[0].startswith("BC2") else "v1", length=len(seq), seq=seq,
        hotspot_set=hot_of(k[0]) or "", hotspot_frac=round(len(hs & set(b["contacted"])) / len(hs), 2) if hs else "", egf_site_touched=b["epi_egf"], cet_epitope_touched=b["epi_cet"],
        glycan_core=a["glycan_core_clash"], glycan_outer=a["glycan_outer_clash"], dom_clash_6ARU=b["dom_clash"], mouse_diff_contacts=a["mouse_diff_contacts"],
        s1_h_i_ptm=float(r["i_ptm"]), s1_h_i_pae=float(r["i_pae"]), s1_m_i_ptm=m["m_i_ptm"], s1_m_i_pae=m["m_i_pae"],
        v_h_i_ptm_mean=v.get("h_i_ptm_mean", ""), v_h_i_ptm_min=v.get("h_i_ptm_min", ""), v_m_i_ptm_mean=v.get("m_i_ptm_mean", ""), v_m_i_ptm_min=v.get("m_i_ptm_min", ""),
        v_pose_rmsd_max=max(float(v["h_rmsd_max"]), float(v["m_rmsd_max"])) if v else "", mono_plddt=v.get("mono_plddt", ""), mono_rmsd=v.get("mono_rmsd", ""),
        gate_his=int(p["n_gate_his"]), his_acid_contacts=int(p["his_acid_contacts"]), his_partner_acids=",".join(str(x) for x in sorted(set(pairs))),
        salt_pH_indep=int(p["salt_pH_indep"]), dG_neutral=float(p["dG_neutral"]), dG_prot=float(p["dG_prot"]), ddG_min=float(p["ddG_pH"]), ddG_mean=float(p["ddG_mean"]),
        dG_n_spread=float(p["dG_n_spread"]), pI=round(pa.isoelectric_point(), 2), charge74=round(pa.charge_at_pH(7.4), 1), gravy=round(pa.gravy(), 2), cys=seq.count("C"),
        max_id_natural=round(hits.get(f"{k[0]}|{k[1]}", 0.0), 1) if nov_run else "")
    return row
from multiprocessing import Pool
with Pool(int(os.environ.get('NPROC', '4'))) as pool: rows = [x for x in pool.map(build, list(s1.items())) if x]
# sequence families: greedy clustering at >=70% identity (position-wise for equal length, else global alignment score identity)
al = Align.PairwiseAligner(); al.mode = "global"; al.substitution_matrix = Align.substitution_matrices.load("BLOSUM62"); al.open_gap_score = -10; al.extend_gap_score = -1
def ident(a, b):
    if len(a) == len(b): return sum(x == y for x, y in zip(a, b)) / len(a)
    aln = al.align(a, b)[0]; n = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-"); return n / min(len(a), len(b))
reps = []
for r in sorted(rows, key=lambda r: -r["s1_h_i_ptm"]):
    for i, rep in enumerate(reps):
        if r["backbone"] == rep["backbone"] or ident(r["seq"], rep["seq"]) >= 0.70: r["family"] = rep["family"]; break
    else: r["family"] = f"fam{len(reps):03d}"; reps.append(r)
REQ = ["hotspot_set", "egf_site_touched", "glycan_core", "dom_clash_6ARU", "s1_h_i_ptm", "s1_m_i_ptm", "gate_his", "dG_neutral", "dG_prot", "ddG_min", "ddG_mean", "max_id_natural", "cys"]
for r in rows:
    miss = [c for c in REQ if r[c] == ""]; fail = []
    if r["egf_site_touched"] != "" and r["egf_site_touched"] < 12: fail.append("off_functional_epitope")
    if r["glycan_core"] != "" and r["glycan_core"] > 0: fail.append("glycan_core_clash")
    if r["dom_clash_6ARU"] != "" and r["dom_clash_6ARU"] > 0: fail.append("domain_clash")
    if r["s1_h_i_ptm"] < 0.65 or r["s1_h_i_pae"] > 0.32 or r["s1_m_i_ptm"] < 0.60: fail.append("af2_stage1")
    if r["cys"] not in ("", 0): fail.append("cysteine")
    if r["max_id_natural"] != "" and r["max_id_natural"] >= 70: fail.append("not_novel")
    vmiss = r["v_h_i_ptm_mean"] == ""
    if not vmiss:
        if float(r["v_h_i_ptm_mean"]) < 0.65 or float(r["v_m_i_ptm_mean"]) < 0.60 or float(r["v_h_i_ptm_min"]) < 0.45: fail.append("af2_multimodel")
        if r["mono_plddt"] != "" and float(r["mono_plddt"]) < 0.70: fail.append("monomer_unstable")
        if r["mono_rmsd"] not in ("", None) and float(r["mono_rmsd"]) > 3.0: fail.append("monomer_differs_from_complex")
    r["missing"] = ",".join(miss) + ("," if miss and vmiss else "") + ("validation" if vmiss else "")
    r["fail"] = ",".join(fail)
    r["gated"] = int(r["ddG_min"] != "" and r["ddG_min"] <= -2 and r["ddG_mean"] <= -1.5 and r["his_acid_contacts"] >= 1)
    r["status"] = "NO_DATA" if miss else "FAIL" if fail else "NEEDS_VALIDATION" if vmiss else "PASS"
out = sys.argv[1] if len(sys.argv) > 1 else f"{E}/round2/audit/audit_table.csv"
if rows:
    cols = list(rows[0]); w = csv.DictWriter(open(out, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print(len(rows), "designs in audit table ->", out); print("status:", dict(collections.Counter(r["status"] for r in rows)))
print("fail reasons:", dict(collections.Counter(x for r in rows for x in r["fail"].split(",") if x)))
print("gated (ddG min<=-2, mean<=-1.5, His-acid contact):", sum(r["gated"] for r in rows), "| families:", len({r["family"] for r in rows}), "| backbones:", len({r["backbone"] for r in rows}))
