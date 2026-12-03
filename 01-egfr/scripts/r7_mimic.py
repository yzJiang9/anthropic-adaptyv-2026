"""Charge-mimic co-folding (untested idea, a second predictor's view of the pH hypothesis): the interface His of each candidate are replaced
 K : all gate His -> Lys   (cationic mimic of the protonated state, pH 6.5)
 A : all gate His -> Ala   (neutral / no side chain)
and Boltz-2 co-folds each variant with human Domain III (same settings as the wild-type D3 runs: template 6ARU D3, no MSA, seed 1).
A gating-consistent design is expected to keep or raise ipTM with K and to lose it with A. Boltz does not know protonation, so this only tests whether the predicted complex needs a positive charge there.
prep : python r7_mimic.py prep -> round2/v4/mimic/in_0/*.yaml, map.tsv      parse: python r7_mimic.py parse -> round2/v4/mimic_results.csv"""
import sys, os, csv, json, glob, re, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
from Bio import PDB
M = f"{L.E}/round2/v4/mimic"
if sys.argv[1] == "prep":
    os.makedirs(f"{M}/in_0", exist_ok=True)
    rows = L.build(); first = {}
    for p in L.rcsv(f"{L.V3}/poses.tsv", "\t"): first.setdefault(p["key"], p["pdb"])
    el = [r for r in rows if not L.hard_filters(r) or r["key"] in ("egfrL_FLP2_m3_l96_s795527__v28__v674", "BC2_P3s4_hm_multitarget_l96_62a9891cb604e54c_seq0__v22")]
    tpl = open(glob.glob(f"{L.E}/round2/tierG/in_0/*__h.yaml")[0]).read(); tgt = re.search(r"id: A\s+sequence: ([A-Z]+)", tpl).group(1)
    P = PDB.PDBParser(QUIET=True); n = 0
    with open(f"{M}/map.tsv", "w") as mp:
        for r in el:
            m = P.get_structure("x", first[r["key"]])[0]; tall = np.array([a.coord for x in m["A"] if x.id[0] == " " for a in x]); seq = r["seq"]; gate = []
            for i, x in enumerate([x for x in m["B"] if x.id[0] == " "]):
                if x.get_resname() in ("HIS", "HID", "HIE", "HIP") and min(np.linalg.norm(tall - a.coord, axis=1).min() for a in x) <= 5.0: gate.append(i)
            if not gate or any(seq[i] != "H" for i in gate): print("skip", r["key"][-40:], gate); continue
            for tag, aa in (("K", "K"), ("A", "A")):
                s = list(seq)
                for i in gate: s[i] = aa
                name = f"{r['seq_sha256'][:8]}_{tag}"; y = tpl.replace(re.search(r"id: B\s+sequence: ([A-Z]+)", tpl).group(1), "".join(s))
                open(f"{M}/in_0/{name}.yaml", "w").write(y); mp.write(f"{r['key']}\t{r['seq_sha256']}\t{tag}\t{name}\t{','.join(str(i+1) for i in gate)}\n"); n += 1
    print(len(el), "candidates ->", n, "yaml")
else:
    reg = {r["key"]: r for r in L.rcsv(f"{L.V3}/registry.csv")}; res = {}
    for line in open(f"{M}/map.tsv"):
        k, h, tag, name, gate = line.rstrip("\n").split("\t")
        cj = glob.glob(f"{M}/out_0/**/confidence_{name}_model_0.json", recursive=True)
        if cj: res.setdefault(k, dict(key=k, gate_his=gate))[f"iptm_{tag}"] = round(json.load(open(cj[0])).get("iptm", float("nan")), 3)
    rows = []
    for k, r in res.items():
        r["iptm_WT"] = reg[k]["bz_h"]; rows.append(r)
    with open(f"{L.E}/round2/v4/mimic_results.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=["key", "gate_his", "iptm_WT", "iptm_K", "iptm_A"], restval=""); w.writeheader(); w.writerows(rows)
    print(len(rows), "candidates parsed")
