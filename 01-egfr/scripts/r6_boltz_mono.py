"""Independent monomer check with Boltz-2 (a second predictor, no target, no template, no MSA): does the binder fold by itself, and into the shape it has in the complex?
prep : python r6_boltz_mono.py prep  <keys.txt: one stable_key per line>   -> round2/v3/mono/in_0/<sha8>.yaml, round2/v3/mono/map.tsv
run  : boltz predict round2/v3/mono/in_0 --out_dir round2/v3/mono/out_0 (see round2/v3/run_mono.sh)
parse: python r6_boltz_mono.py parse                                         -> round2/v3/mono/boltz_mono.csv  (key, sequence_sha256, pLDDT, pTM, RMSD of the monomer to the binder chain of the candidate's base relaxed complex)"""
import sys, os, csv, json, glob
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
M = f"{L.V3}/mono"; os.makedirs(f"{M}/in_0", exist_ok=True)
if sys.argv[1] == "prep":
    keys = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    cand = {r["key"]: r for r in L.rcsv(f"{L.V3}/candidates.tsv", "\t")}; first = {}
    for p in L.rcsv(f"{L.V3}/poses.tsv", "\t"): first.setdefault(p["key"], p["pdb"])
    with open(f"{M}/map.tsv", "w") as mp:
        for k in keys:
            c = cand[k]; n = c["seq_sha256"][:8]
            open(f"{M}/in_0/{n}.yaml", "w").write(f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {c['seq']}\n      msa: empty\n")
            mp.write(f"{k}\t{c['seq_sha256']}\t{n}\t{first[k]}\n")
    print(len(keys), "monomer inputs written")
else:
    import numpy as np
    from Bio import PDB
    out = []
    for line in open(f"{M}/map.tsv"):
        k, h, n, pdb = line.rstrip("\n").split("\t")
        cj = glob.glob(f"{M}/out_0/**/confidence_{n}_model_0.json", recursive=True); pp = glob.glob(f"{M}/out_0/**/{n}_model_0.pdb", recursive=True)
        if not cj or not pp: out.append(dict(key=k, sequence_sha256=h, status="missing")); continue
        c = json.load(open(cj[0])); P = PDB.PDBParser(QUIET=True)
        a = [r["CA"] for r in P.get_structure("m", pp[0])[0]["A"] if "CA" in r]; b = [r["CA"] for r in P.get_structure("c", pdb)[0]["B"] if r.id[0] == " " and "CA" in r]
        rms = ""
        if len(a) == len(b):
            sup = PDB.Superimposer(); sup.set_atoms(b, a); rms = round(float(sup.rms), 2)
        out.append(dict(key=k, sequence_sha256=h, status="ok", boltz_mono_plddt=round(c.get("complex_plddt", float("nan")), 3), boltz_mono_ptm=round(c.get("ptm", float("nan")), 3), boltz_mono_rmsd_to_complex=rms))
    cols = list(dict.fromkeys(c for r in out for c in r))
    with open(f"{M}/boltz_mono.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, restval=""); w.writeheader(); w.writerows(out)
    print(len(out), "rows ->", f"{M}/boltz_mono.csv")
