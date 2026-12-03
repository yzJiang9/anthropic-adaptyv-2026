"""Stage 1 of the unified candidate registry (v3).
One row per candidate with an IMMUTABLE identity (stable_key = <backbone>__<variant>, plus the SHA-256 of the sequence), its parent (for variants), its own relaxed structures, and the
provenance of each variant. `egfr_phgate_XX` names are display names of one particular draft only and are never used as keys (v2 mixed them up for the hypothesis variant).
Sources:  A = main pipeline, audit status PASS (relaxed_v2 + 4 seeds);  B = weak-baseline branch (Proton-PottsMPNN / MPNN weak baseline / shave) with >= 3 own relaxations;
          H = hypothesis variants (alanine substitutions far from the gate His) with >= 3 own relaxations.
Writes round2/v3/candidates.tsv (one row per candidate) and round2/v3/poses.tsv (one row per relaxed structure, with the per-pose pH metrics that already exist).
usage: python r6_enumerate.py"""
import csv, glob, os, re, sys, json, hashlib, collections
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; OUT = f"{E}/round2/v3"; os.makedirs(OUT, exist_ok=True)
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
def method(bb): return "BindCraft2" if bb.startswith("BC2_") else "BoltzGen" if bb.startswith("BG_") else "BindCraft v1"
audit_all = list(csv.DictReader(open(f"{E}/round2/audit/audit_table.csv"))); audit = {(r["backbone"], r["variant"]): r for r in audit_all}
split_key = lambda base: (m.group(1), m.group(2)) if (m := re.match(r"(.+)__(v\d+)$", base)) else (base, "")   # '<backbone>__<variant>' -> (backbone, variant)
def family_of(base):
    """family of the nearest ancestor that is in the audit table (second-generation variants q000.. inherit the family of their grandparent)"""
    while base:
        bb, v = split_key(base)
        if (bb, v) in audit: return audit[(bb, v)]["family"]
        if "__" not in base: return ""
        base = base.rsplit("__", 1)[0]
    return ""

# ---- per-pose pH metric tables that exist already (pool A: tierB S5 files; B/H: eval CSVs of their own relaxations)
Spose = {}
for fn in sorted(glob.glob(f"{E}/round2/tierB/S5*.csv")):
    for r in csv.DictReader(open(fn)): Spose.setdefault(r["pdb"], r)          # first occurrence; baseline_*.csv repeats the same scored pose
cands, poses = [], []
# ---------------- pool A
for r in audit_all:
    if r["status"] != "PASS": continue
    bb, v = r["backbone"], r["variant"]; key = f"{bb}__{v}"
    ps = [("v2", f"{E}/round2/relaxed_v2/{key}_m1_relaxed.pdb")] + [(s, f"{E}/round2/relaxed_seed/{s}/{key}_m1_relaxed.pdb") for s in ("s21", "s22", "s23", "s24")]
    cands.append(dict(key=key, src="A", backbone=bb, variant=v, parent_key="", parent_pdb="", seq=r["seq"], family=r["family"], method=method(bb), generator="main pipeline (His-biased MPNN redesign of the generated backbone)", n_poses=len(ps)))
    for tag, p in ps: poses.append(dict(key=key, tag=tag, pdb=p, **{c: (Spose.get(p) or {}).get(c, "") for c in ("S_k05", "S_k1", "E0", "E_all", "pH_gap", "Eapp65_k1", "Eapp74_k1", "gate_his", "n_gate_his")}))
# ---------------- pool B and H: own relaxations from the eval tables
def pose_tag(path):
    m = re.search(r"_(s2[1-4])_relaxed\.pdb$", path); return m.group(1) if m else "base"
def eval_rows(*dirs):
    d = collections.defaultdict(dict)
    for sub in dirs:
        for fn in sorted(glob.glob(f"{E}/round2/{sub}/af2/eval_*.csv") + glob.glob(f"{E}/round2/{sub}/af2/evalseed_*.csv")):
            for r in csv.DictReader(open(fn)): d[(r["name"], r["vid"])].setdefault(r["relaxed"], r)
    return d
varB = {(r["name"], r["vid"]): r for r in csv.DictReader(open(f"{E}/round2/tierC/variants_all.tsv"), delimiter="\t")}
for (nm, vid), prs in sorted(eval_rows("tierC").items()):
    if len(prs) < 3: continue
    rs = list(prs.values()); seq = rs[0]["seq"]; v = varB.get((nm, vid), {}); bb, pv = split_key(nm)
    par_pdb = v.get("parent_pdb", "")
    key = f"{nm}__{vid}"; parent_key = nm
    gen = {"ProtonPottsMPNN": "Proton-PottsMPNN redesign for pH 6.5 (protonated His pinned)"}.get(v.get("source", ""), v.get("source", "") or "weak-baseline redesign")
    fam = family_of(nm)
    cands.append(dict(key=key, src="B", backbone=nm, variant=vid, parent_key=parent_key, parent_pdb=par_pdb, seq=seq, family=fam, method=method(bb) + " backbone + " + gen, generator=v.get("meta", ""), n_poses=len(rs)))
    for r in rs:
        poses.append(dict(key=key, tag=pose_tag(r["relaxed"]), pdb=r["relaxed"], S_k05=r["S_k05"], S_k1=r["S_k1"], E0=r["E0"], Eapp65_k1=r["Eapp65_k1"], Eapp74_k1=r["Eapp74_k1"], gate_his=r["gate_his"], n_gate_his=r["n_gate_his"],
                          neutral_contrib=r["neutral_contrib"], prot_contrib=r["prot_contrib"], pH_gap=r["pH_gap"]))
# hypothesis variants: the parent is identified from the parent STRUCTURE path (never from the draft display name)
varH = {(r["name"], r["vid"]): r for fn in glob.glob(f"{E}/round2/tierF/mech/*_variants.tsv") for r in csv.DictReader(open(fn), delimiter="\t")}
for (nm, vid), prs in sorted(eval_rows("tierF").items()):
    if len(prs) < 3: continue
    rs = list(prs.values()); seq = rs[0]["seq"]; v = varH.get((nm, vid))
    if not v: continue
    m = re.search(r"/([^/]+?)_m1_relaxed\.pdb$", v["parent_pdb"]); pk = m.group(1) if m else ""; bb, pv = split_key(pk)
    key = f"{pk}__{vid}"; fam = family_of(pk)
    cands.append(dict(key=key, src="H", backbone=pk, variant=vid, parent_key=pk, parent_pdb=v["parent_pdb"], seq=seq, family=fam, method=method(bb) + " backbone + hypothesis-driven alanine substitutions", generator=f"muts {v['muts']} (draft display name {nm})", n_poses=len(rs)))
    for r in rs:
        poses.append(dict(key=key, tag=pose_tag(r["relaxed"]), pdb=r["relaxed"], S_k05=r["S_k05"], S_k1=r["S_k1"], E0=r["E0"], Eapp65_k1=r["Eapp65_k1"], Eapp74_k1=r["Eapp74_k1"], gate_his=r["gate_his"], n_gate_his=r["n_gate_his"],
                          neutral_contrib=r["neutral_contrib"], prot_contrib=r["prot_contrib"], pH_gap=r["pH_gap"]))
# ---------------- identity checks: duplicates by sequence, pose files exist, chain B sequence equals the candidate sequence
from Bio import PDB
three = PDB.Polypeptide.three_to_index if hasattr(PDB.Polypeptide, "three_to_index") else None
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HID": "H", "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
def chainB_seq(p):
    s = PDB.PDBParser(QUIET=True).get_structure("x", p)[0]
    return "".join(ONE.get(r.get_resname(), "X") for r in s["B"] if r.id[0] == " ")
seen, keep = {}, []
for c in cands:
    c["seq_sha256"] = sha(c["seq"])
    if c["seq_sha256"] in seen: c["duplicate_of"] = seen[c["seq_sha256"]]; continue      # A is enumerated first, so A wins over B/H
    seen[c["seq_sha256"]] = c["key"]; keep.append(c)
kept = {c["key"]: c for c in keep}; poses = [p for p in poses if p["key"] in kept]
bad = collections.Counter()
for p in poses:
    p["exists"] = os.path.exists(p["pdb"])
    if not p["exists"]: p["seq_match"] = ""; bad["missing_pose"] += 1; continue
    p["seq_match"] = int(chainB_seq(p["pdb"]) == kept[p["key"]]["seq"])
    if not p["seq_match"]: bad["pose_sequence_mismatch"] += 1
print("candidates:", collections.Counter(c["src"] for c in keep), "| sequence duplicates dropped:", len(cands) - len(keep), "| problems:", dict(bad))
for name, rows in (("candidates", keep), ("poses", poses)):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/{name}.tsv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval=""); w.writeheader(); w.writerows(rows)
print("wrote", f"{OUT}/candidates.tsv", f"{OUT}/poses.tsv")
