"""Tier B generative route, step 0: choose parent complexes for the weak-baseline / strong-His-cluster MPNN redesign.
Parents = audit_table.csv status PASS designs whose relaxed complex (round2/relaxed_v2/<backbone>__<variant>_m1_relaxed.pdb, chain A target, chain B binder)
has >= MIN_ACID binder positions that touch the target AND face a target Asp/Glu (classify_interface kind=='acid'). One per backbone; within a backbone prefer
His-KO pattern 'gated' (round2/audit/hisko.csv), then more acid-facing positions, then the larger predicted pH effect (ddG_min). At most MAXP (20) parents.
Output round2/tierB/design/parents_T.csv, ordered so that array task k (= parents 2k, 2k+1) pairs a long binder with a short one.
usage: python r3b_parents.py [min_acid=3] [max_parents=20]"""
import sys, os, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
MIN_ACID = int(sys.argv[1]) if len(sys.argv) > 1 else 3; MAXP = int(sys.argv[2]) if len(sys.argv) > 2 else 20
aud = list(csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")))
pat = {(r["backbone"], r["variant"]): r["pattern"] for r in csv.DictReader(open(f"{E}/round2/audit/hisko.csv"))}
best = {}
for r in aud:
    if r["status"] != "PASS": continue
    f = f"{E}/round2/relaxed_v2/{r['backbone']}__{r['variant']}_m1_relaxed.pdb"
    if not os.path.exists(f): print("missing", f); continue
    rows, LA = classify_interface(f); touch = [x for x in rows if x["touch"]]
    nac = sum(x["kind"] == "acid" for x in touch); nh = sum(x["kind"] == "acid" and x["aa"] == "H" for x in touch)
    if nac < MIN_ACID: continue
    p = pat.get((r["backbone"], r["variant"]), "?")
    key = (p == "gated", nac, -float(r["ddG_min"] or 0))          # higher is better
    d = dict(backbone=r["backbone"], variant=r["variant"], pattern=p, length=len(rows), n_iface=len(touch), n_acid=nac, n_his_acid=nh, dG_neutral=r["dG_neutral"],
             ddG_min=r["ddG_min"], family=r["family"], parent_pdb=f, seq="".join(x["aa"] for x in rows), _k=key)
    if r["backbone"] not in best or key > best[r["backbone"]]["_k"]: best[r["backbone"]] = d
ps = sorted(best.values(), key=lambda d: d["_k"], reverse=True)[:MAXP]
ps.sort(key=lambda d: d["length"])                                  # pair i-th shortest with i-th longest
order = []; lo, hi = 0, len(ps) - 1
while lo <= hi:
    order.append(ps[hi]);
    if lo != hi: order.append(ps[lo])
    lo += 1; hi -= 1
cols = ["backbone", "variant", "pattern", "length", "n_iface", "n_acid", "n_his_acid", "dG_neutral", "ddG_min", "family", "parent_pdb", "seq"]
os.makedirs(f"{E}/round2/tierB/design", exist_ok=True)
with open(f"{E}/round2/tierB/design/parents_T.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(order)
print(len(order), "parents ->", f"{E}/round2/tierB/design/parents_T.csv")
for d in order: print(f"{d['backbone'][:60]:60s} {d['variant']} {d['pattern']:6s} L={d['length']:3d} iface={d['n_iface']:2d} acid={d['n_acid']} Hacid={d['n_his_acid']} {d['family']}")
