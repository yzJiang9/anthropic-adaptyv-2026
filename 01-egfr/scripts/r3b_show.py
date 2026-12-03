"""Print the designed interface of one parent with the parent residue and the new residues of the first N candidates (read from <OUT>/<backbone>/cands.csv).
usage: python r3b_show.py <parent index in parents_T.csv> [n=8]      env OUT=..., CANDS=cands_800.csv"""
import sys, os, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
OUT = os.environ.get("OUT", f"{E}/round2/tierB/design"); BIG = "FWYLIM"
P = list(csv.DictReader(open(os.environ.get("PARENTS", f"{E}/round2/tierB/design/parents_T.csv"))))[int(sys.argv[1])]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rows, LA = classify_interface(P["parent_pdb"]); cands = list(csv.DictReader(open(f"{OUT}/{P['backbone']}/{os.environ.get('CANDS', 'cands.csv')}")))
iface = [r for r in rows if r["touch"]]; pseq = "".join(r["aa"] for r in rows)
print(P["backbone"], P["variant"], P["pattern"], f"L={len(rows)}", f"{len(iface)} interface positions, kinds:", {k: sum(r['kind'] == k for r in iface) for k in ('acid', 'base', 'mixed', 'neutral')})
print("pos  kind    parent | " + " ".join(c["variant"].rjust(5) for c in cands[:n]))
for r in iface:
    new = [c["seq"][r["i"]] for c in cands[:n]]
    print(f"{r['num']:3d}  {r['kind']:7s}   {r['aa']}    | " + " ".join(x.rjust(5) for x in new))
print("hbias   :", [c["hbias"] + c["profile"] for c in cands[:n]]); print("n_his_ac:", [c["n_his_acid"] for c in cands[:n]])
def nbig(s, kinds): return sum(1 for r in iface if r["kind"] in kinds and s[r["i"]] in BIG)
def nh(s): return sum(1 for r in iface if r["kind"] == "acid" and s[r["i"]] == "H")
nonacid = ("base", "mixed", "neutral")
print(f"parent: His at acid-facing {nh(pseq)}, big hydrophobics (FWYLIM) at non-acid-facing interface {nbig(pseq, nonacid)}, at acid-facing {nbig(pseq, ('acid',))}")
import statistics as st
for k, f in (("His at acid-facing", nh), ("FWYLIM non-acid-facing", lambda s: nbig(s, nonacid)), ("FWYLIM acid-facing", lambda s: nbig(s, ("acid",)))):
    v = [f(c["seq"]) for c in cands]; print(f"candidates ({len(cands)}): {k}: mean {st.mean(v):.2f} min {min(v)} max {max(v)}")
by = {}
for c in cands: by.setdefault((c["hbias"], c["profile"]), []).append(nh(c["seq"]))
print("His at acid-facing by group:", {k: f"{st.mean(v):.1f} (n={len(v)})" for k, v in sorted(by.items())})
