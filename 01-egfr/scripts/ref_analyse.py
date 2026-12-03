import csv,json,collections,statistics as st,math
from Bio.SeqUtils.ProtParam import ProteinAnalysis
csv.field_size_limit(10**9)
rows=list(csv.DictReader(open("ref/proteinbase_all.csv",encoding="utf-8-sig")))
D=[]
for r in rows:
    ev=json.loads(r["evaluations"]) if r["evaluations"] else []
    eg=[x for x in ev if x.get("target")=="egfr" and x.get("type")=="experimental"]
    if not eg: continue
    comp={x["metric"]:x.get("value") for x in ev if x.get("type")=="computational"}
    binding=[x["value"] for x in eg if x["metric"]=="binding"]; strength=[x["value"] for x in eg if x["metric"]=="binding_strength"]
    kd=[x["value"] for x in eg if x["metric"]=="kd"]
    if not binding: continue
    seq=r["sequence"]; pa=ProteinAnalysis("".join(c for c in seq if c in "ACDEFGHIKLMNPQRSTVWY"))
    D.append(dict(id=r["id"],name=r["name"],method=r["designMethod"] or "unspecified",seq=seq,L=len(seq),bind=any(b is True for b in binding),
        strength=max(strength,key=lambda s:["None","Weak","Medium","Strong"].index(s) if s in ["None","Weak","Medium","Strong"] else -1) if strength else None,
        kd=min(kd) if kd else None,plddt=comp.get("esmfold_plddt"),pI=pa.isoelectric_point(),charge=pa.charge_at_pH(7.4),gravy=pa.gravy(),
        helix=pa.secondary_structure_fraction()[0],ssf=pa.secondary_structure_fraction(),identity=comp.get("seqidentitypdb100"),cls=comp.get("design_class")))
print(len(D),"EGFR-tested designs; binders:",sum(d["bind"] for d in D),"(%.1f%%)"%(100*sum(d["bind"] for d in D)/len(D)))
print("binding_strength:",collections.Counter(d["strength"] for d in D))
print("design_class:",collections.Counter(d["cls"] for d in D).most_common(8))
print("\nhit rate by design method (n>=8):")
for m,c in collections.Counter(d["method"] for d in D).most_common():
    v=[d for d in D if d["method"]==m]
    if len(v)>=8: print(f"  {m[:34]:34s} n={len(v):3d} binders={sum(d['bind'] for d in v):3d} ({100*sum(d['bind'] for d in v)/len(v):4.1f}%)  median len {st.median(d['L'] for d in v):.0f}")
json.dump(D,open("ref/egfr_tested.json","w"))
def auc(pos,neg):
    s=0
    for p in pos:
        for n in neg: s+= 1 if p>n else 0.5 if p==n else 0
    return s/(len(pos)*len(neg))
B=[d for d in D if d["bind"]]; N=[d for d in D if not d["bind"]]
print("\nbinders vs non-binders (all methods):")
for k in ("L","pI","charge","gravy","helix","plddt","identity"):
    a=[d[k] for d in B if d[k] is not None]; b=[d[k] for d in N if d[k] is not None]
    if a and b: print(f"  {k:9s} binders median {st.median(a):7.2f} | non-binders median {st.median(b):7.2f} | AUC(binder>non) {auc(a,b):.2f}")
