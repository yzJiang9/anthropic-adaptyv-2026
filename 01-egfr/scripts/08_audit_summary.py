"""Summarise pH-gating readiness across all accepted BindCraft complexes (uses audit() from script 07)."""
import glob, os, re, csv, collections
src=open("scripts/07_interface_audit.py").read().split("for f in sorted(glob.glob")[0]
exec(src)
best={}   # one complex per design name: the model file with the highest rank in final_design_stats
for f in sorted(glob.glob("bindcraft/results/P*_r*/Accepted/*.pdb")):
    m=re.match(r"(.*)_model(\d)\.pdb",os.path.basename(f)); best.setdefault((f.split("/")[2],m.group(1)),f)
out=[]
for (job,name),f in best.items():
    try: a=audit(f)
    except Exception as e: continue
    out.append(dict(job=job,name=name,backbone=name.split("_mpnn")[0],nif=a["n_iface"],sb=a["salt_bridges"],
                    ifHis=a["iface_seq"].count("H"),site=len(a["his_sites"]),chg=a["iface_charged"]))
print("complexes audited:",len(out))
def dist(k): c=collections.Counter(o[k] for o in out); return dict(sorted(c.items()))
print("pH-independent salt bridges per design:",dist("sb"))
print("interface His per design:",dist("ifHis"))
print("His-installable sites near target Asp/Glu per design:",dist("site"))
by=collections.defaultdict(list)
for o in out: by[o["job"].split("_")[0]].append(o)
for p,v in sorted(by.items()):
    print(f"{p}: n={len(v)} mean salt-bridges {sum(o['sb'] for o in v)/len(v):.1f}  mean His-sites {sum(o['site'] for o in v)/len(v):.1f}  designs with >=1 interface His {sum(o['ifHis']>0 for o in v)}")
