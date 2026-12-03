import numpy as np
exec(open("scripts/03_hotspots.py").read().split("ok={n:v")[0])   # reuse rows/egf_res/cet/gcoords setup
tot=len(rows)
f_sasa=sum(v["sasa"]<40 for v in rows.values()); f_cons=sum(not v["cons"] for v in rows.values())
print(f"total {tot}; buried(<40): {f_sasa}; non-conserved: {f_cons}")
for cut in (4,5,6,8):
    n=sum(1 for v in rows.values() if v["sasa"]>=40 and v["cons"] and v["dglyc"]>cut)
    print(f"  glycan-distance cutoff {cut} A -> usable residues {n}")
print("SASA distribution D3 (>=20,>=40,>=60):",[sum(v['sasa']>=t for v in rows.values()) for t in (20,40,60)])
print("\nEGF-contact residues on Domain III (1IVO):")
for n in sorted(k for k in egf_res if D3[0]<=k<=D3[1]):
    v=rows[n]; print(f"  {v['aa']}{n}: SASA {v['sasa']:.0f}, conserved {v['cons']}, dist-glycan {v['dglyc']:.1f}")
print("\nall EGF-contact residues on chain A (any domain):",len(egf_res),sorted(egf_res)[:40])
