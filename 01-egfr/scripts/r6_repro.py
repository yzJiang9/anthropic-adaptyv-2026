"""Reproducibility of the pH proxies: discovery structures (the first 5 relaxations, which took part in choosing candidates) versus the confirmation structures (seeds 31-38, created afterwards)
for every candidate that passes the hard filters and has >= 6 confirmation structures.  Reports Spearman correlations of the per-candidate medians and the regression to the mean.
usage: python r6_repro.py  -> round2/v3/REPRO.txt"""
import sys, math, statistics as st
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L
from scipy.stats import spearmanr
rows = L.build()
el = [r for r in rows if not L.hard_filters(r) and r["nF"] >= 6]
out = [f"candidates passing the hard filters with >= 6 confirmation structures: {len(el)} of {sum(1 for r in rows if not L.hard_filters(r))}"]
for lab, d, f in (("S (k=0.5)", "SD_med", "SF_med"), ("PROPKA ratio", "pkD_med", "pkF_med"), ("Eapp74 (REU)", "E74D_med", "E74F_med")):
    xs = [(r[d], r[f]) for r in el if r[d] is not None and r[f] is not None]
    rho, p = spearmanr([a for a, _ in xs], [b for _, b in xs])
    out.append(f"{lab:14s} n={len(xs)}  Spearman rho discovery vs confirmation = {rho:.2f} (p={p:.3g}) | median discovery {st.median(a for a, _ in xs):.2f} -> confirmation {st.median(b for _, b in xs):.2f}")
# regression to the mean among the top of the discovery ranking
for lab, d, f, top in (("S", "SD_med", "SF_med", 10), ("PROPKA", "pkD_med", "pkF_med", 10)):
    xs = sorted([r for r in el if r[d] is not None and r[f] is not None], key=lambda r: -r[d])[:top]
    out.append(f"top {top} by discovery {lab}: median discovery {st.median(r[d] for r in xs):.2f} -> confirmation {st.median(r[f] for r in xs):.2f}")
# label persistence
import collections
def lab(S, pk, ko, s_cut=5):
    if S is None or pk is None: return None
    return "supported" if (S >= s_cut and pk >= 1.0 and ko != "always") else "not supported"
c = collections.Counter((lab(r["SD_med"], r["pkD_med"], r["ko"]), lab(r["SF_med"], r["pkF_med"], r["koF"])) for r in el)
out.append("label (S median >= 5 and PROPKA median >= 1 and KO not 'always'): discovery -> confirmation counts " + str(dict(c)))
open(f"{L.V3}/REPRO.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
