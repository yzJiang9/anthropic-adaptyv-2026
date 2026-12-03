import os, sys, csv, warnings; warnings.filterwarnings("ignore")
os.environ.pop("DEBUG", None); os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HBPLUS_PATH"] = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/hbplus_shim/hbplus"
import numpy as np
from mpnn.potts_inference import prepare_potts_input
P = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/ProtonPottsMPNN"
out = prepare_potts_input(f"{P}/inference/examples/pdl1_seed_binder.pdb", extended_vocab="v6")
aa = out["atom_array"]; ca = aa[aa.atom_name == "CA"]; lab = ca.get_annotation("protonation_label")
mine = {(c, int(r)): (n, str(l)) for c, r, n, l in zip(ca.chain_id, ca.res_id, ca.res_name, lab) if n in ("HIS", "ASP", "GLU")}
ref = {}
for r in csv.DictReader(open(f"{P}/labeller/outputs/protonation_labels.csv")):
    ks = list(r.keys()); ref[(r[ks[0]], int(r[ks[1]]))] = (r[ks[2]], r[ks[3]])
print("shipped columns:", list(r.keys()))
same = sum(1 for k in ref if k in mine and mine[k][1] == ref[k][1]); print("titratable residues shipped", len(ref), "mine", len(mine), "same label", same)
for k in sorted(ref):
    if k in mine and mine[k][1] != ref[k][1]: print("DIFF", k, "shipped", ref[k], "shim", mine[k])
print("shim label counts", {l: sum(1 for v in mine.values() if v[1] == l) for l in set(v[1] for v in mine.values())})
