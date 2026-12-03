"""Diagnostic: ddG_pH for each interface His protonated ALONE (others neutral/fixed neutral HIS) vs the all-at-once value used by r2_phscore.
usage: python diag_perhis.py <id> ; uses the default-relax model in relaxed/. NREP=5."""
import sys, os, json
os.environ.setdefault("NREP", "5")
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib")
import r2_phscore_calib as M
i = sys.argv[1]
rel = f"/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib/relaxed/calib__{i}_AB_relaxed.pdb"
gate, hacid, salt = M.geo(rel)
pose = M.pr.pose_from_pdb(rel)
mp = json.load(open(f"/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib/{i}_AB.map.json"))
byn = {n: (c, o) for n, c, o, ic, rn in mp["B"]}
idx = {n: pose.pdb_info().pdb2pose("B", n) for n in gate}
def ddg(his_pose_idx, others=()):
    # others: interface His kept as HIS (neutral) but included in the repack shell/frozen via name "HIS" -> handled by passing only `his` to dG_state
    n1, n2, p = M.dG_state(pose, his_pose_idx, "HIS"), M.dG_state(pose, his_pose_idx, "HIS_D"), M.dG_state(pose, his_pose_idx, "HIS_P")
    return min(p) - min(n1 + n2), sum(p)/len(p) - min(sum(n1)/len(n1), sum(n2)/len(n2))
print(i, "gate His (src numbering):", [byn[n] for n in gate], flush=True)
print("ALL  ", [byn[n] for n in gate], "ddG_pH(min), ddG(mean) = %.2f, %.2f" % ddg(list(idx.values())), flush=True)
for n in gate:
    print("ONLY ", byn[n], "ddG_pH(min), ddG(mean) = %.2f, %.2f" % ddg([idx[n]]), flush=True)
