"""Tier-D scoring of complexes (chain A target, chain B binder/helix) with the pipeline pH-selectivity metric (scripts/r3b_metric.py: E0 neutral, per-His protonation
contribution, S_k05/S_k1, Eapp65/Eapp74) and, with env FULL=1, the His->Ala knock-out contributions of scripts/r3_hisko.py (dG_ko_all, neutral_contrib, prot_contrib).
usage: python r3d_score.py <list.txt (pdb per line)> <out.csv> [shard nshards]       env NREP (default 3), FULL (0/1), SEED"""
import sys, os, csv
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3_hisko as h
import r3b_metric as M
FULL = os.environ.get("FULL", "0") == "1"
cols = M.COLS + (["dG_ko_all", "neutral_contrib", "prot_contrib", "per_his_ko_minus_neutral"] if FULL else [])
if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    if len(sys.argv) > 4: k, n = int(sys.argv[3]), int(sys.argv[4]); paths = paths[k::n]
    out = sys.argv[2]; done = {r["pdb"] for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    if not os.path.exists(out): csv.writer(open(out, "w")).writerow(cols)
    for p in paths:
        if p in done: continue
        try:
            m = M.metric(p)
            if not m: print("noHis", p, flush=True); continue
            if FULL:
                ko = h.run(p)
                m.update(dG_ko_all=ko["dG_ko_all"], neutral_contrib=ko["neutral_contrib"], prot_contrib=ko["prot_contrib"], per_his_ko_minus_neutral=ko["per_his_ko_minus_neutral"]) if ko else None
        except Exception as e: print("FAIL", p, repr(e)[:200], flush=True); continue
        with open(out, "a", newline="") as fh: csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore").writerow(m)
        print(os.path.basename(p), m["n_gate_his"], m["E0"], m["d_per_his"], m["S_k1"], m["S_k05"], flush=True)
