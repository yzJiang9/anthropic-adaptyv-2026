"""Round 2, stage 1: His-biased MPNN interface redesign + AF2 complex re-prediction on the cropped target.
usage: python r2_design.py <first> <last> <tag> [n_per_bias] [max_pred]"""
import sys, os, csv, time, random
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
from colabdesign import clear_mem
first, last, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 40; MAXP = int(sys.argv[5]) if len(sys.argv) > 5 else 36
SEL = os.environ.get("SEL", f"{E}/round2/sel/backbones.csv")
bbs = list(csv.DictReader(open(SEL)))[first:last]
out_csv = f"{E}/round2/designs/stage1_{tag}.csv"
NOREDESIGN = os.environ.get("NOREDESIGN", "0") == "1"; VOFF = 900 if NOREDESIGN else 0
MOUSE = os.environ.get("MOUSE", "0") == "1"; MT = f"{E}/data/EGFR_D3_306-484_mouse.pdb"
cols = ["backbone","variant","seq","hbias","mpnn_score","n_his_acid","n_his","plddt","i_ptm","i_pae","pose_rmsd","passed","pdb","m_plddt","m_i_ptm","m_i_pae","m_rmsd"]
if not os.path.exists(out_csv): csv.writer(open(out_csv, "w")).writerow(cols)
for b in bbs:
    t0 = time.time(); name = b["backbone"]; L = int(b["length"])
    d = f"{E}/round2/designs/{name}"; os.makedirs(d, exist_ok=True)
    orig = {}; cand = {}
    if NOREDESIGN:   # predict the ORIGINAL sequence of this backbone (variant v900): hedge candidates get the same human+mouse AF2, relaxation, pH proxy and audit
        rows_, _ = classify_interface(b["pdb"]); oseq = "".join(x["aa"] for x in rows_)
        ha_, ht_ = his_stats(oseq, rows_); cl = [dict(seq=oseq, hbias=0.0, mpnn_score=0.0, n_his_acid=ha_, n_his=ht_)]; cand = {oseq: cl[0]}
    else:
        for hb in (1.0, 2.0, 3.5):
            seqs, rows = mpnn_sample(b["pdb"], n=NB, temp=0.2, hbias=hb, seed=random.randrange(10**6))
            for s in seqs:
                if s["seq"] in cand: continue
                ha, ht = his_stats(s["seq"], rows)
                if ha >= int(os.environ.get("MINHIS", "2")): cand[s["seq"]] = dict(seq=s["seq"], hbias=hb, mpnn_score=s["score"], n_his_acid=ha, n_his=ht)
        buckets = {}
        for c in sorted(cand.values(), key=lambda c: c["mpnn_score"]): buckets.setdefault(min(c["n_his_acid"], 5), []).append(c)
        cl = []   # stratify by number of acid-facing His (2,3,4,5+) so the set spans weak-to-strong gating
        per = max(1, MAXP // max(1, len(buckets)))
        for k in sorted(buckets): cl += buckets[k][:per]
        rest = [c for k in sorted(buckets) for c in buckets[k][per:]]
        cl += rest[:max(0, MAXP - len(cl))]
    print(f"[{name}] {len(cand)} unique candidates with >=2 acid-facing His; predicting {len(cl)}", flush=True)
    if not cl: continue
    clear_mem(); af = make_af_model(b["target"], L); pending = []
    for j, c in enumerate(cl):
        pre = f"{d}/v{j+VOFF:02d}"
        res = predict(af, c["seq"], pre)
        avg = {k: sum(r[k] for r in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
        rm = pose_rmsd(b["pdb"], f"{pre}_m1.pdb")
        ok = avg["plddt"] >= 0.80 and avg["i_ptm"] >= 0.55 and avg["i_pae"] <= 0.35 and rm <= 3.0
        for f in (f"{pre}_m2.pdb",):
            if not ok and os.path.exists(f): os.remove(f)
        if not ok and os.path.exists(f"{pre}_m1.pdb"): os.remove(f"{pre}_m1.pdb")
        csv.writer(open(out_csv, "a")).writerow([name, f"v{j+VOFF:02d}", c["seq"], c["hbias"], round(c["mpnn_score"], 3), c["n_his_acid"], c["n_his"],
            round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(rm, 2), int(ok), f"{pre}_m1.pdb" if ok else "", "", "", "", ""])
        if ok and MOUSE:
            pending.append((j, pre, c["seq"]))
    if MOUSE and pending:   # mouse Domain III, same numbering: does the predicted complex survive the human->mouse swaps?
        clear_mem(); am = make_af_model(MT, L)
        for j, pre, seq in pending:
            r = predict(am, seq, pre + "_mouse"); avg = {k: sum(x[k] for x in r.values()) / len(r) for k in ("plddt", "i_ptm", "i_pae")}
            rm = pose_rmsd(f"{pre}_m1.pdb", f"{pre}_mouse_m1.pdb")
            for f in (f"{pre}_mouse_m2.pdb",):
                if os.path.exists(f): os.remove(f)
            csv.writer(open(out_csv.replace(".csv", "_mouse.csv"), "a")).writerow([name, f"v{j+VOFF:02d}", round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(rm, 2)])
    print(f"[{name}] done in {(time.time()-t0)/60:.1f} min", flush=True)
