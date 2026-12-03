"""Tier B generative route (stage 1): MPNN interface redesign that WEAKENS the pH-independent baseline and STRENGTHENS the His cluster, then AF2 (human, then mouse).
Parents = relaxed complexes (chain A target = Domain III, chain B binder) listed in round2/tierB/design/parents_T.csv (scripts/r3b_parents.py).
Per designed interface position (binder residue within 5 A of the target; non-interface residues and the parent's acid-facing gate His are fixed, FIXHIS=1 behaviour):
  acid-facing (CB <= 7 A from a target Asp/Glu carboxylate O):  His += hbias, Lys/Arg removed, Asp/Glu -2, big hydrophobics (F,W,Y,L,I,M) penalised by ACIDFRAC (0.5) * hphob
  base-facing: His/Asp/Glu removed;  mixed: His removed;  all non-acid-facing positions:  F,W,Y,L,I,M -= hphob, V -= 2, His -= hneut (His is the natural fallback for
  F/Y once those are penalised, and a neutral-pocket His is not a pH switch), optional small reward for A,S,T,N,Q (G half)
  NB colabdesign adds the bias to the raw logits BEFORE dividing by the temperature, so a bias b acts as b/TEMP on the sampling scale (TEMP 0.25 -> x4).
Sampling groups = hbias (HBIAS, default 2.0,3.5,5.0) x profile (A: hphob 5, V -2, reward 0.5, hneut 2 | B: hphob 3, V -2, no reward, hneut 1 | C mild: hphob 1.5, V -1, hneut 0.5), NB sequences each (default 45 -> 405 per parent).
Second-pass profiles (PROFSET): M1/M2 = intermediate penalties (hphob 2.0/2.5); K1/K2 = profile A but the parent's 1/2 most target-buried F/W/Y/L/I/M side chains are kept ("anchors").
Kept sequences need >= MINHIS acid-facing His in total (3, or 2 if the parent has < 3 acid-facing positions), are clustered by identity over the designed positions
(round-robin over the sampling groups, cluster threshold IDMAX=0.90) and the best MAXP are predicted with AF2 (2 models, human D3) with RELAXED weak-binder thresholds
(mean plddt >= 0.75, i_ptm >= 0.40, i_pae <= 0.45, binder CA RMSD of model 1 to the parent <= 4.0 A). Passers also get the mouse D3 prediction.
Also predicts the PARENT sequence itself as a control (stage1_T<tag>_ctrl.csv): shows what AF2 gives for the real, stronger binder under the same settings.
usage: python r3b_design.py <first> <last> <tag> [n_per_group] [max_pred]       env: OUT (output root), PARENTS, HBIAS, PROFSET (A,B,C), VOFF (600), TEMP, SMOKE=1, DRY=1 (sample only)"""
import sys, os, csv, time, zlib, itertools
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts"); from r2lib import *
first, last, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 45; MAXP = int(sys.argv[5]) if len(sys.argv) > 5 else 150
OUT = os.environ.get("OUT", f"{E}/round2/tierB/design"); PARENTS = os.environ.get("PARENTS", f"{E}/round2/tierB/design/parents_T.csv")
HBIAS = [float(x) for x in os.environ.get("HBIAS", "2.0,3.5,5.0").split(",")]
VOFF = int(os.environ.get("VOFF", "600")); TEMP = float(os.environ.get("TEMP", "0.25")); IDMAX = float(os.environ.get("IDMAX", "0.90"))
ACIDFRAC = float(os.environ.get("ACIDFRAC", "0.5"))
PROFILES = {"A": dict(hphob=5.0, vpen=2.0, reward=0.5, hneut=2.0), "B": dict(hphob=3.0, vpen=2.0, reward=0.0, hneut=1.0),
            "C": dict(hphob=1.5, vpen=1.0, reward=0.0, hneut=0.5),
            "M1": dict(hphob=2.0, vpen=1.5, reward=0.0, hneut=0.5), "M2": dict(hphob=2.5, vpen=1.5, reward=0.0, hneut=0.75),   # M1/M2: intermediate, second pass
            "K1": dict(hphob=5.0, vpen=2.0, reward=0.5, hneut=2.0, anchors=1), "K2": dict(hphob=5.0, vpen=2.0, reward=0.5, hneut=2.0, anchors=2)}   # K*: profile A but the parent's top-`anchors` (by target contacts) F/W/Y/L/I/M residues are kept as they are   # C = mild (outside the requested -3..-5 range): fallback because AF2 loses weak interfaces; spans the baseline-strength spectrum   # hneut: His penalty at non-acid-facing positions (His is the natural fallback once F/W/Y/L/I/M are penalised)
SMOKE = os.environ.get("SMOKE", "0") == "1"
TARGET = f"{E}/data/EGFR_D3_306-484.pdb"; MT = f"{E}/data/EGFR_D3_306-484_mouse.pdb"
BIG = "FWYLIM"; SMALL = "ASTNQ"
os.makedirs(OUT, exist_ok=True)
out_csv = f"{OUT}/stage1_T{tag}.csv"; mouse_csv = f"{OUT}/stage1_T{tag}_mouse.csv"; ctrl_csv = f"{OUT}/stage1_T{tag}_ctrl.csv"
cols = ["backbone", "variant", "seq", "parent", "hbias", "profile", "mpnn_score", "n_his_acid", "n_his", "n_changed", "n_bighyd_iface", "plddt", "i_ptm", "i_pae", "pose_rmsd", "passed", "pdb"]
mcols = ["backbone", "variant", "m_plddt", "m_i_ptm", "m_i_pae", "m_rmsd"]

def append(path, row, header):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:       # closed (and flushed) before anything else reads it
        w = csv.writer(fh)
        if new: w.writerow(header)
        w.writerow(row)

def read_csv(path): return list(csv.DictReader(open(path))) if os.path.exists(path) else []

def tierB_model(pdb, rows, LA):
    """MPNN model with fixed non-interface residues + fixed gate His; returns model, base bias (before group-specific terms), designed rows."""
    from colabdesign.mpnn import mk_mpnn_model
    design = [r for r in rows if r["touch"]]
    fixed = [r["num"] for r in rows if not r["touch"]]
    fixed += [r["num"] for r in rows if r["touch"] and r["kind"] == "acid" and r["aa"] == "H"]        # FIXHIS=1: keep the parent's gate His
    design = [r for r in design if not (r["kind"] == "acid" and r["aa"] == "H")]
    m = mk_mpnn_model(backbone_noise=0.0, model_name="v_48_020", weights="soluble", seed=0)
    spec = "A" + ("," + ",".join(f"B{x}" for x in fixed) if fixed else "")
    m.prep_inputs(pdb_filename=pdb, chain="A,B", fix_pos=spec, rm_aa="C")
    return m, m._inputs["bias"].copy(), design

def anchor_positions(pdb, design, k):
    """parent's k most-buried big hydrophobics among the designed non-acid-facing positions (side-chain heavy atoms with most target heavy atoms within 4.5 A)"""
    if k <= 0: return set()
    T, B = load_complex(pdb); ns = PDB.NeighborSearch([a for r in T if r.id[0] == ' ' for a in r]); bres = [r for r in B if r.id[0] == ' ']; sc = []
    for r in design:
        if r["kind"] == "acid" or r["aa"] not in BIG: continue
        res = bres[r["i"]]; n = len({(t.get_parent().id[1], t.get_id()) for a in res if a.get_id() not in ("N", "C", "O", "CA") for t in ns.search(a.coord, 4.5)})
        sc.append((n, r["i"]))
    return {i for n, i in sorted(sc, reverse=True)[:k]}

def group_bias(base, design, LA, hbias, hphob, vpen, reward, hneut, anchors=()):
    from colabdesign.af.alphafold.common import residue_constants
    aa = residue_constants.restype_order; b = base.copy()
    for r in design:
        p = LA + r["i"]
        if r["i"] in anchors:                    # anchor: keep the parent residue (this position adds to the baseline on purpose, so AF2 can still see the pose)
            b[p] = base[p]; b[p, aa[r["aa"]]] += 1e7; continue
        pen = hphob * (ACIDFRAC if r["kind"] == "acid" else 1.0)
        for x in BIG: b[p, aa[x]] -= pen
        if r["kind"] != "acid":
            b[p, aa["V"]] -= vpen; b[p, aa["H"]] -= hneut
            for x in SMALL: b[p, aa[x]] += reward
            b[p, aa["G"]] += 0.5 * reward
        if r["kind"] == "acid": b[p, aa["H"]] += hbias; b[p, aa["K"]] -= 1e6; b[p, aa["R"]] -= 1e6; b[p, aa["D"]] -= 2.0; b[p, aa["E"]] -= 2.0   # Asp/Glu would repel the target carboxylate
        elif r["kind"] == "base":
            for x in "HDE": b[p, aa[x]] -= 1e6
        elif r["kind"] == "mixed": b[p, aa["H"]] -= 1e6
    return b

def ident(a, b, pos): return sum(a[i] == b[i] for i in pos) / max(1, len(pos))

def choose(cands, pos, maxp):
    """round-robin over sampling groups (best MPNN score first inside a group), skip sequences >= IDMAX identical (designed positions) to an already chosen one;
    if that leaves fewer than maxp, fill up with the best remaining ones."""
    groups = {}
    for c in sorted(cands, key=lambda c: c["mpnn_score"]): groups.setdefault((c["hbias"], c["profile"]), []).append(c)
    chosen, rest = [], []
    while any(groups.values()) and len(chosen) < maxp:
        for k in list(groups):
            while groups[k]:
                c = groups[k].pop(0)
                if all(ident(c["seq"], x["seq"], pos) < IDMAX for x in chosen): chosen.append(c); break
                rest.append(c)
            if len(chosen) >= maxp: break
    if len(chosen) < maxp: chosen += rest[:maxp - len(chosen)]
    return chosen

def sample_parent(P):
    pdb = P["parent_pdb"]; rows, LA = classify_interface(pdb)
    pseq = "".join(r["aa"] for r in rows); assert pseq == P["seq"], "parent sequence mismatch"
    n_acid_pos = sum(1 for r in rows if r["touch"] and r["kind"] == "acid"); minhis = int(os.environ.get("MINHIS", 3 if n_acid_pos >= 3 else min(2, n_acid_pos)))
    m, base, design = tierB_model(pdb, rows, LA); pos = [r["i"] for r in design]; cand = {}
    seed0 = zlib.crc32(P["backbone"].encode()) % 10**6
    combos = list(itertools.product(HBIAS, os.environ.get("PROFSET", "A,B,C").split(",")))
    if SMOKE: combos = [combos[0], combos[-1]]
    for gi, (hb, pf) in enumerate(combos):
        m._inputs["bias"] = group_bias(base, design, LA, hb, PROFILES[pf]["hphob"], PROFILES[pf]["vpen"], PROFILES[pf]["reward"], PROFILES[pf]["hneut"],
                                       anchor_positions(pdb, design, PROFILES[pf].get("anchors", 0)))
        m.set_seed(seed0 + 17 * gi)
        out = m.sample(temperature=TEMP, num=1, batch=NB); L = len(rows)
        for s, sc in zip(out["seq"], out["score"]):
            s = s[-L:]
            if s in cand or s == pseq: continue
            ha, ht = his_stats(s, rows)
            if ha < minhis: continue
            nbig = sum(1 for r in rows if r["touch"] and s[r["i"]] in BIG)
            cand[s] = dict(seq=s, hbias=hb, profile=pf, mpnn_score=float(sc), n_his_acid=ha, n_his=ht, n_changed=sum(a != b for a, b in zip(s, pseq)), n_bighyd_iface=nbig)
    return rows, LA, pseq, minhis, pos, list(cand.values()), len(combos) * NB

def load_or_make(P, d):
    """candidate list is frozen in <backbone>/cands.csv so a resumed job predicts exactly the same variants (v600...)"""
    f = f"{d}/cands.csv" if VOFF == 600 else f"{d}/cands_{VOFF}.csv"          # one frozen list per run (variant offset)
    if os.path.exists(f): return read_csv(f)
    rows, LA, pseq, minhis, pos, cand, nraw = sample_parent(P)
    ch = choose(cand, pos, MAXP)
    print(f"[{P['backbone']}] {nraw} sampled, {len(cand)} unique with >= {minhis} acid-facing His, {len(ch)} kept after clustering (IDMAX {IDMAX}); designed positions {len(pos)}", flush=True)
    keys = ["variant", "seq", "hbias", "profile", "mpnn_score", "n_his_acid", "n_his", "n_changed", "n_bighyd_iface"]
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for j, c in enumerate(ch): w.writerow({**c, "variant": f"v{VOFF + j}"})
    return read_csv(f)

if __name__ == "__main__":
    bbs = list(csv.DictReader(open(PARENTS)))[first:last]
    for P in bbs:
        t0 = time.time(); name = P["backbone"]; L = int(P["length"]); d = f"{OUT}/{name}"; os.makedirs(d, exist_ok=True)
        cl = load_or_make(P, d)
        done = {r["variant"] for r in read_csv(out_csv) if r["backbone"] == name}
        todo = [c for c in cl if c["variant"] not in done]
        print(f"[{name}] parent {P['variant']} ({P['pattern']}), {len(cl)} candidates, {len(todo)} to predict", flush=True)
        if not cl or os.environ.get("DRY", "0") == "1": continue          # DRY=1: only sample + write cands.csv
        from colabdesign import clear_mem
        clear_mem(); af = make_af_model(TARGET, L); pending = []
        if not read_csv(ctrl_csv) or all(r["backbone"] != name for r in read_csv(ctrl_csv)):      # control: the parent sequence itself
            res = predict(af, P["seq"], f"{d}/ctrl_parent"); avg = {k: sum(r[k] for r in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
            append(ctrl_csv, [name, P["variant"], round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(pose_rmsd(P["parent_pdb"], f"{d}/ctrl_parent_m1.pdb"), 2)],
                   ["backbone", "parent", "plddt", "i_ptm", "i_pae", "pose_rmsd"])
            for f in (f"{d}/ctrl_parent_m2.pdb",):
                if os.path.exists(f): os.remove(f)
        for c in todo:
            pre = f"{d}/{c['variant']}"
            res = predict(af, c["seq"], pre)
            avg = {k: sum(r[k] for r in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
            rm = pose_rmsd(P["parent_pdb"], f"{pre}_m1.pdb")
            ok = avg["plddt"] >= 0.75 and avg["i_ptm"] >= 0.40 and avg["i_pae"] <= 0.45 and rm <= 4.0
            if not ok:
                for f in (f"{pre}_m1.pdb", f"{pre}_m2.pdb"):
                    if os.path.exists(f): os.remove(f)
            append(out_csv, [name, c["variant"], c["seq"], P["variant"], c["hbias"], c["profile"], round(float(c["mpnn_score"]), 3), c["n_his_acid"], c["n_his"], c["n_changed"], c["n_bighyd_iface"],
                             round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(rm, 2), int(ok), f"{pre}_m1.pdb" if ok else ""], cols)
        # mouse for every human-passing variant of this parent that has no mouse row yet (also covers a resumed job)
        mdone = {r["variant"] for r in read_csv(mouse_csv) if r["backbone"] == name}
        passers = [r for r in read_csv(out_csv) if r["backbone"] == name and r["passed"] == "1" and r["variant"] not in mdone]
        if passers:
            clear_mem(); am = make_af_model(MT, L)
            for r in passers:
                pre = f"{d}/{r['variant']}"
                res = predict(am, r["seq"], pre + "_mouse"); avg = {k: sum(x[k] for x in res.values()) / len(res) for k in ("plddt", "i_ptm", "i_pae")}
                rm = pose_rmsd(f"{pre}_m1.pdb", f"{pre}_mouse_m1.pdb")
                if os.path.exists(f"{pre}_mouse_m2.pdb"): os.remove(f"{pre}_mouse_m2.pdb")
                append(mouse_csv, [name, r["variant"], round(avg["plddt"], 3), round(avg["i_ptm"], 3), round(avg["i_pae"], 3), round(rm, 2)], mcols)
        npass = sum(1 for r in read_csv(out_csv) if r["backbone"] == name and r["passed"] == "1")
        print(f"[{name}] {npass}/{len(cl)} passed human AF2; {len(passers)} mouse predictions; {(time.time()-t0)/60:.1f} min", flush=True)
