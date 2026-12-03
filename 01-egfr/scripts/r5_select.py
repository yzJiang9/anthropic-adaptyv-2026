"""Selection with TWO INDEPENDENT objectives (reviewer's point: the earlier selectors never required the residual pH 7.4 binding to be low, and the predicted selectivity S cancels the baseline energy).
Pool: (A) all structurally audited designs (audit PASS) and (B/C) the weak-baseline candidates from the Proton-PottsMPNN / MPNN-weak-baseline / shave branches that were validated (5 relaxations, Boltz-2 D3, full ECD human+mouse, MMseqs2).
Hard filters: sequence novelty (no hit), developability, Boltz-2 D3 (human >= 0.80, mouse >= 0.70, pose <= 3.5 A), full-ECD Boltz-2 (human >= 0.80 and pose <= 4.5 A and no clash; mouse >= 0.70), pH gate (ddG proxy median <= -2.5 over >= 3 relaxations, >= 60 % <= -2).
Independent objectives (predicted by the same Rosetta framework, REU, not affinities):
  ON  at 6.5 : Eapp65 (median over relaxations) <= -38
  OFF at 7.4 : residual Eapp74 as WEAK as possible; "weak" := Eapp74 >= -50 (about the pool median -50.8; there is no calibrated absolute threshold)
  evidence that His protonation (not the baseline) makes the difference: S_k05 >= 8, PROPKA pH6.5/7.4 ratio >= 1.0, His-KO not 'always'
Tiers: W = ON and weak-OFF and evidence;  M / D / X as in scripts/r4_select.py.  Fill: W (weakest residual first) -> M -> D -> X, one per sequence family.
usage: python r5_select.py [N=20] [MAXX=6]  -> submission/egfr_submission_TWOOBJ_DRAFT.csv, selection_TWOOBJ_DRAFT.json, round2/REPORT_twoobj.txt"""
import csv, json, sys, os, glob, collections, re, math, statistics as st
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import make_submission as ms
from Bio.SeqUtils.ProtParam import ProteinAnalysis
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 20; MAXX = int(sys.argv[2]) if len(sys.argv) > 2 else 6
f = lambda x: float(x) if x not in ("", None) else None
def rd(p, key=("backbone", "variant")): return {tuple(r[k] for k in key): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
def method(bb):
    return "BindCraft2" if bb.startswith("BC2_") else "BoltzGen" if bb.startswith("BG_") else "BindCraft v1"
def ecd_tab(*dirs):
    d = {}
    for sub in dirs:
        for p in glob.glob(f"{E}/round2/boltz/{sub}/ecd_summary*.csv") + glob.glob(f"{E}/round2/{sub}/ecd*.csv"):
            for r in csv.DictReader(open(p)):
                if "name" in r: d[r["name"]] = r
    return d
ECDH = ecd_tab("ecd", "ecd2", "../tierG/ecdh"); ECDM = ecd_tab("ecdm", "ecdm2", "../tierG/ecdm")
SEQ2NAME = json.load(open(f"{E}/round2/tierF/seq2name.json"))
audit_all = list(csv.DictReader(open(f"{E}/round2/audit/audit_table.csv"))); audit = {(r["backbone"], r["variant"]): r for r in audit_all}
pool = []
# ---------------- pool A
bz, pk, rb, nv, ko, sl = (rd(f"{E}/round2/boltz/boltz_summary.csv"), rd(f"{E}/round2/audit/propka.csv"), rd(f"{E}/round2/audit/ph_robust.csv"), rd(f"{E}/round2/audit/novelty_table.csv"), rd(f"{E}/round2/audit/hisko.csv"), rd(f"{E}/round2/audit/selectivity.csv"))
for r in audit_all:
    if r["status"] != "PASS": continue
    k = (r["backbone"], r["variant"]); z, q, w, n, h, s = bz.get(k), pk.get(k), rb.get(k), nv.get(k), ko.get(k), sl.get(k)
    if not (z and q and w and n and h and s): continue
    nm = SEQ2NAME.get(r["seq"]) or f"{r['backbone']}__{r['variant']}"
    pa = ProteinAnalysis(r["seq"])
    pool.append(dict(src="A", key=f"{r['backbone']}__{r['variant']}", backbone=r["backbone"], seq=r["seq"], family=r["family"], method=method(r["backbone"]), length=int(r["length"]), glyc_outer=int(float(r["glycan_outer"] or 0)),
        af2_h=f(r["v_h_i_ptm_mean"]), af2_m=f(r["v_m_i_ptm_mean"]), bz_h=f(z["bz_h_iptm"]), bz_m=f(z["bz_m_iptm"]), bz_rmsd=max(f(z["bz_h_rmsd"]) or 99, f(z["bz_m_rmsd"]) or 99), ddG=f(w["ddG_median"]), ddG_sd=f(w["ddG_sd"]), ddG_n=int(w["n_relax"]), ddG_frac=f(w["frac_le_m2"]),
        S=f(s["S_k05_median"]), Eapp65=f(s["Eapp65_k1_median"]), Eapp74=f(s["Eapp74_k1_median"]), pk=f(q["pH65_over_pH74_affinity_ratio"]), pk_his=q["his"], ko=h["pattern"], ko_frac=f(h["frac_gated_poses"]),
        nov_hit=(n.get("seq_any_hit") == "1" or n.get("seq_ident_ge30") == "1"), charge=pa.charge_at_pH(7.4), gravy=pa.gravy(), cys=r["seq"].count("C"), n_his=int(r["gate_his"]),
        ecd_h=(f(ECDH[nm]["ecd_iptm"]) if nm in ECDH and ECDH[nm].get("status") == "ok" else None), ecd_h_rmsd=(f(ECDH[nm]["binder_rmsd_vs_D3_complex"]) if nm in ECDH and ECDH[nm].get("status") == "ok" else None),
        ecd_h_clash=(int(ECDH[nm]["n_binder_atoms_clash_other_domains_lt3"]) if nm in ECDH and ECDH[nm].get("status") == "ok" else None), ecd_m=(f(ECDM[nm]["ecd_iptm"]) if nm in ECDM and ECDM[nm].get("status") == "ok" else None)))
# ---------------- pool B/C (weak-baseline branches), all numbers from their own validated runs
var = {(r["name"], r["vid"]): r for r in csv.DictReader(open(f"{E}/round2/tierC/variants_all.tsv"), delimiter="\t")}
ev = collections.defaultdict(list)
for fn in glob.glob(f"{E}/round2/tierC/af2/eval_*.csv") + glob.glob(f"{E}/round2/tierC/af2/evalseed_*.csv"):
    for r in csv.DictReader(open(fn)): ev[(r["name"], r["vid"])].append(r)
afb = {(r["name"], r["vid"]): r for fn in glob.glob(f"{E}/round2/tierC/af2/af2*.csv") for r in csv.DictReader(open(fn))}
bzg = {}
for k in (0, 1):
    p = f"{E}/round2/tierG/summary_{k}.csv"
    if os.path.exists(p):
        for r in csv.DictReader(open(p)): bzg[(r["backbone"], r["variant"])] = r
nvg = rd(f"{E}/round2/tierG/novelty_out.csv", ("name",)) if os.path.exists(f"{E}/round2/tierG/novelty_out.csv") else {}
pkg = {r["key"]: r for r in csv.DictReader(open(f"{E}/round2/tierG/propka.csv"))} if os.path.exists(f"{E}/round2/tierG/propka.csv") else {}
for k, rs in ev.items():
    nm = f"{k[0]}__{k[1]}"; b = bzg.get(k); n = nvg.get((nm,)); q = pkg.get(nm)
    if not (b and n and q and len(rs) >= 3): continue
    seq = rs[0]["seq"]; pa = ProteinAnalysis(seq); base = k[0]
    m = re.match(r"(.+)__(v\d+)", base); par = audit.get((m.group(1), m.group(2))) if m else None
    fam = par["family"] if par else base
    gap = [f(r["pH_gap"]) for r in rs]; ddg = st.median(gap)
    gated = [1 if (f(r["prot_contrib"]) is not None and f(r["neutral_contrib"]) is not None and f(r["prot_contrib"]) <= -2 and f(r["neutral_contrib"]) >= -2) else 0 for r in rs]
    always = st.median(f(r["neutral_contrib"]) for r in rs) < -2
    a = afb.get(k, {}); ed, em = ECDH.get(nm), ECDM.get(nm)
    pool.append(dict(src="B", key=nm, backbone=(m.group(1) if m else base), seq=seq, family=fam, method=method(m.group(1) if m else base) + " + weak-baseline redesign", length=len(seq), glyc_outer=int(float(par["glycan_outer"] or 0)) if par else 0,
        af2_h=f(a.get("h_i_ptm")), af2_m=f(a.get("m_i_ptm")), bz_h=f(b["bz_h_iptm"]), bz_m=f(b["bz_m_iptm"]), bz_rmsd=max(f(b["bz_h_rmsd"]) or 99, f(b["bz_m_rmsd"]) or 99), ddG=ddg, ddG_sd=st.pstdev(gap), ddG_n=len(rs), ddG_frac=sum(1 for g in gap if g <= -2) / len(gap),
        S=st.median(f(r["S_k05"]) for r in rs), Eapp65=st.median(f(r["Eapp65_k1"]) for r in rs), Eapp74=st.median(f(r["Eapp74_k1"]) for r in rs), pk=f(q["pH65_over_pH74_affinity_ratio"]), pk_his=q["his"],
        ko="always" if always else ("gated" if sum(gated) / len(gated) >= 0.5 else "none"), ko_frac=sum(gated) / len(gated), nov_hit=(n.get("seq_any_hit") == "1" or n.get("seq_ident_ge30") == "1"), charge=pa.charge_at_pH(7.4), gravy=pa.gravy(), cys=seq.count("C"),
        n_his=int(rs[0]["n_gate_his"]), ecd_h=(f(ed["ecd_iptm"]) if ed and ed.get("status") == "ok" else None), ecd_h_rmsd=(f(ed["binder_rmsd_vs_D3_complex"]) if ed and ed.get("status") == "ok" else None),
        ecd_h_clash=(int(ed["n_binder_atoms_clash_other_domains_lt3"]) if ed and ed.get("status") == "ok" else None), ecd_m=(f(em["ecd_iptm"]) if em and em.get("status") == "ok" else None)))
print("pool:", collections.Counter(p["src"] for p in pool))
rows, dropped = [], collections.Counter()
for x in pool:
    why = []
    if x["nov_hit"]: why.append("seq_not_novel")
    if x["cys"] or abs(x["charge"]) > 15 or x["gravy"] > 0.3: why.append("developability")
    if (x["bz_h"] or 0) < 0.80 or (x["bz_m"] or 0) < 0.70 or x["bz_rmsd"] > 3.5: why.append("boltz_d3")
    if x["ddG_n"] < 3 or x["ddG"] > -2.5 or (x["ddG_frac"] or 0) < 0.6: why.append("ph_gate")
    if x["ecd_h"] is None: why.append("no_ecd_check")
    elif x["ecd_h"] < 0.80 or (x["ecd_h_rmsd"] or 99) > 4.5 or (x["ecd_h_clash"] or 0) > 0: why.append("ecd_fail")
    if x["ecd_m"] is not None and x["ecd_m"] < 0.70: why.append("ecd_mouse_fail")
    if why: dropped[(x["src"], ",".join(why))] += 1; continue
    bound = [float(t.split(":")[1].split("/")[0]) for t in x["pk_his"].split(";") if ":" in t]
    conflict = []
    if x["pk"] is not None and x["pk"] < 1.0: conflict.append("PROPKA<1")
    if x["ko"] == "always": conflict.append("KO=always")
    if bound and sum(1 for b_ in bound if b_ > 7.6) >= 0.5 * len(bound): conflict.append("most_boundHis_pKa>7.6")
    x["conflicts"] = conflict
    on = x["Eapp65"] <= -38; weak = x["Eapp74"] >= -50; evid = (x["S"] >= 8 and (x["pk"] or 0) >= 1.0 and x["ko"] != "always")
    M = (not conflict) and x["S"] >= 5 and (x["pk"] or 0) >= 1.5 and (x["ko_frac"] or 0) >= 0.6
    D = (not conflict) and (not M) and (x["af2_h"] or 0) >= 0.75 and (x["af2_m"] or 0) >= 0.70 and x["bz_h"] >= 0.85 and x["bz_m"] >= 0.80
    x["on"], x["weak"], x["evid"] = on, weak, evid
    x["tier"] = "W" if (on and weak and evid) else "M" if M else "D" if D else "X"
    rows.append(x)
print(len(rows), "pass the hard filters; tiers:", dict(collections.Counter(r["tier"] for r in rows)), "| from pool:", dict(collections.Counter((r["src"], r["tier"]) for r in rows)))
print("dropped:", dict(dropped))
chosen, fam, meth = [], set(), collections.Counter()
def take(tier, key, cap, limit):
    n0 = len(chosen)
    for r in sorted([r for r in rows if r["tier"] == tier], key=key):
        if len(chosen) >= N or len(chosen) - n0 >= limit: break
        if r["family"] in fam or meth[(tier, r["method"])] >= cap: continue
        chosen.append(r); fam.add(r["family"]); meth[(tier, r["method"])] += 1
take("W", lambda r: (-(r["Eapp74"]), -(r["S"])), 6, N)
take("M", lambda r: (-(r["S"]), -(r["Eapp74"])), 6, N)
take("D", lambda r: (-(r["Eapp74"]), -(r["ecd_h"] or 0)), 4, N)
take("X", lambda r: (len(r["conflicts"]), -(r["Eapp74"]), -(r["S"])), 4, MAXX)
FORCE = [x for x in os.environ.get("FORCE", "").split(",") if x]       # explicit exploratory picks (kept on purpose, e.g. to test a model conflict), added after the tier fill
for key in FORCE:
    for r in rows:
        if key in r["key"] and r not in chosen and len(chosen) < N: r["tier"] = "X"; r["forced"] = True; chosen.append(r); fam.add(r["family"]); break
sel, rep = [], []
for i, r in enumerate(chosen, 1):
    sel.append(dict(name=f"egfr_phgate_{i:02d}", sequence=r["seq"], molecule_class="protein", evidence_tier=r["tier"], source_pool=r["src"], design_method=r["method"], parent=r["key"], family=r["family"], length=r["length"],
                    af2_i_ptm_human=r["af2_h"], af2_i_ptm_mouse=r["af2_m"], boltz2_D3_i_ptm_human=r["bz_h"], boltz2_D3_i_ptm_mouse=r["bz_m"], boltz2_fullECD_i_ptm_human=r["ecd_h"], boltz2_fullECD_i_ptm_mouse=r["ecd_m"],
                    pH_proxy_ddG_median_REU=round(r["ddG"], 2), predicted_S_k05=round(r["S"], 2), predicted_Eapp_pH65_REU=round(r["Eapp65"], 1), predicted_Eapp_pH74_REU=round(r["Eapp74"], 1),
                    propka_affinity_ratio_pH6p5_vs_7p4=r["pk"], His_KO_pattern=r["ko"], His_KO_frac_gated_poses=r["ko_frac"], conflicts=";".join(r["conflicts"]), note=("kept on purpose: Rosetta and PROPKA disagree, tests which is right" if r.get("forced") else ""), outer_glycan_clash_atoms=r["glyc_outer"], interface_his=r["n_his"], net_charge_pH7_4=round(r["charge"], 1)))
    rep.append(f"{i:2d} [{r['tier']}] {r['src']} {r['method'][:34]:34s} L{r['length']:3d} {r['family'][:8]:8s} ddG {r['ddG']:6.2f} S {r['S']:5.1f} Eapp65/74 {r['Eapp65']:6.1f}/{r['Eapp74']:6.1f} PROPKA x{(r['pk'] or 0):.2f} KO {r['ko']}({r['ko_frac']}) "
               f"AF2 {r['af2_h']}/{r['af2_m']} Bz {r['bz_h']:.2f}/{r['bz_m']:.2f} ECD {r['ecd_h']}/{r['ecd_m']} glyc {r['glyc_outer']} conflicts {','.join(r['conflicts']) or '-'}")
errs = ms.validate([dict(name=d["name"], sequence=d["sequence"], molecule_class=d["molecule_class"]) for d in sel])
rep += ["", "format validation: " + ("OK" if not errs else str(errs))]
open(f"{E}/round2/REPORT_twoobj.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
print("Eapp74 median of the selection: %.1f (whole eligible pool %.1f)" % (st.median(d["predicted_Eapp_pH74_REU"] for d in sel), st.median(r["Eapp74"] for r in rows)))
if sel and not errs:
    json.dump(sel, open(f"{E}/submission/selection_TWOOBJ_DRAFT.json", "w"), indent=1)
    w = csv.DictWriter(open(f"{E}/submission/egfr_submission_TWOOBJ_DRAFT.csv", "w", newline=""), fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel); print("wrote submission/egfr_submission_TWOOBJ_DRAFT.csv")
