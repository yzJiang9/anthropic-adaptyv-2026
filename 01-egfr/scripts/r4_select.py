"""Evidence-tiered selection (no summed composite score; disagreements between models stay visible).
Hard filters : audit PASS, pH gate (Rosetta ddG median <= -2.5 and >= 60 % of relaxations <= -2), Boltz-2 (D3) human/mouse and pose, developability, MMseqs2 novelty (no hit), full-ECD Boltz-2 (human: i_pTM >= 0.80, binder pose <= 4.5 A from the D3 complex, no atoms < 3 A of other domains;
               mouse ECD i_pTM >= 0.70 when available).
Tier M mechanism-consistent  : Rosetta ddG median <= -2.5 over >= 3 relaxations, predicted selectivity S_k05 (median over relaxations) >= 5, PROPKA pH6.5/7.4 ratio >= 1.5, His-KO 'gated' in >= 60 % of poses,
               no gate His with bound-state PROPKA pKa > 7.6 (already protonated at pH 7.4).
Tier D structure-strong      : not M, no direction conflict, AF2 human/mouse >= 0.75/0.70 and Boltz D3 human/mouse >= 0.85/0.80.
Tier X exploratory           : everything else that passed the hard filters, including every design whose Rosetta and PROPKA directions disagree (PROPKA ratio < 1) or whose KO pattern is 'always'.
Fill order M (by S, then ECD i_pTM) -> D (by ECD i_pTM) -> X (at most MAXX), one design per sequence family, at most 2 per generator method in each tier pass so no method floods a tier.
usage: python r4_select.py [N=20] [MAXX=3]  -> submission/egfr_submission_TIERED_DRAFT.csv, selection_TIERED_DRAFT.json, round2/REPORT_tiered.txt"""
import csv, json, sys, os, glob, collections, re, math
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import make_submission as ms
from Bio.SeqUtils.ProtParam import ProteinAnalysis
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; N = int(sys.argv[1]) if len(sys.argv) > 1 else 20; MAXX = int(sys.argv[2]) if len(sys.argv) > 2 else 3
f = lambda x: float(x) if x not in ("", None) else None
def rd(p, key=("backbone", "variant")): return {tuple(r[k] for k in key): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
audit = [r for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")) if r["status"] == "PASS"]
bz, pk, rb, nv, ko, sl = (rd(f"{E}/round2/boltz/boltz_summary.csv"), rd(f"{E}/round2/audit/propka.csv"), rd(f"{E}/round2/audit/ph_robust.csv"), rd(f"{E}/round2/audit/novelty_table.csv"),
                           rd(f"{E}/round2/audit/hisko.csv"), rd(f"{E}/round2/audit/selectivity.csv"))
def ecd_table(*subs):
    d = {}
    for sub in subs:
        for p in glob.glob(f"{E}/round2/boltz/{sub}/ecd_summary*.csv"):
            for r in csv.DictReader(open(p)): d[r["name"]] = r
    return d
ECDH, ECDM = ecd_table("ecd", "ecd2"), ecd_table("ecdm", "ecdm2")        # keyed by submission-style name (seq -> name mapping below)
SEQ2NAME = {}
if os.path.exists(f"{E}/round2/tierF/seq2name.json"): SEQ2NAME = json.load(open(f"{E}/round2/tierF/seq2name.json"))
def method(bb):
    if bb.startswith("BC2_"): return "BindCraft2"
    if bb.startswith("BG_"): return "BoltzGen"
    return "BindCraft v1"
rows, dropped, TODO = [], collections.Counter(), []
for r in audit:
    k = (r["backbone"], r["variant"]); z, q, w, n, h, s = bz.get(k), pk.get(k), rb.get(k), nv.get(k), ko.get(k), sl.get(k)
    if not (z and q and w and n and h and s): dropped["missing_data"] += 1; continue
    nm = SEQ2NAME.get(r["seq"]) or f"{r['backbone']}__{r['variant']}"; eh = ECDH.get(nm); em = ECDM.get(nm)
    x = dict(backbone=r["backbone"], variant=r["variant"], seq=r["seq"], family=r["family"], length=int(r["length"]), method=method(r["backbone"]), name_tmp=nm, glyc_outer=int(float(r["glycan_outer"] or 0)))
    pa = ProteinAnalysis(r["seq"])
    x.update(af2_h=f(r["v_h_i_ptm_mean"]), af2_m=f(r["v_m_i_ptm_mean"]), bz_h=f(z["bz_h_iptm"]), bz_m=f(z["bz_m_iptm"]), bz_rmsd=max(f(z["bz_h_rmsd"]) or 99, f(z["bz_m_rmsd"]) or 99),
             ddG=f(w["ddG_median"]), ddG_sd=f(w["ddG_sd"]), ddG_n=int(w["n_relax"]), S=f(s["S_k05_median"]), S1=f(s["S_k1_median"]), Eapp65=f(s["Eapp65_k1_median"]), Eapp74=f(s["Eapp74_k1_median"]),
             pk=f(q["pH65_over_pH74_affinity_ratio"]), pk_his=q["his"], ko=h["pattern"], ko_frac=f(h["frac_gated_poses"]), nov_hit=(n.get("seq_any_hit") == "1" or n.get("seq_ident_ge30") == "1"),
             charge=pa.charge_at_pH(7.4), gravy=pa.gravy(), cys=r["seq"].count("C"), his_acid=int(r["his_acid_contacts"]), n_his=int(r["gate_his"]),
             ecd_h=f(eh["ecd_iptm"]) if eh and eh.get("status") == "ok" else None, ecd_h_rmsd=f(eh["binder_rmsd_vs_D3_complex"]) if eh and eh.get("status") == "ok" else None,
             ecd_h_clash=int(eh["n_binder_atoms_clash_other_domains_lt3"]) if eh and eh.get("status") == "ok" else None, ecd_m=f(em["ecd_iptm"]) if em and em.get("status") == "ok" else None)
    bound = [float(t.split(":")[1].split("/")[0]) for t in x["pk_his"].split(";") if ":" in t]
    x["max_bound_pKa"] = max(bound) if bound else None
    why = []
    if x["nov_hit"]: why.append("seq_not_novel")
    if x["cys"] or abs(x["charge"]) > 15 or x["gravy"] > 0.3: why.append("developability")
    if x["bz_h"] < 0.80 or x["bz_m"] < 0.70 or x["bz_rmsd"] > 3.5: why.append("boltz_d3")
    if x["ddG_n"] < 3: why.append("ph_not_robust")
    elif x["ddG"] > -2.5 or (f(w["frac_le_m2"]) or 0) < 0.6: why.append("ph_gate")
    if x["ecd_h"] is None: why.append("no_ecd_check")
    elif x["ecd_h"] < 0.80 or (x["ecd_h_rmsd"] or 99) > 4.5 or (x["ecd_h_clash"] or 0) > 0: why.append("ecd_fail")
    if x["ecd_m"] is not None and x["ecd_m"] < 0.70: why.append("ecd_mouse_fail")
    if why == ["no_ecd_check"] and os.environ.get("LISTONLY"): TODO.append((nm, r["seq"], f"{E}/round2/relaxed_v2/{r['backbone']}__{r['variant']}_m1_relaxed.pdb"))
    if why: dropped[",".join(why)] += 1; continue
    conflict = []
    if x["pk"] is not None and x["pk"] < 1.0: conflict.append("PROPKA<1")
    if x["ko"] == "always": conflict.append("KO=always")
    if bound and sum(1 for b in bound if b > 7.6) >= 0.5 * len(bound): conflict.append("most_boundHis_pKa>7.6")
    x["conflicts"] = conflict
    M = (not conflict) and x["S"] >= 5 and x["pk"] >= 1.5 and x["ko_frac"] >= 0.6
    D = (not conflict) and (not M) and x["af2_h"] >= 0.75 and x["af2_m"] >= 0.70 and x["bz_h"] >= 0.85 and x["bz_m"] >= 0.80
    x["tier"] = "M" if M else "D" if D else "X"
    rows.append(x)
if os.environ.get("LISTONLY"):
    open(f"{E}/round2/tierF/ecd_todo.tsv", "w").write("\n".join("\t".join(t) for t in TODO) + "\n"); print(len(TODO), "designs need the full-ECD check -> round2/tierF/ecd_todo.tsv"); sys.exit(0)
print(len(rows), "designs pass the hard filters; tiers:", dict(collections.Counter(r["tier"] for r in rows)), "| dropped:", dict(dropped))
chosen, fam, meth = [], set(), collections.Counter()
def take(tier, key, cap_per_method, limit):
    n0 = len(chosen)
    for r in sorted([r for r in rows if r["tier"] == tier], key=key):
        if len(chosen) >= N or len(chosen) - n0 >= limit: break
        if r["family"] in fam or meth[(tier, r["method"])] >= cap_per_method: continue
        chosen.append(r); fam.add(r["family"]); meth[(tier, r["method"])] += 1
take("M", lambda r: (-(r["S"] or 0), -(r["ecd_h"] or 0)), 6, N)
take("D", lambda r: (-(r["ecd_h"] or 0), r["glyc_outer"]), 4, N)
take("X", lambda r: (len(r["conflicts"]), -(r["S"] or 0), -(r["ecd_h"] or 0)), 4, MAXX)
FORCE = [x for x in os.environ.get("FORCE", "").split(",") if x]       # explicit exploratory picks (e.g. a design kept on purpose to test a model conflict), added after the tier fill
for key in FORCE:
    for r in rows:
        if key in f"{r['backbone']}__{r['variant']}" and r not in chosen and len(chosen) < N: r["tier"] = "X"; r["forced"] = True; chosen.append(r); fam.add(r["family"]); break
sel, rep = [], []
for i, r in enumerate(chosen, 1):
    sel.append(dict(name=f"egfr_phgate_{i:02d}", sequence=r["seq"], molecule_class="protein", evidence_tier=r["tier"], design_method=r["method"], parent_backbone=r["backbone"], family=r["family"], length=r["length"],
                    af2_i_ptm_human=r["af2_h"], af2_i_ptm_mouse=r["af2_m"], boltz2_D3_i_ptm_human=r["bz_h"], boltz2_D3_i_ptm_mouse=r["bz_m"], boltz2_fullECD_i_ptm_human=r["ecd_h"], boltz2_fullECD_i_ptm_mouse=r["ecd_m"],
                    pH_proxy_ddG_median_REU=r["ddG"], pH_proxy_ddG_sd_REU=r["ddG_sd"], predicted_S_k05=r["S"], predicted_Eapp_pH65_REU=r["Eapp65"], predicted_Eapp_pH74_REU=r["Eapp74"],
                    propka_affinity_ratio_pH6p5_vs_7p4=r["pk"], propka_iface_his_pKa_complex_vs_alone=r["pk_his"], His_KO_pattern=r["ko"], His_KO_frac_gated_poses=r["ko_frac"], conflicts=";".join(r["conflicts"]), note=("kept on purpose: Rosetta and PROPKA disagree, tests which is right" if r.get("forced") else ""),
                    outer_glycan_clash_atoms=r["glyc_outer"], interface_his=r["n_his"], net_charge_pH7_4=round(r["charge"], 1)))
    rep.append(f"{i:2d} [{r['tier']}] {r['method']:12s} L{r['length']:3d} {r['family']} ddG {r['ddG']:6.2f}±{r['ddG_sd']:3.1f} S {r['S']:5.1f} Eapp65/74 {r['Eapp65']:6.1f}/{r['Eapp74']:6.1f} PROPKA x{r['pk']:.2f} KO {r['ko']}({r['ko_frac']}) "
               f"AF2 {r['af2_h']:.2f}/{r['af2_m']:.2f} Bz {r['bz_h']:.2f}/{r['bz_m']:.2f} ECD {r['ecd_h']}/{r['ecd_m']} glyc {r['glyc_outer']} conflicts {','.join(r['conflicts']) or '-'}")
errs = ms.validate([dict(name=d["name"], sequence=d["sequence"], molecule_class=d["molecule_class"]) for d in sel])
rep += ["", "format validation: " + ("OK" if not errs else str(errs))]
open(f"{E}/round2/REPORT_tiered.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
if sel and not errs:
    json.dump(sel, open(f"{E}/submission/selection_TIERED_DRAFT.json", "w"), indent=1)
    w = csv.DictWriter(open(f"{E}/submission/egfr_submission_TIERED_DRAFT.csv", "w", newline=""), fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel); print("wrote submission/egfr_submission_TIERED_DRAFT.csv")
