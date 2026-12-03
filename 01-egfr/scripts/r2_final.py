"""Final selection of <=20 designs. Inputs: strict audit table (round2/audit/audit_table.csv), Boltz-2 co-fold (round2/boltz/boltz_summary.csv), PROPKA (round2/audit/propka.csv),
multi-relaxation pH proxy (round2/audit/ph_robust.csv, scripts/r3_phrobust.py), optional organiser-style novelty screen (round2/audit/novelty_table.csv).
Hard filters: audit PASS (every key column present; no glycan-core / domain clash; AF2 stage-1, multi-model, monomer; Cys-free), Boltz-2 human/mouse agreement, developability,
pH gate on the MEDIAN over >=3 independent relaxations (calibration, round2/calib/CALIBRATION.md: single-relaxation values between -2 and -4 are indistinguishable from neutral His interfaces;
relaxation-to-relaxation SD is ~1-2 REU), and the novelty screen when available.
Selection: greedy by score with penalties for repeating a sequence family or a design method, so the final pool spans families and generators.
usage: python r2_final.py [N=20]   writes submission/egfr_submission_DRAFT.csv + selection_DRAFT.json + round2/REPORT_final.txt"""
import csv, json, sys, collections, os, math
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import make_submission as ms
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
FAM_CAP, BB_CAP, FAM_PEN, METH_PEN = 3, 2, 2.5, 1.0
PH_MED, PH_FRAC = float(os.environ.get("PH_MED", "-2.5")), 0.6
def rd(p, key=("backbone", "variant")):
    return {tuple(r[k] for k in key): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}
audit = list(csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")))
bz, pk, rb, nv = (rd(f"{E}/round2/boltz/boltz_summary.csv"), rd(f"{E}/round2/audit/propka.csv"), rd(f"{E}/round2/audit/ph_robust.csv"), rd(f"{E}/round2/audit/novelty_table.csv"))
sel_ = rd(f"{E}/round2/audit/selectivity.csv")   # predicted pH selectivity S (scripts/r3b_metric.py, r3b_S_agg.py)
ko = rd(f"{E}/round2/audit/hisko.csv")   # His->Ala knock-out control (scripts/r3_hisko.py, r3_hisko_agg.py)
f = lambda x: float(x) if x not in ("", None) else None
def method(bb):
    if bb.startswith("BC2_"): return "BindCraft2 (human+mouse co-optimised backbone)"
    if bb.startswith("BG_"): return "BoltzGen (helix-conditioned)"
    if "egfrF_FB" in bb: return "BindCraft v1, beta-sheet-biased"
    if "egfrL_" in bb: return "BindCraft v1, extended length range"
    return "BindCraft v1 (AF2 hallucination)"
rows, dropped = [], collections.Counter()
for r in audit:
    if r["status"] != "PASS": continue
    k = (r["backbone"], r["variant"]); z, q, w, n = bz.get(k), pk.get(k), rb.get(k), nv.get(k)
    if not z or f(z["bz_h_iptm"]) is None or f(z["bz_m_iptm"]) is None: dropped["no_boltz"] += 1; continue
    r = dict(r); r.update({c: f(z[c]) for c in ("bz_h_iptm", "bz_m_iptm", "bz_h_rmsd", "bz_m_rmsd")})
    for c in ("ddG_min", "ddG_mean", "dG_prot", "dG_neutral", "dG_n_spread", "v_h_i_ptm_mean", "v_m_i_ptm_mean", "v_pose_rmsd_max", "charge74", "gravy", "max_id_natural"): r[c] = f(r[c])
    for c in ("length", "his_acid_contacts", "salt_pH_indep", "gate_his"): r[c] = int(r[c])
    r["glyc_outer"] = int(float(r["glycan_outer"])) if r.get("glycan_outer") not in ("", None) else 0
    r["method"] = method(r["backbone"])
    r["ph_n"] = int(w["n_relax"]) if w else 1
    r["ph_med"] = f(w["ddG_median"]) if w else r["ddG_mean"]; r["ph_sd"] = f(w["ddG_sd"]) if w else 3.0; r["ph_frac"] = f(w["frac_le_m2"]) if w else (1.0 if r["ddG_min"] <= -2 else 0.0)
    r["pk_ratio"] = f(q["pH65_over_pH74_affinity_ratio"]) if q else None; r["pk_his"] = q["his"] if q else ""
    r["novelty_level"] = n.get("novelty_level", "") if n else ""; r["nov"] = n or {}
    sv = sel_.get(k); r["S05"] = f(sv["S_k05_median"]) if sv else None; r["S1"] = f(sv["S_k1_median"]) if sv else None; r["Eapp65"] = f(sv["Eapp65_k1_median"]) if sv else None
    h = ko.get(k); r["ko_pattern"] = h["pattern"] if h else ""; r["ko_frac"] = f(h["frac_gated_poses"]) if h else None; r["ko_neutral"] = f(h["neutral_contrib_median"]) if h else None; r["ko_prot"] = f(h["prot_contrib_median"]) if h else None
    why = []
    if r["ph_n"] < 3: why.append("ph_not_robust_scored")
    elif r["ph_med"] > PH_MED or r["ph_frac"] < PH_FRAC: why.append("ph_gate")
    if r["his_acid_contacts"] < 1: why.append("no_his_acid")
    if r["bz_h_iptm"] < 0.80 or r["bz_m_iptm"] < 0.70: why.append("boltz_iptm")
    if max(r["bz_h_rmsd"] or 99, r["bz_m_rmsd"] or 99) > 3.5: why.append("boltz_pose")
    if abs(r["charge74"]) > 15 or r["gravy"] > 0.3: why.append("developability")
    if ko and not h: why.append("no_ko_control")
    if h and h["pattern"] == "none": why.append("ko_no_protonation_benefit")
    if nv and not n: why.append("no_novelty_screen")
    if n and (n.get("seq_any_hit") == "1" or n.get("seq_ident_ge30") == "1"): why.append("seq_not_novel")
    if why: dropped[",".join(why)] += 1; continue
    pkb = max(-2.0, min(3.0, math.log2(r["pk_ratio"]))) if r["pk_ratio"] else 0.0
    conf = 10 * (min(r["v_h_i_ptm_mean"], r["v_m_i_ptm_mean"], r["bz_h_iptm"] - 0.15, r["bz_m_iptm"] - 0.15) - 0.6)
    nb = (1.0 if n and n.get("novelty_level_mutual") == "4" else 0.0) - (2.0 if n and n.get("structural_level") == "high" else 0.0)       # structural novelty: soft term (sequence novelty is the hard filter)
    sb = min(math.log2(max(r["S05"], 1.0)), 4.0) if r["S05"] else 0.0      # predicted pH selectivity (REU->kcal 0.5), capped at 16x
    kob = (0.0 if not h else (2.0 * (r["ko_frac"] or 0) - (3.0 if h["pattern"] == "always" else 0.0)))   # His knock-out: reward poses with the gate pattern, penalise neutral His that already helps binding
    gp = min(r["glyc_outer"], 60) / 20.0          # static outer-glycan clash atoms (flexible glycans: soft term only; core clashes are a hard filter)
    r["score"] = round(nb + kob + sb - gp + -max(min(r["ph_med"], 0), -8) + 0.5 * pkb - 0.3 * min(r["ph_sd"], 6) + min(r["his_acid_contacts"], 2) - 1.5 * min(r["salt_pH_indep"], 2) + conf
                       - max(0, r["v_pose_rmsd_max"] - 2) - max(0, max(r["bz_h_rmsd"], r["bz_m_rmsd"]) - 2.5) - 0.03 * r["dG_prot"], 2)
    rows.append(r)
def ident(a, b): return sum(x == y for x, y in zip(a, b)) / len(a) if len(a) == len(b) else 0.0
chosen, fam, bb, meth = [], collections.Counter(), collections.Counter(), collections.Counter()
pool = list(rows)
while pool and len(chosen) < N:
    best = None
    for r in pool:
        if fam[r["family"]] >= FAM_CAP or bb[r["backbone"]] >= BB_CAP or any(ident(c["seq"], r["seq"]) >= 0.90 for c in chosen): continue
        adj = r["score"] - FAM_PEN * fam[r["family"]] - METH_PEN * meth[r["method"]]
        if best is None or adj > best[0]: best = (adj, r)
    if best is None: break
    r = best[1]; chosen.append(r); fam[r["family"]] += 1; bb[r["backbone"]] += 1; meth[r["method"]] += 1; pool.remove(r)
rep = [f"eligible after hard filters: {len(rows)} (dropped: {dict(dropped)})", f"selected {len(chosen)} from {len(fam)} families, {len(bb)} backbones; methods: {dict(meth)}", ""]
sel = []
for i, r in enumerate(chosen, 1):
    sel.append(dict(name=f"egfr_phgate_{i:02d}", sequence=r["seq"], molecule_class="protein", design_method=r["method"], parent_backbone=r["backbone"], family=r["family"], length=r["length"],
        pH_proxy_ddG_median_REU=r["ph_med"], pH_proxy_ddG_sd_REU=r["ph_sd"], pH_proxy_n_relaxations=r["ph_n"], dG_prot_REU=r["dG_prot"], dG_neutral_REU=r["dG_neutral"], interface_his=r["gate_his"],
        his_acid_contacts=r["his_acid_contacts"], target_acid_partners=r["his_partner_acids"], pH_independent_salt_bridges=r["salt_pH_indep"],
        af2_i_ptm_human=r["v_h_i_ptm_mean"], af2_i_ptm_mouse=r["v_m_i_ptm_mean"], boltz2_i_ptm_human=r["bz_h_iptm"], boltz2_i_ptm_mouse=r["bz_m_iptm"],
        pI=r["pI"], net_charge_pH7_4=r["charge74"], novelty_level=r["novelty_level"], seq_max_identity_pct_any_db=r["nov"].get("seq_max_pident", ""), seq_best_db=r["nov"].get("seq_best_db", ""),
        structural_best_TM=r["nov"].get("struct_best_mtm", ""), structural_level=r["nov"].get("structural_level", ""),
        predicted_pH_selectivity_S_k05=r["S05"], predicted_pH_selectivity_S_k1=r["S1"], predicted_Eapp_pH65_REU=r["Eapp65"], His_KO_pattern=r["ko_pattern"], His_KO_neutral_contrib_REU=r["ko_neutral"], His_KO_protonated_contrib_REU=r["ko_prot"], His_KO_frac_gated_poses=r["ko_frac"], propka_affinity_ratio_pH6p5_vs_7p4=r["pk_ratio"], propka_iface_his_pKa_complex_vs_alone=r["pk_his"], score=r["score"]))
    rep.append(f"{i:2d} {r['backbone'][-30:]:30s}{r['variant']} {r['method'][:18]:18s} L{r['length']:3d} {r['family']} {r['hotspot_set']} His{r['gate_his']} acid{r['his_acid_contacts']}({r['his_partner_acids']}) salt{r['salt_pH_indep']} "
               f"ddG med {r['ph_med']:6.2f} sd {r['ph_sd']:4.1f} (n{r['ph_n']}) AF2 h/m {r['v_h_i_ptm_mean']:.2f}/{r['v_m_i_ptm_mean']:.2f} Boltz h/m {r['bz_h_iptm']:.2f}/{r['bz_m_iptm']:.2f} PROPKA x{r['pk_ratio']} S {r['S05']} glyc_out {r['glyc_outer']} KO {r['ko_pattern']}({r['ko_frac']}) nov {r['novelty_level']} score {r['score']}")
errs = ms.validate([dict(name=d["name"], sequence=d["sequence"], molecule_class=d["molecule_class"]) for d in sel])
rep.append(""); rep.append("format validation: " + ("OK" if not errs else str(errs)))
open(f"{E}/round2/REPORT_final.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
if sel and not errs:
    json.dump(sel, open(f"{E}/submission/selection_DRAFT.json", "w"), indent=1)
    w = csv.DictWriter(open(f"{E}/submission/egfr_submission_DRAFT.csv", "w", newline=""), fieldnames=list(sel[0])); w.writeheader(); w.writerows(sel)
    print("wrote submission/egfr_submission_DRAFT.csv")
