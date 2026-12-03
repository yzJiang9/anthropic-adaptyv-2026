"""Selection v3 on the unified registry (scripts/r6_lib.py): identical hard filters for every source, descriptive evidence labels (not gates), multi-objective Pareto ranking, roles, NO padding to 20.

Hard filters (r6_lib.hard_filters): novelty, developability, AF2 stage 1 + multi-model + monomer, glycan core clash in >= 60 % of the candidate's OWN relaxed structures, no domain clash, functional epitope,
Boltz-2 D3 (human+mouse), full-ECD Boltz-2 for human AND mouse (ipTM, pose, clash), pH proxy gate. A failure is a failure; a waiver is possible only through round2/v3/exceptions.json and is printed.
Descriptive labels (never gates; sensitivity to the cut-offs is reported):
  acid_support  concordant : S lower quartile >= 5 over the poses AND PROPKA ratio median >= 1.5 AND His-KO 'gated'   (two independent lines agree: Rosetta two-state model and PROPKA pKa shifts)
                partial    : S median >= 5 AND PROPKA median >= 1.0 AND His-KO not 'always'
                weak       : otherwise;   conflict := PROPKA median over ALL structures < 1.0, or His-KO 'always' in the discovery or the confirmation structures   (a high bound-state pKa alone is NOT a conflict)
                (these words describe agreement between two model proxies; the size of the predicted effect is given by the S and PROPKA numbers themselves)
  baseline      tercile of the median predicted apparent interface energy at pH 7.4 (Eapp74, REU) within the eligible set: relatively weak / intermediate / relatively strong (relative only; no calibrated cut-off exists)
Pareto objectives (maximise): log2 S lower quartile, log2 PROPKA ratio median, Eapp74 median (weaker residual binding).
Roles (one design per sequence family; a role is a purpose, not a quality grade):
        P = pH-enhancement hypothesis candidates (acid_support concordant/partial, no conflict; Pareto order)
        W = weak-baseline probes (relatively weak predicted residual binding at pH 7.4, no conflict, modest or no pH evidence): test the 'no binding at 7.4' end, may also bind weakly at 6.5
        B = binding / cross-reactivity hedges (strongest predicted interface and best structural confidence, no conflict, no pH claim): priorities 2 and 3 if no pH selectivity materialises
        X = model-conflict probes (Rosetta and PROPKA disagree), explicitly labelled, at most 2
usage: python r6_select.py [NP=10] [NW=3] [NB=3] [NX=2]   env EXC (exceptions json, default round2/v3/exceptions.json)    -> submission/egfr_submission_FINAL_CANDIDATE_v3.csv/json, round2/REPORT_v3.txt"""
import sys, os, csv, json, math, collections, statistics as st
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r6_lib as L, make_submission as ms
E = L.E; NP = int(sys.argv[1]) if len(sys.argv) > 1 else 10; NW = int(sys.argv[2]) if len(sys.argv) > 2 else 3; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 3; NX = int(sys.argv[4]) if len(sys.argv) > 4 else 2
EXC = json.load(open(os.environ.get("EXC", f"{L.V3}/exceptions.json"))) if os.path.exists(os.environ.get("EXC", f"{L.V3}/exceptions.json")) else {}
rows = L.build(); reg = {r["key"]: r for r in rows}
pairs = {r["variant"]: r for r in L.rcsv(f"{L.V3}/pair_comparison.csv")}; pairsF = {r["variant"]: r for r in L.rcsv(f"{L.V3}/pair_comparison_fresh.csv")}
for r in rows:
    r["fails_all"] = L.hard_filters(r); ex = EXC.get(r["key"], {}); r["waived"] = [w for w in r["fails_all"] if w in ex.get("waive", [])]
    r["fails"] = [w for w in r["fails_all"] if w not in r["waived"]]; r["eligible"] = not r["fails"]
    r["waive_reason"] = ex.get("reason", "")
el = [r for r in rows if r["eligible"]]
print("registry", len(rows), "| eligible", len(el), dict(collections.Counter(r["src"] for r in el)), "| waived:", [(r["key"][-30:], r["waived"]) for r in rows if r["waived"] and r["eligible"]])
def acid(r, s_cut=5, pk_cut_strong=1.5, pk_cut_mod=1.0):
    """label from the CONFIRMATION poses (seeds 31-38, never used to choose a candidate); candidates without >= 6 of them stay 'unconfirmed'"""
    if r["nF"] < 6 or r["pkF_n"] < 6 or r["SF_q25"] is None or r["koF"] is None: return "unconfirmed"
    if r["SF_q25"] >= s_cut and r["pkF_med"] >= pk_cut_strong and r["koF"] == "gated": return "concordant"
    if r["SF_med"] >= s_cut and r["pkF_med"] >= pk_cut_mod and r["koF"] != "always": return "partial"
    return "weak"
for r in el:
    # support labels use the confirmation structures only; the conflict flag is deliberately conservative and uses ALL structures (PROPKA median over all, His-KO 'always' in either set)
    r["acid"] = acid(r); r["conflict"] = [x for x, c in (("PROPKA<1", r["pk_med"] is not None and r["pk_med"] < 1.0), ("KO=always", "always" in (r["koF"], r["ko"]))) if c]
    # objectives are binned at the scale of the pose-to-pose noise (half a log2 unit for S and PROPKA, 3 REU for Eapp74) so that differences inside the noise are ties, not dominance
    ok = r["acid"] != "unconfirmed"
    r["o1"] = math.floor(2 * math.log2(min(max(r["SF_q25"], 1), 32))) / 2 if ok else None
    r["o2"] = math.floor(2 * math.log2(min(max(r["pkF_med"], 0.5), 8))) / 2 if ok else None
    r["o3"] = math.floor(r["E74F_med"] / 3) * 3 if r["E74F_med"] is not None else None
    r["conf"] = min(x for x in (r["bz_h"], r["bz_m"], r["ecd_h"], r["ecd_m"], r["v_h"], r["v_m"]) if x is not None)
for r in el:
    if r["E74F_med"] is None: r["E74F_med"] = r["Eapp74_med"]; r["o3"] = math.floor(r["E74F_med"] / 3) * 3
e74 = sorted(r["E74F_med"] for r in el); t1, t2 = e74[len(e74) // 3], e74[2 * len(e74) // 3]
for r in el: r["baseline"] = "relatively weak" if r["E74F_med"] > t2 else "relatively strong" if r["E74F_med"] < t1 else "intermediate"
print("Eapp74 terciles of the eligible set: %.1f / %.1f REU (median %.1f)" % (t1, t2, st.median(e74)))
# ---- Pareto layers over eligible candidates with complete objectives
def dominates(b, a): return all(b[k] >= a[k] for k in ("o1", "o2", "o3")) and any(b[k] > a[k] for k in ("o1", "o2", "o3"))
rem = [r for r in el if r["o2"] is not None and r["o1"] is not None and r["o3"] is not None]; layer = 0
while rem:
    layer += 1; front = [a for a in rem if not any(dominates(b, a) for b in rem if b is not a)]
    for a in front: a["layer"] = layer
    rem = [a for a in rem if a not in front]
for r in el: r.setdefault("layer", 99)
print("Pareto layers:", dict(collections.Counter(r["layer"] for r in el)))
# ---- roles
chosen, fam, meth = [], set(), collections.Counter()
def add(r, role, note=""):
    r["role"] = role; r["role_note"] = note; chosen.append(r); fam.add(r["family"]); meth[(role, r["method"].split(" + ")[0])] += 1
def pick(cands, role, limit, cap, note=""):
    n = 0
    for r in cands:
        if n >= limit: break
        if r in chosen or r["family"] in fam or meth[(role, r["method"].split(" + ")[0])] >= cap: continue
        add(r, role, note); n += 1
prim = sorted([r for r in el if r["acid"] in ("concordant", "partial") and not r["conflict"]], key=lambda r: (r["layer"], -(r["o1"] + r["o2"]), -r["o3"]))
pick(prim, "P", NP, 5)
weak = sorted([r for r in el if r not in chosen and r["baseline"] == "relatively weak" and not r["conflict"] and r["acid"] != "unconfirmed"], key=lambda r: (-r["o3"], -r["conf"]))
pick(weak, "W", NW, 2, "probe: relatively weak predicted residual binding at pH 7.4, modest or no pH evidence")
hedge = sorted([r for r in el if r not in chosen and not r["conflict"] and r["conf"] >= 0.80 and r["acid"] != "unconfirmed"], key=lambda r: ((r["E65F_med"] if r["E65F_med"] is not None else r["Eapp65_med"]), -r["conf"]))
pick(hedge, "B", NB, 2, "binding / cross-reactivity hedge: strongest predicted interface, no pH claim")
confl = sorted([r for r in el if r not in chosen and r["conflict"]], key=lambda r: -r["conf"])
pick(confl, "X", NX, 1, "model-conflict probe: " )
for r in chosen:
    if r["role"] == "X": r["role_note"] = "model-conflict probe: " + ",".join(r["conflict"])
# ---- explicit pair controls: only when the PARENT is itself eligible and the variant was selected for a reason
for r in list(chosen):
    pk = r["parent_key"]
    if pk and pk in reg and reg[pk] in el and reg[pk] not in chosen and os.environ.get("PAIRS"): add(reg[pk], "C", f"paired parent control of {r['key'][-24:]}")
for i, r in enumerate(sorted(chosen, key=lambda r: ("PWBXC".index(r["role"]), r.get("layer", 99), -(r["o1"] or 0))), 1): r["rank"] = i
chosen.sort(key=lambda r: r["rank"])
# ---- sensitivity of the descriptive acid-support label to its cut-offs (eligible set)
sens = []
for s_cut in (4, 5, 8):
    for pk_s in (1.2, 1.5, 2.0):
        lab = collections.Counter(acid(r, s_cut, pk_s, 1.0) for r in el); sens.append((s_cut, pk_s, lab["concordant"], lab["partial"], lab["weak"]))
# ---- output
sel, rep = [], []
roles = collections.Counter()
for r in chosen:
    roles[r["role"]] += 1; name = f"egfr_v3_{r['role']}{roles[r['role']]:02d}_{r['seq_sha256'][:6]}"
    par = pairs.get(r["key"], {}); parF = pairsF.get(r["key"], {})
    ci = lambda d, c: (f"{d[c + '_diff']} [{d[c + '_ci_lo']}, {d[c + '_ci_hi']}]" if d.get(c + "_ci_lo") not in (None, "") else "")
    sel.append(dict(name=name, sequence=r["seq"], molecule_class="protein", role=r["role"], role_note=r["role_note"], acid_support=r["acid"], baseline_relative=r["baseline"], conflicts=";".join(r["conflict"]),
                    waived_checks=";".join(r["waived"]), waiver_reason=r["waive_reason"] if r["waived"] else "", stable_key=r["key"], sequence_sha256=r["seq_sha256"], parent_key=r["parent_key"], family=r["family"], design_method=r["method"], length=r["length"],
                    n_relaxed_structures=r["n_poses"], n_confirmation_structures=r["nF"],
                    S_k05_confirm_median=r["SF_med"], S_k05_confirm_q25=r["SF_q25"], S_confirm_frac_ge5=r["SF_frac_ge5"], S_k05_discovery_median=r["SD_med"],
                    propka_ratio_confirm_median=r["pkF_med"], propka_ratio_confirm_min=r["pkF_min"], propka_ratio_discovery_median=r["pkD_med"], propka_ratio_all_min=r["pk_min"], propka_ratio_all_max=r["pk_max"],
                    His_KO_confirm=r["koF"], His_KO_confirm_frac_gated=r["koF_frac"], Eapp65_confirm_median_REU=r["E65F_med"], Eapp74_confirm_median_REU=r["E74F_med"], Eapp74_discovery_median_REU=r["E74D_med"], Eapp74_all_q25_q75_REU=f"{r['Eapp74_q25']}..{r['Eapp74_q75']}", pH_gap_all_median_REU=r["gap_med"],
                    glycan_core_clean_fraction_all_structures=r["core_frac0"], glycan_outer_clash_atoms_median=r["outer_med"], mouse_diff_contacts_median=r["mouse_diff_contacts_med"],
                    af2_stage1_i_ptm_human=r["s1_h"], af2_stage1_i_ptm_mouse=r["s1_m"], af2_multimodel_i_ptm_human=r["v_h"], af2_multimodel_i_ptm_mouse=r["v_m"], monomer_plddt_af2=r["mono_plddt"], monomer_rmsd_af2_to_complex=r["mono_rmsd"], monomer_plddt_boltz2=r["bmono_plddt"], monomer_rmsd_boltz2_to_complex=r["bmono_rmsd"],
                    boltz2_D3_i_ptm_human=r["bz_h"], boltz2_D3_i_ptm_mouse=r["bz_m"], boltz2_fullECD_i_ptm_human=r["ecd_h"], boltz2_fullECD_i_ptm_mouse=r["ecd_m"], net_charge_pH7_4=r["charge74"], pareto_layer=r["layer"], closest_existing_sequence_near_full_length=r["nov_near_full_length"], closest_existing_sequence_any_local=r["nov_near_local"],
                    parent_Eapp74_median_REU=par.get("Eapp74_par_med", ""), delta_Eapp74_vs_parent_all_structures=ci(par, "Eapp74"), delta_Eapp74_vs_parent_confirmation_only=ci(parF, "Eapp74"),
                    delta_log2S_vs_parent_confirmation_only=ci(parF, "log2S"), delta_log2PROPKA_vs_parent_confirmation_only=ci(parF, "log2PK")))
    rep.append(f"{len(rep)+1:2d} {name} [{r['role']}] {r['method'][:40]:40s} L{r['length']:3d} {r['family']:7s} acid {r['acid']:11s} | S confirm med/q25 {r['SF_med']}/{r['SF_q25']} (discovery {r['SD_med']}) frac>=5 {r['SF_frac_ge5']} | PROPKA confirm med {r['pkF_med']} min {r['pkF_min']} (discovery {r['pkD_med']}) | KO {r['koF']}({r['koF_frac']}) | "
               f"Eapp74 confirm {r['E74F_med']} (discovery {r['E74D_med']}) Eapp65 {r['E65F_med']} {r['baseline']} | layer {r['layer']} | D3 {r['bz_h']}/{r['bz_m']} ECD {r['ecd_h']}/{r['ecd_m']} core-clean {r['core_frac0']} | conflicts {','.join(r['conflict']) or '-'} | waived {','.join(r['waived']) or '-'}")
errs = ms.validate([dict(name=d["name"], sequence=d["sequence"], molecule_class=d["molecule_class"]) for d in sel])
rep += ["", "NOTE: the structural-confidence hard filters and the wish for weak residual binding pull in opposite directions: median Eapp74 (confirmation poses) of the registry %.1f REU, of the eligible set %.1f REU." % (st.median(r["E74F_med"] if r["E74F_med"] is not None else r["Eapp74_med"] for r in rows), st.median(r["E74F_med"] for r in el))]
rep += ["", f"roles: {dict(roles)}  total {len(sel)} (not padded to 20)  | format validation: " + ("OK" if not errs else str(errs)),
        "median Eapp74 (confirmation poses) of the selection %.1f REU; of the eligible pool %.1f REU" % (st.median(r["E74F_med"] for r in chosen), st.median(r["E74F_med"] for r in el)),
        "", "regression to the mean on the discovery -> confirmation poses (eligible set, median of per-candidate values): S %.1f -> %.1f ; PROPKA %.2f -> %.2f ; Eapp74 %.1f -> %.1f REU" % (
            st.median(r["SD_med"] for r in el if r["SD_med"] is not None), st.median(r["SF_med"] for r in el if r["SF_med"] is not None), st.median(r["pkD_med"] for r in el if r["pkD_med"] is not None), st.median(r["pkF_med"] for r in el if r["pkF_med"] is not None),
            st.median(r["E74D_med"] for r in el if r["E74D_med"] is not None), st.median(r["E74F_med"] for r in el if r["E74F_med"] is not None)),
        "", "sensitivity of the acid_support label on the confirmation poses (eligible set): S cut-off, PROPKA cut-off(concordant) -> concordant/partial/weak"] + [f"  S>={a}, PROPKA>={b}: {c}/{d}/{e}" for a, b, c, d, e in sens]
# reserve list (eligible, no conflict, family not used by the list): shown so that the researcher can decide to add hedges; nothing is added automatically
reserve = sorted([r for r in el if r not in chosen and not r["conflict"] and r["acid"] != "unconfirmed" and r["family"] not in fam], key=lambda r: ((r["E65F_med"] if r["E65F_med"] is not None else r["Eapp65_med"]), -r["conf"]))
rep += ["", "RESERVE (eligible, not selected, family not used; NOT in the file; by strongest predicted interface):"] + [
    f"  {r['seq_sha256'][:6]} {r['method'][:34]:34s} L{r['length']:3d} {r['family']:7s} acid {r['acid']:11s} S confirm {r['SF_med']}/{r['SF_q25']} PROPKA {r['pkF_med']} Eapp74 {r['E74F_med']} core-clean {r['core_frac0']} D3 {r['bz_h']}/{r['bz_m']} ECD {r['ecd_h']}/{r['ecd_m']} | {r['key'][-48:]}" for r in reserve[:10]]
# near-misses: candidates with strong pH evidence that were NOT eligible, with the reasons (so that no strong candidate disappears silently)
near = sorted([r for r in rows if not r["eligible"] and r["S_q25"] is not None and r["S_q25"] >= 5 and (r["pk_med"] or 0) >= 1.0], key=lambda r: -(r["S_q25"] or 0))
rep += ["", "NOT eligible although S lower quartile >= 5 and PROPKA median >= 1.0 (all discovery poses; reason):"] + [f"  {r['key'][-58:]:58s} S {r['S_med']}/{r['S_q25']} PK {r['pk_med']} Eapp74 {r['Eapp74_med']} -> {';'.join(r['fails'])}" for r in near[:25]]
open(f"{E}/round2/REPORT_v3.txt", "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
if sel and not errs:
    json.dump(sel, open(f"{E}/submission/selection_FINAL_CANDIDATE_v3.json", "w"), indent=1)
    with open(f"{E}/submission/egfr_submission_FINAL_CANDIDATE_v3.csv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(sel[0]), restval=""); w.writeheader(); w.writerows(sel)
    print("wrote submission/egfr_submission_FINAL_CANDIDATE_v3.csv", len(sel), "designs")
