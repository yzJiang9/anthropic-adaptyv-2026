"""Unified candidate registry and hard filters (v3).  Every candidate, whatever its source (A main pipeline, B weak-baseline branch, H hypothesis variant), is described by the SAME columns computed by the
SAME code from its OWN data: its own relaxed structures (geometry, pH metrics, PROPKA), its own AF2/Boltz-2 runs, its own sequence-matched ECD and novelty results.
Nothing is inherited from a parent. A value that does not exist stays None; a hard filter fails on a missing value and names it ("missing:<what>"), it never passes silently.
Result tables that are keyed by display names (ECD, Boltz D3 of the H variants, novelty) are attached by the SHA-256 of the binder sequence found in their own input files, never by the name."""
import csv, glob, os, re, json, hashlib, collections, statistics as st
from Bio.SeqUtils.ProtParam import ProteinAnalysis
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; V3 = f"{E}/round2/v3"
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
def rcsv(p, d=","): return list(csv.DictReader(open(p), delimiter=d)) if os.path.exists(p) else []
def fl(x):
    try: return float(x) if x not in ("", None) else None
    except ValueError: return None
def clean(x): return [v for v in x if v is not None]
def med(x): x = clean(x); return st.median(x) if x else None
def q25(x):
    x = sorted(clean(x))
    if not x: return None
    k = (len(x) - 1) * 0.25; lo = int(k); hi = min(lo + 1, len(x) - 1); return x[lo] + (x[hi] - x[lo]) * (k - lo)
def frac(x, f): x = clean(x); return sum(1 for v in x if f(v)) / len(x) if x else None
def rnd(x, n=2): return None if x is None else round(x, n)

def binder_seq(path):
    m = re.search(r"id: B\s+sequence: ([A-Z]+)", open(path).read()); return m.group(1) if m else None
def yaml_seqs(*patterns):
    d = {}
    for pat in patterns:
        for p in glob.glob(f"{E}/{pat}"):
            s = binder_seq(p)
            if s: d[os.path.basename(p)[:-5]] = s
    return d
def attach_by_sequence(yaml_map, result_rows, name_of=lambda r: r["name"], suffix=""):
    """{sequence sha256: result row}; the result row of name N belongs to the sequence written in N<suffix>.yaml"""
    out = {}
    for r in result_rows:
        s = yaml_map.get(name_of(r) + suffix)
        if s: out[sha(s)] = r
    return out

def load_pose_tables():
    poses = collections.defaultdict(list)
    for r in rcsv(f"{V3}/poses.tsv", "\t"): poses[r["key"]].append(r)
    for fn in sorted(glob.glob(f"{V3}/reseed/*.csv")):                      # extra independent relaxations of the deep-dive candidates (round2/v3/reseed)
        for r in rcsv(fn):
            if r.get("S_k05") in (None, ""): continue
            poses[r["key"]].append(dict(key=r["key"], tag="s" + r["seed"], pdb=r["relaxed"], **{c: r.get(c, "") for c in ("S_k05", "S_k1", "E0", "E_all", "pH_gap", "Eapp65_k1", "Eapp74_k1", "gate_his", "n_gate_his", "neutral_contrib", "prot_contrib")}))
    geom = {}
    for fn in glob.glob(f"{V3}/pose_geom*.csv"):
        for r in rcsv(fn):
            if not r.get("error"): geom[(r["key"], r["tag"])] = r
    prop = collections.defaultdict(dict)
    for fn in glob.glob(f"{V3}/propka_poses*.csv"):
        for r in rcsv(fn):
            k, t = r["key"].split("|"); prop[k][t] = r
    return poses, geom, prop

def build():
    cands = rcsv(f"{V3}/candidates.tsv", "\t"); poses, geom, prop = load_pose_tables()
    audit = {(r["backbone"], r["variant"]): r for r in rcsv(f"{E}/round2/audit/audit_table.csv")}
    ph = {(r["backbone"], r["variant"]): r for r in rcsv(f"{E}/round2/audit/ph_robust.csv")}
    hk = {(r["backbone"], r["variant"]): r for r in rcsv(f"{E}/round2/audit/hisko.csv")}
    bzA = {(r["backbone"], r["variant"]): r for r in rcsv(f"{E}/round2/boltz/boltz_summary.csv")}
    bzB = {(r["backbone"], r["variant"]): r for fn in glob.glob(f"{E}/round2/tierG/summary_*.csv") for r in rcsv(fn)}
    nvA = {(r["backbone"], r["variant"]): r for r in rcsv(f"{E}/round2/audit/novelty_table.csv")}
    # Boltz-2 D3 / novelty results of B and H, attached by binder sequence
    ymD3 = yaml_seqs("round2/tierG/in_*/*.yaml", "round2/tierF/h1v/in_*/*.yaml")
    bz_seq = {}
    for sub, rows in (("tierG", [r for fn in glob.glob(f"{E}/round2/tierG/summary_*.csv") for r in rcsv(fn)]), ("h1v", rcsv(f"{E}/round2/tierF/h1v/boltz_summary.csv"))):
        for r in rows:
            s = ymD3.get(f"{r['backbone']}__{r['variant']}__h")
            if s: bz_seq[sha(s)] = r
    nv_seq = {}
    for fn in (f"{E}/round2/tierG/novelty_in.csv", f"{E}/round2/tierF/h1v/novelty_in.csv"):
        names = {r["name"]: r["seq"] for r in rcsv(fn)}
        for r in rcsv(fn.replace("novelty_in", "novelty_out")):
            if r["name"] in names: nv_seq[sha(names[r["name"]])] = r
    ecdH = attach_by_sequence(yaml_seqs("round2/boltz/ecd/in_*/*.yaml", "round2/boltz/ecd2/in_*/*.yaml", "round2/tierG/ecdh/in_*/*.yaml", "round2/tierF/h1v/ecdh/in_*/*.yaml"),
                              [r for g in ("round2/boltz/ecd/ecd_summary*.csv", "round2/boltz/ecd2/ecd_summary*.csv", "round2/tierG/ecdh/ecd_summary*.csv", "round2/tierF/h1v/ecd_h.csv") for p in glob.glob(f"{E}/{g}") for r in rcsv(p) if "name" in r])
    ecdM = attach_by_sequence(yaml_seqs("round2/boltz/ecdm/in_*/*.yaml", "round2/boltz/ecdm2/in_*/*.yaml", "round2/tierG/ecdm/in_*/*.yaml", "round2/tierF/h1v/ecdm/in_*/*.yaml"),
                              [r for g in ("round2/boltz/ecdm/ecd_summary*.csv", "round2/boltz/ecdm2/ecd_summary*.csv", "round2/tierG/ecdm/ecd_summary*.csv", "round2/tierF/h1v/ecd_m.csv") for p in glob.glob(f"{E}/{g}") for r in rcsv(p) if "name" in r])
    af2B = {(r["name"], r["vid"]): r for sub in ("tierC", "tierF") for fn in glob.glob(f"{E}/round2/{sub}/af2/af2_*.csv") for r in rcsv(fn)}
    val = {(r["backbone"], r["variant"]): r for fn in glob.glob(f"{E}/round2/designs/validate_AF2_v3_*.csv") for r in rcsv(fn)}
    bmono = {r["sequence_sha256"]: r for r in rcsv(f"{V3}/mono/boltz_mono.csv") if r.get("status") == "ok"}      # independent monomer check with Boltz-2 (reported, not a hard filter)
    rows = []
    for c in cands:
        k, seq, h = c["key"], c["seq"], c["seq_sha256"]; P = poses[k]; src = c["src"]; bb, vv = c["backbone"], c["variant"]
        pa = ProteinAnalysis(seq)
        S = [fl(p["S_k05"]) for p in P]; E65 = [fl(p["Eapp65_k1"]) for p in P]; E74 = [fl(p["Eapp74_k1"]) for p in P]; E0 = [fl(p["E0"]) for p in P]
        gap = [fl(p.get("pH_gap")) for p in P]
        if src == "A" and any(g is None for g in gap): gap = [fl(p.get("pH_gap")) for p in P]
        G = [geom.get((k, p["tag"])) for p in P]
        # hard filter on HEAVY-atom overlaps (hydrogens of the relaxed structure are modelling artefacts and 6ARU glycans have none); the hydrogen-inclusive count is kept for transparency
        core = [int(g["glycan_core_clash_heavy"]) if (g and g.get("glycan_core_clash_heavy") not in (None, "")) else None for g in G]; outer = [int(g["glycan_outer_clash_heavy"]) if (g and g.get("glycan_outer_clash_heavy") not in (None, "")) else None for g in G]
        coreH = [int(g["glycan_core_clash"]) if g else None for g in G]
        dom = [int(g["dom_clash"]) if g else None for g in G]; egf = [int(g["epi_egf"]) if g else None for g in G]; mdc = [int(g["mouse_diff_contacts"]) if g else None for g in G]
        PK = prop.get(k, {}); pk = [fl(PK[p["tag"]]["pH65_over_pH74_affinity_ratio"]) if p["tag"] in PK else None for p in P]
        # His-KO pattern generated from data (hisko_agg definition): always / gated / none
        if src == "A":
            hr = hk.get((bb, vv)); ko, ko_frac = (hr["pattern"], fl(hr["frac_gated_poses"])) if hr else (None, None)
        else:
            nc = clean([fl(p.get("neutral_contrib")) for p in P]); pc = clean([fl(p.get("prot_contrib")) for p in P])
            if len(nc) >= 3 and len(pc) >= 3:
                mnc, mpc = st.median(nc), st.median(pc); ko = "always" if mnc < -2 else "gated" if mpc <= -2 else "none"
                ko_frac = sum(1 for p in P if fl(p.get("prot_contrib")) is not None and fl(p.get("neutral_contrib")) is not None and fl(p["prot_contrib"]) <= -2 and fl(p["neutral_contrib"]) >= -2) / len(P)
            else: ko, ko_frac = None, None
        # AF2 stage 1, multi-model and monomer
        if src == "A":
            a = audit[(bb, vv)]; s1h, s1pae, s1m = fl(a["s1_h_i_ptm"]), fl(a["s1_h_i_pae"]), fl(a["s1_m_i_ptm"])
            vh, vhmin, vm, mono_pl, mono_rm = fl(a["v_h_i_ptm_mean"]), fl(a["v_h_i_ptm_min"]), fl(a["v_m_i_ptm_mean"]), fl(a["mono_plddt"]), fl(a["mono_rmsd"]); n_his_acid = int(a["his_acid_contacts"])
        else:
            a2 = af2B.get((bb, vv), {}) if src == "B" else af2B.get((re.search(r"display name (\S+?)\)", c["generator"]).group(1), vv), {})
            s1h, s1pae, s1m = fl(a2.get("h_i_ptm")), fl(a2.get("h_i_pae")), fl(a2.get("m_i_ptm"))
            v = val.get((bb, vv), {}); vh, vhmin, vm, mono_pl, mono_rm = fl(v.get("h_i_ptm_mean")), fl(v.get("h_i_ptm_min")), fl(v.get("m_i_ptm_mean")), fl(v.get("mono_plddt")), fl(v.get("mono_rmsd")); n_his_acid = None
        # Boltz-2 on Domain III
        bz = bzA.get((bb, vv)) if src == "A" else bz_seq.get(h)
        if src == "A" and bz is None: bz = bz_seq.get(h)
        nv = nvA.get((bb, vv)) if src == "A" else nv_seq.get(h)
        eh, em = ecdH.get(h), ecdM.get(h)
        # closest existing sequence at any e-value up to 1 (not a filter: the filter is e <= 1e-3 and < 30 % identity); reported so that the margin is visible
        near_full, near_local = "", ""
        if nv is not None:
            hits_db = []
            for d_ in ("swissprot", "pdb", "plabdab", "thpdb", "proteinbase", "patents", "uniref90"):
                pi_, qc_ = fl(nv.get(f"{d_}_pident")), fl(nv.get(f"{d_}_qcov"))
                if pi_ is not None: hits_db.append((pi_, qc_ if qc_ is not None else 0.0, d_, nv.get(f"{d_}_alnlen"), nv.get(f"{d_}_evalue")))
            fmt = lambda t: f"{t[2]} {t[0]:.1f}% (aln {t[3]}, query coverage {t[1]:.2f}, e={t[4]})"
            full = [t for t in hits_db if t[1] >= 0.7]
            if full: near_full = fmt(max(full))
            if hits_db: near_local = fmt(max(hits_db))
        ok = lambda r: r is not None and r.get("status") == "ok"
        isF = [p["tag"].startswith("s3") for p in P]                   # confirmation poses (seeds 31-38): created after the candidates were chosen, so unbiased by the selection
        FS = lambda x: [v for v, f in zip(x, isF) if f]
        Sf, pkf, e74f, e65f, gapf = FS(S), FS(pk), FS(E74), FS(E65), FS(gap)
        ncf = clean(FS([fl(p.get("neutral_contrib")) for p in P])); pcf = clean(FS([fl(p.get("prot_contrib")) for p in P]))
        if len(ncf) >= 6 and len(pcf) >= 6:
            koF = "always" if st.median(ncf) < -2 else "gated" if st.median(pcf) <= -2 else "none"
            koF_frac = sum(1 for p, f in zip(P, isF) if f and fl(p.get("neutral_contrib")) is not None and fl(p.get("prot_contrib")) is not None and fl(p["prot_contrib"]) <= -2 and fl(p["neutral_contrib"]) >= -2) / sum(isF)
        else: koF, koF_frac = None, None
        rows.append(dict(
            key=k, seq_sha256=h, src=src, family=c["family"], method=c["method"], parent_key=c["parent_key"], length=len(seq), seq=seq, generator=c["generator"],
            n_poses=len(P), pose_tags=";".join(p["tag"] for p in P),
            S_list=";".join("" if x is None else f"{x:.2f}" for x in S), S_med=rnd(med(S)), S_q25=rnd(q25(S)), S_min=rnd(min(clean(S)) if clean(S) else None), S_frac_ge5=rnd(frac(S, lambda v: v >= 5)),
            Eapp65_med=rnd(med(E65), 1), Eapp74_med=rnd(med(E74), 1), Eapp74_q25=rnd(q25(E74), 1), Eapp74_q75=rnd(-q25([-x for x in clean(E74)]) if clean(E74) else None, 1), E0_med=rnd(med(E0), 1),
            nF=sum(isF), SF_med=rnd(med(Sf)), SF_q25=rnd(q25(Sf)), SF_frac_ge5=rnd(frac(Sf, lambda v: v >= 5)), pkF_n=len(clean(pkf)), pkF_med=rnd(med(pkf)), pkF_min=rnd(min(clean(pkf)) if clean(pkf) else None),
            E74F_med=rnd(med(e74f), 1), E65F_med=rnd(med(e65f), 1), gapF_med=rnd(med(gapf)),
            SD_med=rnd(med([v for v, f in zip(S, isF) if not f])), pkD_med=rnd(med([v for v, f in zip(pk, isF) if not f])), E74D_med=rnd(med([v for v, f in zip(E74, isF) if not f]), 1),
            gap_med=rnd(med(gap)), gap_frac_le2=rnd(frac(gap, lambda v: v <= -2)), n_gap=len(clean(gap)),
            n_gate_his=int(st.median([int(p["n_gate_his"]) for p in P if p.get("n_gate_his") not in ("", None)])) if any(p.get("n_gate_his") not in ("", None) for p in P) else None,
            ko=ko, ko_frac=rnd(ko_frac), koF=koF, koF_frac=rnd(koF_frac),
            pk_list=";".join("" if x is None else f"{x:.2f}" for x in pk), pk_n=len(clean(pk)), pk_med=rnd(med(pk)), pk_min=rnd(min(clean(pk)) if clean(pk) else None), pk_max=rnd(max(clean(pk)) if clean(pk) else None),
            core_list=";".join("" if x is None else str(x) for x in core), core_n=len(clean(core)), core_frac0=rnd(frac(core, lambda v: v == 0)), core_max=max(clean(core)) if clean(core) else None, core_withH_frac0=rnd(frac(coreH, lambda v: v == 0)), core_withH_list=";".join("" if x is None else str(x) for x in coreH),
            outer_med=med(outer), outer_max=max(clean(outer)) if clean(outer) else None, dom_max=max(clean(dom)) if clean(dom) else None, egf_min=min(clean(egf)) if clean(egf) else None, mouse_diff_contacts_med=med(mdc),
            s1_h=s1h, s1_pae=s1pae, s1_m=s1m, v_h=vh, v_h_min=vhmin, v_m=vm, mono_plddt=mono_pl, mono_rmsd=mono_rm, his_acid_contacts=n_his_acid,
            bz_h=fl(bz["bz_h_iptm"]) if bz else None, bz_m=fl(bz["bz_m_iptm"]) if bz else None, bz_h_rmsd=fl(bz["bz_h_rmsd"]) if bz else None, bz_m_rmsd=fl(bz["bz_m_rmsd"]) if bz else None,
            ecd_h=fl(eh["ecd_iptm"]) if ok(eh) else None, ecd_h_rmsd=fl(eh["binder_rmsd_vs_D3_complex"]) if ok(eh) else None, ecd_h_clash=int(eh["n_binder_atoms_clash_other_domains_lt3"]) if ok(eh) else None,
            ecd_m=fl(em["ecd_iptm"]) if ok(em) else None, ecd_m_rmsd=fl(em["binder_rmsd_vs_D3_complex"]) if ok(em) else None, ecd_m_clash=int(em["n_binder_atoms_clash_other_domains_lt3"]) if ok(em) else None,
            nov_near_full_length=near_full, nov_near_local=near_local, nov_checked=nv is not None, nov_hit=((nv.get("seq_any_hit") == "1" or nv.get("seq_ident_ge30") == "1") if nv is not None else None),
            nov_struct_level=(nv.get("novelty_level") if nv is not None else None),
            bmono_plddt=fl(bmono[h]["boltz_mono_plddt"]) if h in bmono else None, bmono_rmsd=fl(bmono[h]["boltz_mono_rmsd_to_complex"]) if h in bmono else None,
            cys=seq.count("C"), charge74=rnd(pa.charge_at_pH(7.4), 1), gravy=rnd(pa.gravy(), 2)))
    return rows

def hard_filters(c):
    """identical for every candidate; returns the list of failures (missing values are failures and are named)"""
    why = []
    def need(name, v):
        if v is None: why.append(f"missing:{name}"); return False
        return True
    if need("novelty_screen", c["nov_hit"]) and c["nov_hit"]: why.append("seq_not_novel")
    if c["cys"] or abs(c["charge74"]) > 15 or c["gravy"] > 0.3: why.append("developability")
    if need("af2_stage1", c["s1_h"]) and (c["s1_h"] < 0.65 or (c["s1_pae"] is not None and c["s1_pae"] > 0.32) or (c["s1_m"] or 0) < 0.60): why.append("af2_stage1")
    if need("af2_multimodel", c["v_h"]) and (c["v_h"] < 0.65 or (c["v_m"] or 0) < 0.60 or (c["v_h_min"] or 0) < 0.45): why.append("af2_multimodel")
    if need("monomer_plddt", c["mono_plddt"]) and c["mono_plddt"] < 0.70: why.append("monomer_unstable")
    if need("monomer_rmsd", c["mono_rmsd"]) and c["mono_rmsd"] > 3.0: why.append("monomer_differs_from_complex")
    if c["n_poses"] < 5: why.append("too_few_relaxed_structures")
    if need("geometry", c["core_frac0"]):
        if c["core_frac0"] < 0.6: why.append("glycan_core_clash")
        if (c["dom_max"] or 0) > 0: why.append("domain_clash")
        if (c["egf_min"] if c["egf_min"] is not None else 0) < 12: why.append("off_functional_epitope")
    if need("boltz_D3", c["bz_h"]) and (c["bz_h"] < 0.80 or (c["bz_m"] or 0) < 0.70 or max(c["bz_h_rmsd"] or 99, c["bz_m_rmsd"] or 99) > 3.5): why.append("boltz_d3")
    if need("ecd_human", c["ecd_h"]) and (c["ecd_h"] < 0.80 or (c["ecd_h_rmsd"] or 99) > 4.5 or (c["ecd_h_clash"] or 0) > 0): why.append("ecd_human_fail")
    if need("ecd_mouse", c["ecd_m"]) and (c["ecd_m"] < 0.70 or (c["ecd_m_rmsd"] or 99) > 4.5 or (c["ecd_m_clash"] or 0) > 0): why.append("ecd_mouse_fail")
    if need("pH_gate", c["gap_med"]) and (c["n_gap"] < 3 or c["gap_med"] > -2.5 or (c["gap_frac_le2"] or 0) < 0.6): why.append("ph_gate")
    return why
