#!/usr/bin/env python
"""D2 step 1: evidence completion for the independent-backbone candidates.

Writes
  tables/indep_family_checks.tsv        one row per candidate design: provenance, AF2 human/mouse per model,
                                        ESMFold-vs-AF2 fold check, interface SASA, Boltz seed support,
                                        His/Cys content, developability flags, criterion (i)-(vi) booleans
  tables/indep_family_independence.tsv  one row per structure pair: US-align TM-scores + sequence identity

usage:
  indep_checks.py --ids work/redesign/indep/parents_ids.txt [--refs tnf_db5e518eb906,tnf_53fc93d7102e,tnf_d36de8bb58d8]
                  [--novelty novelty/af2strong_outside/novelty_summary.tsv] [--out-prefix tables/indep_family]
Everything is read-only apart from the two output tables and work/redesign/indep/.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/redesign")
sys.path.insert(0, f"{PROJ}/scripts/quality")
import indep_common as ic                                  # noqa: E402
import structure_index as si                               # noqa: E402

WORK = f"{PROJ}/work/redesign/indep"
ESM_DIRS = [f"{PROJ}/novelty/af2strong_outside/work/esm", f"{PROJ}/novelty/triage2/work/esm",
            f"{PROJ}/novelty/d36_fullscreen/work/esm", f"{PROJ}/novelty/research_set_v2rs5/work/esm",
            f"{PROJ}/novelty/research_set_v2rs4_fix/work/esm"]


def load_boltz():
    rows = []
    for f in sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv")):
        b = os.path.basename(f)
        if any(k in b for k in ("cal1", "cal2")):
            continue
        d = pd.read_csv(f, sep="\t")
        d["seed"] = 1
        m = re.search(r"zseed(\d+)", b)
        if m:
            d["seed"] = int(m.group(1))
        d["source_table"] = b
        rows.append(d)
    d = pd.concat(rows, ignore_index=True, sort=False)
    d = d[d.design_id.astype(str).str.startswith("tnf_")]
    d = d.drop_duplicates(["design_id", "species", "seed", "prediction"])
    return (d.groupby(["design_id", "species", "seed"])
             .agg(ipsae=("ipsae_binder_to_target", "mean"), ipae=("interface_pae_median", "mean"),
                  iptm=("iptm", "mean"), tables=("source_table", lambda s: ";".join(sorted(set(s)))))
             .reset_index())


def esm_pdb(did):
    for d in ESM_DIRS:
        p = f"{d}/{did}.pdb"
        if os.path.exists(p):
            return p
    hits = sorted(glob.glob(f"{PROJ}/novelty/*/work/esm/{did}.pdb"))
    return hits[0] if hits else ""


def esm_plddt(pdb):
    """ESMFold writes pLDDT (0-100) into the B-factor column; mean over CA"""
    vals = []
    for ln in open(pdb):
        if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
            try:
                vals.append(float(ln[60:66]))
            except ValueError:
                pass
    return float(np.mean(vals)) if vals else float("nan")


def fold_check(did, af2_paths):
    """ESMFold monomer vs AF2 complex binder chain: CA RMSD after optimal superposition (common resnums)"""
    p = esm_pdb(did)
    out = dict(esm_pdb=os.path.relpath(p, PROJ) if p else "", esm_mean_plddt=float("nan"))
    if not p:
        return out
    out["esm_mean_plddt"] = round(esm_plddt(p), 2)
    em = ic.read_model(p)
    ech = [c.name for c in em][0]
    E = ic.ca_coords(em, ech)
    for lab, cif in af2_paths.items():
        if not cif or not os.path.exists(cif):
            continue
        A = ic.ca_coords(ic.read_model(cif), "Z")
        common = sorted(set(E) & set(A))
        if len(common) < 20:
            continue
        out[f"esm_vs_{lab}_ca_rmsd_A"] = round(ic.kabsch_rmsd(np.array([E[i] for i in common]),
                                                              np.array([A[i] for i in common])), 3)
        out[f"esm_vs_{lab}_n_res"] = len(common)
    r = [v for k, v in out.items() if k.startswith("esm_vs_") and k.endswith("_ca_rmsd_A")]
    out["esm_vs_af2_ca_rmsd_min_A"] = round(min(r), 3) if r else float("nan")
    out["esm_vs_af2_ca_rmsd_max_A"] = round(max(r), 3) if r else float("nan")
    return out


def interface_sasa(cif, binder="Z", targets=("A", "B", "C")):
    """buried SASA on complex formation, computed from the SAME coordinates (binder/target cut out of the complex)"""
    m = ic.read_model(cif)
    present = [c.name for c in m]
    tg = tuple(t for t in targets if t in present)
    cplx = ic.residue_sasa(m, (binder,) + tg)
    b_free = ic.residue_sasa(m, (binder,))
    t_free = ic.residue_sasa(m, tg)
    sb_c = sum(v["total"] for k, v in cplx.items() if k[0] == binder)
    st_c = sum(v["total"] for k, v in cplx.items() if k[0] != binder)
    sb_f = sum(v["total"] for v in b_free.values())
    st_f = sum(v["total"] for v in t_free.values())
    return dict(bsa_total_A2=round((sb_f - sb_c) + (st_f - st_c), 1),
                bsa_binder_side_A2=round(sb_f - sb_c, 1),
                binder_sasa_free_A2=round(sb_f, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=f"{WORK}/parents_ids.txt")
    ap.add_argument("--refs", default="tnf_db5e518eb906,tnf_53fc93d7102e,tnf_d36de8bb58d8")
    ap.add_argument("--novelty", default=f"{PROJ}/novelty/af2strong_outside/novelty_summary.tsv")
    ap.add_argument("--out-prefix", default=f"{PROJ}/tables/indep_family")
    a = ap.parse_args()

    ids = [l.strip() for l in open(a.ids) if l.strip()]
    refs = [x for x in a.refs.split(",") if x]
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    af2 = pd.DataFrame(si.af2_for(ids + refs))
    bz = load_boltz()
    os.makedirs(f"{WORK}/binders", exist_ok=True)

    # developability (own output path; the shared table is not touched)
    dev_out = f"{WORK}/developability_indep.tsv"
    import subprocess
    idf = f"{WORK}/ids_for_dev.txt"
    open(idf, "w").write("\n".join(ids + refs) + "\n")
    subprocess.run([f"{PROJ}/environment/venv_analysis/bin/python", f"{PROJ}/scripts/campaign/developability.py",
                    "--ids", idf, "--out", dev_out], capture_output=True, text=True)
    dev = pd.read_csv(dev_out, sep="\t").set_index("design_id") if os.path.exists(dev_out) else pd.DataFrame()

    nov = pd.DataFrame()
    if os.path.exists(a.novelty):
        nov = pd.read_csv(a.novelty, sep="\t", dtype=str).drop_duplicates("design_id").set_index("design_id")

    rows, binder_pdbs = [], {}
    for did in ids + refs:
        seq = reg.at[did, "sequence"]
        r = dict(design_id=did, sequence=seq, length=len(seq), role=("candidate" if did in ids else "d36_reference"),
                 generator=reg.at[did, "generator"], generator_version=reg.at[did, "generator_version"],
                 run_tag=reg.at[did, "run_tag"], spec_name=reg.at[did, "spec_name"],
                 epitope_id=reg.at[did, "epitope_id"], groove=reg.at[did, "groove"], crop=reg.at[did, "crop"],
                 target_species_generation=reg.at[did, "target_species_generation"],
                 parent_id=reg.at[did, "parent_id"] or "NONE",
                 de_novo=bool(reg.at[did, "generator"] in ("boltzgen", "proteinmpnn_soluble_redesign",
                                                           "h73_panel", "ph_panel", "redesign_v4")),
                 his_count=seq.count("H"), cys_count=seq.count("C"))
        af = af2[af2.design_id == did]
        paths = {}
        for sp, lab in (("human", "h"), ("mouse", "m")):
            for k in (1, 2):
                g = af[(af.species == sp) & (af.source == f"af2_m{k}")]
                if len(g):
                    r[f"af2_{lab}_ipsae_m{k}"] = round(float(g.iloc[0].ipsae), 4)
                    r[f"af2_{lab}_ipae_m{k}"] = round(float(g.iloc[0].ipae), 2)
                    paths[f"{sp}_m{k}"] = g.iloc[0].path
            v = [r.get(f"af2_{lab}_ipsae_m{k}") for k in (1, 2)]
            p = [r.get(f"af2_{lab}_ipae_m{k}") for k in (1, 2)]
            r[f"af2_{lab}_n_models"] = sum(x is not None for x in v)
            if all(x is not None for x in v):
                r[f"af2_{lab}_ipsae_min"] = min(v)
                r[f"af2_{lab}_ipae_mean"] = round(float(np.mean(p)), 2)
        # fold check vs the two human AF2 models
        r.update(fold_check(did, {k: v for k, v in paths.items() if k.startswith("human")}))
        # interface SASA on the better human AF2 model
        best = max([k for k in paths if k.startswith("human")],
                   key=lambda k: r.get(f"af2_h_ipsae_m{k[-1]}", -1), default=None)
        if best:
            r["sasa_structure"] = os.path.relpath(paths[best], PROJ)
            try:
                r.update(interface_sasa(paths[best]))
            except Exception as e:
                r["sasa_error"] = str(e)[:100]
            ic.write_chain_pdb(paths[best], "Z", f"{WORK}/binders/{did}__af2.pdb")
            binder_pdbs[did] = f"{WORK}/binders/{did}__af2.pdb"
        # d36 root: AF2 is unreliable (ipSAE 0 / iPAE 25) -> also keep the Boltz seed-1 binder backbone
        bzp = [x for x in si.boltz_for([did], ("human",)) if x["seed"] == 1]
        if bzp:
            ic.write_chain_pdb(bzp[0]["path"], "Z", f"{WORK}/binders/{did}__boltz1.pdb")
            binder_pdbs.setdefault(f"{did}#boltz1", f"{WORK}/binders/{did}__boltz1.pdb")
            if did not in binder_pdbs:
                binder_pdbs[did] = f"{WORK}/binders/{did}__boltz1.pdb"
        # Boltz seeds
        for sp, lab in (("human", "h"), ("mouse", "m")):
            g = bz[(bz.design_id == did) & (bz.species == sp)].sort_values("seed")
            r[f"boltz_{lab}_seeds"] = ";".join(str(int(s)) for s in g.seed)
            r[f"boltz_{lab}_n_runs"] = len(g)
            if len(g):
                r[f"boltz_{lab}_ipsae_min"] = round(float(g.ipsae.min()), 4)
                r[f"boltz_{lab}_ipsae_median"] = round(float(g.ipsae.median()), 4)
                r[f"boltz_{lab}_n_ge_0.30"] = int((g.ipsae >= 0.30).sum())
                r[f"boltz_{lab}_seeds_below_0.30"] = ";".join(str(int(s)) for s in g[g.ipsae < 0.30].seed)
                r[f"boltz_{lab}_ipsae_by_seed"] = ";".join(f"{int(s)}:{v:.3f}" for s, v in zip(g.seed, g.ipsae))
        # developability
        if did in getattr(dev, "index", []):
            for c in ("has_cys", "his_tag_mimic", "nglyc_sequon", "longest_low_complexity_run",
                      "max_kd_window19", "net_charge_pH7p4", "net_charge_pH6p0", "pI",
                      "deamidation_NG", "isomerization_DG"):
                if c in dev.columns:
                    r[f"dev_{c}"] = dev.at[did, c]
        # novelty
        if did in getattr(nov, "index", []):
            for c in nov.columns:
                if any(k in c for k in ("level", "ident", "tm", "closest", "hit", "struct", "seq")):
                    r[f"nov_{c}"] = nov.at[did, c]
        rows.append(r)

    df = pd.DataFrame(rows)

    # ---------------- criteria (i), (iv), (v), (vi) of D2_selection_preregistration.md part 1
    def g(col, i, default=np.nan):
        return df[col].iloc[i] if col in df.columns else default

    df["crit_i_af2"] = ((df.get("af2_h_ipsae_min", pd.Series(np.nan, index=df.index)) >= 0.65)
                        & (df.get("af2_h_ipae_mean", pd.Series(np.nan, index=df.index)) <= 7)
                        & (df.get("af2_m_ipsae_min", pd.Series(np.nan, index=df.index)) >= 0.65))
    df["crit_iv_fold"] = df.get("esm_vs_af2_ca_rmsd_min_A", pd.Series(np.nan, index=df.index)) <= 1.5
    df["crit_v_boltz_human"] = df.get("boltz_h_n_ge_0.30", pd.Series(0, index=df.index)).fillna(0) >= 4
    hard = pd.Series(False, index=df.index)
    for c, bad in (("dev_has_cys", True), ("dev_his_tag_mimic", True), ("dev_nglyc_sequon", True)):
        if c in df.columns:
            hard |= df[c].astype(str).str.lower().isin(["true", "1"])
    if "dev_longest_low_complexity_run" in df.columns:
        hard |= pd.to_numeric(df.dev_longest_low_complexity_run, errors="coerce").fillna(0) > 22
    hard |= ~df.length.between(70, 100)
    df["crit_vi_developability_ok"] = ~hard
    df["checks_utc"] = ic.utc()
    ic.atomic_write_tsv(df, f"{a.out_prefix}_checks.tsv")
    print(f"wrote {a.out_prefix}_checks.tsv  ({len(df)} rows)")

    # ---------------- independence: US-align over binder backbones + sequence identity
    keys = sorted(binder_pdbs)
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            d1, d2 = k1.split("#")[0], k2.split("#")[0]
            if d1 == d2:
                continue
            t = ic.tm_score(binder_pdbs[k1], binder_pdbs[k2])
            si_ = ic.seq_identity(reg.at[d1, "sequence"], reg.at[d2, "sequence"])
            pairs.append(dict(struct_a=k1, struct_b=k2, design_a=d1, design_b=d2,
                              role_a=("candidate" if d1 in ids else "d36_reference"),
                              role_b=("candidate" if d2 in ids else "d36_reference"),
                              pdb_a=os.path.relpath(binder_pdbs[k1], PROJ),
                              pdb_b=os.path.relpath(binder_pdbs[k2], PROJ),
                              tm_norm_a=t.get("tm1"), tm_norm_b=t.get("tm2"), tm_max=t.get("tm_max"),
                              tm_min=t.get("tm_min"), usalign_rmsd_A=t.get("rmsd"),
                              seq_id_pct_of_shorter=si_["pct_of_shorter"],
                              seq_identities=si_["identities"], seq_aligned=si_["aligned"],
                              error=t.get("error", ""), tool="USalign 20260527", utc=ic.utc()))
    pp = pd.DataFrame(pairs)
    ic.atomic_write_tsv(pp, f"{a.out_prefix}_independence.tsv")
    print(f"wrote {a.out_prefix}_independence.tsv  ({len(pp)} pairs)")
    if len(pp):
        pd.set_option("display.width", 220)
        print(pp[["design_a", "design_b", "tm_max", "tm_min", "seq_id_pct_of_shorter"]].to_string(index=False))


if __name__ == "__main__":
    main()
