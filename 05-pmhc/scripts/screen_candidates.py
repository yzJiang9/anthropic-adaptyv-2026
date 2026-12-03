#!/usr/bin/env python3
"""Stage-1 hygiene + geometry screen over BoltzGen runs.

    screen_candidates.py --manifests analysis/manifest_W1_*.tsv [analysis/manifest_R001.tsv] --out analysis/screen_W1.tsv

For every design (all rows of all_designs_metrics, not only BoltzGen's final set):
  1. exact-duplicate sequences are collapsed (first occurrence kept, duplicates listed);
  2. format / hygiene flags: unknown residue, cysteine, target-copy (>= 50 % identity over >= 50 % of the binder to HLA/beta2m), low complexity
     (max single-residue fraction > 0.4 or min 12-mer entropy < 1.5 bits), homopolymer run >= 6;
  3. geometry on BoltzGen's complex refold (`refold_cif`; chain roles from sequences): contacts per target chain, dSASA, peptide positions touched,
     Asp/Gly6 side-chain contact.  Geometry is DESCRIPTIVE; the only geometric gates are `no_peptide_contact` and `beta2m_reader` (see THRESH).
Gate thresholds are internal conventions (not official rules) and are printed with their pass counts; the raw columns stay in the output.
Failures are recorded with a reason (never dropped silently) and `stage1_pass` = no hygiene flag and no geometric gate failed.
"""
import argparse, json, re, sys, hashlib
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_complex as AC, pmhc_checks as C
import novelty_gate as NG   # class-aware novelty rule (D-025)

THRESH = dict(min_peptide_contact_pairs=20, max_b2m_contact_pairs=50, low_complexity_single_aa=0.4, low_complexity_entropy=1.5, max_homopolymer=5, copy_identity=0.5, copy_cover=0.5)
ap = argparse.ArgumentParser(); ap.add_argument("--manifests", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--novelty", help="merged table of scripts/r3_novelty.py (columns name, seq_max_pident, seq_ident_ge30); name = candidate_id with ':' -> '_'")
ap.add_argument("--prescreen-report", help="binder-prescreen report.csv (columns id, category) used to type the molecule class; without it every design is treated as a non-antibody BoltzGen design")
a = ap.parse_args()
m = pd.concat([pd.read_csv(p, sep="\t").assign(manifest=Path(p).name) for p in a.manifests], ignore_index=True)
m["run"] = m["candidate_id"].str.split(":").str[0]; m["design"] = m["candidate_id"].str.split(":").str[1]
quar = {r for r in m["run"].unique() if (ROOT / "runs" / r / "QUARANTINED.json").exists()}
if quar:
    print("EXCLUDED quarantined runs:", sorted(quar)); m = m[~m["run"].isin(quar)].reset_index(drop=True)
n_all = len(m)
m["dup_of"] = ""
first = {}
for i, r in m.iterrows():
    k = r["sequence"]
    if k in first: m.at[i, "dup_of"] = m.at[first[k], "candidate_id"]
    else: first[k] = i
man = C.load_manifest()["assay_construct"]; tseq = {"B2M": man["B2M"]["sequence"], "HLA": man["HLA"]["sequence"]}
nov = pd.read_csv(a.novelty).set_index("name") if a.novelty else None
psr = pd.read_csv(a.prescreen_report).set_index("id") if a.prescreen_report else None
rows = []
for i, r in m.iterrows():
    seq = r["sequence"]; f = AC.seq_features(seq); sim = AC.target_similarity(seq, tseq)
    flags = []
    if r["dup_of"]: flags.append("duplicate")
    if f["n_unknown"]: flags.append("unknown_residue")
    if f["n_cys"]: flags.append("cysteine")
    if any(v["identity"] >= THRESH["copy_identity"] and v["binder_cover"] >= THRESH["copy_cover"] for v in sim.values()): flags.append("target_copy")
    if f["max_single_aa_frac"] > THRESH["low_complexity_single_aa"] or f["min_window12_entropy"] < THRESH["low_complexity_entropy"]: flags.append("low_complexity")
    if f["longest_homopolymer"] > THRESH["max_homopolymer"]: flags.append("homopolymer")
    row = dict(candidate_id=r["candidate_id"], run=r["run"], route=r["route"], target_state=r["target_state"], seed=r["seed"], length=f["length"], mean_kyte_doolittle=f["mean_kyte_doolittle"],
               net_charge_ph7=f["net_charge_ph7"], max_single_aa_frac=f["max_single_aa_frac"], min_window12_entropy=f["min_window12_entropy"],
               B2M_identity=sim["B2M"]["identity"], B2M_cover=sim["B2M"]["binder_cover"], HLA_identity=sim["HLA"]["identity"], HLA_cover=sim["HLA"]["binder_cover"],
               boltzgen_pass_filters=r["boltzgen_pass_filters"], design_to_target_iptm=r["design_to_target_iptm"], complex_refold_bb_rmsd_design=r["complex_refold_bb_rmsd_design"], sequence=seq)
    cif = ROOT / "runs" / r["run"] / "out/intermediate_designs_inverse_folded/refold_cif" / f"{r['design']}.cif"
    if cif.exists() and not any(x in flags for x in ("duplicate", "unknown_residue")):
        integ = C.check_target_integrity(cif, "G12D")      # the target must still be the assay construct (peptide exactly the 10-mer)
        if integ:
            flags.append("target_altered"); row["integrity_problems"] = " | ".join(integ)[:200]
        try:
            ident = C.structure_roles(cif); b = [c for c, x in ident.items() if x == "BINDER"][0]
            g = AC.analyze(cif, None, None, b, {c: x for c, x in ident.items() if x != "BINDER"})
            for k in ("contact_pairs_HLA", "contact_pairs_B2M", "contact_pairs_PEPTIDE", "contact_share_PEPTIDE", "dSASA_binder_HLA", "dSASA_binder_B2M", "dSASA_binder_PEPTIDE", "pos6_residue",
                      "pos6_min_dist_sidechain", "binder_contacts_pos6_sidechain", "binder_plddt_mean"):
                row[k] = g.get(k)
            row["peptide_positions_in_contact"] = ",".join(map(str, g["peptide_positions_in_contact"])) if g.get("peptide_positions_in_contact") else ""
            if "target_altered" not in flags and (row.get("contact_pairs_PEPTIDE") or 0) < THRESH["min_peptide_contact_pairs"]: flags.append("no_peptide_contact")
            if (row.get("contact_pairs_B2M") or 0) > THRESH["max_b2m_contact_pairs"]: flags.append("beta2m_reader")
        except Exception as e:  # recorded
            flags.append(f"geometry_failed:{type(e).__name__}")
    elif not cif.exists():
        flags.append("no_refold_structure")
    if nov is not None:
        k = r["candidate_id"].replace(":", "_")
        if k not in nov.index: flags.append("novelty_not_run")
        else:
            mp = nov.loc[k, "seq_max_pident"]; mp = 0.0 if pd.isna(mp) else float(mp); row["seq_max_pident"] = mp; row["seq_best_db"] = nov.loc[k, "seq_best_db"]
            bname = "c" + hashlib.sha256(seq.encode()).hexdigest()[:8]    # public binder id used in provenance tables / prescreen reports ('c' + first 8 hex of sha256(sequence))
            pcat = psr.loc[bname, "category"] if (psr is not None and bname in psr.index) else None
            cls, cls_why = NG.class_status(seq, pcat); gate = NG.sequence_gate(mp, cls); row["molecule_class_status"] = cls; row["class_reason"] = cls_why
            flags += gate["flags"]                                          # non-antibody: prior_art_gt70 (level 2 by sequence alone, hard exclusion);
            if gate["caution"]: row["novelty_caution_30_70"] = True         # antibody_like / class_unresolved: no 70 % cut, no pass -> blocked until the right rule is run
    row["flags"] = ";".join(flags); row["stage1_pass"] = not flags
    rows.append(row)
d = pd.DataFrame(rows)
d.to_csv(a.out, sep="\t", index=False)
print(f"{n_all} designs from {len(a.manifests)} manifests; exact duplicates={int((m.dup_of != '').sum())}")
from collections import Counter
cnt = Counter(f for x in d["flags"] for f in x.split(";") if f)
print("flag counts:", dict(cnt)); print("stage1_pass:", int(d.stage1_pass.sum()), "of", len(d), "| thresholds:", THRESH)
print(d.groupby(["route", "target_state"]).agg(n=("candidate_id", "size"), stage1=("stage1_pass", "sum"), boltzgen_pass=("boltzgen_pass_filters", "sum")).to_string())
(Path(a.out).with_suffix(".thresholds.json")).write_text(json.dumps(THRESH, indent=1))
