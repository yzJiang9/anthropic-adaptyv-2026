#!/usr/bin/env python3
"""Stage-1 hygiene for route C (RFdiffusion3 + ProteinMPNN) -- the same sequence/format gates as screen_candidates.py (thresholds are READ from that file, one source of truth).

    screen_route_c.py --runs runs/R3P1_* --out analysis/screen_R3P1.tsv [--novelty merged.csv] [--prescreen-report report.csv]
    screen_route_c.py --runs runs/R3P1_* --emit-novelty-input runs/N005_R3P1/in.csv            (name,seq; name = candidate_id with ':' -> '_')

Differences from the BoltzGen screen (deliberate): the RFD3/MPNN structure is a BACKBONE-ONLY design model, not a complex refold, so the geometric gates (no_peptide_contact, beta2m_reader)
are NOT applied here -- backbone-contact columns are carried as descriptive `bb_*` columns only. Geometry gates are applied later, on the Boltz-2 G12D prediction of each sequence.
Hygiene flags: duplicate, unknown_residue, cysteine, target_copy, low_complexity, homopolymer, target_altered; with --novelty also prior_art_gt70 / novelty_not_run (class-aware, scripts/novelty_gate.py).
"""
import argparse, ast, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_complex as AC, pmhc_checks as C, novelty_gate as NG


def thresholds():
    src = (ROOT / "scripts/screen_candidates.py").read_text()
    m = re.search(r"^THRESH\s*=\s*(dict\(.*\))\s*$", src, re.M)
    assert m, "THRESH definition not found in screen_candidates.py"
    call = ast.parse(m.group(1), mode="eval").body
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def load(runs):
    parts = []
    for r in runs:
        p = Path(r) / "binders_rfd3_all.tsv"
        if not (Path(r) / "job1/DONE.json").exists() and not any(Path(r).glob("job*/DONE.json")): print(f"SKIP {r}: no DONE.json"); continue
        if not p.exists(): print(f"SKIP {r}: no binders_rfd3_all.tsv"); continue
        d = pd.read_csv(p, sep="\t"); d["run"] = Path(r).name; d["candidate_id"] = d["run"] + ":" + d["name"].astype(str); parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out"); ap.add_argument("--novelty"); ap.add_argument("--prescreen-report"); ap.add_argument("--emit-novelty-input")
    a = ap.parse_args(); T = thresholds(); m = load(a.runs)
    if m.empty: sys.exit("no completed runs")
    ok = m[m["status"] == "ok"].copy(); print(f"{len(m)} rows from {m.run.nunique()} runs; status ok {len(ok)}")
    if a.emit_novelty_input:
        u = ok.drop_duplicates("sequence"); Path(a.emit_novelty_input).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"name": u["candidate_id"].str.replace(":", "_"), "seq": u["sequence"]}).to_csv(a.emit_novelty_input, index=False); print("wrote", a.emit_novelty_input, len(u)); return
    man = C.load_manifest()["assay_construct"]; tseq = {"B2M": man["B2M"]["sequence"], "HLA": man["HLA"]["sequence"]}
    nov = pd.read_csv(a.novelty).set_index("name") if a.novelty else None; psr = pd.read_csv(a.prescreen_report).set_index("id") if a.prescreen_report else None
    seen, rows = {}, []
    for _, r in ok.iterrows():
        seq = r["sequence"]; f = AC.seq_features(seq); sim = AC.target_similarity(seq, tseq); flags = []
        if seq in seen: flags.append("duplicate")
        else: seen[seq] = r["candidate_id"]
        if f["n_unknown"]: flags.append("unknown_residue")
        if f["n_cys"]: flags.append("cysteine")
        if any(v["identity"] >= T["copy_identity"] and v["binder_cover"] >= T["copy_cover"] for v in sim.values()): flags.append("target_copy")
        if f["max_single_aa_frac"] > T["low_complexity_single_aa"] or f["min_window12_entropy"] < T["low_complexity_entropy"]: flags.append("low_complexity")
        if f["longest_homopolymer"] > T["max_homopolymer"]: flags.append("homopolymer")
        if str(r.get("target_integrity", "ok")) != "ok": flags.append("target_altered")
        row = dict(candidate_id=r["candidate_id"], run=r["run"], route="C_rfd3", target_state=r["target_state"], seed=r["rfd3_seed"], parent_backbone=r["parent_backbone"], length=f["length"],
                   mean_kyte_doolittle=f["mean_kyte_doolittle"], net_charge_ph7=f["net_charge_ph7"], max_single_aa_frac=f["max_single_aa_frac"], min_window12_entropy=f["min_window12_entropy"],
                   B2M_identity=sim["B2M"]["identity"], B2M_cover=sim["B2M"]["binder_cover"], HLA_identity=sim["HLA"]["identity"], HLA_cover=sim["HLA"]["binder_cover"],
                   **{k: r.get(k) for k in ("bb_contacts_PEPTIDE", "bb_contacts_HLA", "bb_contacts_B2M", "bb_peptide_positions", "bb_dSASA_PEPTIDE")}, sequence=seq)
        if nov is not None:
            k = r["candidate_id"].replace(":", "_")
            if k not in nov.index: flags.append("novelty_not_run")
            else:
                mp = nov.loc[k, "seq_max_pident"]; mp = 0.0 if pd.isna(mp) else float(mp); row["seq_max_pident"] = mp; row["seq_best_db"] = nov.loc[k, "seq_best_db"]
                bname = "c" + hashlib.sha256(seq.encode()).hexdigest()[:8]; pcat = psr.loc[bname, "category"] if (psr is not None and bname in psr.index) else None
                cls, why = NG.class_status(seq, pcat); gate = NG.sequence_gate(mp, cls); row["molecule_class_status"] = cls; row["class_reason"] = why; flags += gate["flags"]
                if gate["caution"]: row["novelty_caution_30_70"] = True
        row["flags"] = ";".join(flags); row["stage1_pass"] = not flags; rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(a.out, sep="\t", index=False); Path(a.out).with_suffix(".thresholds.json").write_text(json.dumps(T, indent=1))
    print("flag counts:", dict(Counter(x for s in d["flags"] for x in s.split(";") if x)), "| stage1_pass:", int(d.stage1_pass.sum()), "of", len(d), "| thresholds:", T)
    print(d.groupby(["target_state"]).agg(n=("candidate_id", "size"), stage1=("stage1_pass", "sum")).to_string())


if __name__ == "__main__": main()
