#!/usr/bin/env python
"""tables/shortlist_novelty.tsv : per-design novelty evidence rebuilt from the RAW search outputs of a run of scripts/shortlist/run_novelty_shortlist.sh
(independent re-implementation of the scoring of novelty_screen.py merge, cross-checked against the pipeline's own novelty_full.csv).

Per design:
  * best hit of every sequence database (accession, identity %, aligned length, query / target coverage, e-value, bits, 'significant' = e <= 1e-3, identity over the QUERY length
    = identical residues / query length) -- best = lowest e-value among all hits with e <= 1 of the union of the searches (see novelty_screen.py header, fix S1);
  * maximum identity among SIGNIFICANT hits (the quantity the pipeline rule uses) for two scopes:
        official scope = Swiss-Prot, PDB seqres, PLAbDab, THPdb, EBI patents, Proteinbase  (blog databases + Proteinbase, as required by the track definition)
        all scope      = official scope + tnf_known (known TNF binders / designs) + UniRef90 (DIAMOND)
  * structure: for each structure source (cplx = binder chain of the best AF2 human complex, esm = ESMFold monomer) and database (Foldseek PDB100, AFDB Swiss-Prot):
        best hit by query-normalised TM-score (accession, qTM, tTM, coverage, aligned length), fractions of residues in domains matching at TM >= 0.5 / >= 0.8, level;
        the same with the mutual TM = min(qTM, tTM); overall best hit and levels (max over sources and databases = the stricter one)
  * levels (blog thresholds, Adaptyv scale 1-4) with the pipeline rule, the submit-form wording, the strictest of both, and the mutual-TM variant
  * pass flags for the track standard (identity <= 30 % AND structural similarity below moderate) and for selection rule G8 (identity <= 30 % AND structural level not high)
Foldseek's 'rmsd' column is not reported (not in Angstrom in alignment-type 1 mode).  All numbers come from saved files; nothing is tuned.

usage: build_novelty_table.py [--run novelty/research_set_v1/shortlist_run] [--out tables/shortlist_novelty.tsv]
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROJ, research_ids

SEQ_COLS = "query,target,pident,alnlen,qcov,tcov,evalue,bits,qstart,qend,tstart,tend,theader".split(",")
FS_COLS = "query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader".split(",")
SEQ_DBS = ["swissprot", "pdb", "plabdab", "thpdb", "proteinbase", "tnf_known", "patents", "uniref90"]
OFFICIAL = ["swissprot", "pdb", "plabdab", "thpdb", "patents", "proteinbase"]
E_SIG = 1e-3
LV = {"low": 0, "moderate": 1, "high": 2}
LVN = {v: k for k, v in LV.items()}


def f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def read_tsv(path, cols):
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for l in fh:
            p = l.rstrip("\n").split("\t")
            if len(p) < len(cols) - 1:
                continue
            p += [""] * (len(cols) - len(p))
            yield dict(zip(cols, p))


def struct_level(dom05, dom08, rule):
    thr_high = 0.70 if rule == "blog" else 0.50
    if dom08 >= thr_high:
        return "high"
    if dom05 > 0.70:
        return "moderate"
    return "low"


def novelty_level(seq_id, sl):
    s = LV[sl]
    if seq_id > 0.70 and s >= 1:
        return 1
    if seq_id > 0.70 or s == 2 or (seq_id > 0.30 and s >= 1):
        return 2
    if seq_id > 0.30 or s == 1:
        return 3
    return 4


def novelty_level_form(seq_id, sl):
    s = LV[sl]
    hi, mod = seq_id > 0.70, 0.50 < seq_id <= 0.70
    if hi and s == 2:
        return 1
    if hi or s == 2 or (mod and s >= 1):
        return 2
    if mod or s == 1:
        return 3
    return 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{PROJ}/novelty/research_set_v1/shortlist_run")
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--out", default=f"{PROJ}/tables/shortlist_novelty.tsv")
    ap.add_argument("--hits-out", default=None, help="long table of all sequence hits (default <run>/hits_seq_all.tsv)")
    a = ap.parse_args()
    W = f"{a.run}/work"
    ids = research_ids(a.ids)
    prep = pd.read_csv(f"{W}/prep.csv").set_index("name")
    seqlen = {d: int(prep.at[d, "length"]) for d in ids}
    ver = pd.read_csv(f"{PROJ}/novelty/db/db_versions.tsv", sep="\t").set_index("db")
    scope_json = json.load(open(f"{a.run}/scope.json")) if os.path.exists(f"{a.run}/scope.json") else {}
    full = pd.read_csv(f"{a.run}/novelty_full.csv").set_index("name") if os.path.exists(f"{a.run}/novelty_full.csv") else pd.DataFrame()
    # ------------------------------------------------------------------ sequence hits (union of prefilter / exhaustive)
    hits = {}                                                                    # db -> query -> target -> hit
    long_rows = []
    for db in SEQ_DBS:
        by = defaultdict(dict)
        for path, mode in ((f"{W}/seq/{db}.tsv", "prefilter" if db != "uniref90" else "diamond_sensitive"), (f"{W}/seq/{db}.exh.tsv", "exhaustive")):
            for h in read_tsv(path, SEQ_COLS):
                for k in ("pident", "alnlen", "qcov", "tcov", "evalue", "bits"):
                    h[k] = f(h[k])
                h["mode"] = mode
                cur = by[h["query"]].get(h["target"])
                if cur is None or h["evalue"] < cur["evalue"]:
                    by[h["query"]][h["target"]] = h
        hits[db] = by
        for q, t in by.items():
            for h in t.values():
                long_rows.append(dict(design_id=q, db=db, target=h["target"], pident=h["pident"], alnlen=int(h["alnlen"]), qcov=h["qcov"], tcov=h["tcov"], evalue=h["evalue"], bits=h["bits"],
                                      significant=int(h["evalue"] <= E_SIG), search_mode=h["mode"], description=h["theader"][:140]))
    have = {db: os.path.exists(f"{W}/seq/{db}.tsv") for db in SEQ_DBS}
    # ------------------------------------------------------------------ structure hits
    units = {}
    for src in ("cplx", "esm"):
        for fp in glob.glob(f"{W}/struct/units_{src}.*.csv"):
            for r in csv.DictReader(open(fp)):
                units[(src, r["unit"])] = r
    shits = {}
    for src in ("cplx", "esm"):
        for db in ("pdb", "afsp"):
            by = defaultdict(list)
            for fp in sorted(glob.glob(f"{W}/struct/{src}__{db}.*.tsv")):
                for h in read_tsv(fp, FS_COLS):
                    for k in ("qtmscore", "ttmscore", "alntmscore", "qcov", "tcov", "alnlen", "fident", "evalue", "bits"):
                        h[k] = f(h[k])
                    by[h["query"]].append(h)
            shits[(src, db)] = by
    srcs = [s for s in ("cplx", "esm") if any(shits[(s, d)] for d in ("pdb", "afsp")) or any(k[0] == s for k in units)]
    rows = []
    for d in ids:
        L = seqlen[d]
        r = dict(design_id=d, length=L)
        # ---- sequence
        best_sig = {}
        for db in SEQ_DBS:
            if not have[db]:
                r[f"{db}_acc"] = "NOT_SEARCHED"
                continue
            hs = list(hits[db].get(d, {}).values())
            sig = [h for h in hs if h["evalue"] <= E_SIG]
            if hs:
                b = min(hs, key=lambda h: (h["evalue"], -h["bits"]))
                nid = round(b["pident"] / 100 * b["alnlen"])
                r.update({f"{db}_acc": b["target"], f"{db}_pident": round(b["pident"], 1), f"{db}_alnlen": int(b["alnlen"]), f"{db}_qcov": round(b["qcov"], 3), f"{db}_tcov": round(b["tcov"], 3),
                          f"{db}_evalue": f"{b['evalue']:.3g}", f"{db}_bits": b["bits"], f"{db}_significant": int(b["evalue"] <= E_SIG), f"{db}_ident_over_query": round(nid / L, 3), f"{db}_mode": b["mode"]})
            else:
                r.update({f"{db}_acc": "", f"{db}_pident": "", f"{db}_alnlen": "", f"{db}_qcov": "", f"{db}_tcov": "", f"{db}_evalue": "", f"{db}_bits": "", f"{db}_significant": 0, f"{db}_ident_over_query": "", f"{db}_mode": ""})
            r[f"{db}_n_sig_hits"] = len(sig)
            if db == "tnf_known":                                                # labels of the known-TNF entries: binder_exp / binder_structure = known TNF binder; nonbinder_* = tested non-binders
                lab = lambda h: (re.search(r"label=([^ |]+)", h["theader"]) or [None, ""])[1]
                r["tnf_known_best_label"] = lab(b) if hs else ""
                r["tnf_known_n_sig_hits_to_known_binders"] = sum(1 for h in sig if lab(h) in ("binder_exp", "binder_structure"))
                r["tnf_known_sig_hit_labels"] = ";".join(sorted({f"{lab(h)}" for h in sig}))
            if sig:
                m = max(sig, key=lambda h: (h["pident"], h["qcov"]))
                best_sig[db] = m
                r[f"{db}_maxid_sig_pident"] = round(m["pident"], 1)
                r[f"{db}_maxid_sig_acc"] = m["target"]
            else:
                r[f"{db}_maxid_sig_pident"] = 0.0
                r[f"{db}_maxid_sig_acc"] = ""

        def agg(dbs, tag):
            c = {db: best_sig[db] for db in dbs if db in best_sig}
            if c:
                db, m = max(c.items(), key=lambda kv: (kv[1]["pident"], kv[1]["qcov"]))
                nid = round(m["pident"] / 100 * m["alnlen"])
                r.update({f"seq_maxid_{tag}_pident": round(m["pident"], 1), f"seq_maxid_{tag}_db": db, f"seq_maxid_{tag}_acc": m["target"], f"seq_maxid_{tag}_qcov": round(m["qcov"], 3),
                          f"seq_maxid_{tag}_alnlen": int(m["alnlen"]), f"seq_maxid_{tag}_evalue": f"{m['evalue']:.3g}", f"seq_maxid_{tag}_ident_over_query": round(nid / L, 3)})
                # coverage-adjusted variant: max over significant hits of identical residues / query length
                cov_adj = max((round(h["pident"] / 100 * h["alnlen"]) / L, db2) for db2 in dbs if have.get(db2) for h in hits[db2].get(d, {}).values() if h["evalue"] <= E_SIG)
                r[f"seq_maxid_{tag}_cov_adjusted"] = round(cov_adj[0], 3)
                r[f"seq_maxid_{tag}_cov_adjusted_db"] = cov_adj[1]
            else:
                r.update({f"seq_maxid_{tag}_pident": 0.0, f"seq_maxid_{tag}_db": "", f"seq_maxid_{tag}_acc": "", f"seq_maxid_{tag}_qcov": "", f"seq_maxid_{tag}_alnlen": "",
                          f"seq_maxid_{tag}_evalue": "", f"seq_maxid_{tag}_ident_over_query": "", f"seq_maxid_{tag}_cov_adjusted": 0.0, f"seq_maxid_{tag}_cov_adjusted_db": ""})
        agg([x for x in OFFICIAL if have[x]], "official")
        agg([x for x in SEQ_DBS if have[x]], "all")
        r["seq_sig_hit_dbs"] = ";".join(db for db in SEQ_DBS if have[db] and r.get(f"{db}_n_sig_hits", 0) > 0)
        # ---- structure
        bestq, bestm = None, None
        n08, n05 = set(), set()                                                  # distinct hit accessions with qTM >= 0.8 / >= 0.5 over all sources and databases
        lv_q, lv_m, lv_f = "low", "low", "low"
        for src in srcs:
            my = [(u, ur) for (s_, u), ur in units.items() if s_ == src and ur["safe"] == d]
            if not my:
                continue
            for db in ("pdb", "afsp"):
                allh = []
                dom05 = dom08 = dom05m = dom08m = 0
                for u, ur in my:
                    hs = shits[(src, db)].get(u, [])
                    bu = max((h["qtmscore"] for h in hs), default=0)
                    bm = max((min(h["qtmscore"], h["ttmscore"]) for h in hs), default=0)
                    n = int(ur["len"])
                    dom05 += n * (bu >= 0.5)
                    dom08 += n * (bu >= 0.8)
                    dom05m += n * (bm >= 0.5)
                    dom08m += n * (bm >= 0.8)
                    allh += hs
                n08 |= {h["target"] for h in allh if h["qtmscore"] >= 0.8}
                n05 |= {h["target"] for h in allh if h["qtmscore"] >= 0.5}
                dom05, dom08, dom05m, dom08m = dom05 / L, dom08 / L, dom05m / L, dom08m / L
                pre = f"struct_{src}_{db}"
                if allh:
                    b = max(allh, key=lambda h: h["qtmscore"])
                    r.update({f"{pre}_acc": b["target"], f"{pre}_qtm": round(b["qtmscore"], 3), f"{pre}_ttm": round(b["ttmscore"], 3), f"{pre}_qcov": round(b["qcov"], 3), f"{pre}_tcov": round(b["tcov"], 3),
                              f"{pre}_alnlen": int(b["alnlen"]), f"{pre}_fident": round(b["fident"], 3), f"{pre}_desc": b["theader"][:80]})
                    bm_ = max(allh, key=lambda h: min(h["qtmscore"], h["ttmscore"]))
                    r.update({f"{pre}_mutualTM": round(min(bm_["qtmscore"], bm_["ttmscore"]), 3), f"{pre}_mutualTM_acc": bm_["target"]})
                    if bestq is None or b["qtmscore"] > bestq[0]:
                        bestq = (b["qtmscore"], src, db, b)
                    if bestm is None or min(bm_["qtmscore"], bm_["ttmscore"]) > bestm[0]:
                        bestm = (min(bm_["qtmscore"], bm_["ttmscore"]), src, db, bm_)
                else:
                    r.update({f"{pre}_acc": "", f"{pre}_qtm": 0.0})
                r[f"{pre}_frac_res_tm05"] = round(dom05, 3)
                r[f"{pre}_frac_res_tm08"] = round(dom08, 3)
                lq, lm, lf = struct_level(dom05, dom08, "blog"), struct_level(dom05m, dom08m, "blog"), struct_level(dom05, dom08, "form")
                r[f"{pre}_level"], r[f"{pre}_level_mutualTM"] = lq, lm
                lv_q, lv_m, lv_f = (LVN[max(LV[lv_q], LV[lq])], LVN[max(LV[lv_m], LV[lm])], LVN[max(LV[lv_f], LV[lf])])
        r["structural_level"], r["structural_level_mutualTM"], r["structural_level_formtext"] = lv_q, lv_m, lv_f
        r["struct_n_distinct_hits_qtm_ge_0p8"], r["struct_n_distinct_hits_qtm_ge_0p5"] = len(n08), len(n05)
        if bestq:
            q, src, db, b = bestq
            r["struct_best_qtm_minus_0p8"] = round(q - 0.8, 3)
            r.update(struct_best_qtm=round(q, 3), struct_best_src=src, struct_best_db=db, struct_best_acc=b["target"], struct_best_ttm=round(b["ttmscore"], 3), struct_best_qcov=round(b["qcov"], 3),
                     struct_best_tcov=round(b["tcov"], 3), struct_best_alnlen=int(b["alnlen"]), struct_best_desc=b["theader"][:100])
        if bestm:
            r.update(struct_best_mutualTM=round(bestm[0], 3), struct_best_mutualTM_src=bestm[1], struct_best_mutualTM_db=bestm[2], struct_best_mutualTM_acc=bestm[3]["target"])
        # ---- levels
        sid_all, sid_off = r["seq_maxid_all_pident"] / 100, r["seq_maxid_official_pident"] / 100
        r["novelty_level"] = novelty_level(sid_all, lv_q)
        r["novelty_level_formtext"] = novelty_level_form(sid_all, lv_f)
        r["novelty_level_strictest"] = min(r["novelty_level"], r["novelty_level_formtext"])
        r["novelty_level_mutualTM"] = novelty_level(sid_all, lv_m)
        r["novelty_level_official_scope_seq"] = novelty_level(sid_off, lv_q)
        r["best_seq_identity"] = round(sid_all, 4)                              # fraction; read by final_select.py when no pipeline summary exists
        r["pass_track_standard"] = "yes" if (sid_all <= 0.30 and lv_q == "low") else "no"          # identity <= 30 % AND structural similarity below moderate
        r["pass_G8_rule_v1"] = "yes" if (sid_all <= 0.30 and lv_q != "high") else "no"             # selection_rules_v1 G8
        r["pass_G8_with_mutualTM"] = "yes" if (sid_all <= 0.30 and lv_m != "high") else "no"        # same, structure judged by min(qTM, tTM): sensitivity only
        r["pass_seq_only_all_scope"] = "yes" if sid_all <= 0.30 else "no"
        r["pass_seq_only_official_scope"] = "yes" if sid_off <= 0.30 else "no"
        r["pass_seq_only_cov_adjusted"] = "yes" if r["seq_maxid_all_cov_adjusted"] <= 0.30 else "no"
        # ---- cross-check with the pipeline's own merge
        if not full.empty and d in full.index:
            pf = full.loc[d]
            r["check_pipeline_novelty_level"] = int(pf["novelty_level"]) if str(pf["novelty_level"]) != "" else ""
            r["check_pipeline_structural_level"] = pf["structural_level"]
            r["check_pipeline_seq_max_pident"] = pf["seq_max_pident"]
            r["check_consistent"] = "yes" if (int(pf["novelty_level"]) == r["novelty_level"] and pf["structural_level"] == lv_q and abs(float(pf["seq_max_pident"]) - r["seq_maxid_all_pident"]) < 0.051) else "NO"
            for k in ("closest_known_TNF_binder", "closest_tnf_binder_id", "closest_tnf_binder_pident", "closest_tnf_binder_n_aligned", "closest_tnf_binder_qcov", "closest_tnf_binder_bits",
                      "closest_tnf_binder_mm_e", "closest_tnf_binder_sig"):
                if k in pf.index:
                    r[k] = pf[k]
        r["screen_complete"] = scope_json.get("screen_complete", "")
        rows.append(r)
    df = pd.DataFrame(rows)
    # database scope / versions, identical for every row (also written as a separate table)
    for db in SEQ_DBS + ["fs_pdb", "fs_afsp"]:
        df[f"ver_{db}"] = f"{ver.at[db, 'version']} ({int(ver.at[db, 'entries'])} entries; {ver.at[db, 'kind']})" if db in ver.index else ""
    df["screen_scope"] = scope_json.get("scope", "")
    tv = dict(scope_json.get("tool_versions", {}))
    for lf in sorted(glob.glob(f"{a.run}/logs/nov_uniref.*.log")):                  # DIAMOND is only on PATH inside the uniref90 job: take its version from that job's log
        m_ = re.search(r"diamond v([0-9][0-9.]+)", open(lf, errors="replace").read())
        if m_:
            tv["diamond"] = f"v{m_.group(1)}"
    df["tool_versions"] = json.dumps(tv)
    df["run_dir"] = os.path.relpath(a.run, PROJ)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + f".tmp{os.getpid()}"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    compact = ["design_id", "length", "seq_maxid_all_pident", "seq_maxid_all_db", "seq_maxid_all_acc", "seq_maxid_all_qcov", "seq_maxid_all_alnlen", "seq_maxid_all_evalue", "seq_maxid_all_cov_adjusted",
               "seq_maxid_official_pident", "seq_maxid_official_db", "seq_maxid_official_acc", "seq_sig_hit_dbs", "struct_best_qtm", "struct_best_ttm", "struct_best_src", "struct_best_db", "struct_best_acc",
               "struct_best_qcov", "struct_best_tcov", "struct_best_desc", "struct_best_qtm_minus_0p8", "struct_n_distinct_hits_qtm_ge_0p8", "struct_best_mutualTM", "struct_best_mutualTM_acc", "structural_level", "structural_level_mutualTM", "structural_level_formtext",
               "novelty_level", "novelty_level_formtext", "novelty_level_strictest", "novelty_level_mutualTM", "novelty_level_official_scope_seq", "pass_track_standard", "pass_G8_rule_v1", "pass_G8_with_mutualTM",
               "pass_seq_only_all_scope", "pass_seq_only_official_scope", "pass_seq_only_cov_adjusted", "closest_tnf_binder_id", "closest_tnf_binder_pident", "closest_tnf_binder_n_aligned", "closest_tnf_binder_qcov",
               "closest_tnf_binder_mm_e", "check_consistent", "screen_complete"]
    cp = os.path.join(os.path.dirname(a.out), os.path.basename(a.out).replace(".tsv", "_compact.tsv"))
    df[[c for c in compact if c in df.columns]].to_csv(cp + ".tmp", sep="\t", index=False)
    os.replace(cp + ".tmp", cp)
    hp = a.hits_out or f"{a.run}/hits_seq_all.tsv"
    pd.DataFrame(long_rows).sort_values(["design_id", "db", "evalue"]).to_csv(hp + ".tmp", sep="\t", index=False)
    os.replace(hp + ".tmp", hp)
    dbtab = ver.reset_index()[["db", "kind", "version", "entries", "detail", "status"]]
    dbtab.to_csv(f"{os.path.dirname(a.out)}/shortlist_novelty_databases.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    show = ["design_id", "seq_maxid_all_pident", "seq_maxid_all_db", "seq_maxid_all_qcov", "seq_maxid_official_pident", "seq_maxid_all_cov_adjusted", "struct_best_qtm", "structural_level", "structural_level_mutualTM",
            "novelty_level", "novelty_level_mutualTM", "pass_track_standard", "pass_G8_rule_v1", "check_consistent"]
    print(df[[c for c in show if c in df.columns]].to_string(index=False))
    print(f"-> {a.out} ({len(df)} rows, {len(df.columns)} columns); hits -> {hp}")


if __name__ == "__main__":
    main()
