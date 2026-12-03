#!/usr/bin/env python
"""Real-data dry run of the pairwise-identity constraint in SANDBOX roots (never the live ledger, ranking or submission/).

docs/pairwise_identity_spec.md section 10. Nothing under the live ledger/ or submission/ is written; sandboxes live under tmp/.

  pairwise_identity_dryrun.py prepare --snapshot DIR                       one consistent hard-linked snapshot of the live ledger + config copies (all variants use it)
  pairwise_identity_dryrun.py run --snapshot DIR --variant NAME --ranking-yaml FILE --out DIR [--whatif-format] [--n-draws N]
                                                                           clone the snapshot, rank (mechanism_hypothesis, no merge, written INTO THE CLONE) and run
                                                                           `export --dry-run` with the code the current PYTHONPATH provides; --whatif-format sets the family
                                                                           format status to `confirmed` in private copies of the clone's ledger files (SANDBOX-ONLY what-if:
                                                                           NOT an acceptance, the real records stay unresolved, the exploratory-format switch is not touched)
  pairwise_identity_dryrun.py analyze --runs DIR [DIR ...] --out-json FILE [--out-md FILE]
                                                                           list sizes and max / median / p90 pairwise identity of the provisional, final (cap) and reserve
                                                                           lists before / after the constraint under BOTH the project measure and the reference script's
                                                                           measure, the feasibility table, the export dry-run blockers

Iteration 2 (2026-10-16): the shipped configuration also enforces the local-alignment view (MMseqs2); `analyze` re-checks every list with a fresh MMseqs2 call of the reference flags; `run --target-final N`
sizes the clone's lists (sandbox only).

Typical use: `run` with the OLD code (PYTHONPATH of the pre-change tree and the old ranking.yaml), with the new code and `max: null` (constraint off) and with the shipped
configuration. Everything reported is a computational screening record; nothing is evidence of binding or activation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LISTS = (("provisional", "rank_selected_provisional"), ("final", "rank_selected"), ("reserve", "rank_reserve"),
         ("exploratory", "rank_selected_exploratory"), ("exploratory_reserve", "rank_reserve_exploratory"))


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


# --------------------------------------------------------------------------------------------- sandboxes


def cmd_prepare(a) -> int:
    import evidence_depth_dryrun as D

    sb = Path(a.snapshot).resolve()
    if PROJECT in sb.parents and PROJECT / "tmp" not in sb.parents:
        raise SystemExit("the snapshot must lie under tmp/")
    snap = D.make_sandbox(sb, Path(a.ranking_yaml or PROJECT / "configs" / "ranking.yaml"))
    shutil.copy2(PROJECT / "configs" / "novelty.yaml", sb / "configs" / "novelty.yaml")           # tools.mmseqs: the local-alignment view of the pairwise constraint needs the binary
    print(json.dumps(snap))
    (sb / "snapshot.json").write_text(json.dumps(snap))
    return 0


def clone(snapshot: Path, dst: Path) -> None:
    """Clone a snapshot: hard links for the ledger tables (never modified), plain copies for everything else (a config edit must not reach the other clones)."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(snapshot, dst, copy_function=lambda s, d, **k: os.link(s, d) if "/ledger/" in str(s) else shutil.copy2(s, d))


def apply_whatif_format(sb: Path) -> None:
    from glp1r_design import ledger as L

    import hashlib

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for f in ("candidates.parquet", "ledger_state.json"):                       # break the hard links of the two files that are edited
        p = sb / "ledger" / f
        data = p.read_bytes()
        p.unlink()
        p.write_bytes(data)
    cand = pd.read_parquet(sb / "ledger" / "candidates.parquet")
    cand["fmt_terminus_compatibility"] = "confirmed"
    cand["fmt_branch_decision"] = "documented_compatible"
    (sb / "ledger" / "candidates.parquet").write_bytes(L.parquet_bytes(cand))
    st = json.loads((sb / "ledger" / "ledger_state.json").read_text())
    st["outputs"]["candidates.parquet"]["sha256"] = sha(sb / "ledger" / "candidates.parquet")
    if "bytes" in st["outputs"]["candidates.parquet"]:
        st["outputs"]["candidates.parquet"]["bytes"] = (sb / "ledger" / "candidates.parquet").stat().st_size
    (sb / "ledger" / "ledger_state.json").write_text(json.dumps(st, indent=1, sort_keys=True))


def link_structures(sb: Path, table: pd.DataFrame, n_bundle: int = 150) -> int:
    from glp1r_design import export as X

    pred = pd.read_parquet(sb / "ledger" / "predictions.parquet")
    want = table[table["rev_export_class"].isin(["ranked", "reserve"])]["cand_id"].tolist() + \
        table[table["rev_export_class"].eq("review_bundle")].sort_values("rank_position")["cand_id"].head(n_bundle).tolist()
    n = 0
    for cid in want:
        r = table[table["cand_id"] == cid].iloc[0]
        sr = X.choose_structure_row(pred, cid, None if pd.isna(r.get("rank_principal_stratum")) else str(r["rank_principal_stratum"]))
        if sr is None or pd.isna(sr.get("structure_path")):
            continue
        src, dst = PROJECT / str(sr["structure_path"]), sb / str(sr["structure_path"])
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.hardlink_to(src)
            n += 1
    return n


def cmd_run(a) -> int:
    from glp1r_design import export as X, rank as R
    from glp1r_design.schemas import Layout

    snap, out = Path(a.snapshot).resolve(), Path(a.out).resolve()
    sb = Path(str(out) + "_root")
    for p in (sb, out):
        if PROJECT in p.parents and PROJECT / "tmp" not in p.parents:
            raise SystemExit("sandboxes and outputs must lie under tmp/")
    out.mkdir(parents=True, exist_ok=True)
    clone(snap, sb)
    shutil.copy2(a.ranking_yaml, sb / "configs" / "ranking.yaml")
    if a.whatif_format:
        apply_whatif_format(sb)
    if a.target_final:                                                           # sandbox-only: size the lists as asked (campaign.yaml of the CLONE; the live file is untouched)
        import yaml

        cp = yaml.safe_load((sb / "configs" / "campaign.yaml").read_text())
        cp["campaign"]["target_final_candidates"] = int(a.target_final)
        (sb / "configs" / "campaign.yaml").write_text(yaml.safe_dump(cp, sort_keys=False))
    lay = Layout(sb)
    t0 = time.monotonic()
    res = R.run_ranking(lay, force_hypothesis=True, merge_first=False, merge_after=False, n_draws=a.n_draws, write=True)
    t_rank = time.monotonic() - t0
    t = res.table
    t.to_parquet(out / "ranking.parquet")
    res.strata.to_parquet(out / "strata.parquet")
    res.rejections.to_csv(out / "rank_rejections.tsv", sep="\t", index=False)
    (out / "report.json").write_text(json.dumps(res.report, indent=1, sort_keys=True, default=_json_default))
    lists = {}
    for name, col in LISTS:
        m = t[col].fillna(False).astype(bool)
        sub = t[m].sort_values("rank_position")
        lists[name] = {"cand_ids": sub["cand_id"].tolist(), "rank_positions": [int(x) for x in sub["rank_position"]]}
    n_linked = link_structures(sb, t) if a.whatif_format else 0
    t1 = time.monotonic()
    try:
        ex = X.export_portfolio(lay, out_dir=sb / "submission", dry_run=True)
        export = {"status": ex.status, "counts": ex.readiness["counts"],
                  "blockers": [{"code": b["code"], "n": b.get("n_candidates"), "scope": b.get("scope"), "detail": (b.get("detail") or "")[:900]} for b in ex.readiness["blockers"]],
                  "pairwise_identity": ex.readiness.get("pairwise_identity"), "format_unresolved": ex.readiness.get("format_unresolved"),
                  "exploratory_format": ex.readiness.get("exploratory_format"), "guards": ex.readiness.get("guards")}
    except X.ExportRefused as e:
        export = {"status": "REFUSED", "message": str(e)[:3000], "problems": [str(p)[:400] for p in e.problems[:12]]}
    meta = {"variant": a.variant, "whatif_format": bool(a.whatif_format), "target_final": a.target_final, "rank_module": R.__file__, "ranking_yaml_sha256": __import__("hashlib").sha256(Path(a.ranking_yaml).read_bytes()).hexdigest(),
            "snapshot": json.loads((snap / "snapshot.json").read_text()) if (snap / "snapshot.json").exists() else None, "n_draws": a.n_draws,
            "rank_seconds": round(t_rank, 1), "export_seconds": round(time.monotonic() - t1, 1), "counts": res.report["counts"], "lists": lists,
            "n_candidates": int(len(t)), "structures_linked": n_linked, "export_dry_run": export,
            "pairwise_report": res.report.get("pairwise_identity"), "notes": res.report.get("notes")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True, default=_json_default))
    print(f"{a.variant}: ranked {len(t)} candidates in {t_rank:.0f} s with {R.__file__}; lists " + ", ".join(f"{k}={len(v['cand_ids'])}" for k, v in lists.items()) + f"; export {export['status']}")
    return 0


# --------------------------------------------------------------------------------------------- analysis


def pair_stats(seqs: list[str], fn) -> dict:
    vals = [fn(a, b) for a, b in itertools.combinations(seqs, 2)]
    if not vals:
        return {"n": len(seqs), "n_pairs": 0, "max": None, "median": None, "p90": None}
    v = np.array(vals)
    return {"n": len(seqs), "n_pairs": len(vals), "max": round(float(v.max()), 4), "median": round(float(np.median(v)), 4), "p90": round(float(np.percentile(v, 90)), 4),
            "n_exactly_040": int((np.abs(v - 0.40) <= 1e-9).sum()), "n_above_040": int((v > 0.40 + 1e-9).sum()), "n_above_050": int((v > 0.50 + 1e-9).sum()), "n_above_070": int((v > 0.70 + 1e-9).sum())}


def local_view_stats(seqs: list[str], thr: float = 0.40, min_cov: float = 0.5) -> dict:
    """Independent check of the local-alignment view with the reference call of scripts/check_requirements.py (easy-search -s 8 --min-seq-id 0 -e 100000, default --max-seqs; ONE run per
    list): largest identity among alignments with coverage >= min_cov on either side, and the number of pairs flagged at identity >= thr."""
    import subprocess
    import tempfile

    import yaml

    if len(seqs) < 2:
        return {"max_local": None, "n_flagged": 0 if seqs else None, "n_pairs": 0}
    exe = str(yaml.safe_load((PROJECT / "configs" / "novelty.yaml").read_text())["tools"]["mmseqs"]).split()[0]
    with tempfile.TemporaryDirectory(dir=str(PROJECT / "tmp")) as td:
        fa = Path(td) / "in.fa"
        fa.write_text("".join(f">q{k}\n{x}\n" for k, x in enumerate(seqs)))
        cp = subprocess.run([exe, "easy-search", str(fa), str(fa), str(Path(td) / "res.m8"), str(Path(td) / "tmp"), "-s", "8", "--min-seq-id", "0", "-e", "100000",
                             "--format-output", "query,target,pident,alnlen,qcov,tcov", "-v", "1"], capture_output=True, text=True, timeout=900)
        if cp.returncode:
            return {"max_local": None, "error": cp.stderr[-200:]}
        best: dict[frozenset, float] = {}
        for ln in (Path(td) / "res.m8").read_text().splitlines():
            q, t, pid, _al, qc, tc = ln.split("\t")[:6]
            if q != t and max(float(qc), float(tc)) >= min_cov:
                k = frozenset((q, t))
                best[k] = max(best.get(k, 0.0), float(pid) / 100.0)
    return {"max_local": round(max(best.values(), default=0.0), 4), "n_flagged": int(sum(v >= thr - 1e-9 for v in best.values())), "n_pairs": len(seqs) * (len(seqs) - 1) // 2,
            "n_with_qualifying_alignment": len(best)}


def matrix(seqs: list[str], fn) -> np.ndarray:
    n = len(seqs)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = fn(seqs[i], seqs[j])
    return M


def exact_max_set(M: np.ndarray, thr: float, limit_s: float = 120.0) -> int | None:
    from glp1r_design import pair_select as PS

    return PS.max_clique_size(PS.adjacency_masks(M, thr), limit_s)


def greedy_size(M: np.ndarray, thr: float) -> int:
    sel: list[int] = []
    for p in range(len(M)):
        if not sel or float(M[p, sel].max()) <= thr + 1e-9:
            sel.append(p)
    return len(sel)


def cmd_analyze(a) -> int:
    import pair_identity_reference as REF
    from glp1r_design import pair_identity as PI

    proj = lambda x, y: PI.pair_identity(x, y, "conservative_union")      # noqa: E731
    ref = REF.pair_identity
    runs = {}
    for d in a.runs:
        m = json.loads((Path(d) / "meta.json").read_text())
        runs[(m["variant"], m["whatif_format"])] = (Path(d), m)
    snap = None
    for (_v, _w), (_d, m) in runs.items():
        snap = m["snapshot"]
        break
    cand = pd.read_parquet(Path(a.candidates)) if a.candidates else None
    out: dict = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "snapshot": snap, "runs": {}}
    seq_of = dict(zip(cand["cand_id"], cand["sequence"])) if cand is not None else {}
    for (variant, whatif), (d, m) in sorted(runs.items()):
        key = f"{variant}{'+whatif_format_confirmed' if whatif else ''}"
        ent: dict = {"rank_seconds": m["rank_seconds"], "counts": {k: m["counts"][k] for k in ("candidates", "gated_in", "complete_axes", "export_eligible", "ranked", "reserve",
                                                                                                 "provisional_selected", "not_selected_diversity", "not_selected_cap")
                                                                    if k in m["counts"]},
                     "lists": {}}
        for name, _col in LISTS:
            ids = m["lists"][name]["cand_ids"]
            seqs = [seq_of[c] for c in ids]
            ent["lists"][name] = {"n": len(ids), "rank_positions": m["lists"][name]["rank_positions"], "project_measure": pair_stats(seqs, proj), "reference_measure": pair_stats(seqs, ref),
                                  "local_view_reference_call": local_view_stats(seqs)}
        fr = m["lists"]["final"]["cand_ids"] + m["lists"]["reserve"]["cand_ids"]
        ent["lists"]["final_and_reserve"] = {"n": len(fr), "project_measure": pair_stats([seq_of[c] for c in fr], proj), "reference_measure": pair_stats([seq_of[c] for c in fr], ref),
                                             "local_view_reference_call": local_view_stats([seq_of[c] for c in fr])}
        pw = m.get("pairwise_report")
        if pw:
            ent["pairwise_report"] = {k: pw.get(k) for k in ("enabled", "threshold", "measure", "lists", "skipped_by_constraint", "optimisation", "shortfall", "pool_if_format_resolved",
                                                              "priority", "work", "warnings")}
            ent["sensitivity_rows"] = (pw.get("sensitivity") or {}).get("rows")
        ex = m["export_dry_run"]
        ent["export_dry_run"] = {"status": ex.get("status"), "counts": ex.get("counts"), "blockers": [{"code": b["code"], "n": b["n"], "scope": b["scope"]} for b in ex.get("blockers", [])],
                                 "pairwise_identity": ex.get("pairwise_identity"), "message": ex.get("message"), "problems": ex.get("problems")}
        out["runs"][key] = ent
    # feasibility of the pool under both measures (what-if variant without the constraint = the pool the final lists would draw from)
    base = runs.get(("off", True)) or runs.get(("on", True))
    if base is not None:
        t = pd.read_parquet(base[0] / "ranking.parquet")
        pool = t[(t["rev_eligibility_review"] == "computational_review_cleared") & t["rev_evaluations_complete"].fillna(False).astype(bool) & t["rev_stage_eligible"].fillna(False).astype(bool)
                 & t["rank_evidence_depth"].eq("complete") & t["rank_position"].notna()].sort_values("rank_position")
        ids = pool["cand_id"].tolist()[:300]
        seqs = [seq_of[c] for c in ids]
        Mp, Mr = matrix(seqs, proj), matrix(seqs, ref)
        iu = np.triu_indices(len(ids), 1)
        feas = {"n_pool": int(len(pool)), "n_window": len(ids), "n_pairs": int(len(iu[0])),
                "project_measure": {"median": round(float(np.median(Mp[iu])), 4), "p90": round(float(np.percentile(Mp[iu], 90)), 4)},
                "reference_measure": {"median": round(float(np.median(Mr[iu])), 4), "p90": round(float(np.percentile(Mr[iu], 90)), 4)},
                "n_pairs_project_larger_than_reference": int((Mp[iu] > Mr[iu] + 1e-9).sum()), "max_difference": round(float((Mp[iu] - Mr[iu]).max()), 4),
                "n_pairs_project_smaller_than_reference": int((Mp[iu] < Mr[iu] - 1e-9).sum()), "rows": []}
        for thr in (0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90):
            row = {"threshold": thr, "greedy_project": greedy_size(Mp, thr), "greedy_reference": greedy_size(Mr, thr),
                   "exact_project": exact_max_set(Mp, thr) if thr <= 0.5 else None, "exact_reference": exact_max_set(Mr, thr) if thr <= 0.5 else None}
            feas["rows"].append(row)
        out["feasibility_pool"] = feas
    Path(a.out_json).write_text(json.dumps(out, indent=1, sort_keys=True, default=_json_default))
    if a.out_md:
        Path(a.out_md).write_text(render_md(out))
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1, default=_json_default)[:3000])
    return 0


def _f(v) -> str:
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def render_md(o: dict) -> str:
    L = ["# Pairwise-identity constraint: real-data dry run (sandbox)", "",
         f"Generated {o['utc']} by `scripts/pairwise_identity_dryrun.py` (hard-linked snapshot of the live ledger, base signature `{str((o.get('snapshot') or {}).get('base_signature'))[:12]}`, "
         f"{(o.get('snapshot') or {}).get('n_candidates')} candidates). Computational screening records only.", ""]
    for key, ent in o["runs"].items():
        L += [f"## {key}", "", f"ranking {ent['rank_seconds']} s; counts {json.dumps(ent['counts'])}", "",
              "| list | n | max (union) | median | p90 | pairs > 0.40 | pairs > 0.50 | max (reference measure) | max local identity | pairs local >= 0.40 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, lst in ent["lists"].items():
            p, r, lv = lst["project_measure"], lst["reference_measure"], lst.get("local_view_reference_call") or {}
            L.append(f"| {name} | {lst['n']} | {_f(p['max'])} | {_f(p['median'])} | {_f(p['p90'])} | {p.get('n_above_040', '-')} | {p.get('n_above_050', '-')} | {_f(r['max'])} | "
                     f"{_f(lv.get('max_local'))} | {lv.get('n_flagged', '-')} |")
        L.append("")
        pwr = ent.get("pairwise_report") or {}
        sk = pwr.get("skipped_by_constraint") or {}
        if sk:
            L += ["candidates skipped by the constraint: " + "; ".join(f"{k}: {v.get('n_skipped_in_greedy_walk', v)} (greedy walk)" if isinstance(v, dict) and "n_skipped_in_greedy_walk" in v
                                                                      else f"{k}: {v}" for k, v in sk.items()), ""]
        rows = ent.get("sensitivity_rows") or []
        if rows:
            L += ["| threshold | greedy list size (both views) | greedy (union only) | max compatible set (both views) | max compatible set (union only) |", "|---:|---:|---:|---:|---:|"]
            for r in rows:
                L.append(f"| {r['threshold']} | {r['greedy_list_size']} | {_f(r.get('greedy_list_size_union_only'))} | {_f(r['max_compatible_set'])} | {_f(r.get('max_compatible_set_union_only'))} |")
            L.append("")
        ex = ent.get("export_dry_run") or {}
        if ex:
            L += [f"export dry run: status {ex.get('status')}; blockers: " + ", ".join(f"{b['code']} ({b['n']})" if b.get("n") is not None else b["code"] for b in ex.get("blockers", [])), ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--ranking-yaml", default=None)
    p.set_defaults(f=cmd_prepare)
    p = sub.add_parser("run")
    p.add_argument("--snapshot", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--ranking-yaml", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--whatif-format", action="store_true")
    p.add_argument("--n-draws", type=int, default=20)
    p.add_argument("--target-final", type=int, default=None, help="sandbox only: campaign.target_final_candidates of the clone (the live value is 15)")
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("analyze")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--candidates", required=True, help="candidates.parquet of the snapshot (cand_id, sequence)")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    p.set_defaults(f=cmd_analyze)
    a = ap.parse_args()
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
