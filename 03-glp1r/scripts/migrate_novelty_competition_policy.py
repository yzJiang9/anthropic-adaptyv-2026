"""Re-decide existing evidence under FAQ 8, without repeating searches.

Run on a CPU worker while the coordinator is paused. The supplied backup must
contain the old decisions. Original candidate TSVs must match the cached IDs,
sequences and ancestry exactly; no missing raw inputs are guessed.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from glp1r_design import novelty as N
from glp1r_design.common import atomic_write_json, read_json, sha256_file, utc_now_iso


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", type=Path, required=True)
    ap.add_argument("--run", type=Path, action="append", required=True)
    args = ap.parse_args()
    cfg = N.load_config()
    totals = []
    for out in args.run:
        old_results = args.backup / out / "novelty_results.tsv"
        if not old_results.is_file():
            raise ValueError(f"missing pre-migration backup: {old_results}")
        source = out.parent / "candidates.tsv"
        cands = read_json(out / "candidates.json")
        originals = N.read_candidates(source, cfg)
        by_id = {c.cand_id: c for c in originals}
        if set(by_id) != {c["cand_id"] for c in cands}:
            raise ValueError(f"original candidate IDs differ: {source}")
        for c in cands:
            original = by_id[c["cand_id"]]
            for key in ("sequence", "family", "lineage_id", "parent_cand_id"):
                if c[key] != getattr(original, key):
                    raise ValueError(f"original {key} differs: {c['cand_id']}")
            if original.parent_cand_id and original.parent_cand_id not in by_id:
                raise ValueError("recover original external parent records before migration")
            c["raw"] = original.raw
            c["optimization_steps"] = original.optimization_steps
        with old_results.open() as f:
            before = {r["cand_id"]: r for r in csv.DictReader(f, delimiter="\t")}
        atomic_write_json(out / "candidates.json", cands)
        atomic_write_json(out / "provenance_parents.json", [])
        summary = N.stage_decide(N.Run(out, cfg))
        with (out / "novelty_results.tsv").open() as f:
            after = {r["cand_id"]: r for r in csv.DictReader(f, delimiter="\t")}
        # All scientific measurements and identifiers are unchanged. Only policy,
        # search-status vocabulary and decision metadata may differ.
        decision_columns = {"nov_origin_provenance_only", "nov_origin_compliance", "nov_origin_reasons", "nov_seq_search_status",
                            "nov_seq_reasons", "nov_struct_search_status", "nov_struct_reasons", "nov_eligibility_review",
                            "nov_eligibility_reasons", "nov_review_rationale", "nov_run_config_sha256", "nov_code_fingerprint"}
        for cid, old in before.items():
            for key, val in old.items():
                if key not in decision_columns and after[cid].get(key) != val:
                    raise AssertionError(f"measurement changed: {cid} {key}: {val!r} -> {after[cid].get(key)!r}")
        record = {"utc": utc_now_iso(), "policy_id": N.POLICY_ID, "original_candidates": str(source),
                  "original_candidates_sha256": sha256_file(source), "backup_results": str(old_results),
                  "before": dict(Counter(r["nov_eligibility_review"] for r in before.values())), "after": summary,
                  "searches_repeated": False, "measurements_unchanged": True}
        atomic_write_json(out / "policy_migration.json", record)
        totals.append({"run": str(out), **record})
        print(out, summary["eligibility_review"], flush=True)
    atomic_write_json(Path("reports/novelty_policy_migration_2026-10-13.json"), totals)


if __name__ == "__main__":
    main()
