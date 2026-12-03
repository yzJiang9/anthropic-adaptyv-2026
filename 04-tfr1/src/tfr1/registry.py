"""Candidate registry: ingest per-run candidates.tsv / failed_attempts.tsv files into one parquet with stable ids, validation and lineage.

Usage:  envs/analysis/bin/python -I src/tfr1/registry.py build [--out DIR] [--prior DIR]
Reads runs/*/*/candidates.tsv AND runs/*/*/failed_attempts.tsv (same 15-column format: docs/data_contract.md section 4).
Writes ledger/candidate_registry.parquet, ledger/all_records.parquet, ledger/registry_summary.json, ledger/rejections.tsv and the id
sidecar ledger/cand_id_assignments.tsv (--out redirects all of them; --prior = where earlier ids are read from, default = --out).

Rules (review fix 9.6):
* Rows are NEVER silently dropped. Every row of every source file is in all_records.parquet with a registry_status:
    generated | filtered | failed   as written by the tool (status 'failed' stays 'failed' even without a sequence),
    invalid                         unknown status, or a generated/filtered row whose sequence is not submittable as written.
  Non-fatal problems go to the `validation_warnings` column (missing reject_reason, unknown epitope id, unknown parent_seq_id, tag motif).
* seq_id = 'S' + 10 hex of sha256(sequence); cand_id = TF1-<method3>-<seq_id>; one cand_id per unique sequence. The method3 comes from the
  EARLIEST record of that sequence (creation proxy = mtime of the source TSV, then path, then row order). Once assigned, a cand_id is
  STICKY: it is stored in ledger/cand_id_assignments.tsv (and recovered from an earlier candidate_registry.parquet if no sidecar exists), so
  adding a later or earlier-sorting run can never change an existing id.
* Two different sequences with the same seq_id (or a stored id whose sequence hash differs) stop the build with an error before any output
  is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("/gpfs/gibbs/pi/gerstein/yj329/TfR1")
ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
EXPECTED_COLS = ["run_id", "method", "epitope", "bb_id", "sequence", "molecule_class", "length", "seed", "config_hash", "parent_seq_id",
                 "struct_path", "struct_chains", "status", "reject_reason", "tool_metrics_json"]
KNOWN_STATUSES = ("generated", "filtered", "failed")
SOURCE_FILES = ("candidates.tsv", "failed_attempts.tsv")
MIN_LEN, MAX_LEN = 10, 250
# affinity / epitope tags that must not be part of a submitted binder sequence (data contract 6: tag-free); a hit is a WARNING, not a verdict
TAG_MOTIFS = {"WSHPQFEK": "Strep-tag II", "HHHHHH": "6xHis", "DYKDDDDK": "FLAG", "EQKLISEEDL": "myc", "YPYDVPDYA": "HA", "ENLYFQ": "TEV site",
              "GLNDIFEAQKIEWHE": "AviTag"}
ASSIGN_COLS = ["seq_id", "cand_id", "sequence_sha256", "first_run_id", "first_bb_id", "first_source_tsv", "first_seen_utc"]


class RegistryError(RuntimeError):
    """A condition under which no registry output may be written (e.g. seq_id collision)."""


def seq_id(seq: str) -> str:
    return "S" + hashlib.sha256(seq.encode()).hexdigest()[:10]


def check_sequence(seq: object, molecule_class: object) -> str | None:
    """Return a reason string if the sequence is not submittable as written, else None."""
    if not isinstance(seq, str) or not seq:
        return "empty_sequence"
    if seq != seq.strip() or seq != seq.upper():
        return "whitespace_or_lowercase"
    bad = sorted(set(seq) - ALPHABET)
    if bad:
        return "non_standard_residue:" + "".join(bad)
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return f"length_{len(seq)}_outside_{MIN_LEN}_{MAX_LEN}"
    if molecule_class not in ("protein", "nanobody"):
        return f"molecule_class_{molecule_class}_not_supported_here"
    return None


def method3(m: str) -> str:
    return (m.replace("-", "").replace("_", "")[:3]).upper()


def classify(status: str, sequence: str, molecule_class: str) -> tuple[str, str]:
    """(registry_status, validation_reason) for one row."""
    seq_reason = check_sequence(sequence, molecule_class) or ""
    if status not in KNOWN_STATUSES:
        return "invalid", ";".join(x for x in (f"unknown_status:{status}", seq_reason) if x)
    if status == "failed":
        # a failed attempt normally has no sequence: that is the failure, not a malformed submission
        return "failed", ("" if sequence == "" else seq_reason)
    return ("invalid", seq_reason) if seq_reason else (status, "")


def row_warnings(r: pd.Series, epitope_ids: set[str] | None, known_seq_ids: set[str]) -> str:
    w = []
    if r.status in ("failed", "filtered") and not r.reject_reason.strip():
        w.append("missing_reject_reason")
    if epitope_ids is not None and r.epitope and r.epitope not in epitope_ids:
        w.append(f"unknown_epitope:{r.epitope}")
    if r.parent_seq_id and r.parent_seq_id not in known_seq_ids:
        w.append(f"parent_seq_id_not_in_registry:{r.parent_seq_id}")
    hits = [m for m in TAG_MOTIFS if m in r.sequence.upper()]
    if hits:
        w.append("tag_motif:" + "+".join(hits))
    return ";".join(w)


def _utc(ns: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ns / 1e9))


def load_sources(root: Path) -> tuple[list[pd.DataFrame], list[dict], list[str]]:
    frames, problems, kinds = [], [], []
    tsvs = sorted(p for name in SOURCE_FILES for p in root.glob(f"runs/*/*/{name}"))
    for tsv in tsvs:
        try:
            df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
        except Exception as e:  # keep going, record loudly
            problems.append({"file": str(tsv), "problem": f"unreadable: {e}"})
            continue
        missing = [c for c in EXPECTED_COLS if c not in df.columns]
        if missing:
            problems.append({"file": str(tsv), "problem": f"missing columns {missing}"})
            continue
        df = df[EXPECTED_COLS].copy()
        df["source_tsv"] = str(tsv.relative_to(root))
        df["source_kind"] = tsv.stem
        df["source_mtime_ns"] = tsv.stat().st_mtime_ns
        df["row_in_file"] = range(len(df))
        frames.append(df)
        kinds.append(tsv.name)
    return frames, problems, kinds


def read_assignments(prior_dir: Path) -> dict[str, dict]:
    """Earlier seq_id -> {cand_id, sequence_sha256, ...}: from the sidecar, else (older builds) from candidate_registry.parquet."""
    out: dict[str, dict] = {}
    side = prior_dir / "cand_id_assignments.tsv"
    if side.exists():
        for r in pd.read_csv(side, sep="\t", dtype=str, keep_default_na=False).to_dict("records"):
            out[r["seq_id"]] = r
    old = prior_dir / "candidate_registry.parquet"
    if old.exists():
        o = pd.read_parquet(old)
        for r in o.to_dict("records"):
            if r["seq_id"] not in out and r.get("cand_id"):
                out[r["seq_id"]] = {"seq_id": r["seq_id"], "cand_id": r["cand_id"], "sequence_sha256": hashlib.sha256(r["sequence"].encode()).hexdigest(),
                                    "first_run_id": r.get("run_id", ""), "first_bb_id": r.get("bb_id", ""), "first_source_tsv": r.get("source_tsv", ""),
                                    "first_seen_utc": "recovered_from_candidate_registry.parquet"}
    return out


def assign_ids(df: pd.DataFrame, prior: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Adds seq_id / cand_id / is_first_record to df. Returns (df, assignments table, stats). Raises RegistryError on seq_id collisions."""
    has = df.sequence != ""
    df["seq_id"] = ""
    df.loc[has, "seq_id"] = [seq_id(s) for s in df.sequence[has]]
    # collision: one seq_id, several different sequences (in this input, or against a stored assignment)
    coll = df[has].groupby("seq_id").sequence.nunique()
    coll = coll[coll > 1]
    if len(coll):
        raise RegistryError("seq_id collision: " + "; ".join(f"{k} has {n} different sequences" for k, n in coll.items()))
    for sid, sha in df[has].assign(sha=lambda d: [hashlib.sha256(s.encode()).hexdigest() for s in d.sequence]).groupby("seq_id").sha.first().items():
        if sid in prior and prior[sid]["sequence_sha256"] != sha:
            raise RegistryError(f"seq_id collision: {sid} is stored for a different sequence (sha256 {prior[sid]['sequence_sha256'][:12]}) than the one now ingested ({sha[:12]})")
    # earliest record per sequence = creation proxy (mtime of the source TSV), then source path, then row order
    order = df[has].sort_values(["source_mtime_ns", "source_tsv", "row_in_file"], kind="stable")
    first = order.drop_duplicates("seq_id", keep="first").set_index("seq_id")
    new_rows, cand = [], {}
    for sid, r in first.iterrows():
        if sid in prior:
            cand[sid] = prior[sid]["cand_id"]
        else:
            cand[sid] = f"TF1-{method3(r.method)}-{sid}"
            new_rows.append({"seq_id": sid, "cand_id": cand[sid], "sequence_sha256": hashlib.sha256(r.sequence.encode()).hexdigest(),
                             "first_run_id": r.run_id, "first_bb_id": r.bb_id, "first_source_tsv": r.source_tsv, "first_seen_utc": _utc(int(r.source_mtime_ns))})
    df["cand_id"] = [cand.get(s, "") for s in df.seq_id]
    first_idx = set(order.drop_duplicates("seq_id", keep="first").index)
    df["is_first_record"] = [i in first_idx for i in df.index]
    # assignments table = everything stored before + the new ones (stored entries are never rewritten)
    table = pd.DataFrame(list(prior.values()) + new_rows, columns=ASSIGN_COLS).drop_duplicates("seq_id", keep="first").sort_values("seq_id")
    return df, table, {"cand_ids_reused": int(len(first) - len(new_rows)), "cand_ids_new": len(new_rows)}


def _write(path: Path, writer) -> None:
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def build(root: Path | None = None, out_dir: Path | None = None, prior_dir: Path | None = None, quiet: bool = False) -> dict:
    root = root or ROOT
    out_dir = out_dir or root / "ledger"
    prior_dir = prior_dir or out_dir
    frames, problems, kinds = load_sources(root)
    if not frames:
        if not quiet:
            print("no candidates.tsv files found yet")
        out_dir.mkdir(exist_ok=True)
        summ = {"n_files": 0, "problems": problems}
        _write(out_dir / "registry_summary.json", lambda p: p.write_text(json.dumps(summ, indent=1)))
        return summ
    df = pd.concat(frames, ignore_index=True)
    df, assignments, id_stats = assign_ids(df, read_assignments(prior_dir))
    cls = [classify(s, q, c) for s, q, c in zip(df.status, df.sequence, df.molecule_class)]
    df["registry_status"] = [c[0] for c in cls]
    df["validation_reason"] = [c[1] for c in cls]
    try:
        import yaml
        epitope_ids = set(yaml.safe_load((root / "epitopes/epitope_definitions.yaml").read_text()))
    except Exception as e:  # the epitope check is skipped (and said so), never silently
        epitope_ids = None
        problems.append({"file": "epitopes/epitope_definitions.yaml", "problem": f"epitope ids not checked: {e}"})
    known = set(df.seq_id[df.seq_id != ""]) | set(assignments.seq_id)
    df["validation_warnings"] = [row_warnings(r, epitope_ids, known) for _, r in df.iterrows()]
    df["record_created_utc"] = [_utc(int(n)) for n in df.source_mtime_ns]
    for c in ("seq_id", "cand_id", "registry_status", "validation_reason", "validation_warnings", "record_created_utc"):
        df[c] = df[c].astype(str)  # keeps string dtype when a source file has a header and no rows
    # candidate = one row per unique generated sequence: the earliest generated record is the representative
    gen = df[df.registry_status == "generated"].copy()
    gen["n_records"] = gen.groupby("seq_id")["seq_id"].transform("count")
    cands = gen.sort_values(["source_mtime_ns", "source_tsv", "row_in_file"], kind="stable").drop_duplicates("seq_id", keep="first")
    out_dir.mkdir(exist_ok=True)
    _write(out_dir / "all_records.parquet", lambda p: df.to_parquet(p, index=False))
    _write(out_dir / "candidate_registry.parquet", lambda p: cands.to_parquet(p, index=False))
    _write(out_dir / "cand_id_assignments.tsv", lambda p: assignments.to_csv(p, sep="\t", index=False))
    rej_cols = ["run_id", "method", "epitope", "bb_id", "registry_status", "reject_reason", "validation_reason", "validation_warnings", "source_tsv"]
    _write(out_dir / "rejections.tsv", lambda p: df[df.registry_status.isin(["failed", "filtered", "invalid"])][rej_cols].to_csv(p, sep="\t", index=False))
    warn_counts: dict[str, int] = {}
    for w in df.validation_warnings:
        for item in filter(None, w.split(";")):
            key = item.split(":")[0]
            warn_counts[key] = warn_counts.get(key, 0) + 1
    summ = {
        "n_files": len(frames), "problems": problems,
        "n_files_by_kind": {k: sum(1 for kk in kinds if kk == k) for k in SOURCE_FILES},
        "records_total": int(len(df)),
        "by_status": df.registry_status.value_counts().to_dict(),
        "by_source_kind": df.source_kind.value_counts().to_dict(),
        "unknown_status_rows": int(df.validation_reason.str.startswith("unknown_status").sum()),
        "warnings_by_type": warn_counts,
        "unique_generated_sequences": int(len(cands)),
        "duplicate_sequence_records": int(len(gen) - len(cands)),
        **id_stats,
        "by_method_epitope": cands.groupby(["method", "epitope"]).size().rename("n").reset_index().to_dict("records"),
    }
    _write(out_dir / "registry_summary.json", lambda p: p.write_text(json.dumps(summ, indent=1)))
    if not quiet:
        print(json.dumps({k: v for k, v in summ.items() if k != "by_method_epitope"}, indent=1))
    return summ


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "build":
        opts = {args[i]: args[i + 1] for i in range(1, len(args) - 1, 2)}
        build(out_dir=Path(opts["--out"]) if "--out" in opts else None, prior_dir=Path(opts["--prior"]) if "--prior" in opts else None)
    else:
        print(__doc__)
