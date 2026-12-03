#!/usr/bin/env python
"""Design registry keyed by IMMUTABLE ids (lesson from the EGFR project: display names / drafts numbering caused wrong parents).

design_id = 'tnf_' + sha256(sequence)[:12]   (same sequence -> same id, whatever the run; different sequence -> different id)
Every other table (candidates.csv, prediction_runs.csv, metrics.json, submission) must reference design_id and carry the sequence
hash, never a free-text name. register() refuses to overwrite an existing id with a different sequence or change immutable fields.
"""
import csv, hashlib, os, re, sys
from datetime import datetime, timezone

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
REGISTRY = os.path.join(PROJ, "tables", "designs_registry.tsv")
FIELDS = ["design_id", "seq_sha256", "sequence", "length", "generator", "generator_version", "run_tag", "generator_native_id",
          "spec_name", "epitope_id", "groove", "crop", "ss_condition", "target_species_generation", "target_file", "target_sha256",
          "parent_id", "backbone_sha256", "family_id", "seed_or_batch", "design_cif", "refold_cif", "registered_utc", "notes"]
IMMUTABLE = ["design_id", "seq_sha256", "sequence", "generator", "generator_version", "run_tag", "generator_native_id", "spec_name",
             "epitope_id", "target_file", "target_sha256", "parent_id", "backbone_sha256"]
AA = set("ACDEFGHIKLMNPQRSTVWY")


def seq_sha(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()


def make_id(seq: str) -> str:
    return "tnf_" + seq_sha(seq)[:12]


def read(path=REGISTRY):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as fh:
        return {r["design_id"]: r for r in csv.DictReader(fh, delimiter="\t")}


def write(rows, path=REGISTRY):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for k in sorted(rows):
            w.writerow({f: rows[k].get(f, "") for f in FIELDS})
    os.replace(tmp, path)          # atomic: never leave a half-written registry


def register(new_rows, path=REGISTRY):
    """new_rows: list of dicts with at least sequence + provenance fields. Returns list of design_ids (same order)."""
    reg = read(path)
    ids = []
    for r in new_rows:
        seq = str(r["sequence"]).strip()
        if not seq or set(seq) - AA:
            raise ValueError(f"illegal sequence for {r.get('generator_native_id')}: {seq[:30]}")
        did = make_id(seq)
        row = dict(r)
        row.update(design_id=did, seq_sha256=seq_sha(seq), sequence=seq, length=len(seq))
        row.setdefault("registered_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        if did in reg:
            old = reg[did]
            if old["sequence"] != seq:
                raise ValueError(f"id collision {did}: different sequences")
            for f in IMMUTABLE:
                if row.get(f, "") not in ("", None) and old.get(f, "") not in ("", None) and str(row[f]) != str(old[f]):
                    # same sequence produced again by another run/spec: keep the first registration, record the duplicate in notes
                    reg[did]["notes"] = (old.get("notes", "") + f"; duplicate_from={row.get('run_tag')}:{row.get('generator_native_id')}").strip("; ")
                    break
        else:
            reg[did] = {f: ("" if row.get(f) is None else str(row.get(f))) for f in FIELDS}
        ids.append(did)
    write(reg, path)
    return ids


if __name__ == "__main__":
    reg = read()
    print(f"{len(reg)} designs registered in {REGISTRY}")
