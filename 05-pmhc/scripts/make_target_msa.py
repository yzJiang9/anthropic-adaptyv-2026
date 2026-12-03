#!/usr/bin/env python3
"""Fetch single-chain MSAs for the PUBLIC target chains (HLA heavy chain, beta2m) from the ColabFold server via Boltz's client.
Only sequences from data/processed/target_manifest.json are sent -- never a designed binder (DECISIONS D-005).
Run once on the interactive host (compute nodes are offline); outputs are cached and hashed."""
import json, hashlib, sys, datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "data/processed/msa"; out.mkdir(parents=True, exist_ok=True)
man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())
from boltz.data.msa.mmseqs2 import run_mmseqs2
rec = {}
for key in ("HLA", "B2M"):
    seq = man["assay_construct"][key]["sequence"]
    res = run_mmseqs2([seq], prefix=str(out / f"tmp_{key}"), use_env=True, use_filter=True, use_pairing=False)
    msa = res[0] if isinstance(res, tuple) else res
    a3m = msa[0] if isinstance(msa, list) else msa
    lines = a3m.strip().splitlines()
    assert lines and lines[0].startswith(">") and lines[1].strip() == seq, f"{key}: first MSA record is not the query"
    n = sum(1 for l in lines if l.startswith(">"))
    p = out / f"{key}.a3m"; tmp = p.with_suffix(".tmp"); tmp.write_text(a3m if a3m.endswith("\n") else a3m + "\n"); tmp.replace(p)
    rec[key] = dict(path=f"data/processed/msa/{key}.a3m", n_sequences=n, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), query_sha256=hashlib.sha256(seq.encode()).hexdigest())
    print(key, n, "sequences", p)
rec["server"] = "https://api.colabfold.com (via boltz.data.msa.mmseqs2.run_mmseqs2, boltz 2.2.1)"
rec["fetched_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
(out / "msa_manifest.json").write_text(json.dumps(rec, indent=1))
