#!/usr/bin/env python
"""Step 1b: RCSB data-API and UniProt REST metadata for 1TNF / 2TNF / P01375 / P06804.

For every record the script fetches a fresh copy and
  * if targets/meta/<name> already exists (e.g. from the interrupted first attempt): compares normalised JSON/FASTA text;
    identical -> existing file kept (verified); different -> old file moved to targets/meta/_superseded/<ts>/ and replaced;
  * if it does not exist: written.
All HTTP statuses, UTC times, sha256 of the saved bytes and the UniProt release headers are logged to
targets/meta/META_VERIFICATION.tsv .  targets/meta/meta_fetch_time.txt holds the UTC time of this (latest) fetch run.
Needs internet.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from common import META, sha256_bytes, utc_now, write_tsv  # noqa: E402

UA = {"User-Agent": "tnf-alpha-research-fetch/1.0", "Accept": "application/json"}
RCSB = "https://data.rcsb.org/rest/v1/core"
UNIPROT = "https://rest.uniprot.org"

ITEMS = []  # (filename, url, kind)
for pid in ("1TNF", "2TNF"):
    ITEMS.append((f"rcsb_entry_{pid}.json", f"{RCSB}/entry/{pid}", "json"))
    for ent in (1, 2):  # entity 2 does not exist as polymer entity -> expected 404 (documents absence)
        ITEMS.append((f"rcsb_entity_{pid}_{ent}.json", f"{RCSB}/polymer_entity/{pid}/{ent}", "json"))
    for asm in (1, 2):  # assembly 2 does not exist -> expected 404
        ITEMS.append((f"rcsb_assembly_{pid}_{asm}.json", f"{RCSB}/assembly/{pid}/{asm}", "json"))
    for ch in "ABC":
        ITEMS.append((f"rcsb_instance_{pid}_{ch}.json", f"{RCSB}/polymer_entity_instance/{pid}/{ch}", "json"))
for ent in (2, 3):  # 2TNF: TRS and IPA
    ITEMS.append((f"rcsb_nonpolymer_entity_2TNF_{ent}.json", f"{RCSB}/nonpolymer_entity/2TNF/{ent}", "json"))
for acc in ("P01375", "P06804"):
    ITEMS.append((f"uniprot_{acc}.json", f"{UNIPROT}/uniprotkb/{acc}.json", "json"))
    ITEMS.append((f"uniprot_{acc}.fasta", f"{UNIPROT}/uniprotkb/{acc}.fasta", "text"))
    ITEMS.append((f"unisave_{acc}.json", f"{UNIPROT}/unisave/{acc}?format=json", "json"))


def get(url, accept_json=True):
    last = None
    for attempt in range(3):
        try:
            h = dict(UA)
            if not accept_json:
                h["Accept"] = "text/plain"
            r = requests.get(url, headers=h, timeout=90)
            return r
        except requests.RequestException as e:  # pragma: no cover
            last = e
            time.sleep(3)
    raise RuntimeError(f"fetch failed {url}: {last}")


def canon(kind, b):
    if kind == "json":
        return json.dumps(json.loads(b), sort_keys=True)
    return b.decode().strip()


def main():
    META.mkdir(parents=True, exist_ok=True)
    t_run = utc_now()
    stamp = t_run.replace(":", "").replace("-", "")
    rows = []
    for name, url, kind in ITEMS:
        t0 = utc_now()
        r = get(url, accept_json=(kind == "json"))
        time.sleep(1.0)
        body = r.content
        dest = META / name
        status = "written"
        old_sha = ""
        if dest.exists():
            old_bytes = dest.read_bytes()
            old_sha = sha256_bytes(old_bytes)
            try:
                same = canon(kind, old_bytes) == canon(kind, body)
            except Exception:
                same = old_bytes == body
            if same:
                status = "verified_identical_kept_existing"
            else:
                sup = META / "_superseded" / stamp
                sup.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(sup / name))
                dest.write_bytes(body)
                status = "content_differed_old_moved_to__superseded"
        else:
            dest.write_bytes(body)
        saved = dest.read_bytes()
        rows.append(dict(utc_time=t0, name=name, url=url, http_status=r.status_code, bytes=len(saved),
                         sha256_saved=sha256_bytes(saved), sha256_previous=old_sha, status=status,
                         uniprot_release=r.headers.get("X-UniProt-Release", ""),
                         uniprot_release_date=r.headers.get("X-UniProt-Release-Date", ""),
                         uniprot_api_deployment=r.headers.get("X-API-Deployment-Date", ""),
                         http_date=r.headers.get("Date", "")))
    (META / "meta_fetch_time.txt").write_text(t_run + "\n")
    cols = ["utc_time", "name", "url", "http_status", "bytes", "sha256_saved", "sha256_previous", "status",
            "uniprot_release", "uniprot_release_date", "uniprot_api_deployment", "http_date"]
    write_tsv(META / "META_VERIFICATION.tsv", rows, cols)
    n_same = sum(r["status"].startswith("verified_identical") for r in rows)
    n_new = sum(r["status"] == "written" for r in rows)
    n_diff = sum(r["status"].startswith("content_differed") for r in rows)
    print(f"records: {len(rows)}  identical-to-existing: {n_same}  newly written: {n_new}  differed (old superseded): {n_diff}")
    for r in rows:
        if r["http_status"] != 200 or r["status"].startswith("content_differed"):
            print(f"  {r['name']}: HTTP {r['http_status']} {r['status']}")
    rel = {(r["uniprot_release"], r["uniprot_release_date"]) for r in rows if r["uniprot_release"]}
    print("UniProt release headers:", rel)


if __name__ == "__main__":
    main()
