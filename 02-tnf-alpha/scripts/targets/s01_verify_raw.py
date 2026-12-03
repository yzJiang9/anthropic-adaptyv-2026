#!/usr/bin/env python
"""Step 1: verify (and, if missing, download) the original RCSB coordinate files for 1TNF and 2TNF (+ Asp143 donor structures).

* Files that already exist in targets/raw/ are NEVER overwritten.  They are verified by downloading a fresh copy into a
  temporary directory ($TMPDIR, i.e. outside targets/raw) and comparing sha256 + size + HTTP headers.
* Files that do not exist yet are downloaded into targets/raw/ (original download) and logged in download_log.tsv.
* targets/raw/CHECKSUMS.sha256 (sha256sum -c compatible) is (re)written for the original files.
* targets/raw/verification_redownload.tsv documents every verification download (UTC time, URL, sha256 of old and fresh);
  rows are APPENDED, so earlier verification runs stay on record.

Donor structures (wild-type human TNF chains used ONLY to graft the side chain of Asp143 onto 1TNF, see s03b/s04) are handled
the same way into targets/raw/donors/ (own CHECKSUMS.sha256, download_log.tsv, verification_redownload.tsv); in addition each donor
file is compared with the reference copy stored under references/complexes/raw/ (read-only reference) when
that copy exists.

usage: s01_verify_raw.py [--no-originals] [--no-donors]
Needs internet (interactive node only).  Offline reproduction uses `sha256sum -c CHECKSUMS.sha256` in targets/raw and targets/raw/donors.
"""
import csv
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
from common import PROJ, RAW, sha256_file, utc_now  # noqa: E402

FILES = ["1TNF.pdb", "1TNF.cif", "1TNF.pdb1", "1TNF-assembly1.cif",
         "2TNF.pdb", "2TNF.cif", "2TNF.pdb1", "2TNF-assembly1.cif"]
PROBES = ["1TNF-assembly2.cif", "1TNF.pdb2", "2TNF-assembly2.cif", "2TNF.pdb2"]  # expected 404: only assembly 1 exists
# wild-type human TNF donors for the Asp143 graft (chosen in scripts/targets/s03b_d143_audit.py from a scan of all local TNF structures;
# 4TWT and 7KPB were named by the coordinator, the others are well-resolved wild-type chains with an unperturbed Asp143 carboxylate)
DONORS = ["9OJO", "9BN7", "5M2J", "3L9J", "2AZ5", "7JRA", "5M2I", "5M2M", "4TWT", "7KPB"]
DONOR_DIR = RAW / "donors"
COMPLEXES_RAW = PROJ / "references" / "complexes" / "raw"
BASE = "https://files.rcsb.org/download/"
UA = {"User-Agent": "tnf-alpha-research-fetch/1.0"}
COLS = ["utc_time", "url", "file", "action", "http_code", "bytes_fresh", "bytes_existing", "sha256_existing", "sha256_fresh",
        "identical", "content_length_hdr", "last_modified_hdr", "etag_hdr", "content_type_hdr", "server_date_hdr",
        "sha256_complexes_agent_copy", "identical_to_complexes_agent_copy"]


def fetch(url, dest):
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=60, stream=True)
            code = r.status_code
            hdr = {k.lower(): v for k, v in r.headers.items()}
            n = 0
            if code == 200:
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
                        n += len(chunk)
            return code, hdr, n
        except requests.RequestException as e:  # pragma: no cover
            last = e
            time.sleep(3)
    raise RuntimeError(f"download failed for {url}: {last}")


def append_tsv(path, rows, cols):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else ("true" if r.get(c) is True else "false" if r.get(c) is False else r.get(c)) for c in cols])


def process(files, dest_dir, tmpdir, probes=(), compare_dir=None):
    """verify/download `files` into dest_dir; returns (verification rows, new-download rows)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    ver, new = [], []
    for fn in files:
        url = BASE + fn
        tmp = tmpdir / fn
        t0 = utc_now()
        code, hdr, n = fetch(url, tmp)
        time.sleep(1.0)
        if code != 200:
            raise SystemExit(f"{url} returned HTTP {code}")
        fresh = sha256_file(tmp)
        existing = dest_dir / fn
        if existing.exists():
            old = sha256_file(existing)
            match, action = old == fresh, "verified_existing"
            if not match:
                print(f"WARNING: {fn} differs from a fresh download (old {old[:12]} vs fresh {fresh[:12]}); "
                      f"existing file left untouched, fresh copy kept in {tmpdir}", file=sys.stderr)
        else:
            shutil.copy2(tmp, existing)
            old, match, action = "", True, "new_original_download"
            new.append(dict(utc_time=t0, url=url, file=fn, http_code=code, bytes=n))
        other = None
        other_match = None
        if compare_dir is not None and (compare_dir / fn).exists():
            other = sha256_file(compare_dir / fn)
            other_match = other == sha256_file(existing)
        ver.append(dict(utc_time=t0, url=url, file=fn, action=action, http_code=code, bytes_fresh=n, bytes_existing=existing.stat().st_size,
                        sha256_existing=old, sha256_fresh=fresh, identical=match, content_length_hdr=hdr.get("content-length", ""),
                        last_modified_hdr=hdr.get("last-modified", ""), etag_hdr=hdr.get("etag", ""),
                        content_type_hdr=hdr.get("content-type", ""), server_date_hdr=hdr.get("date", ""),
                        sha256_complexes_agent_copy=other, identical_to_complexes_agent_copy=other_match))
    for fn in probes:
        url = BASE + fn
        t0 = utc_now()
        code, hdr, n = fetch(url, tmpdir / fn)
        time.sleep(1.0)
        ver.append(dict(utc_time=t0, url=url, file=fn, action="probe_expected_404", http_code=code, bytes_fresh=n,
                        content_length_hdr=hdr.get("content-length", ""), content_type_hdr=hdr.get("content-type", ""),
                        server_date_hdr=hdr.get("date", "")))
    return ver, new


def write_outputs(dest_dir, files, ver, new):
    append_tsv(dest_dir / "verification_redownload.tsv", ver, COLS)
    if new:
        append_tsv(dest_dir / "download_log.tsv", new, ["utc_time", "url", "file", "http_code", "bytes"])
    with open(dest_dir / "CHECKSUMS.sha256", "w") as f:
        for fn in files:
            f.write(f"{sha256_file(dest_dir / fn)}  {fn}\n")


def main():
    do_orig = "--no-originals" not in sys.argv
    do_donors = "--no-donors" not in sys.argv
    RAW.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix="verify_raw_", dir=os.environ.get("TMPDIR", None)))
    bad = []
    try:
        if do_orig:
            ver, new = process(FILES, RAW, tmpdir, probes=PROBES)
            write_outputs(RAW, FILES, ver, new)
            bad += [r["file"] for r in ver if r["action"] == "verified_existing" and not r["identical"]]
            n_ok = sum(1 for r in ver if r["action"] == "verified_existing" and r["identical"])
            print(f"originals: verified identical {n_ok}/{sum(1 for r in ver if r['action'] == 'verified_existing')}; new downloads {len(new)}")
            print("  probe status:", {r["file"]: r["http_code"] for r in ver if r["action"] == "probe_expected_404"})
        if do_donors:
            dfiles = [f"{p}.cif" for p in DONORS]
            ver, new = process(dfiles, DONOR_DIR, tmpdir, compare_dir=COMPLEXES_RAW)
            write_outputs(DONOR_DIR, dfiles, ver, new)
            bad += [r["file"] for r in ver if r["action"] == "verified_existing" and not r["identical"]]
            cmp_bad = [r["file"] for r in ver if r["identical_to_complexes_agent_copy"] is False]
            n_cmp = sum(1 for r in ver if r["identical_to_complexes_agent_copy"] is not None)
            print(f"donors: new downloads {len(new)}; verified existing {sum(1 for r in ver if r['action'] == 'verified_existing')}; "
                  f"identical to reference copy: {n_cmp - len(cmp_bad)}/{n_cmp}; mismatching: {cmp_bad}")
            bad += cmp_bad
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if bad:
        print("PROBLEMS:", bad, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
