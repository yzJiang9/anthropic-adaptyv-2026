#!/usr/bin/env python
"""Publish the result files of a finished shortlist novelty run (novelty/research_set_v1/shortlist_run) to the directory read by scripts/campaign/final_select.py,
make_submission.py and review_card.py (novelty/research_set_v1/novelty_summary.tsv etc.).

  * the files currently in the destination (written by the coordinator's earlier run of 2026-10-08 05:23Z, jobs 12355994-12355999) are first COPIED, once, to
    <dest>/prev_coordinator_run_<mtime>/ together with a sha256 manifest (nothing is deleted or modified in place);
  * the new files are copied to <name>.tmp and renamed (atomic replace);
  * PUBLISHED_FROM.txt records the run directory, the job ids, the sha256 of every published file and the UTC time.
Refuses to publish when the run is incomplete (scope.json: screen_complete false) unless --force-incomplete.

usage: publish_novelty.py [--run novelty/research_set_v1/shortlist_run] [--dest novelty/research_set_v1]
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import PROJ

FILES = ["novelty_summary.tsv", "novelty_full.csv", "hits_seq.tsv", "hits_struct.tsv", "scope.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{PROJ}/novelty/research_set_v1/shortlist_run")
    ap.add_argument("--dest", default=f"{PROJ}/novelty/research_set_v1")
    ap.add_argument("--force-incomplete", action="store_true")
    a = ap.parse_args()
    sc = json.load(open(f"{a.run}/scope.json"))
    if not sc.get("screen_complete") and not a.force_incomplete:
        sys.exit(f"run is incomplete (missing: {sc.get('missing')}); not publishing")
    for f in FILES:
        if not os.path.exists(f"{a.run}/{f}"):
            sys.exit(f"{a.run}/{f} missing")
    old = [f for f in FILES if os.path.exists(f"{a.dest}/{f}")]
    if old and os.path.exists(f"{a.dest}/PUBLISHED_FROM.txt"):
        old = []                                             # the files in the destination were written by an earlier call of this script: nothing of the coordinator's left to back up
    if old:
        mt = datetime.datetime.fromtimestamp(os.path.getmtime(f"{a.dest}/novelty_summary.tsv"), datetime.timezone.utc).strftime("%Y%m%dT%H%MZ")
        bk = f"{a.dest}/prev_coordinator_run_{mt}"
        if not os.path.exists(bk):
            os.makedirs(bk)
            with open(f"{bk}/MANIFEST_sha256.txt", "w") as m:
                for f in old:
                    shutil.copy2(f"{a.dest}/{f}", f"{bk}/{f}")
                    m.write(f"{sha(f'{bk}/{f}')}  {f}\n")
            print(f"previous files copied to {bk}")
    lines = []
    for f in FILES:
        tmp = f"{a.dest}/{f}.tmp{os.getpid()}"
        shutil.copy2(f"{a.run}/{f}", tmp)
        os.replace(tmp, f"{a.dest}/{f}")
        lines.append(f"{sha(f'{a.dest}/{f}')}  {f}")
    jobs = json.dumps(json.load(open(f"{a.run}/submitted_jobs.json"))) if os.path.exists(f"{a.run}/submitted_jobs.json") else ""
    with open(f"{a.dest}/PUBLISHED_FROM.txt", "w") as m:
        m.write(f"published_utc {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\nsource_run {os.path.relpath(a.run, PROJ)}\nscript scripts/shortlist/publish_novelty.py\n"
                f"submitted_jobs {jobs}\nscreen_scope {sc.get('scope')}\ntool_versions {json.dumps(sc.get('tool_versions'))}\nsha256 of the published files:\n" + "\n".join(lines) + "\n")
    print("published:", ", ".join(FILES), "->", a.dest)


if __name__ == "__main__":
    main()
