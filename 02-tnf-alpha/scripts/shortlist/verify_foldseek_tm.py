#!/usr/bin/env python
"""Independent check of the Foldseek TM-scores that decide the structural level: for every design the best PDB100 hit and the best AFDB Swiss-Prot hit of the ESMFold monomer (and of
the AF2-complex binder chain) are downloaded (RCSB entry in PDB format / AlphaFold DB model v6 file; internet: interactive node only, neutral User-Agent, one new directory per
download) and the design is aligned to all chains of that entry with US-align (sequence-independent TM-align).  Compared: Foldseek qTM (normalised by the design length) vs US-align TM1 (normalised by the design length), plus US-align RMSD.
Downloaded files are untrusted data: they are only read by US-align (a binary) and by `python -I` / gemmi-free text parsing here; nothing is executed from them.

usage: verify_foldseek_tm.py [--run novelty/research_set_v1/shortlist_run] [--max-mb 12] [--out work/shortlist/verify_tm/verify_foldseek_tm.tsv]
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EGFR, PROJ, SHORT, research_ids

UA = "tnf-alpha-research-fetch/1.0"
USALIGN = f"{EGFR}/tools/USalign"
FS_COLS = "query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader".split(",")


def best_hits(work, src, db):
    best = {}
    for fp in glob.glob(f"{work}/struct/{src}__{db}.*.tsv"):
        for l in open(fp):
            p = l.rstrip("\n").split("\t")
            if len(p) < 16:
                continue
            h = dict(zip(FS_COLS, p))
            q = float(h["qtmscore"])
            if h["query"] not in best or q > best[h["query"]][0]:
                best[h["query"]] = (q, float(h["ttmscore"]), h["target"], int(float(h["alnlen"])))
    return best


def download(name, outdir, max_mb, url):
    d = os.path.join(outdir, f"dl_{name}")
    path = os.path.join(d, f"{name}.pdb")
    if os.path.exists(path):
        return path
    os.makedirs(d, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            n = int(r.headers.get("Content-Length") or 0)
            if n > max_mb * 1e6:
                return None
            data = r.read(int(max_mb * 1e6) + 1)
            if len(data) > max_mb * 1e6:
                return None
    except Exception as e:                                                         # no PDB-format file (large cryo-EM entries) or network problem
        print(f"  download {name} failed: {type(e).__name__}", flush=True)
        return None
    open(path, "wb").write(data)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=f"{PROJ}/novelty/research_set_v1/shortlist_run")
    ap.add_argument("--max-mb", type=float, default=12)
    ap.add_argument("--out", default=f"{SHORT}/verify_tm/verify_foldseek_tm.tsv")
    a = ap.parse_args()
    W = f"{a.run}/work"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rows = []
    for src in ("esm", "cplx"):
        qpdb_dir = f"{W}/esm" if src == "esm" else f"{W}/struct_in"
        for db in ("pdb", "afsp"):
            for q, (qtm, ttm, target, aln) in sorted(best_hits(W, src, db).items()):
                if db == "pdb":
                    m = re.match(r"([0-9a-z]{4})-assembly", target)
                    if not m:
                        continue
                    name, url = m.group(1), f"https://files.rcsb.org/download/{m.group(1)}.pdb"
                else:
                    name, url = target, f"https://alphafold.ebi.ac.uk/files/{target}.pdb"
                qp = f"{qpdb_dir}/{q}.pdb"
                if not os.path.exists(qp):
                    continue
                tp = download(name, f"{SHORT}/verify_tm", a.max_mb, url)
                if tp is None:
                    rows.append(dict(design_id=q, source=src, db=db, foldseek_hit=target, foldseek_qtm=round(qtm, 4), foldseek_ttm=round(ttm, 4), usalign_status="not_downloaded"))
                    continue
                out = subprocess.run([USALIGN, qp, tp, "-mol", "prot", "-ter", "1", "-outfmt", "2"], capture_output=True, text=True).stdout.strip().splitlines()
                best = None
                for l in out:
                    if l.startswith("#"):
                        continue
                    f = l.split("\t")
                    tm1, tm2, rm, lali = float(f[2]), float(f[3]), float(f[4]), int(f[10])
                    if best is None or tm1 > best[0]:
                        best = (tm1, tm2, rm, lali, f[1].split(":")[-1])
                rows.append(dict(design_id=q, source=src, db=db, foldseek_hit=target, foldseek_qtm=round(qtm, 4), foldseek_ttm=round(ttm, 4), usalign_status="ok", usalign_TM_norm_design=best[0],
                                 usalign_TM_norm_target=best[1], usalign_rmsd_A=best[2], usalign_Lali=best[3], usalign_best_chain=best[4], diff_qtm=round(best[0] - qtm, 4)))
                print(f"{q} {src} {db} {target}: Foldseek qTM {qtm:.3f} | US-align TM {best[0]:.3f} RMSD {best[2]:.2f} A over {best[3]} residues (chain {best[4]})", flush=True)
    cols = ["design_id", "source", "db", "foldseek_hit", "foldseek_qtm", "foldseek_ttm", "usalign_status", "usalign_TM_norm_design", "usalign_TM_norm_target", "usalign_rmsd_A", "usalign_Lali", "usalign_best_chain", "diff_qtm"]
    with open(a.out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["usalign_status"] == "ok"]
    if ok:
        d = [abs(r["diff_qtm"]) for r in ok]
        print(f"{len(ok)} checked, {len(rows) - len(ok)} not downloaded; |US-align TM - Foldseek qTM|: median {sorted(d)[len(d) // 2]:.3f}, max {max(d):.3f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
