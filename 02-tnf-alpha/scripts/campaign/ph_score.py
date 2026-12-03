#!/usr/bin/env python
"""Queue pH-linkage scoring (scripts/ph/apbs_linkage.py, fast method A + PROPKA linkage P) for human Boltz-2 trimer predictions with usable support.

usage: ph_score.py --name w2 [--tags w2v1 mpnn1 ...] [--min-ipsae 0.25] [--submit]
Selects human predictions with ipSAE >= min and not yet scored (OUTROOT/<prediction>/record.tsv absent); writes work/ph/score_<name>/list.tsv and submits a CPU array
(day partition, 4 CPUs/task, fast mode: --methods A --dime 129 --no-pdb2pqr-check, ~13 s per complex). Collect with scripts/ph/collect_ph_apbs.py.
DDG sign: positive = binding weaker at pH 6.0 (desired). Scores are weak evidence (reports/ph_scoring_notes.md): usable for ranking within families and for
flagging wrong-direction designs, NOT as proof of an acid switch.
"""
import argparse, glob, os, subprocess, datetime
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
METHOD = "A_fast_dime129+P (apbs_linkage.py, pdie 4)"
_KEYS = None


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def scored_keys():
    """(design id, structure sha256, method) of every finished pH record (summary.json stores the input structure hash)"""
    global _KEYS
    if _KEYS is None:
        import json
        _KEYS = set()
        for f in glob.glob(f"{PROJ}/work/ph/score_*/*/summary.json"):
            try:
                d = json.load(open(f)); _KEYS.add((d["id"], d.get("cif_sha256"), METHOD))
            except Exception: pass
    return _KEYS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--tags", nargs="*"); ap.add_argument("--min-ipsae", type=float, default=0.25)
    ap.add_argument("--submit", action="store_true"); ap.add_argument("--chunk", type=int, default=6)
    a = ap.parse_args()
    files = [f"{PROJ}/tables/{t}_predictions.tsv" for t in a.tags] if a.tags else [f for f in sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv")) if "cal1" not in f and "seed" not in f]
    p = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True, sort=False)
    p = p[(p.species == "human") & (p.ipsae_binder_to_target >= a.min_ipsae)].drop_duplicates("prediction")
    root = f"{PROJ}/work/ph/score_{a.name}"; os.makedirs(root, exist_ok=True)
    rows = []
    for r in p.itertuples():
        out = f"{root}/{r.design_id}"
        g = glob.glob(f"{PROJ}/validation/*/boltz_results_{r.prediction}/predictions/{r.prediction}/{r.prediction}_model_0.cif")
        if not g: continue
        # cache identity = design id + SHA-256 of the input structure + method (independent review 2026-10-08: caching by design id alone blocks re-scoring of a new structure/protocol)
        key = (r.design_id, sha256_file(g[0]), METHOD)
        if os.path.exists(f"{out}/record.tsv") or key in scored_keys(): continue
        rows.append((r.design_id, g[0], "Z", "A,B,C"))
    lst = f"{root}/list_{datetime.datetime.now(datetime.timezone.utc):%H%M%S}.tsv"
    pd.DataFrame(rows).to_csv(lst, sep="\t", header=False, index=False)
    n = len(rows); ntask = max(1, -(-n // a.chunk))
    print(f"{n} human predictions to score -> {lst} ({ntask} array tasks)")
    if a.submit and n:
        jid = subprocess.check_output(["sbatch", "--parsable", f"--array=0-{ntask - 1}%4", "-J", f"ph_{a.name}", "-t", "00:40:00", f"{PROJ}/jobs/ph_apbs.sbatch", lst, root, str(a.chunk),
                                       "--methods", "A", "--dime", "129", "--no-pdb2pqr-check"], text=True).strip()
        with open(f"{PROJ}/logs/campaign_jobs.tsv", "a") as fh:
            fh.write(f"{jid}\tph_{a.name}\tCPU pH linkage scoring (fast A + P), {n} human complexes\t{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n")
        print("submitted", jid)


if __name__ == "__main__":
    main()
