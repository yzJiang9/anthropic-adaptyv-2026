#!/usr/bin/env python
"""Stage B of the oracle loop: variants that passed Boltz-2 on one species (ipSAE >= min and interface PAE <= max) are tested on the OTHER species too.

usage: stage_b.py --from evo1a --to evo1b [--min-ipsae 0.30] [--max-ipae 10] [--submit]
A variant is skipped if it already has a prediction for the other species in ANY tables/*_predictions.tsv or a queued YAML for it exists (boltz_inputs/*/*/*.yaml).
"""
import argparse, glob, os, re, subprocess
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="src", required=True); ap.add_argument("--to", required=True)
    ap.add_argument("--min-ipsae", type=float, default=0.30); ap.add_argument("--max-ipae", type=float, default=10.0); ap.add_argument("--submit", action="store_true")
    ap.add_argument("--chunk", type=int, default=24)
    a = ap.parse_args()
    p = pd.read_csv(f"{PROJ}/tables/{a.src}_predictions.tsv", sep="\t")
    p = p[p.ipsae_binder_to_target.notna()]
    queued = set()
    for f in glob.glob(f"{PROJ}/boltz_inputs/*/c*/*.yaml"):
        m = re.search(r"((?:tnf|cal)_[0-9a-f]{12})__(human|mouse)__", os.path.basename(f))
        if m: queued.add(m.groups())
    for f in glob.glob(f"{PROJ}/tables/*_predictions.tsv"):
        if "cal1" in f or "seed" in f: continue
        d = pd.read_csv(f, sep="\t")
        queued |= set(zip(d.design_id, d.species))
    good = p[(p.ipsae_binder_to_target >= a.min_ipsae) & (p.interface_pae_median <= a.max_ipae)]
    rows = []
    for r in good.itertuples():
        other = "mouse" if r.species == "human" else "human"
        if (r.design_id, other) not in queued:
            rows.append(dict(design_id=r.design_id, other=other, ipsae_first=r.ipsae_binder_to_target))
    q = pd.DataFrame(rows).drop_duplicates("design_id")
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    print(f"{len(good)} passing predictions in {a.src}; {len(q)} designs need the other species ({q.other.value_counts().to_dict() if len(q) else {}})")
    if not len(q): return
    q["sequence"] = q.design_id.map(reg.sequence)
    q = q.sort_values("ipsae_first", ascending=False).reset_index(drop=True); q["rank"] = range(1, len(q) + 1)
    for sp, g in q.groupby("other"):
        fn = f"{PROJ}/tables/{a.to}_queue_{sp}.tsv"; g[["design_id", "sequence", "rank"]].to_csv(fn, sep="\t", index=False)
        cmd = [PY, f"{PROJ}/scripts/campaign/launch_boltz.py", "--designs", fn, "--tag", a.to, "--chunk", str(a.chunk), "--species", sp, "--time", "03:00:00"] + (["--submit"] if a.submit else [])
        print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip().replace("\n", " | ")[:300])


if __name__ == "__main__":
    main()
