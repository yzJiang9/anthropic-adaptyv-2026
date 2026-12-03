#!/usr/bin/env python
"""make_relax_list.py - list of structures to relax (restrained relaxation, scripts/quality/relax_restrained.py).

For every research design (work/research_set_v1.txt):
  * AF2 human  : every canonical fused_template prediction (seed 0: af2_m1, af2_m2; the seed-1 replicate af2_s1_m1/m2 and further seeds when present)
  * AF2 mouse  : seed 0 only (af2_m1, af2_m2)
  * Boltz-2 human: every canonical seed (boltz_seed1/2/3).  Boltz mouse complexes are NOT relaxed (the pH mechanism check is a human-complex analysis; the
    mouse Boltz structures are only quality-checked).
Order (three priority groups, so that the structures that carry the pH verdict are relaxed first):
  0: human af2_m1, af2_m2, boltz_seed1, af2_s1_m1      1: mouse af2_m1, af2_m2      2: all other human structures (af2_s1_m2, boltz_seed2, boltz_seed3, ...)
Output columns: design_id, source, species, path.
usage: make_relax_list.py [--out work/quality/relax_list.tsv] [--only-new]   (--only-new skips structures that already have a structures_relaxed/<design>/<source>_<species>_relaxed.json with the same input sha256)
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import structure_index as si
import structure_quality as sq
import relax_restrained as rr

PROJ = si.PROJ
MAX_BREAKS_TOTAL = 40           # same eligibility cut as ph_multiconf.py: a sample with more peptide breaks than this is a failed prediction and is not relaxed


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(only_new=False, ids=None):
    ids = ids or si.research_ids()
    rows = []
    first_group = ("af2_m1", "af2_m2", "boltz_seed1", "af2_s1_m1")
    for r in si.af2_for(ids, ("human", "mouse"), ("fused_template",)):
        if not (r["canonical"] and r["exists"]):
            continue
        if r["species"] == "mouse":
            if r["source"] in ("af2_m1", "af2_m2"):
                rows.append((1, r["design_id"], r["source"], r["species"], r["path"]))
        else:
            rows.append((0 if r["source"] in first_group else 2, r["design_id"], r["source"], r["species"], r["path"]))
    for r in si.boltz_for(ids, ("human",)):
        if r["canonical"]:
            if sum(1 for c, a, b, d, g in sq.peptide_bonds(sq.load_atoms(r["path"])) if d > sq.CN_BREAK) > MAX_BREAKS_TOTAL:
                continue
            rows.append((0 if r["source"] in first_group else 2, r["design_id"], r["source"], r["species"], r["path"]))
    rows.sort(key=lambda t: (t[0], t[2], t[1]))
    out = []
    for pri, d, s, sp, p in rows:
        if only_new:
            js = f"{PROJ}/structures_relaxed/{d}/{s}_{sp}_relaxed.json"
            if os.path.exists(js):
                try:
                    j = json.load(open(js))
                    if j.get("input_sha256") == sha256(p) and rr.record_ok(j):
                        continue
                except Exception:
                    pass
        out.append((d, s, sp, p))
    return out


def needed_for_multiconf(ids=None, max_conf=8):
    """human predictions that ph_multiconf.collect() will take as conformers (same eligibility and de-duplication, original + relaxed pairs up to max_conf), assuming each can be relaxed;
    returns rows (design, source, species, path)"""
    sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/ph")
    import ph_multiconf as pm
    ids = ids or si.research_ids()
    preds = si.af2_for(ids, ("human",), ("fused_template",)) + si.boltz_for(ids, ("human",))
    out = []
    for d in ids:
        mine = {p["source"]: p for p in preds if p["design_id"] == d and p["canonical"] and p["exists"]}
        order = [x for x in pm.PRED_ORDER if x in mine] + sorted(x for x in mine if x not in pm.PRED_ORDER)
        n, seen = 0, set()
        for x in order:
            if n >= max_conf:
                break
            nb, nt, ni = pm._breaks(mine[x]["path"])
            h = sq.sha256(mine[x]["path"])
            if nb > 0 or nt > pm.MAX_BREAKS_TOTAL or ni > 0 or h in seen:
                continue
            seen.add(h)
            out.append((d, x, "human", mine[x]["path"]))
            n += 2
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PROJ}/work/quality/relax_list.tsv")
    ap.add_argument("--only-new", action="store_true")
    ap.add_argument("--needed-only", action="store_true", help="human predictions that ph_multiconf will use (eligible, non-duplicate, <= 4 predictions per design) + AF2 mouse m1/m2; skips already relaxed")
    a = ap.parse_args()
    if a.needed_only:
        need = needed_for_multiconf()
        mouse = [(d, s, sp, p) for (d, s, sp, p) in build(False) if sp == "mouse"]
        rows = []
        for (d, s, sp, p) in need + mouse:
            js = f"{PROJ}/structures_relaxed/{d}/{s}_{sp}_relaxed.json"
            done = False
            if os.path.exists(js):
                try:
                    j = json.load(open(js))
                    done = j.get("input_sha256") == sha256(p) and rr.record_ok(j)
                except Exception:
                    pass
            if not done:
                rows.append((d, s, sp, p))
        with open(a.out, "w") as fh:
            for r in rows:
                fh.write("\t".join(r) + "\n")
        print(f"{len(need)} human predictions needed by ph_multiconf + {len(mouse)} mouse; {len(rows)} still to relax -> {a.out}")
        sys.exit(0)
    rows = build(a.only_new)
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    print(f"{len(rows)} structures -> {a.out}")
