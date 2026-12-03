#!/usr/bin/env python
"""structure_index.py - enumerate the predicted complexes (AF2-multimer, Boltz-2) of designs, with stable 'source' labels.

Shared by structure_quality.py, relax_restrained.py and ph_multiconf.py (track "quality").  Read-only: nothing under validation/ or tables/
is written here.  All paths returned are absolute.

source labels (the same strings are used in tables/structure_quality.tsv, structures_relaxed/<design>/<source>_<species>_relaxed.cif and
tables/ph_multiconf*.tsv):
  af2_m1, af2_m2        AF2-multimer v3, fused_template protocol, seed 0, model_1 / model_2        (primary predictions used for selection)
  af2_s<k>_m1, _m2      same protocol, other seed k (e.g. the seed-1 replicate validation/af2mm/af2_rs1_s1 once it exists)
  af2ct_m1, af2ct_m2    chains_template protocol (held-out verification protocol; NOT a conformer in ph_multiconf)
  boltz_seed1/2/3       Boltz-2 trimer prediction (model_0); seed 1 = main run (w2v1/afs1/...), seed 2 = zseed2*, seed 3 = zseed3*
A second file that carries the same label for the same design/species (an AF2 prediction that was written under two TAGs, or a Boltz run that
exists in two directories) gets the suffix _dup1, _dup2 ...; the canonical one is the LAST file in sorted table order for AF2 (the rule of
scripts/campaign/evidence_table.py) and the FIRST sorted path for Boltz (the rule of scripts/campaign/interface_report.py).
"""
import glob
import os
import re

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def research_ids(path=None):
    path = path or os.environ.get("TNF_RESEARCH_IDS") or f"{PROJ}/work/research_set_v1.txt"       # TNF_RESEARCH_IDS=work/research_set_v2.txt extends every quality script to research set v2 (v2 contains v1 first)
    return [l.strip() for l in open(path) if l.strip()]


_AF2_CACHE = {}


def af2_table():
    """All per-prediction AF2 rows (tables/af2mm_af2_*.tsv, without *_agg), one row per (table, prediction)."""
    if "t" in _AF2_CACHE:
        return _AF2_CACHE["t"]
    fr = []
    for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")):
        b = os.path.basename(f)
        if "_agg" in b:
            continue
        try:
            d = pd.read_csv(f, sep="\t", usecols=lambda c: c in ("prediction", "design_id", "species", "mode", "model", "recycles", "seed",
                                                                  "ipsae_binder_to_target", "interface_pae_median", "cif"))
        except Exception:
            continue
        d["table"] = b
        d["table_order"] = len(fr)
        fr.append(d)
    t = pd.concat(fr, ignore_index=True, sort=False)
    t = t[t.design_id.astype(str).str.startswith("tnf_")].copy()
    t["model_k"] = t.model.str.extract(r"model_(\d)")[0].astype(int)
    _AF2_CACHE["t"] = t
    return t


def _af2_label(mode, seed, k):
    if mode == "chains_template":
        return f"af2ct_m{k}" if int(seed) == 0 else f"af2ct_s{int(seed)}_m{k}"
    if int(seed) == 0:
        return f"af2_m{k}"
    return f"af2_s{int(seed)}_m{k}"


def af2_for(design_ids, species=("human", "mouse"), modes=("fused_template",)):
    """list of dicts: design_id, species, source, path, ipsae, ipae, table, canonical(bool), seed, model, mode, exists"""
    t = af2_table()
    t = t[t.design_id.isin(list(design_ids)) & t.species.isin(list(species)) & t["mode"].isin(list(modes))]
    out = []
    for (d, sp, mode, seed, k), g in t.groupby(["design_id", "species", "mode", "seed", "model_k"]):
        # distinct files, in sorted table order; the last one is canonical (evidence_table keep='last')
        g = g.sort_values("table_order").drop_duplicates("cif", keep="last")
        paths = [os.path.join(PROJ, c) for c in g.cif]
        lab = _af2_label(mode, seed, k)
        for i, (p, (_, r)) in enumerate(zip(paths[::-1], g.iloc[::-1].iterrows())):
            out.append(dict(design_id=d, species=sp, source=lab if i == 0 else f"{lab}_dup{i}", path=p, ipsae=r.ipsae_binder_to_target,
                            ipae=r.interface_pae_median, table=r.table, canonical=(i == 0), seed=int(seed), model=int(k), mode=mode, tool="af2",
                            exists=os.path.exists(p)))
    return out


def boltz_seed_of_tag(tag):
    m = re.match(r"zseed(\d)", tag)
    return int(m.group(1)) if m else 1


def boltz_for(design_ids, species=("human", "mouse")):
    out = []
    for d in design_ids:
        for sp in species:
            g = sorted(glob.glob(f"{PROJ}/validation/*/boltz_results_*{d}__{sp}__trimer/predictions/*/*_model_0.cif"))
            by_seed = {}
            for p in g:
                tag = p[len(PROJ) + 1:].split("/")[1]
                by_seed.setdefault(boltz_seed_of_tag(tag), []).append((tag, p))
            for seed, lst in sorted(by_seed.items()):
                for i, (tag, p) in enumerate(lst):
                    lab = f"boltz_seed{seed}"
                    out.append(dict(design_id=d, species=sp, source=lab if i == 0 else f"{lab}_dup{i}", path=p, tag=tag, canonical=(i == 0), seed=seed,
                                    model=0, mode="boltz2_trimer", tool="boltz2", ipsae=None, ipae=None, table=tag, exists=True))
    return out


def ph_inputs(list_path=None):
    """the 133 AF2 pH-input structures: list of dicts (design_id, path, binder, targets, species, source)"""
    list_path = list_path or f"{PROJ}/work/ph/score_af2s1/list.tsv"
    out = []
    for ln in open(list_path):
        if not ln.strip() or ln.startswith("#"):
            continue
        r = ln.rstrip("\n").split("\t")
        p = r[1]
        m = re.search(r"__(human|mouse)__(fused_template|chains_template)__model_(\d)_multimer_v3", os.path.basename(p))
        out.append(dict(design_id=r[0], path=p, binder=(r[2] if len(r) > 2 and r[2] else "Z"), targets=(r[3] if len(r) > 3 and r[3] else "A,B,C"),
                        species=m.group(1) if m else "human", source=f"af2_m{m.group(3)}" if m else "af2", mode=m.group(2) if m else "",
                        tool="af2", exists=os.path.exists(p)))
    return out


def research_structures(ids=None, species=("human", "mouse"), include_ct=False):
    """every AF2 (seed 0 and replicate seeds, fused_template) and Boltz structure of the research designs"""
    ids = ids or research_ids()
    modes = ("fused_template", "chains_template") if include_ct else ("fused_template",)
    return af2_for(ids, species, modes) + boltz_for(ids, species)


if __name__ == "__main__":
    ids = research_ids()
    rs = research_structures(ids, include_ct=True)
    df = pd.DataFrame(rs)
    print(len(df), "research-design structures")
    print(df.groupby(["tool", "source", "species"]).size().unstack().fillna(0).astype(int).to_string())
    print(len(ph_inputs()), "pH-input structures")
