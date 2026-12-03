#!/usr/bin/env python
"""Shared helpers of the 'shortlist' evidence track (final-shortlist evidence: novelty, monomer fold, developability, diversity).

Everything is read-only with respect to the rest of the project; this track writes only to scripts/shortlist/, tables/shortlist_*.tsv,
novelty/research_set_v1/, work/shortlist/ and reports/shortlist_evidence_notes.md.
"""
import glob
import hashlib
import os

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
EGFR = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"           # read-only toolchain
SHORT = f"{PROJ}/work/shortlist"                        # scratch / intermediate files of this track
RESEARCH_SET_V1 = f"{PROJ}/work/research_set_v1.txt"    # the 22 frozen designs (order = tables/research_set_v1.tsv)
AA20 = "ACDEFGHIKLMNPQRSTVWY"


def research_ids(path=RESEARCH_SET_V1):
    return open(path).read().split()


def registry():
    return pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def design_id_of(seq):
    """design_id = 'tnf_' + sha256(sequence)[:12] (project convention)"""
    return "tnf_" + hashlib.sha256(seq.encode()).hexdigest()[:12]


def abspath(p):
    return p if str(p).startswith("/") else f"{PROJ}/{p}"


def af2_human_predictions(ids=None):
    """All stored AF2-multimer predictions of the HUMAN trimer (fused_template, seed 0, 3 recycles) of `ids`, one row per prediction name.
    Same filter and duplicate rule as scripts/campaign/make_novelty_input.py (per-prediction tables, not the *_agg.tsv max)."""
    files = [f for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv")) if "agg" not in f and "cal" not in f and "neg1" not in f]
    per = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    sel = (per["mode"] == "fused_template") & (per.seed == 0) & (per.species == "human")
    if ids is not None:
        sel &= per.design_id.isin(ids)
    per = per[sel].drop_duplicates("prediction", keep="last").copy()
    per["cif_abs"] = per.cif.map(abspath)
    per["model_k"] = per.model.str.extract(r"model_(\d)_")[0].astype(int)
    return per


def best_af2_human(ids):
    """design_id -> row of the AF2 human model (1 or 2) with the higher ipSAE (binder->target); ties -> model 1."""
    per = af2_human_predictions(ids).sort_values(["ipsae_binder_to_target", "model_k"], ascending=[False, True])
    return per.drop_duplicates("design_id").set_index("design_id")
