#!/usr/bin/env python
"""Pareto (non-dominated sorting) layering of candidates over several objectives, with explicit missing-value handling.

No single scalar score is produced; the layer index is only an ordering device. Rules (spec section 9):
  * every objective is 'higher is better' (flip signs before calling)
  * a candidate with ANY missing objective is never placed in a layer: it is returned with layer = NaN and missing_evidence listing the
    objectives that are missing (missing is never converted to zero or to 'pass')
  * a minimum-difference tolerance per objective (noise bins) avoids ranking on measurement noise: differences smaller than tol are ties
Typical objectives for TNF: cross_species_bottleneck, human_binding_support, folding_support, ph_support, -developability_risk, novelty.
"""
import numpy as np
import pandas as pd


def dominates(a, b, tol):
    """a dominates b if a >= b - tol everywhere (ties allowed within tol) and a > b + tol in at least one objective."""
    ge = np.all(a >= b - tol)
    gt = np.any(a > b + tol)
    return bool(ge and gt)


def pareto_layers(df, objectives, tol=None):
    """Return a copy of df with columns pareto_layer (1 = non-dominated) and missing_evidence."""
    tol = np.zeros(len(objectives)) if tol is None else np.asarray(tol, float)
    out = df.copy()
    out["pareto_layer"] = np.nan
    miss = []
    for _, r in out.iterrows():
        m = [o for o in objectives if pd.isna(r[o])]
        miss.append(";".join(m))
    out["missing_evidence"] = miss
    ok = out.index[out["missing_evidence"] == ""].tolist()
    X = {i: out.loc[i, objectives].astype(float).to_numpy() for i in ok}
    remaining = set(ok)
    layer = 1
    while remaining:
        front = [i for i in remaining if not any(dominates(X[j], X[i], tol) for j in remaining if j != i)]
        if not front:                      # cannot happen with a strict partial order, guard against numerical oddities
            front = list(remaining)
        for i in front:
            out.loc[i, "pareto_layer"] = layer
        remaining -= set(front)
        layer += 1
    return out
