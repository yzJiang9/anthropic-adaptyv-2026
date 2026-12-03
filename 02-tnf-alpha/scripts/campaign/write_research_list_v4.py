#!/usr/bin/env python
"""Auto-generate reports/redesign_20261010/research_list_v4.md from the v4 tables of a single build.

The report is a rendering of the staged tables -- it never re-derives a number and it carries the build_id and the
input-manifest hash, so verify_publication.py can prove that report, lists and candidate table are the same build.
Called by scripts/campaign/publish_lists.py; the CLI below only re-renders from an existing build directory.

usage: write_research_list_v4.py --stage work/publish/<build_id> [--out <path>]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_select_v4 as fsv4  # noqa: E402

DISCLAIMER = "> Computational estimates only. Mouse scores describe structural compatibility. The candidate lists do not establish binding or competition eligibility."


def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "" if x is None or str(x) in ("nan", "") else str(x)
    return "" if v != v else f"{v:.{nd}f}"


def _s(x):
    """string form that is stable across an in-memory frame and the same frame read back from TSV ('' for NaN)"""
    if x is None:
        return ""
    if isinstance(x, float) and x != x:
        return ""
    s = str(x)
    return "" if s in ("nan", "NaN", "<NA>", "None") else s


def _truthy(x):
    return _s(x).strip().lower() in ("true", "1", "yes")


def _caveat(r):
    """the visible caveats next to a pH label (requested after verification wave 1): does the label depend on
    boltz_target_rebuilt structures, did the sensitivity block run, is the class protocol-sensitive, is the family
    a single backbone"""
    bits = []
    if _truthy(r.get("ph_label_requires_rebuilt_prep")):
        bits.append(f"Rebuilt-structure sensitivity: {_s(r.get('ph_state_excl_rebuilt_boltz'))}, n={_s(r.get('ph_n_main_excl_rebuilt'))}")
    asn = _s(r.get("ph_assignment_sensitive"))
    if asn == "True":
        bits.append(f"Assignment-sensitive: {_s(r.get('ph_class_by_assignment'))}")
    elif asn == "not tested":
        bits.append("Assignment sensitivity not tested")
    ev = _s(r.get("ph_sensitivity_block_evaluable"))
    nnc = _s(r.get("ph_n_sensitivity_not_computed"))
    if ev and not _truthy(ev):
        bits.append("Sensitivity block unevaluated")
    elif nnc and nnc not in ("0", "0.0"):
        bits.append(f"{nnc} sensitivity clusters missing")
    ps = _s(r.get("ph_protocol_sensitive"))
    if ps == "not available":
        bits.append("Apo comparison unavailable")
    elif _truthy(ps):
        bits.append(f"Apo class: {_s(r.get('ph_class_apo_free_target'))}, paired class: {_s(r.get('ph_class_cut_free_target'))}")
    elif ps:
        bits.append(f"Unchanged apo class: {_s(r.get('ph_class_apo_free_target'))}")
    if not _truthy(r.get("ph_class_valid", True)):
        bits.append(f"Invalid upstream label: {_s(r.get('ph_class_raw'))}")
    if _s(r.get("family_drift_note")):
        bits.append("Variants share a backbone")
    return "; ".join(bits)


def _md_table(df, cols, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_s(r.get(c, "")).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines) if len(df) else "No qualifying rows in this build."


def write_report(res, meta, out_path, proj=PROJ):
    t, P, X, R, S = res["candidates"], res["listP"], res["listX"], res["listR"], res["sensitivity"]
    bid, man = meta["build_id"], meta["input_manifest_sha256"]
    gate_rows = pd.DataFrame([dict(gate=c.split("_")[0], name=c,
                                   **{k: int((t[c] == k).sum()) for k in ("pass", "fail", "pending")}) for c in fsv4.GATE_COLS])
    ph_counts = t.ph_class.value_counts().to_dict()

    def lrow(r):
        fr = r.get("family_rank")
        return dict(rank=int(float(r.list_rank)), design_id=r.design_id, fam_rank=(int(float(fr)) if _s(fr) else ""),
                    ph_class=_s(r.ph_class), ph_src=_s(r.ph_label_source), n_main=_s(r.get("ph_n_main", "")),
                    Pq=_f(r.get("ph_order_quantity")), human=_f(r.get("human_support_min_af2worst_boltzmedian")),
                    mouse=_f(r.get("score_mouse_structure_compat_UNVALIDATED")),
                    nov=(f"L{int(float(r.novelty_level_blog))}/{_s(r.novelty_struct_level)}" if _s(r.get("novelty_level_blog")) else ""),
                    gates="/".join({"pass": "P", "fail": "F", "pending": "?"}[str(r[c])] for c in fsv4.GATE_COLS)
                          + (f"  ({_s(r.get('gates_pending_display'))})" if _s(r.get("gates_pending_display")) else ""),
                    # F18: a legacy v1 label is shown together with 'superseded by rule v2' wherever a v3 row exists
                    leg=(_s(r.get("ph_legacy_v1_state_display")) or _s(r.get("ph_legacy_v1_state")))
                        + (f" ({_f(r.get('ph_P_legacy_mc_median_termini_on'), 2)})" if _s(r.get("ph_P_legacy_mc_median_termini_on")) else ""),
                    caveat=_caveat(r),
                    note=_s(r.get("preregistered_note", ""))[:90],
                    missing=_s(r.get("missing_evidence", ""))[:160])

    Pm = pd.DataFrame([lrow(r) for _, r in P.iterrows()])
    Xm = pd.DataFrame([lrow(r) for _, r in X.iterrows()])
    hdr = ["#", "Design", "Family rank", "pH class", "Caveats", "Label source", "n_main", "Ordering value", "Legacy label", "Human support", "Mouse compatibility (unvalidated)", "Novelty", "G1..G8", "Preregistered role", "Missing evidence"]
    cols = ["rank", "design_id", "fam_rank", "ph_class", "caveat", "ph_src", "n_main", "Pq", "leg", "human", "mouse", "nov", "gates", "note", "missing"]
    Rm = pd.DataFrame([dict(rank=int(float(r.list_rank)), design_id=r.design_id, ph_class=_s(r.ph_class),
                            reason=_s(r.get("reference_reason", ""))[:200], gates="/".join({"pass": "P", "fail": "F", "pending": "?"}[str(r[c])] for c in fsv4.GATE_COLS))
                       for _, r in R.head(25).iterrows()])
    txt = f"""# Research candidate lists v4

Build `{bid}`, {meta['utc']} UTC. Rules: `{meta['rules_version']}`. Input manifest SHA-256: `{man}`.
Pool: `{meta['pool']['path']}` ({meta['pool']['n']} entries). Rule definition: `{meta['rules_document']['sha256']}`.
Effective G3 configuration: {meta['g3_effective']['config']} ({meta['g3_effective']['criterion']}).
pH labels: {meta['ph_table']['label_source']}. Structure quality: {meta['quality_table']['note']}.

{DISCLAIMER}

## Gate counts

{_md_table(gate_rows, ['gate', 'name', 'pass', 'fail', 'pending'], ['Gate', 'Column', 'Pass', 'Fail', 'Pending'])}

## List P

{_md_table(Pm, cols, hdr)}

## List X

{_md_table(Xm, cols, hdr)}

## Reference entries (first {len(Rm)} of {len(R)})

{_md_table(Rm, ['rank','design_id','ph_class','gates','reason'], ['Rank','Design','pH class','Gates','Reason'])}

## Rank sensitivity

{_md_table(S, ['ordering','top1','top5_family_capped'], ['Ordering','First','First five after family cap'])}

## Outstanding evidence

{_md_table(pd.concat([P, X]).drop_duplicates('design_id'), ['design_id','missing_evidence'], ['Design','Missing evidence'])}

The full source tables and build manifest document label provenance, pending gates and sensitivity to the analysis settings.
"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(txt)
    return out_path


def load_stage(stage, proj=PROJ):
    """read ONE build directory back from disk.  publish_lists.py and verify_publication.py both render the report
    through this function, so re-rendering a staged build is byte-identical to the published report (no in-memory
    dtype differences between the two paths)."""
    stage = stage if os.path.isabs(stage) else os.path.join(proj, stage)
    meta = json.load(open(os.path.join(stage, "manifest.json")))
    rd = lambda n: pd.read_csv(os.path.join(stage, n), sep="\t", low_memory=False)  # noqa: E731
    res = dict(candidates=rd("final_selection_v4_sidebyside.tsv").drop_duplicates("design_id").set_index("design_id"),
               listP=rd("research_list_v4_P.tsv"), listX=rd("research_list_v4_X.tsv"),
               listR=rd("research_list_v4_reference.tsv"), sensitivity=rd("ranking_sensitivity_v4.tsv"))
    return res, meta


def render_from_stage(stage, out_path, proj=PROJ):
    res, meta = load_stage(stage, proj)
    return write_report(res, meta, out_path, proj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    stage = a.stage if os.path.isabs(a.stage) else os.path.join(PROJ, a.stage)
    print(render_from_stage(stage, a.out or os.path.join(stage, "research_list_v4.md"), PROJ))


if __name__ == "__main__":
    main()
