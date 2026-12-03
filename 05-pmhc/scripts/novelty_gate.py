#!/usr/bin/env python3
"""Class-aware novelty gate (review 2026-11-01, D-025).

The sequence-novelty rule used so far ('> 70 % identity to a known sequence = level 2 = exclude', DECISIONS D-021) comes from the NON-ANTIBODY scale of the organisers' novelty article.
Nanobody / scFv / Fab submissions are judged on a different, CDR-driven scale (rules_summary.md section 5: level 4 = CDRH3 identity < 70 % and global identity < 70 %; level 3 = CDRH3 < 70 % but
global >= 70 %, i.e. a common framework).  A whole-chain 70 % cut therefore must not be applied to an antibody-like molecule, and an antibody-like molecule must not be waved through either.

class_status(seq, prescreen_category)  ->  (status, reason)
  'antibody_like'    binder-prescreen typed it as an antibody format (fv, scfv, fab, igg, nanobody, vh_domain, single_domain_antibody): the CDR rule applies (CDRH3 must be extracted
                     with the official numbering; not done here).
  'class_unresolved' prescreen typed it as a miniprotein / small protein, but the sequence carries >= 2 of the VHH framework signatures (FR1 'QVQLVESGG', FR4 'WGQGTxVTVSS', 'GGGLVQ').
                     These are typically BoltzGen designs that collapsed onto a VHH framework with the two canonical cysteines replaced (--inverse_fold_avoid C), which is why antpack
                     numbering fails ('conserved cysteine or tryptophan missing').  Neither scale can be applied until numbering / structure / provenance are verified.  The sequence is NOT
                     edited and the class field is NOT changed to obtain a label.
  'non_antibody'     everything else: the non-antibody scale applies.
Note: 'antibody_numbering_failed' appears in the prescreen context of most miniproteins (85 of the 142 screened binders) because numbering is attempted on every sequence; the flag alone says nothing.

sequence_gate(max_pident, status) -> dict(flags, caution, rule)
  non_antibody     > 70 -> flag 'prior_art_gt70' (level 2 by sequence alone); 30-70 -> caution (level 3 only if the structure arm finds < moderate similarity)
  antibody_like    flag 'antibody_cdr_rule_required' (no global-identity exclusion, no pass)
  class_unresolved flag 'class_unresolved' (no exclusion by the 70 % rule, no pass; blocks automatic progress)
Usage as a table builder:
    novelty_gate.py --matrix analysis/evidence_matrix_novelty.tsv --prescreen runs/PS1_target_arm/report.csv --out analysis/novelty_class_status.tsv
"""
import argparse, re
from pathlib import Path
import pandas as pd

ANTIBODY_CATEGORIES = {"fv", "scfv", "fab", "igg", "nanobody", "vh_domain", "single_domain_antibody"}
VHH_SIGNATURES = {"FR1_QVQLVESGG": re.compile(r"[EQ]VQL[VQ]ESGG"), "FR4_WGQGTxVTVSS": re.compile(r"W[GA]QG[TQAK][QL]VTVS"), "GGGLVQ": re.compile(r"GG[GL]LVQ")}


def vhh_signatures(seq: str) -> list[str]:
    return [k for k, rx in VHH_SIGNATURES.items() if rx.search(seq)]


def class_status(seq: str, prescreen_category: str | None) -> tuple[str, str]:
    if prescreen_category and prescreen_category.lower() in ANTIBODY_CATEGORIES:
        return "antibody_like", f"prescreen category {prescreen_category}"
    sig = vhh_signatures(seq)
    if len(sig) >= 2:
        return "class_unresolved", f"prescreen category {prescreen_category or 'unknown'} but VHH framework signatures {','.join(sig)}; numbering/structure/provenance to be verified"
    return "non_antibody", f"prescreen category {prescreen_category or 'not provided (assumed non-antibody BoltzGen protein-anything design)'}"


def sequence_gate(max_pident: float | None, status: str) -> dict:
    mp = 0.0 if max_pident is None or pd.isna(max_pident) else float(max_pident)
    if status == "antibody_like":
        return dict(flags=["antibody_cdr_rule_required"], caution=False, rule="antibody scale: CDRH3 identity < 70 % and global < 70 % for level 4; not evaluated here")
    if status == "class_unresolved":
        return dict(flags=["class_unresolved"], caution=mp >= 30, rule="class not established; neither scale applied (no automatic exclusion, no pass)")
    if mp > 70:
        return dict(flags=["prior_art_gt70"], caution=False, rule="non-antibody scale: sequence similarity > 70 % alone = level 2")
    return dict(flags=[], caution=mp >= 30, rule="non-antibody scale: 30-70 % = level 3 only if structural similarity < moderate (structure arm not run)" if mp >= 30 else "non-antibody scale: <= 30 % sequence hit")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matrix", required=True); ap.add_argument("--prescreen", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--retained", nargs="*", default=["R001s03", "c3a93cfd2", "c83362340", "cc61f4098"]); a = ap.parse_args()
    m = pd.read_csv(a.matrix, sep="\t"); ps = pd.read_csv(a.prescreen).set_index("id")
    rows = []
    for _, r in m.iterrows():
        b = r["binder"]; cat = ps.loc[b, "category"] if b in ps.index else None
        st, why = class_status(r["sequence"], cat); g = sequence_gate(r.get("seq_max_pident"), st)
        rows.append(dict(binder=b, length=r["length"], prescreen_category=cat, prescreen_verdict=ps.loc[b, "verdict"] if b in ps.index else None,
                         prescreen_target_binder_status=ps.loc[b, "target_binder_status"] if b in ps.index else None,
                         vhh_signatures=",".join(vhh_signatures(r["sequence"])), class_status=st, class_reason=why, seq_max_pident=r.get("seq_max_pident"),
                         seq_best_desc=str(r.get("seq_best_desc", ""))[:80], gate_flags=";".join(g["flags"]), seq_caution_30_70=g["caution"], rule_applied=g["rule"],
                         structure_arm="not run", full_prior_art_db="pending (job PS2 build)", novelty_level="not certified"))
    out = pd.DataFrame(rows); out.to_csv(a.out, sep="\t", index=False)
    print("class_status:", out.class_status.value_counts().to_dict())
    print("gate flags  :", out.gate_flags.replace("", "none").value_counts().to_dict())
    print(out[out.binder.isin(a.retained)][["binder", "length", "class_status", "seq_max_pident", "gate_flags", "structure_arm", "novelty_level"]].to_string(index=False))
    un = out[out.class_status == "class_unresolved"]
    print(f"class_unresolved ({len(un)}):", ", ".join(f"{b}({l} aa, {p})" for b, l, p in zip(un.binder, un.length, un.seq_max_pident)))


if __name__ == "__main__":
    main()
