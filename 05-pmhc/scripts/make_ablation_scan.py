#!/usr/bin/env python3
"""Matched-control alanine scan inputs (E2) -- the follow-up that the review of 2026-11-01 asked for after the E1a knock-outs proved confounded (D-025, B-12).

    make_ablation_scan.py --binders b1 b2 ... --d1 analysis/pos_neg_D1_shard?_s??.tsv --out-dir runs/E2_scan [--k 4] [--template none]

E1a replaced six residues at once; that unfolded or de-bound many binders and its control residues were not matched in burial.  Here, per parent binder (from its own G12D Boltz-2
models, up to 20), residues are scored on
    pep_freq  fraction of models with the residue within 5 A of the PEPTIDE,   hla_freq  same for HLA/beta2m,   rSASA  relative SASA in the binder alone,
and the following variants are written (all single changes to Ala; no Cys, no Gly/Ala/Pro replaced):
    sA<pos>  the top --k residues by (pep_freq - hla_freq, then pep_freq)  -- residues that read the peptide and as little of HLA as possible, one at a time,
    pAB      the 2-residue combinations of the top 3 of them,
    cA<pos>  one MATCHED control per sA: the residue that contacts NO target chain in any model, is not Cys/Gly/Ala/Pro, differs from the scanned residue by <= 0.15 in rSASA
             (closest first) and by <= 2.5 in Kyte-Doolittle hydropathy, each control used once.  If no residue satisfies both limits the control is omitted and listed in notes.
Writes binders.tsv (name, sequence) and binders_provenance.tsv (parent, variant, positions, residue, pep_freq, hla_freq, rSASA, matched_to, notes).  NOTHING is submitted to Slurm here.
Reading rule (fixed before running): a residue is a candidate peptide-contact residue only if its single Ala change lowers binder->peptide pair-ipTM by >= 0.15 MORE than binder->HLA pair-ipTM
(Delta pep - Delta HLA <= -0.15), the matched control does not, and the binder pLDDT stays within 5 points of the parent; evaluated with scripts/ablation_report.py-style medians over >= 12 models."""
import argparse, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from binder_features import residue_features, KD  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--binders", nargs="+", required=True); ap.add_argument("--d1", nargs="+", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--k", type=int, default=4); ap.add_argument("--template", default="none"); ap.add_argument("--max-models", type=int, default=20)
ap.add_argument("--rsasa-tol", type=float, default=0.15); ap.add_argument("--kd-tol", type=float, default=2.5); a = ap.parse_args()
assert not any(str(p).endswith(".summary.tsv") for p in a.d1)
d = pd.concat([pd.read_csv(p, sep="\t") for p in a.d1], ignore_index=True)
d = d[d.status.isin(["ok", "ok_partial"]) & (d.state == "G12D") & (d.template_mode == a.template) & d.binder.isin(a.binders)]
binder_rows, prov = [], []
for b in a.binders:
    g = d[d.binder == b].sort_values(["seed", "sample"]).head(a.max_models)
    if g.empty: print("no models for", b, file=sys.stderr); continue
    R, H, P, seq0 = [], [], [], None
    for cif in g.cif:
        cif = Path(cif); cif = cif if cif.is_absolute() else ROOT / cif
        seq, rs, hla, pep = residue_features(cif); seq0 = seq0 or seq; assert seq == seq0
        R.append(rs); H.append(hla); P.append(pep)
    R, H, P = np.array(R), np.array(H), np.array(P)
    rsasa, hf, pf = np.median(R, axis=0), H.mean(axis=0), P.mean(axis=0)
    allf = (H | P).mean(axis=0)
    ok_resid = [i for i in range(len(seq0)) if seq0[i] not in "CGAP"]
    cand = sorted([i for i in ok_resid if pf[i] > 0], key=lambda i: (-(pf[i] - hf[i]), -pf[i], i))[:a.k]
    never = [i for i in ok_resid if allf[i] == 0]
    used, notes = set(), []

    def mut(pos):
        s = list(seq0); [s.__setitem__(i, "A") for i in pos]; return "".join(s)

    def add(name, pos, variant, matched_to="", note=""):
        binder_rows.append(dict(name=name, sequence=mut(pos)))
        prov.append(dict(name=name, parent=b, variant=variant, positions=",".join(str(i + 1) for i in pos), residues="".join(seq0[i] for i in pos), pep_freq=",".join(f"{pf[i]:.2f}" for i in pos),
                         hla_freq=",".join(f"{hf[i]:.2f}" for i in pos), rSASA=",".join(f"{rsasa[i]:.2f}" for i in pos), matched_to=matched_to, notes=note, sequence=mut(pos)))

    for i in cand: add(f"{b}_sA{i + 1}", [i], "scan_single")
    for i, j in combinations(cand[:3], 2): add(f"{b}_pA{i + 1}A{j + 1}", [i, j], "scan_pair")
    for i in cand:
        opts = sorted([j for j in never if j not in used and abs(rsasa[j] - rsasa[i]) <= a.rsasa_tol and abs(KD[seq0[j]] - KD[seq0[i]]) <= a.kd_tol], key=lambda j: (abs(rsasa[j] - rsasa[i]), j))
        if opts: used.add(opts[0]); add(f"{b}_cA{opts[0] + 1}", [opts[0]], "matched_control", matched_to=f"{b}_sA{i + 1}")
        else: notes.append(f"no matched control for sA{i + 1} ({seq0[i]}, rSASA {rsasa[i]:.2f})"); print(f"{b}: no matched control for position {i + 1}", file=sys.stderr)
    if notes: prov[-1]["notes"] = (prov[-1]["notes"] + ";" if prov[-1]["notes"] else "") + ";".join(notes)
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(binder_rows).to_csv(out / "binders.tsv", sep="\t", index=False); pd.DataFrame(prov).to_csv(out / "binders_provenance.tsv", sep="\t", index=False)
pv = pd.DataFrame(prov)
print(pv.drop(columns=["sequence"]).to_string(index=False, max_colwidth=40))
print(f"\n{len(pv)} variants for {pv.parent.nunique()} parents -> {out}/binders.tsv  (no job submitted); by kind: {pv.variant.value_counts().to_dict()}")
