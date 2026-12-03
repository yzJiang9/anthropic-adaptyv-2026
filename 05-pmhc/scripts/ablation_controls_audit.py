#!/usr/bin/env python3
"""Quality audit of the E1a knock-out variants (review 2026-11-01, D-025): were koPEP and koCTL comparable perturbations?

    ablation_controls_audit.py --prov runs/E1a_ko/binders_provenance.tsv --d1 analysis/pos_neg_D1_shard?_s??.tsv [--e1a analysis/pos_neg_E1a_s2?.tsv] --out analysis/ablation_controls_audit.tsv

For every variant (parent, koPEP | koCTL) and its mutated binder positions, measured on the parent's own G12D Boltz-2 models (D1, template none, up to --max-models per binder):
  n_mut, residue types, mean KD hydropathy of the replaced residues;
  mean_rSASA_parent   relative SASA of the replaced residues in the binder ALONE (chain extracted from the complex; ProtOr radii, 1.4 A probe, Tien et al. 2013 theoretical
                      maximum areas).  A control whose residues are buried (< 0.2) removes core packing, a koPEP set that is exposed does not: the pair is then not matched;
  hla_contact_freq_mean / n_pos_hla_contact_ge50   fraction of models in which a replaced residue lies within 5 A of HLA or beta2m (koPEP residues that also read HLA);
  pep_contact_freq_mean                            same for the peptide;
  from --e1a (optional): d_plddt  = median binder pLDDT of the variant (G12D models) minus the parent's (a drop of >= 5 flags fold loss) and hla_area_ratio.
Flags (internal conventions): ctl_buried_core (koCTL mean rSASA < 0.20) · surface_mismatch (|rSASA koPEP - rSASA koCTL| > 0.15) · kopep_reads_hla (>= 50 % of koPEP positions
contact HLA/beta2m in >= 50 % of models) · fold_loss (d_plddt <= -5) · hla_area_collapse (hla_area_ratio < 0.5).  Flags say a comparison is confounded; they never turn a result into support.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C

from binder_features import residue_features, KD, MAXASA  # noqa: E402  (shared per-residue SASA / contact code)
ap = argparse.ArgumentParser(); ap.add_argument("--prov", nargs="+", required=True); ap.add_argument("--d1", nargs="+", required=True); ap.add_argument("--e1a", nargs="*", default=[])
ap.add_argument("--out", required=True); ap.add_argument("--max-models", type=int, default=20); ap.add_argument("--template", default="none"); a = ap.parse_args()
OK = ["ok", "ok_partial"]


prov = pd.concat([pd.read_csv(p, sep="\t") for p in a.prov], ignore_index=True)
d1 = pd.concat([pd.read_csv(p, sep="\t") for p in a.d1], ignore_index=True)
assert not any(str(p).endswith(".summary.tsv") for p in a.d1)
d1 = d1[d1.status.isin(OK) & (d1.state == "G12D") & (d1.template_mode == a.template)]
e1a = pd.concat([pd.read_csv(p, sep="\t") for p in a.e1a], ignore_index=True) if a.e1a else None
if e1a is not None: e1a = e1a[e1a.status.isin(OK) & (e1a.template_mode == a.template)]
cache, rows = {}, []
for parent in sorted(prov.parent.unique()):
    g = d1[d1.binder == parent].sort_values(["seed", "sample"]).head(a.max_models)
    if g.empty: print("no D1 models for", parent, file=sys.stderr); continue
    R, H, P, seq0 = [], [], [], None
    for cif in g.cif:
        cif = Path(cif); cif = cif if cif.is_absolute() else ROOT / cif
        seq, rs, hla, pep = residue_features(cif)
        seq0 = seq0 or seq; assert seq == seq0, f"{parent}: binder sequence differs between models"
        R.append(rs); H.append(hla); P.append(pep)
    R, H, P = np.array(R), np.array(H), np.array(P)
    for _, v in prov[prov.parent == parent].iterrows():
        pos = [int(x) for x in str(v["positions"]).split(",")]; idx = [p - 1 for p in pos]
        orig = [seq0[i] for i in idx]
        r = dict(parent=parent, variant=v["variant"], n_mut=len(pos), positions=",".join(map(str, pos)), residues="".join(orig), n_models_parent=len(g),
                 mean_KD_replaced=float(np.mean([KD[o] for o in orig])), mean_rSASA_parent=float(np.median(R[:, idx].mean(axis=1))),
                 hla_contact_freq_mean=float(H[:, idx].mean()), pep_contact_freq_mean=float(P[:, idx].mean()),
                 n_pos_hla_contact_ge50=int((H[:, idx].mean(axis=0) >= 0.5).sum()), n_pos_pep_contact_ge50=int((P[:, idx].mean(axis=0) >= 0.5).sum()))
        if e1a is not None:
            x = e1a[(e1a.binder == v["name"]) & (e1a.state == "G12D")]
            if len(x):
                r["n_models_variant"] = len(x); r["d_plddt"] = float(x.binder_plddt_mean.median() - g.binder_plddt_mean.median())
                r["hla_area_ratio"] = float(x.dSASA_binder_HLA.median() / g.dSASA_binder_HLA.median())
        rows.append(r)
out = pd.DataFrame(rows)
fl = {}
for parent, x in out.groupby("parent"):
    k, c = x[x.variant == "koPEP"], x[x.variant == "koCTL"]
    mism = bool(len(k) and len(c) and abs(k.mean_rSASA_parent.iloc[0] - c.mean_rSASA_parent.iloc[0]) > 0.15)
    for _, r in x.iterrows():
        f = []
        if r.variant == "koCTL" and r.mean_rSASA_parent < 0.20: f.append("ctl_buried_core")
        if mism: f.append("surface_mismatch")
        if r.variant == "koPEP" and r.n_pos_hla_contact_ge50 >= 0.5 * r.n_mut: f.append("kopep_reads_hla")
        if "d_plddt" in r and not np.isnan(r.get("d_plddt", np.nan)) and r.d_plddt <= -5: f.append("fold_loss")
        if "hla_area_ratio" in r and not np.isnan(r.get("hla_area_ratio", np.nan)) and r.hla_area_ratio < 0.5: f.append("hla_area_collapse")
        fl[(parent, r.variant)] = ";".join(f)
out["flags"] = [fl[(p, v)] for p, v in zip(out.parent, out.variant)]
out.to_csv(a.out, sep="\t", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(out.drop(columns=["positions", "n_models_parent"]).round(2).to_string(index=False))
c = out[out.variant == "koCTL"]; k = out[out.variant == "koPEP"]
print(f"\nkoPEP mean rSASA {k.mean_rSASA_parent.mean():.2f} vs koCTL {c.mean_rSASA_parent.mean():.2f}; flags: " +
      ", ".join(f"{f}={int(out["flags"].str.contains(f).sum())}" for f in ("ctl_buried_core", "surface_mismatch", "kopep_reads_hla", "fold_loss", "hla_area_collapse")))
