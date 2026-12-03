#!/usr/bin/env python3
"""Flatten all Boltz-2 binder + pMHC predictions of a run into one long table (one row per binder x state x template mode x seed x sample).

    aggregate_boltz2.py --run runs/R004_x/boltz2 --out analysis/pos_neg_R004.tsv

Rows exist for EVERY expected (seed, input) pair: incomplete / missing predictions get status=missing|incomplete and null metrics -- they are
never counted as success and never silently dropped.  Chain roles are identified from sequences (scripts/pmhc_checks.identify_roles).
A descriptive comparison (G12D vs WT vs peptide-free) is written to <out>.summary.tsv: per binder/template/seed the BEST-confidence sample of
each state and, separately, the MAXIMUM over samples; deltas are descriptive -- no pass/fail verdict and no averaging of risks away.
"""
import argparse, json, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_complex as AC, pmhc_checks as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ipsae", default=str(ROOT / "tools/src/ipsae/ipsae.py")); ap.add_argument("--ipsae-cutoff", type=int, default=10)
ap.add_argument("--no-ipsae", action="store_true"); ap.add_argument("--only-seeds", nargs="+", type=int, default=None)
a = ap.parse_args()
run = Path(a.run)
man = json.loads((run / "manifest.json").read_text())
n_samples = man["diffusion_samples"]
rows = []


def flat(prefix, d):
    return {f"{prefix}_{k}": v for k, v in (d or {}).items()}


for seed in (a.only_seeds or man["seeds"]):
    for it in man["items"]:
        key = it["key"]
        base = dict(binder=it["binder"], state=it["state"], template_mode=it["template_mode"], seed=seed, input_sha256=it["input_sha256"][:12], key=key)
        pdir = C.boltz_pred_dir(run, seed, key)
        for s in range(n_samples):
            row = dict(base, sample=s)
            cif, conf, pae = pdir / f"{key}_model_{s}.cif", pdir / f"confidence_{key}_model_{s}.json", pdir / f"pae_{key}_model_{s}.npz"
            have = [p.exists() and p.stat().st_size > 0 for p in (cif, conf, pae)]
            if not all(have):
                row.update(status="missing" if not any(have) else "incomplete", missing_files=",".join(p.name for p, h in zip((cif, conf, pae), have) if not h))
                rows.append(row); continue
            try:
                ident = C.structure_roles(cif)
                binder = [c for c, r in ident.items() if r == "BINDER"][0]
                roles = {c: r for c, r in ident.items() if r != "BINDER"}
                m = AC.analyze(cif, pae, conf, binder, roles, ipsae_script=None if a.no_ipsae else Path(a.ipsae), ipsae_cutoff=a.ipsae_cutoff)
            except Exception as e:  # recorded, not hidden
                row.update(status="analysis_failed", failure_reason=f"{type(e).__name__}: {e}"[:300]); rows.append(row); continue
            row.update(status="ok", cif=str(cif.relative_to(ROOT)) if cif.is_relative_to(ROOT) else str(cif), binder_len=m["binder_features"]["length"])
            for k in ("iptm", "ptm", "complex_plddt", "complex_iplddt", "confidence_score"):
                row[k] = (m.get("boltz_conf") or {}).get(k)
            row.update({f"pair_iptm_b2t_{r}": v for r, v in (m.get("pair_iptm_binder_to") or {}).items()})
            row.update({f"pair_iptm_t2b_{r}": v for r, v in (m.get("pair_iptm_to_binder") or {}).items()})
            row.update({f"pMHC_internal_iptm_{k}": v for k, v in (m.get("pMHC_internal_pair_iptm") or {}).items()})
            for role in ("HLA", "B2M", "PEPTIDE"):
                for k in ("contact_pairs", "if_res_binder", "if_res_target", "contact_share", "dSASA_binder", "pae_if_mean", "pae_if_min", "pae_mean_binder_to", "pae_mean_%s_to_binder"):
                    kk = (k % role) if "%s" in k else f"{k}_{role}"
                    if kk in m:
                        row[kk] = m[kk]
            for k in ("pos6_residue", "pos6_min_dist_sidechain", "pos6_min_dist_backbone", "binder_contacts_peptide_pos6", "binder_contacts_pos6_sidechain", "binder_plddt_mean"):
                row[k] = m.get(k)
            row["peptide_positions_in_contact"] = ",".join(map(str, m["peptide_positions_in_contact"])) if m.get("peptide_positions_in_contact") else ("" if "PEPTIDE" in roles.values() else "n/a")
            for r_ in m.get("ipsae", []):   # ipSAE per directed chain pair involving the binder; types asym only
                if r_["type"] == "asym":
                    other = r_["chn2"] if r_["chn1"] == binder else r_["chn1"]
                    direction = "binder_to" if r_["chn1"] == binder else "to_binder"
                    row[f"ipsae_{direction}_{roles.get(other, other)}"] = r_["ipsae"]
            row["analysis_missing"] = ";".join(m["missing"])
            if any(k in x for x in m["missing"] for k in ("ipsae", "dSASA", "pae", "confidence")):   # a key metric could not be computed
                row["status"] = "ok_partial"
            rows.append(row)
df = pd.DataFrame(rows)
tmp = Path(a.out).with_suffix(".tmp"); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(tmp, sep="\t", index=False); tmp.replace(a.out)
ok = df[df.status.isin(["ok", "ok_partial"])]
if (df.status == "ok_partial").any():
    print(f"WARNING: {(df.status == 'ok_partial').sum()} rows are ok_partial (a key metric missing) -- see analysis_missing")
print(f"{len(df)} rows: ok={len(ok)} missing/incomplete={int(df.status.isin(['missing', 'incomplete']).sum())} analysis_failed={int((df.status == 'analysis_failed').sum())}")
# ---- descriptive summary (no verdicts)
if len(ok):
    cols = [c for c in ("iptm", "pair_iptm_b2t_PEPTIDE", "pair_iptm_b2t_HLA", "pair_iptm_t2b_PEPTIDE", "ipsae_binder_to_PEPTIDE", "ipsae_binder_to_HLA", "contact_share_PEPTIDE",
                        "pae_if_mean_PEPTIDE", "pae_if_mean_HLA", "dSASA_binder_PEPTIDE", "dSASA_binder_HLA", "pos6_min_dist_sidechain") if c in ok.columns]
    best = ok.sort_values("confidence_score", ascending=False).groupby(["binder", "template_mode", "seed", "state"], as_index=False).head(1)
    mx = ok.groupby(["binder", "template_mode", "seed", "state"], as_index=False)[[c for c in cols if c != "pos6_min_dist_sidechain"]].max().rename(columns=lambda c: c if c in ("binder", "template_mode", "seed", "state") else c + "__max_over_samples")
    out2 = best[["binder", "template_mode", "seed", "state", "sample", "status"] + cols].merge(mx, on=["binder", "template_mode", "seed", "state"])
    out2.to_csv(Path(a.out).with_suffix(".summary.tsv"), sep="\t", index=False)
    print("summary ->", Path(a.out).with_suffix(".summary.tsv"))
