#!/usr/bin/env python
"""TASK I step 3: net charge of the TNF trimers and of each receptor-groove neighbourhood at pH 7.4 vs 6.0 from PROPKA pKa values.

Per-residue Henderson-Hasselbalch charge q = +1/(1+10^(pH-pKa)) for bases (His, Lys, Arg, N+), -1/(1+10^(pKa-pH)) for acids (Asp, Glu, C-, Tyr).
Disulfide Cys69-Cys101 is not titratable (PROPKA 99.99) and carries 0.
Two totals are reported for the whole trimer:
  as_modelled  : exactly the groups PROPKA titrated (includes the ARTIFICIAL N+ of the first modelled residue 6/9; human Arg6 and unmodelled
                 residues are absent) -> comparable to PROPKA's own 'folded' charge profile in the .pka file.
  construct    : artificial N+ removed; real N-terminal amine of residue 1 (V1 / L1, model pKa 8.0), Arg2 (+1) and human Arg6 (+1; side chain
                 truncated in 1TNF) added at PROPKA MODEL pKa values (unmodelled -> no environment effect).  The mouse C-terminal His tag of the
                 assay protein (sequence unknown) is NOT included.
Groove sets: 'lining_union' = TNFR1 U TNFR2 footprint residues of the groove (groove_residues.tsv; lining_TNFR1 / lining_TNFR2 = the class-specific subsets);
'shell6A_union' = every residue with a heavy atom within 6 A of a lining_union residue (includes them). Charges of N+/C- groups are assigned to the residue that carries them.
Outputs: charge_per_group_pH.tsv, net_charge_trimer_vs_pH.tsv, net_charge_vs_pH_scan.tsv, net_charge_grooves_vs_pH.tsv
"""
import os
import sys
import re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *       # noqa
from groove_ph import groove_sets

PH_LIST = (7.4, 6.0)
VARS = {"human": "human", "mouse": "mouse", "human_deposited": "human", "human_mouseD143": "human"}
GSET_MODEL = {v: v for v in VARS}


def group_charge(row, ph):
    g = row.residue
    if g == "CYS" or pd.isna(row.pKa_trimer):
        if g == "ARG":      # truncated Arg6: model pKa
            return hh_charge("ARG", MODEL_PKA["ARG"], ph)
        return 0.0
    return hh_charge(g, row.pKa_trimer, ph)


def propka_charge_profile(path, ph):
    """PROPKA's own 'folded' charge at pH `ph` from the .pka file (verification of the HH sums)."""
    with open(path) as fh:
        txt = fh.read().split("\n")
    i0 = [i for i, l in enumerate(txt) if l.startswith("Protein charge of folded and unfolded state")][0]
    for l in txt[i0 + 2:]:
        t = l.split()
        if len(t) == 3:
            try:
                if abs(float(t[0]) - ph) < 1e-6:
                    return float(t[2])
            except ValueError:
                break
    return float("nan")


def main():
    df = pd.read_csv(os.path.join(PH, "propka_pkas_extended_all_variants.tsv"), sep="\t")
    rows_g = []
    for r in df.itertuples():
        # Arg6 of human (truncated side chain): charge at model pKa, flagged
        q74 = group_charge(r, 7.4)
        q60 = group_charge(r, 6.0)
        rows_g.append(dict(variant=r.variant, species=r.species, chain=r.chain, mature_position=r.mature_position, auth_resnum=r.auth_resnum,
                           group=r.residue, pKa_trimer=r.pKa_trimer, q_pH7p4=q74, q_pH6p0=q60, dq_6p0_minus_7p4=q60 - q74,
                           artificial_Nterm=(r.residue == "N+"), truncated_arg6=(r.residue == "ARG" and pd.isna(r.pKa_trimer)),
                           groove_lining=r.groove_lining, groove_shell6A=r.groove_shell6A))
    cg = pd.DataFrame(rows_g)
    cg.round(4).to_csv(os.path.join(PH, "charge_per_group_pH.tsv"), sep="\t", index=False)

    # ---------- whole-trimer totals
    tot_rows = []
    scan_rows = []
    for var, sp in VARS.items():
        c = cg[cg.variant == var].copy()
        pka_file = {"human": "human_trimer", "human_deposited": "human_trimer_deposited", "human_mouseD143": "human_trimer_mouseD143", "mouse": "mouse_trimer"}[var]

        def totals(c, ph, construct):
            cc = c.copy()
            qcol = "q_pH7p4" if abs(ph - 7.4) < 1e-9 else "q_pH6p0"
            if abs(ph - 7.4) > 1e-9 and abs(ph - 6.0) > 1e-9:
                cc["q"] = [hh_charge(g, p, ph) if (g != "CYS" and not np.isnan(p)) else (hh_charge("ARG", 12.5, ph) if (g == "ARG") else 0.0)
                           for g, p in zip(cc.group, cc.pKa_trimer)]
            else:
                cc["q"] = cc[qcol]
            # truncated Arg6 only counted in the 'construct' totals
            if not construct:
                cc.loc[cc.truncated_arg6, "q"] = 0.0
            else:
                cc = cc[~cc.artificial_Nterm]
            q_total = cc.q.sum()
            q_his = cc[cc.group == "HIS"].q.sum()
            extra = {}
            if construct:
                n_chain = 3
                nterm = n_chain * hh_charge("N+", MODEL_PKA["N+"], ph)
                arg2 = n_chain * hh_charge("ARG", MODEL_PKA["ARG"], ph)
                q_total += nterm + arg2
                extra = dict(extra_nterm_amine_res1=nterm, extra_Arg2=arg2)
            by = cc.groupby("group").q.sum().to_dict()
            return q_total, q_his, by, extra
        for construct in (False, True):
            for ph in PH_LIST:
                qt, qh, by, extra = totals(c, ph, construct)
                tot_rows.append(dict(variant=var, charge_model="construct" if construct else "as_modelled", pH=ph, Q_total=qt, Q_His_only=qh,
                                     Q_without_His=qt - qh, **{f"Q_{k}": v for k, v in by.items()}, **extra,
                                     PROPKA_folded_charge=(propka_charge_profile(os.path.join(PROPKA_RAW, pka_file + ".pka"), ph) if not construct else np.nan)))
            for ph in np.arange(5.0, 8.01, 0.25):
                qt, qh, by, extra = totals(c, round(float(ph), 2), construct)
                scan_rows.append(dict(variant=var, charge_model="construct" if construct else "as_modelled", pH=round(float(ph), 2), Q_total=qt, Q_His_only=qh, Q_without_His=qt - qh))
    tot = pd.DataFrame(tot_rows)
    tot.round(3).to_csv(os.path.join(PH, "net_charge_trimer_vs_pH.tsv"), sep="\t", index=False)
    pd.DataFrame(scan_rows).round(3).to_csv(os.path.join(PH, "net_charge_vs_pH_scan.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(tot[["variant", "charge_model", "pH", "Q_total", "Q_His_only", "Q_without_His", "PROPKA_folded_charge"]].round(2).to_string(index=False))

    # ---------- groove neighbourhoods
    g_rows = []
    for var, sp in VARS.items():
        c = cg[(cg.variant == var) & (~cg.artificial_Nterm)]
        sets = {"lining_union": groove_sets(GSET_MODEL[var], subset="union"), "lining_TNFR1": groove_sets(GSET_MODEL[var], subset="TNFR1"),
                "lining_TNFR2": groove_sets(GSET_MODEL[var], subset="TNFR2")}
        shell = groove_sets(GSET_MODEL[var], subset="union")
        for groove in ("A-B", "B-C", "C-A"):
            for setname in ("lining_union", "lining_TNFR1", "lining_TNFR2", "shell6A_union"):
                if setname == "shell6A_union":
                    keys = shell[groove]["shell"]
                else:
                    keys = set(sets[setname][groove]["lining"].keys())
                sel = c[[((ch, int(a)) in keys) for ch, a in zip(c.chain, c.mature_position)]]
                q74 = sel.q_pH7p4.sum(); q60 = sel.q_pH6p0.sum()
                his = sel[sel.group == "HIS"]
                titr = sel[(sel.group != "CYS")]
                g_rows.append(dict(variant=var, groove=groove, residue_set=setname, n_residues=len(keys), n_titratable_groups=len(titr),
                                   n_acidic=int(titr.group.isin(["ASP", "GLU", "C-", "TYR"]).sum()), n_basic=int(titr.group.isin(["LYS", "ARG", "HIS", "N+"]).sum()),
                                   n_His=len(his), Q_pH7p4=q74, Q_pH6p0=q60, dQ_6p0_minus_7p4=q60 - q74,
                                   Q_without_His_pH7p4=q74 - his.q_pH7p4.sum(), Q_without_His_pH6p0=q60 - his.q_pH6p0.sum(),
                                   Q_His_only_pH7p4=his.q_pH7p4.sum(), Q_His_only_pH6p0=his.q_pH6p0.sum(),
                                   dQ_His_only=his.q_pH6p0.sum() - his.q_pH7p4.sum(),
                                   dQ_without_His=(q60 - his.q_pH6p0.sum()) - (q74 - his.q_pH7p4.sum()),
                                   groups_with_pKa_5_8="; ".join(f"{r.group}{r.mature_position}/{r.chain}({r.pKa_trimer:.2f})" for r in sel.itertuples()
                                                              if (not np.isnan(r.pKa_trimer)) and 5.0 <= r.pKa_trimer <= 8.0)))
    gdf = pd.DataFrame(g_rows)
    gdf.round(3).to_csv(os.path.join(PH, "net_charge_grooves_vs_pH.tsv"), sep="\t", index=False)
    print(gdf[gdf.variant.isin(["human", "mouse"])][["variant", "groove", "residue_set", "n_residues", "n_titratable_groups", "n_His", "Q_pH7p4", "Q_pH6p0", "dQ_6p0_minus_7p4", "Q_His_only_pH7p4", "Q_His_only_pH6p0", "dQ_His_only", "dQ_without_His"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
