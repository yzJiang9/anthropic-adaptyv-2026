#!/usr/bin/env python
"""TASK I step 1 (cont.): parse PROPKA .pka files -> targets/ph/propka_pkas.tsv (+ extended / sensitivity tables).

propka_pkas.tsv columns (PRIMARY models = prepared human trimer [1TNF, Asp143 grafted] + prepared mouse trimer [2TNF]):
  species, chain, mature_position, auth_resnum, residue, pKa_trimer, pKa_monomer, delta_pKa, buried_pct, comment
  mature_position = residue number in the analysed structure files (human V=1, mouse L=1); auth_resnum = PDB author number of the source entry
  (1TNF: = mature; 2TNF: +1 for mature>=73).  delta_pKa = pKa_trimer - pKa_monomer (positive: the proton binds more strongly in the trimer).
  pKa values are PROPKA 3.5.1 predictions (empirical); 99.99 (disulfide Cys) is written as NA.  buried_pct = PROPKA 'BURIED' column of the trimer run.
  For N+ / C- the 'residue' column holds the terminal group name; positions refer to the residue that carries the group.
Sensitivity tables: propka_pkas_human_deposited_L143.tsv (1TNF as deposited, Leu143), propka_pkas_human_mouseD143graft.tsv (own Asp143 graft),
all variants with extra columns in propka_pkas_extended_all_variants.tsv.
"""
import os
import sys
import math
import gemmi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ph import *       # noqa
from propka_parse import parse_pka, top_partners
from groove_ph import groove_sets

VARIANTS = {
    # variant: (species, trimer stem, protomer stem pattern)
    "human": ("human", "human_trimer", "human_chain{c}"),
    "mouse": ("mouse", "mouse_trimer", "mouse_chain{c}"),
    "human_deposited": ("human", "human_trimer_deposited", "human_deposited_chain{c}"),
    "human_mouseD143": ("human", "human_trimer_mouseD143", "human_mouseD143_chain{c}"),
}
WINDOW = (5.0, 8.0)


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x))):
        return "NA"
    return f"{x:.{nd}f}"


def resnames(stem):
    st = gemmi.read_structure(os.path.join(INP, stem + ".pdb"))
    return {(ch.name, r.seqid.num): r.name for ch in st[0] for r in ch}


def main():
    rows_long = []
    gsets = {v: groove_sets(v) for v in VARIANTS}
    for var, (sp, trimer, mono_pat) in VARIANTS.items():
        rn = resnames(trimer)
        tri = parse_pka(os.path.join(PROPKA_RAW, trimer + ".pka"))
        alt = {(g["group"], g["resnum"], g["chain"]): g for g in
               parse_pka(os.path.join(PROPKA_RAW, "coupled", trimer + "_alt_state.pka"))}
        mono = {}
        for c in CHAINS:
            for g in parse_pka(os.path.join(PROPKA_RAW, mono_pat.format(c=c) + ".pka")):
                mono[(g["group"], g["resnum"], g["chain"])] = g
        for g in tri:
            key = (g["group"], g["resnum"], g["chain"])
            gm = mono.get(key)
            a = alt.get(key)
            mature = g["resnum"]
            auth = pdb_auth_from_mature(sp, mature)
            hostres = rn[(g["chain"], g["resnum"])]
            nontit = g["pka"] > 90
            pk_t = float("nan") if nontit else g["pka"]
            pk_m = float("nan") if (gm is None or gm["pka"] > 90) else gm["pka"]
            delta = pk_t - pk_m if not (math.isnan(pk_t) or math.isnan(pk_m)) else float("nan")
            row = dict(variant=var, species=sp, chain=g["chain"], mature_position=mature, auth_resnum=auth,
                       residue=g["group"], host_residue=hostres, pKa_trimer=pk_t, pKa_monomer=pk_m, delta_pKa=delta,
                       buried_pct=g["buried_pct"], buried_pct_monomer=(gm["buried_pct"] if gm else float("nan")),
                       model_pKa=g["model_pka"], desolvation=g["desolv_regular"] + g["desolv_re"], sidechain_hbond=g["sc_hb"],
                       backbone_hbond=g["bb_hb"], coulomb=g["coulomb"], coupled_star=g["coupled"],
                       alt_state_pKa=(a["pka"] if (a and g["coupled"]) else float("nan")),
                       top_partners="; ".join(f"{k}:{p}:{e:+.2f}" for k, e, p in top_partners(g)))
            cm = []
            if nontit:
                cm.append("disulfide Cys69-Cys101 (PROPKA 99.99 = not titrated)")
            if g["group"] == "N+":
                cm.append(f"N-terminus of the MODELLED fragment (residue {hostres}{mature}); the real construct N-terminus is residue 1 (unmodelled) -> artificial group, do not interpret")
            if g["group"] == "C-":
                if sp == "mouse":
                    cm.append("C-terminus; the assay protein (Acro TNA-M52H3) carries a C-terminal polyhistidine tag, so no free carboxylate there")
                else:
                    cm.append("C-terminus (human assay construct is tag-free)")
            if sp == "human" and mature == 143 and g["group"] == "ASP" and var != "human_deposited":
                cm.append("Asp143 side chain MODELLED (1TNF has Leu143); carboxylate orientation borrowed from another structure -> pKa model-dependent")
            if g["coupled"]:
                cm.append(f"PROPKA coupled group (*); alt-state pKa={fmt(row['alt_state_pKa'])}")
            if g["buried_pct"] >= 90 and not nontit:
                cm.append(f"deeply buried (PROPKA buried {g['buried_pct']}%)")
            if not nontit and WINDOW[0] <= pk_t <= WINDOW[1] and g["group"] != "CYS":
                cm.append("pKa in 5.0-8.0 window")
            if not nontit and pk_t > 14.0:
                cm.append("pKa >14: outside meaningful range")
            if not math.isnan(delta) and abs(delta) >= 1.0:
                cm.append("|delta_pKa|>=1 (oligomer effect)")
            gs = gsets[var]
            lin = [f"{gn}({d['lining'][(g['chain'], mature)]})" for gn, d in sorted(gs.items()) if (g["chain"], mature) in d["lining"]]
            shl = [gn for gn, d in sorted(gs.items()) if (g["chain"], mature) in d["shell"] and (g["chain"], mature) not in d["lining"]]
            row["groove_lining"] = ";".join(lin) if lin else "no"
            row["groove_shell6A"] = ";".join(shl) if shl else "no"
            if lin:
                cm.append("lines receptor groove " + ",".join(lin))
            elif shl:
                cm.append("within 6 A of lining residues of groove " + ",".join(shl))
            row["comment"] = "; ".join(cm)
            rows_long.append(row)
        if sp == "human":      # truncated Arg6 is skipped by PROPKA -> explicit rows
            for c in CHAINS:
                rows_long.append(dict(variant=var, species=sp, chain=c, mature_position=6, auth_resnum=6, residue="ARG", host_residue="ARG",
                                      pKa_trimer=float("nan"), pKa_monomer=float("nan"), delta_pKa=float("nan"), buried_pct=float("nan"),
                                      buried_pct_monomer=float("nan"), model_pKa=12.5, desolvation=float("nan"), sidechain_hbond=float("nan"),
                                      backbone_hbond=float("nan"), coulomb=float("nan"), coupled_star=False, alt_state_pKa=float("nan"), top_partners="",
                                      groove_lining="no", groove_shell6A="no",
                                      comment="side chain not modelled in 1TNF (only up to CB); PROPKA skipped the residue; +1 charge at model pKa 12.5 assumed in charge sums"))
    group_order = {"N+": 0, "ASP": 1, "GLU": 2, "C-": 3, "HIS": 4, "CYS": 5, "TYR": 6, "LYS": 7, "ARG": 8}
    rows_long.sort(key=lambda r: (list(VARIANTS).index(r["variant"]), r["chain"], r["mature_position"], group_order.get(r["residue"], 9)))
    cols_long = ["variant", "species", "chain", "mature_position", "auth_resnum", "residue", "host_residue", "pKa_trimer", "pKa_monomer",
                 "delta_pKa", "buried_pct", "buried_pct_monomer", "model_pKa", "desolvation", "sidechain_hbond", "backbone_hbond",
                 "coulomb", "coupled_star", "alt_state_pKa", "top_partners", "groove_lining", "groove_shell6A", "comment"]

    def write(path, rows, cols):
        with open(path, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in rows:
                fh.write("\t".join((fmt(r[c]) if isinstance(r[c], float) else str(r[c])) for c in cols) + "\n")

    write(os.path.join(PH, "propka_pkas_extended_all_variants.tsv"), rows_long, cols_long)
    prim_cols = ["species", "chain", "mature_position", "auth_resnum", "residue", "pKa_trimer", "pKa_monomer", "delta_pKa", "buried_pct", "comment"]
    prim = [r for r in rows_long if r["variant"] in ("human", "mouse")]
    prim.sort(key=lambda r: (0 if r["species"] == "human" else 1, r["chain"], r["mature_position"], group_order.get(r["residue"], 9)))
    write(os.path.join(PH, "propka_pkas.tsv"), prim, prim_cols)
    write(os.path.join(PH, "propka_pkas_human_deposited_L143.tsv"), [r for r in rows_long if r["variant"] == "human_deposited"], prim_cols)
    write(os.path.join(PH, "propka_pkas_human_mouseD143graft.tsv"), [r for r in rows_long if r["variant"] == "human_mouseD143"], prim_cols)
    win = [r for r in rows_long if not math.isnan(r["pKa_trimer"]) and WINDOW[0] <= r["pKa_trimer"] <= WINDOW[1] and r["residue"] != "CYS"]
    wcols = ["variant", "species", "chain", "mature_position", "auth_resnum", "residue", "pKa_trimer", "pKa_monomer", "delta_pKa", "buried_pct",
             "coupled_star", "alt_state_pKa", "groove_lining", "groove_shell6A", "comment"]
    write(os.path.join(PH, "titratable_window_5_8.tsv"), win, wcols)
    print("rows long", len(rows_long), "primary", len(prim), "window rows (all variants)", len(win))


if __name__ == "__main__":
    main()
