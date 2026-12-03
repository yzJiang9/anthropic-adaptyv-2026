#!/usr/bin/env python
"""Sequence developability / liability table of the shortlist track (item 3 of the track definition).

Superset of scripts/campaign/developability.py: the columns read by scripts/campaign/final_select.py (his_tag_mimic, has_cys, nglyc_sequon,
longest_low_complexity_run, max_kd_window19), by review_card.py / make_submission.py / build_campaign_tables.py keep their names and definitions; further
columns are appended.  NEW boolean-looking columns are written as yes/no or counts on purpose: build_campaign_tables.py turns every column whose value is
True/1 into a 'developability flag' string.

Charge model (all Henderson-Hasselbalch, free termini, no environment shifts, no disulfides):
  project table (compat columns net_charge_pH7p4 / net_charge_pH6p0 / pI):  N-term 8.0, C-term 3.1, Asp 3.9, Glu 4.1, His 6.0, Cys 8.5, Tyr 10.1, Lys 10.5, Arg 12.5
  Biopython table (columns *_biopython; Bjellqvist-type values in Bio.SeqUtils.IsoelectricPoint): N-term 9.0 (residue specific N-/C-terminal shifts), C-term 2.0, Asp 4.05,
  Glu 4.45, His 5.98, Cys 9.0, Tyr 10.0, Lys 10.0, Arg 12.0.
  pKa values of buried or interface residues in the folded protein can differ by more than 1 unit (His 6.0 in particular), so charges are coarse.
Definitions:
  longest_low_complexity_run (compat) : longest stretch in which every 12-residue window holds <= 4 distinct residues (length >= 12; 0 if none)
  seg_like_longest                     : longest segment made of overlapping 12-residue windows with Shannon entropy <= 2.2 bits (SEG trigger values, no SEG extension step)
  max_kd_window19 (compat)             : maximum mean Kyte-Doolittle hydropathy over 19-residue windows
  his_tag_mimic (compat)               : 'HHH' present or >= 4 His in some 8-residue window (the task definition)
  nglyc_sequon (compat)                : N-X-S/T with X != Pro (overlapping matches); deamidation: NG (high), NS (moderate); isomerisation: DG
  charged runs                         : D/E/K/R only (His excluded)

Assay context used for the 'assay_relevant_flags' column (Adaptyv generic documentation, rules/snapshots/.../adaptyv_docs_construct-tag-design.md; NOT verified for this challenge):
  the lab appends to the C-terminus of the bare design  GGGSGGGS-RDHMVLHEYVNAAGIT(split-GFP11)-GGGSGGGS-GGSAWSHPQFEK-GGGSGGGS-GGSAWSHPQFEK (Twin-Strep-tag); the design is captured through the
  Twin-Strep-tag on a Strep-Tactin XT sensor (BLI / SPR) and is the immobilised ligand, the TNF trimer is the analyte.  The mouse analyte (TNA-M52H3) carries a C-terminal polyhistidine tag,
  the human analyte (TNA-H4211) is tag-free.  Consequences checked here: (i) His clusters are no capture problem (Strep-Tactin, not Ni-NTA) but could bind the mouse His tag (false M7 signal);
  (ii) Strep-tag-like motifs (HPQ/HPM/HPN, WSHPQFEK) would compete for the capture surface; (iii) the design C-terminus is tethered to the surface through the linker + tags, so a C-terminus inside or
  next to the interface (contacts of the last 3 residues with TNF, distance to the interface centroid in the best AF2 human complex) can clash with the linker / sensor; (iv) charged-residue content and pI
  at pH 6.0 / 7.4 bear on solubility and on non-specific electrostatic binding to the Strep-Tactin surface; (v) N-glycosylation sequons matter only for a glycosylating host (unknown), NG deamidation
  only for storage.

usage: developability.py [--ids work/research_set_v1.txt] [--extra-ids work/research_set_v2.txt] [--out tables/shortlist_developability.tsv] [--out2 PATH] [--designs work/shortlist/inputs/designs.tsv]
  --extra-ids adds rows for further designs (research_set_v1 column = no) so that tables read by final_select.py stay complete for the larger pool.
"""
import argparse
import math
import os
import re
import sys
from collections import Counter

import gemmi
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/scripts/pilot")
from common import PROJ, SHORT, registry, research_ids
import seqflags as sf
from Bio.SeqUtils import molecular_weight
from Bio.SeqUtils.ProtParam import ProteinAnalysis

PKA_PROJ = dict(Nterm=8.0, Cterm=3.1, D=3.9, E=4.1, H=6.0, C=8.5, Y=10.1, K=10.5, R=12.5)


def charge_proj(seq, pH, pka=PKA_PROJ):
    q = 1 / (1 + 10 ** (pH - pka["Nterm"])) - 1 / (1 + 10 ** (pka["Cterm"] - pH))
    for aa in "KRH":
        q += seq.count(aa) / (1 + 10 ** (pH - pka[aa]))
    for aa in "DECY":
        q -= seq.count(aa) / (1 + 10 ** (pka[aa] - pH))
    return q


def pI_proj(seq):
    lo, hi = 0.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if charge_proj(seq, mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def longest_low_complexity(seq, w=12, max_distinct=4):
    best = cur = 0
    for i in range(len(seq) - w + 1):
        if len(set(seq[i:i + w])) <= max_distinct:
            cur = cur + 1 if cur else w
            best = max(best, cur)
        else:
            cur = 0
    return best


def entropy_bits(s):
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in Counter(s).values()) if n else 0.0


def seg_like_longest(seq, w=12, h_max=2.2):
    """longest union of overlapping windows with entropy <= h_max (SEG trigger step only)"""
    mark = np.zeros(len(seq), bool)
    for i in range(len(seq) - w + 1):
        if entropy_bits(seq[i:i + w]) <= h_max:
            mark[i:i + w] = True
    best = cur = 0
    for m in mark:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def longest_run(seq, alphabet):
    best = cur = 0
    for c in seq:
        cur = cur + 1 if c in alphabet else 0
        best = max(best, cur)
    return best


def positions(pattern, seq):
    return [m.start() + 1 for m in re.finditer(f"(?=({pattern}))", seq)]


def termini_metrics(cif, n):
    """contacts (heavy atoms within 4.5 A) of the first / last 3 binder residues with TNF chains A, B, C and distance of the C-terminus to the interface in the best AF2 human complex"""
    st = gemmi.read_structure(cif)
    m = st[0]
    ns = gemmi.NeighborSearch(m, gemmi.UnitCell(), 6).populate()
    res = list(m["Z"])
    contact_res, contact_ca = set(), []
    per_res = {}
    for i, r in enumerate(res):
        k = 0
        for at in r:
            if at.element.name == "H":
                continue
            for mk in ns.find_atoms(at.pos, "\0", radius=4.5):
                cra = mk.to_cra(m)
                if cra.chain.name in ("A", "B", "C") and cra.atom.element.name != "H" and at.pos.dist(cra.atom.pos) <= 4.5:
                    k += 1
        per_res[i] = k
        if k:
            ca = r.find_atom("CA", "*")
            contact_res.add(i)
            contact_ca.append([ca.pos.x, ca.pos.y, ca.pos.z])
    last = res[-1]
    tgt_atoms = [a_ for ch in "ABC" for rr in m[ch] for a_ in rr if a_.element.name != "H"]
    dmin = min(at.pos.dist(t_.pos) for at in last if at.element.name != "H" for t_ in tgt_atoms)
    cca = last.find_atom("CA", "*")
    cen = np.mean(contact_ca, axis=0) if contact_ca else None
    d_cen = float(np.linalg.norm(np.array([cca.pos.x, cca.pos.y, cca.pos.z]) - cen)) if cen is not None else float("nan")
    return dict(n_term_first3_contacts=int(sum(per_res[i] for i in range(3))), c_term_last3_contacts=int(sum(per_res[i] for i in range(len(res) - 3, len(res)))),
                c_term_min_dist_to_TNF_A=round(float(dmin), 2), c_term_dist_to_interface_centroid_A=round(d_cen, 1), n_interface_residues=len(contact_res))


def row(d, seq, in_v1, cif=None):
    L = len(seq)
    fl = sf.flag_sequence(seq)
    pa = ProteinAnalysis(seq)
    kd19 = sf._max_kd_window(seq, 19)
    maxh8 = sf._max_his_in_window(seq, 8)
    nglyc = positions(r"N[^P][ST]", seq)
    ng, ns, dg = len(positions("NG", seq)), len(positions("NS", seq)), len(positions("DG", seq))
    ek_rep = re.search(r"([DEKR]{2})\1{2,}", seq)
    chg7, chg6 = charge_proj(seq, 7.4), charge_proj(seq, 6.0)
    c = Counter(seq)
    fr = lambda aa: sum(c[a] for a in aa) / L
    hhh = "HHH" in seq
    hxh = len(positions("H.H", seq))
    n_wy = c["W"] + c["Y"]
    tm = termini_metrics(cif, L) if cif else {}
    hpq = len(positions("HP[QMN]", seq))
    # assay-relevance notes (unverified assay details: design immobilised, TNF trimer analyte; a C-terminal tag MAY be appended by the lab)
    notes = []
    if hpq:
        notes.append(f"strep_like_motif[{hpq} HP(Q/M/N): may compete for the Strep-Tactin capture surface]")
    if tm and tm["c_term_last3_contacts"] > 0:
        notes.append(f"C_term_in_interface[{tm['c_term_last3_contacts']} contacts of the last 3 residues with TNF: the GGGS-tag linker may clash / sensor-surface hindrance]")
    elif tm and tm["c_term_min_dist_to_TNF_A"] < 6.0:
        notes.append(f"C_term_near_interface[{tm['c_term_min_dist_to_TNF_A']} A to TNF]")
    if hhh or maxh8 >= 4:
        notes.append("his_tag_mimic[no capture problem with Strep-Tactin, but could bind the C-terminal His tag of the MOUSE analyte (false M7 signal); Ni-NTA / anti-His reagents if used]")
    elif maxh8 >= 3 or hxh:
        notes.append(f"his_cluster_minor[{maxh8} His/8 aa, {hxh} HxH]")
    if c["C"]:
        notes.append(f"cys[{c['C']}: unpaired thiol / disulfide scrambling]")
    if nglyc:
        notes.append("N-glyc_sequon[only if expressed in a glycosylating host; E. coli / cell-free: none]")
    if ng:
        notes.append(f"NG_deamidation[{ng}: storage / low-pH stability]")
    if ns:
        notes.append(f"NS_deamidation[{ns}: moderate]")
    if abs(pI_proj(seq) - 7.4) < 0.7 or abs(pI_proj(seq) - 6.0) < 0.7:
        notes.append("pI_near_assay_pH[solubility at pH 6.0 / 7.4]")
    if abs(chg7) >= 8:
        notes.append(f"large_net_charge[{chg7:+.1f} at pH 7.4: nonspecific electrostatic binding to charged surfaces / TNF]")
    if n_wy == 0:
        notes.append("no_W_Y[no A280 chromophore: concentration by UV impossible]")
    return dict(
        design_id=d, length=L, has_cys=("C" in seq), cys_count=c["C"], his_count=c["H"],
        his_tag_mimic=bool(hhh or maxh8 >= 4), nglyc_sequon=bool(nglyc),
        deamidation_NG=ng, isomerization_DG=dg, met_count=c["M"], trp_count=c["W"],
        net_charge_pH7p4=round(chg7, 2), net_charge_pH6p0=round(chg6, 2), pI=round(pI_proj(seq), 2),
        frac_acidic=round(fr("DE"), 3), frac_basic=round(fr("KR"), 3), frac_hydrophobic=round(fr("AVILMFWC"), 3),
        longest_low_complexity_run=longest_low_complexity(seq), longest_hydrophobic_run=sf._longest_hydrophobic_run(seq),
        max_kd_window19=round(kd19, 2), max_single_residue_fraction=round(max(c.values()) / L, 3),
        seqflags=";".join(f"{n}[{lv}]" for n, lv, _ in fl["flags"]),
        # ---- appended columns ----
        in_research_set_v1=("yes" if in_v1 else "no"),
        starts_with_M=("yes" if seq[0] == "M" else "no"), n_term_residue=seq[0], c_term_residue=seq[-1],
        frac_polar_STNQ=round(fr("STNQ"), 3), frac_aromatic_FWY=round(fr("FWY"), 3), frac_aliphatic_AVILM=round(fr("AVILM"), 3),
        frac_G_P=round(fr("GP"), 3), frac_his=round(fr("H"), 3), top_residue=c.most_common(1)[0][0], entropy_bits=round(entropy_bits(seq), 3),
        net_charge_pH7p4_biopython=round(pa.charge_at_pH(7.4), 2), net_charge_pH6p0_biopython=round(pa.charge_at_pH(6.0), 2), pI_biopython=round(pa.isoelectric_point(), 2),
        delta_charge_pH6_minus_7p4=round(chg6 - chg7, 2), his_charge_gain_pH6_minus_7p4=round(c["H"] * (1 / (1 + 10 ** (6.0 - 6.0)) - 1 / (1 + 10 ** (7.4 - 6.0))), 2),
        gravy=round(pa.gravy(), 3), mw_Da=round(molecular_weight(seq, "protein"), 1),
        n_trp_tyr=n_wy, ext280_M1cm1=int(5500 * c["W"] + 1490 * c["Y"]),
        seg_like_longest=seg_like_longest(seq), max_homopolymer_run=sf._max_run(seq),
        longest_charged_run=longest_run(seq, set("DEKR")), longest_acidic_run=longest_run(seq, set("DE")), longest_basic_run=longest_run(seq, set("KR")),
        charged_dipeptide_repeat=(ek_rep.group(0) if ek_rep else ""),
        max_his_in_8=maxh8, hhh_motif=("yes" if hhh else "no"), hxh_motif_count=hxh, his_positions=",".join(str(i + 1) for i, a in enumerate(seq) if a == "H"),
        nglyc_sites=",".join(map(str, nglyc)), deamidation_NS=ns,
        dp_acid_labile_count=len(positions("DP", seq)),
        n_hydrophobic_run_ge8=int(sf._longest_hydrophobic_run(seq) >= 8),
        strep_like_motif_count=hpq,
        **tm,
        assay_relevant_flags=";".join(notes),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=f"{PROJ}/work/research_set_v1.txt")
    ap.add_argument("--extra-ids", default=None)
    ap.add_argument("--out", default=f"{PROJ}/tables/shortlist_developability.tsv")
    ap.add_argument("--out2", default=None, help="second copy (unique name that the post_evidence job does not rewrite)")
    ap.add_argument("--designs", default=f"{SHORT}/inputs/designs.tsv", help="table with complex_cif (best AF2 human complex) for the termini / interface metrics; rows missing there get no structure columns")
    a = ap.parse_args()
    ids = research_ids(a.ids)
    allids = list(ids)
    if a.extra_ids and os.path.exists(a.extra_ids):
        allids += [d for d in research_ids(a.extra_ids) if d not in ids]
    reg = registry()
    cifs = {}
    if a.designs and os.path.exists(a.designs):
        t = pd.read_csv(a.designs, sep="\t")
        cifs = dict(zip(t.design_id, t.complex_cif))
    rows = [row(d, reg.at[d, "sequence"], d in ids, cifs.get(d)) for d in allids]
    df = pd.DataFrame(rows)
    for c in ("n_term_first3_contacts", "c_term_last3_contacts", "n_interface_residues"):
        if c in df.columns:
            df[c] = df[c].astype("Int64")
    for out in [o for o in (a.out, a.out2) if o]:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + f".tmp{os.getpid()}"
        df.to_csv(tmp, sep="\t", index=False)
        os.replace(tmp, out)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"{len(df)} designs ({len(ids)} in the research set) -> {a.out}" + (f", {a.out2}" if a.out2 else ""))
    print(df[df.in_research_set_v1 == "yes"][["design_id", "length", "cys_count", "his_count", "his_tag_mimic", "nglyc_sequon", "net_charge_pH7p4", "net_charge_pH6p0", "pI",
                                              "longest_low_complexity_run", "max_kd_window19"]].to_string(index=False))


if __name__ == "__main__":
    main()
