#!/usr/bin/env python
"""D2 step 3: interface switch-site analysis + reverse-contribution audit for the chosen independent families.

Writes
  tables/indep_site_audit.tsv                 one row per (design, structure, binder position in the interface)
  tables/indep_reverse_contribution_audit.tsv one row per (design, structure, audited target/binder group)

Switch-site qualification follows D2_selection_preregistration.md section 1.3 VERBATIM (pre-registered
2026-10-10T01:46Z, before any of these numbers were computed):
  1 buried on binding        side-chain min heavy-atom distance to target <= 4.5 A AND
                             rSASA_sc(free, ESMFold monomer) - rSASA_sc(bound) >= 0.20
  2 target cation within 7 A of the side chain (Arg NE/NH1/NH2, Lys NZ)
  3 NO target carboxylate (Asp OD1/OD2, Glu OE1/OE2) within 7 A of the side chain
  4 not a main neutral contact: n_pairs <= 70th percentile of the interface positions of that structure
                             AND contacts retained after removing this position >= 70 %
  5 not buried in the binder core when free: rSASA_sc(free, ESMFold monomer) >= 0.25
  6 3 <= i <= L-2 and the parent residue is not Gly/Pro/Cys

NOTHING here is a pH result: PROPKA/APBS site pKa values are NOT computed in this script (the parents have no
PROPKA run yet; R1b's scripts/quality/run_ph_v3.sh provides them later). This is a geometric audit.

usage: indep_sites.py --ids FILE [--out-prefix tables/indep] [--max-structures 6]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/redesign")
sys.path.insert(0, f"{PROJ}/scripts/quality")
import indep_common as ic                                  # noqa: E402
import structure_index as si                               # noqa: E402

WORK = f"{PROJ}/work/redesign/indep"
# target positions audited for the reverse direction (design_strategy_v4.md section 6), mature numbering
REVERSE_TARGET_SITES = [146, 143, 127, 23]
H73 = 73


def sse_annotate(model, chain):
    """P-SEA secondary structure per residue number ('a' helix, 'b' strand, 'c' coil) via biotite"""
    try:
        import biotite.structure as struc
        arr = ic._biotite_array(model, (chain,))
        sse = struc.annotate_sse(arr)
        nums = sorted({int(x) for x in arr.res_id})
        return {n: str(s) for n, s in zip(nums, sse)} if len(sse) == len(nums) else {}
    except Exception:
        return {}


def q_main_of(path, source):
    """use R1a's coordinate_quality.py when it exists; otherwise a minimal own chain-continuity check"""
    try:
        import coordinate_quality as cq                     # R1a, may not exist yet
        d = cq.assess_structure(path, binder="Z", targets=("A", "B", "C"), source=source)
        return dict(q_main=bool(d.get("Q_main")), q_fail_reasons=str(d.get("q_fail_reasons", "")),
                    q_source="coordinate_quality.py")
    except Exception:
        m = ic.read_model(path)
        brk = 0
        for ch in [c.name for c in m]:
            prev = None
            for r in m[ch]:
                if r.name not in ic.THREE2ONE:
                    continue
                n = r.find_atom("N", "*")
                if prev is not None and n is not None:
                    c = prev.find_atom("C", "*")
                    if c is not None and c.pos.dist(n.pos) > 1.8:
                        brk += 1
                prev = r
        return dict(q_main=None, q_fail_reasons=f"coordinate_quality.py unavailable; own C-N>1.8A breaks={brk}",
                    q_source="own_minimal_check", n_breaks_all_chains=brk)


def free_rsasa_from_monomer(did):
    """rSASA of the side chain in the free monomer (ESMFold prediction) keyed by residue number"""
    p = ""
    for d in [f"{PROJ}/work/redesign/indep/esm", f"{PROJ}/novelty/af2strong_outside/work/esm",
              f"{PROJ}/novelty/d36_fullscreen/work/esm"]:
        if os.path.exists(f"{d}/{did}.pdb"):
            p = f"{d}/{did}.pdb"
            break
    if not p:
        import glob
        h = sorted(glob.glob(f"{PROJ}/novelty/*/work/esm/{did}.pdb"))
        p = h[0] if h else ""
    if not p:
        return {}, ""
    m = ic.read_model(p)
    ch = [c.name for c in m][0]
    s = ic.residue_sasa(m, (ch,))
    return {k[1]: v for k, v in s.items()}, os.path.relpath(p, PROJ)


def analyse_structure(did, seq, path, source, species):
    m = ic.read_model(path)
    present = [c.name for c in m]
    tg = tuple(t for t in ("A", "B", "C") if t in present)
    cplx = ic.residue_sasa(m, ("Z",) + tg)
    cont = ic.binder_target_contacts(m, "Z", tg, cut=4.5)
    grp = ic.nearby_target_groups(m, "Z", tg, radius=7.0)
    sse = sse_annotate(m, "Z")
    free_mono, mono_path = free_rsasa_from_monomer(did)
    free_cut = ic.residue_sasa(m, ("Z",))                     # free binder cut out of the complex (sensitivity)
    iface = {i: c for i, c in cont.items() if c["n_pairs"] > 0}
    tot_pairs = sum(c["n_pairs"] for c in iface.values()) or 1
    p70 = float(np.percentile([c["n_pairs"] for c in iface.values()], 70)) if iface else 0.0
    q = q_main_of(path, source)
    rows = []
    for i, c in sorted(iface.items()):
        if c["min_dist_sidechain"] != c["min_dist_sidechain"] or c["min_dist_sidechain"] > 4.5:
            sc_close = False
        else:
            sc_close = True
        rb = cplx.get(("Z", i), {}).get("rsasa_sidechain", float("nan"))
        rf = free_mono.get(i, {}).get("rsasa_sidechain", float("nan"))
        rfc = free_cut.get(("Z", i), {}).get("rsasa_sidechain", float("nan"))
        cat = grp.get(i, {}).get("cation", [])
        aci = grp.get(i, {}).get("acid", [])
        d_cat = cat[0][0] if cat else float("nan")
        d_aci = aci[0][0] if aci else float("nan")
        retained = 1.0 - c["n_pairs"] / tot_pairs
        c1 = bool(sc_close and (rf == rf) and (rb == rb) and (rf - rb) >= 0.20)
        c2 = bool(cat)
        c3 = bool(not aci)
        c4 = bool(c["n_pairs"] <= p70 and retained >= 0.70)
        c5 = bool((rf == rf) and rf >= 0.25)
        c6 = bool(3 <= i <= len(seq) - 2 and seq[i - 1] not in "GPC")
        rows.append(dict(
            design_id=did, structure=os.path.relpath(path, PROJ), source=source, species=species,
            q_main=q["q_main"], q_fail_reasons=q["q_fail_reasons"], q_source=q["q_source"],
            resnum=i, resname=seq[i - 1], resname_in_structure=c["resname1"],
            n_contact_pairs=c["n_pairs"], n_contact_pairs_sidechain=c["n_pairs_sidechain"],
            min_dist_A=round(c["min_dist"], 2), min_dist_sidechain_A=(round(c["min_dist_sidechain"], 2)
                                                                      if c["min_dist_sidechain"] == c["min_dist_sidechain"] else None),
            partners=";".join(f"{k}@{d}" for k, d in c["partners"][:6]),
            rsasa_sc_bound=round(rb, 3) if rb == rb else None,
            rsasa_sc_free_esmfold=round(rf, 3) if rf == rf else None,
            rsasa_sc_free_cut_from_complex=round(rfc, 3) if rfc == rfc else None,
            d_rsasa_sc_on_binding=round(rf - rb, 3) if (rf == rf and rb == rb) else None,
            nearest_target_cation=(f"{cat[0][1]}:{ic.THREE2ONE.get(cat[0][3], cat[0][3])}{cat[0][2]}.{cat[0][4]}" if cat else ""),
            nearest_target_cation_dist_A=d_cat if d_cat == d_cat else None,
            n_target_cations_7A=len(cat),
            target_cations_7A=";".join(f"{h[1]}:{ic.THREE2ONE.get(h[3], h[3])}{h[2]}.{h[4]}@{h[0]}" for h in cat[:6]),
            nearest_target_acid=(f"{aci[0][1]}:{ic.THREE2ONE.get(aci[0][3], aci[0][3])}{aci[0][2]}.{aci[0][4]}" if aci else ""),
            nearest_target_acid_dist_A=d_aci if d_aci == d_aci else None,
            n_target_acids_7A=len(aci),
            target_acids_7A=";".join(f"{h[1]}:{ic.THREE2ONE.get(h[3], h[3])}{h[2]}.{h[4]}@{h[0]}" for h in aci[:6]),
            contacts_retained_frac_if_removed=round(retained, 3),
            n_pairs_p70_of_structure=round(p70, 1), n_interface_positions=len(iface),
            sse=sse.get(i, ""), nb_i_minus4=(seq[i - 5] if i - 5 >= 0 else ""),
            nb_i_minus3=(seq[i - 4] if i - 4 >= 0 else ""),
            nb_i_plus3=(seq[i + 2] if i + 2 < len(seq) else ""),
            nb_i_plus4=(seq[i + 3] if i + 3 < len(seq) else ""),
            c1_buried_on_binding=c1, c2_target_cation_7A=c2, c3_no_target_acid_7A=c3,
            c4_not_main_contact=c4, c5_exposed_when_free=c5, c6_position_ok=c6,
            switch_site_candidate=bool(c1 and c2 and c3 and c4 and c5 and c6),
            esm_monomer=mono_path, utc=ic.utc()))
    return rows


def reverse_audit(did, seq, path, source, species):
    """geometric reverse-contribution audit: target E146/D143/E127/E23, H73 neighbourhood, binder Asp/Glu in the shell"""
    m = ic.read_model(path)
    present = [c.name for c in m]
    tg = tuple(t for t in ("A", "B", "C") if t in present)
    binder = [(int(r.seqid.num), r.name, [a for a in r if a.element.name != "H"]) for r in m["Z"]
              if r.name in ic.THREE2ONE]
    rows = []

    def nearest_binder(atoms):
        best = (1e9, None, None, None)
        for (i, rn, batoms) in binder:
            for a in batoms:
                for q in atoms:
                    d = a.pos.dist(q.pos)
                    if d < best[0]:
                        best = (d, i, ic.THREE2ONE.get(rn, "X"), a.name)
        return best

    for chn in tg:
        for r in m[chn]:
            num = int(r.seqid.num)
            if num in REVERSE_TARGET_SITES and r.name in ("GLU", "ASP"):
                oxy = [a for a in r if a.name in ic.TARGET_ACID_ATOMS.get(r.name, ())]
                if not oxy:
                    continue
                d, bi, ba, an = nearest_binder(oxy)
                rows.append(dict(design_id=did, structure=os.path.relpath(path, PROJ), source=source,
                                 species=species, group="target_acid",
                                 site=f"{chn}:{ic.THREE2ONE[r.name]}{num}", protomer=chn, resnum=num,
                                 resname=ic.THREE2ONE[r.name],
                                 nearest_binder_res=(f"{ba}{bi}" if bi else ""),
                                 nearest_binder_atom=an or "", min_dist_A=(round(d, 2) if d < 1e9 else None),
                                 in_6A_shell=bool(d <= 6.0), note="reverse-direction candidate: protonation at pH 6.0 can cancel a positive site term",
                                 pka_free=None, pka_bound=None, pka_source="PROPKA not run for this parent yet",
                                 utc=ic.utc()))
            if num == H73 and r.name == "HIS" and species == "human":
                im = [a for a in r if a.name in ("ND1", "NE2", "CE1", "CD2", "CG")]
                d, bi, ba, an = nearest_binder(im)
                # binder acids near the imidazole: pH-6 ATTRACTION = wrong direction for the task
                acid_hits = []
                for (i, rn, batoms) in binder:
                    if rn in ic.TARGET_ACID_ATOMS:
                        oo = [a for a in batoms if a.name in ic.TARGET_ACID_ATOMS[rn]]
                        if oo:
                            dd = min(a.pos.dist(q.pos) for a in oo for q in im)
                            if dd <= 8.0:
                                acid_hits.append((round(dd, 2), f"{ic.THREE2ONE[rn]}{i}"))
                acid_hits.sort()
                rows.append(dict(design_id=did, structure=os.path.relpath(path, PROJ), source=source,
                                 species=species, group="target_H73",
                                 site=f"{chn}:H73", protomer=chn, resnum=num, resname="H",
                                 nearest_binder_res=(f"{ba}{bi}" if bi else ""), nearest_binder_atom=an or "",
                                 min_dist_A=(round(d, 2) if d < 1e9 else None), in_6A_shell=bool(d <= 6.0),
                                 note=("binder acids within 8 A of the imidazole: "
                                       + (";".join(f"{n}@{v}" for v, n in acid_hits[:6]) or "none")
                                       + " (an acid here STRENGTHENS binding at pH 6.0 = wrong direction)"),
                                 pka_free=None, pka_bound=None, pka_source="PROPKA not run for this parent yet",
                                 utc=ic.utc()))
    # binder Asp/Glu inside the 6 A interface shell
    tatoms = [a for chn in tg for r in m[chn] if r.name in ic.THREE2ONE for a in r if a.element.name != "H"]
    for (i, rn, batoms) in binder:
        if rn not in ("ASP", "GLU"):
            continue
        oo = [a for a in batoms if a.name in ic.TARGET_ACID_ATOMS[rn]]
        if not oo:
            continue
        best = (1e9, None, None)
        for chn in tg:
            for r in m[chn]:
                if r.name not in ic.THREE2ONE:
                    continue
                for a in r:
                    if a.element.name == "H":
                        continue
                    for q in oo:
                        d = a.pos.dist(q.pos)
                        if d < best[0]:
                            best = (d, f"{chn}:{ic.THREE2ONE[r.name]}{int(r.seqid.num)}", a.name)
        if best[0] <= 6.0:
            rows.append(dict(design_id=did, structure=os.path.relpath(path, PROJ), source=source,
                             species=species, group="binder_acid_in_shell",
                             site=f"Z:{ic.THREE2ONE[rn]}{i}", protomer="Z", resnum=i,
                             resname=ic.THREE2ONE[rn], nearest_binder_res=best[1] or "",
                             nearest_binder_atom=best[2] or "", min_dist_A=round(best[0], 2),
                             in_6A_shell=True,
                             note="binder carboxylate in the 6 A shell: its own protonation at pH 6.0 contributes with the opposite sign",
                             pka_free=None, pka_bound=None, pka_source="PROPKA not run for this parent yet",
                             utc=ic.utc()))
    return rows


PH_SITES = f"{PROJ}/tables/ph_sites_v3.tsv"
PH_CLUSTERS_F = f"{PROJ}/tables/ph_clusters_v3.tsv"


def propka_site_table():
    """R1b per-site PROPKA values (I4) aggregated over the MAIN clusters of each design.

    Returns a frame keyed by (design_id, side, resnum, termini) with the mean pKa_free / pKa_bound /
    delta_pKa / ddg_site and the number of main clusters the site appears in.  These are AGGREGATES over
    independent conformer clusters, not per-structure values (my geometric audit uses the ORIGINAL AF2 /
    Boltz coordinates, R1b scores the relaxed / target-rebuilt ones), so they are added as separate
    `propka_*` columns and never overwrite a geometric column.
    """
    if not (os.path.exists(PH_SITES) and os.path.exists(PH_CLUSTERS_F)):
        return pd.DataFrame(), ""
    c = pd.read_csv(PH_CLUSTERS_F, sep="\t", low_memory=False)
    main = set(c[c.main_eligible.astype(str).str.lower().isin(["true", "1"])].cluster_id)
    build = c.build_id.dropna().iloc[0] if "build_id" in c.columns and c.build_id.notna().any() else ""
    s = pd.read_csv(PH_SITES, sep="\t", low_memory=False)
    s = s[s.cluster_id.isin(main)].copy()
    for col in ("pka_free", "pka_bound", "delta_pka", "ddg_site", "ddg_in_P", "min_dist_A"):
        if col in s.columns:
            s[col] = pd.to_numeric(s[col], errors="coerce")
    g = (s.groupby(["design_id", "side", "resnum", "termini"])
          .agg(propka_n_main_clusters=("cluster_id", "nunique"),
               propka_pka_free=("pka_free", "mean"), propka_pka_bound=("pka_bound", "mean"),
               propka_delta_pka=("delta_pka", "mean"), propka_ddg_site_mean=("ddg_site", "mean"),
               propka_ddg_in_P_mean=("ddg_in_P", "mean"), propka_ddg_in_P_sum=("ddg_in_P", "sum"),
               propka_in_shell_frac=("in_shell", lambda x: float(pd.Series(x).astype(str).str.lower()
                                                                 .isin(["true", "1"]).mean())),
               propka_group=("group", "first"), propka_resname=("resname", "first"))
          .reset_index())
    return g, build


def merge_propka_into_sites(sd, pk, build):
    """add propka_* columns to the switch-site audit (binder side, termini on and off)"""
    if not len(sd) or not len(pk):
        sd["propka_source"] = "PENDING: tables/ph_sites_v3.tsv has no main-cluster rows for these designs"
        return sd
    for term in ("off", "on"):
        q = pk[(pk.side == "binder") & (pk.termini == term)].copy()
        q = q.rename(columns={c: f"{c}_{term}" for c in q.columns
                              if c.startswith("propka_")})
        sd = sd.merge(q.drop(columns=["side", "termini"]), left_on=["design_id", "resnum"],
                      right_on=["design_id", "resnum"], how="left")
    sd["propka_source"] = f"tables/ph_sites_v3.tsv main clusters ({build})"
    return sd


def merge_propka_into_reverse(rd, pk, build):
    """add propka_* columns to the reverse-contribution audit, matching its `site` column"""
    if not len(rd):
        return rd
    if not len(pk):
        rd["propka_source"] = "PENDING: tables/ph_sites_v3.tsv has no main-cluster rows for these designs"
        return rd
    rd = rd.copy()
    rd["_side"] = np.where(rd.protomer.astype(str) == "Z", "binder", "target")
    for term in ("off", "on"):
        q = pk[pk.termini == term].copy()
        q = q.rename(columns={c: f"{c}_{term}" for c in q.columns if c.startswith("propka_")})
        rd = rd.merge(q.drop(columns=["termini"]), left_on=["design_id", "_side", "resnum"],
                      right_on=["design_id", "side", "resnum"], how="left", suffixes=("", f"_dup{term}"))
        rd = rd.drop(columns=[c for c in ("side", f"side_dup{term}") if c in rd.columns])
    rd = rd.drop(columns=["_side"])
    rd["propka_source"] = f"tables/ph_sites_v3.tsv main clusters ({build})"
    # the sign convention of ddg_in_P: negative = acidification STRENGTHENS binding (wrong direction)
    for term in ("off", "on"):
        col = f"propka_ddg_in_P_mean_{term}"
        if col in rd.columns:
            rd[f"direction_{term}"] = np.where(
                rd[col].isna(), "",
                np.where(rd[col] > 0.05, "switch_direction(weakens_at_pH6)",
                         np.where(rd[col] < -0.05, "reverse_direction(strengthens_at_pH6)", "negligible")))
    return rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-prefix", default=f"{PROJ}/tables/indep")
    ap.add_argument("--species", nargs="+", default=["human"])
    ap.add_argument("--include-boltz", action="store_true", default=True)
    a = ap.parse_args()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    site_rows, rev_rows = [], []
    for did in ids:
        seq = reg.at[did, "sequence"]
        structs = [x for x in si.af2_for([did], tuple(a.species)) if x["canonical"] and x["exists"]]
        if a.include_boltz:
            structs += [x for x in si.boltz_for([did], tuple(a.species)) if x["canonical"]]
        for s in structs:
            try:
                site_rows += analyse_structure(did, seq, s["path"], s["source"], s["species"])
                rev_rows += reverse_audit(did, seq, s["path"], s["source"], s["species"])
            except Exception as e:
                print(f"ERROR {did} {s['source']}: {e}")
    sd = pd.DataFrame(site_rows)
    rd = pd.DataFrame(rev_rows)
    pk, build = propka_site_table()
    if len(pk):
        pk = pk[pk.design_id.isin(ids)]
    sd = merge_propka_into_sites(sd, pk, build)
    rd = merge_propka_into_reverse(rd, pk, build)
    ic.atomic_write_tsv(sd, f"{a.out_prefix}_site_audit.tsv")
    ic.atomic_write_tsv(rd, f"{a.out_prefix}_reverse_contribution_audit.tsv")
    print(f"wrote {a.out_prefix}_site_audit.tsv ({len(sd)} rows), {a.out_prefix}_reverse_contribution_audit.tsv ({len(rd)} rows)")
    if len(sd):
        k = sd[sd.switch_site_candidate]
        print("\nswitch-site candidates (pre-registered rule 1.3):")
        pd.set_option("display.width", 240)
        if len(k):
            print(k.groupby(["design_id", "resnum", "resname"]).agg(
                n_structures=("source", "size"), sources=("source", lambda s: ";".join(sorted(s))),
                min_cat=("nearest_target_cation_dist_A", "min"),
                d_rsasa=("d_rsasa_sc_on_binding", "mean"), sse=("sse", "first")).to_string())
        else:
            print("  NONE")


if __name__ == "__main__":
    main()
