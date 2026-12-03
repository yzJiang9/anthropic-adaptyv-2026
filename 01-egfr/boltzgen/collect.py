#!/usr/bin/env python
"""Collect BoltzGen designs from all runs under boltzgen/out/ into boltzgen/designs_all.csv.

Run with the boltzgen venv (needs gemmi, pandas, numpy):
  source /gpfs/gibbs/pi/gerstein/yj329/EGFR/boltzgen/env.sh
  /gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/boltzgen_venv/bin/python boltzgen/collect.py [--runs out/prodA_S_1 ...] [--mode final|passed|all]

--mode final  (default) : the diversity-optimised "final_<budget>" set that each run's filtering step selected
--mode passed           : every design of the run with pass_filters == True (BoltzGen hard filters)
--mode all              : every design that went through the whole pipeline (large)

Per design this writes one row (columns below) and one PDB of the Boltz-2 refolded complex
(chain A = EGFR D3 target with MATURE numbering 306-484, chain B = binder numbered 1..N) to boltzgen/complexes/.
The BoltzGen design-time (pre-refold) structure is converted the same way into boltzgen/complexes_design/.

Own geometry columns (computed here, not by BoltzGen): minimum heavy-atom distance (A) between the binder and
selected target residues (mature numbering) in the refolded complex, and n_set_contacts = number of the hotspots
of this design's set that the binder touches (heavy atoms <= 4.5 A).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import gemmi

ROOT = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/boltzgen"
TARGET_PDB = f"{ROOT}/targets/EGFR_D3_306-484.pdb"
MATURE_OFFSET = 305  # label_seq_id (1-based) + 305 = mature numbering (306 -> 1)
HOTSPOT_SETS = {"A": [323, 355, 358], "B": [355, 357, 358], "P2": [411, 412, 417]}
ALL_HOTSPOTS = sorted({r for v in HOTSPOT_SETS.values() for r in v} | {357})
CONTACT_CUTOFF = 4.5

# unconditioned BoltzGen on this target collapses onto memorised folds (see README_RUN.md):
#  - camelid VHH / antibody VL scaffolds at 100-150 aa, ubiquitin at 60-100 aa. A sequence carrying >=2 of these
#    conserved framework motifs is flagged (not de novo; do not submit).
VHH_MOTIFS = [r"VQLVESGGG", r"VQLQESGGG", r"LRLS[CE]AAS", r"WFRQAPGKERE", r"WVRQAPGK", r"ADSVKGRF", r"RFTISRDNA",
              r"WGQGT[QL]VTVSS", r"YYC[AN]A", r"GSGTDFTL", r"RASQ", r"FGQGTK", r"WYQQKPG"]
UBQ_MOTIFS = [r"QIFVKT", r"TITLEVEPSDTIENVK", r"DYNIQKESTLHL", r"GKQLEDGRTL", r"IFAGKQLEDG"]

METRIC_COLS = [
    "final_rank", "quality_score", "pass_filters", "num_filters_passed",
    "design_to_target_iptm", "design_iptm", "iptm", "ptm", "design_ptm",
    "min_design_to_target_pae", "min_interaction_pae", "design_to_target_ipsae", "design_ipsae_min",
    "complex_plddt", "complex_iplddt",
    "filter_rmsd", "filter_rmsd_design", "designfolding-filter_rmsd",
    "plip_hbonds_refolded", "plip_saltbridge_refolded", "delta_sasa_refolded",
    "design_largest_hydrophobic_patch_refolded", "design_hydrophobicity",
    "liability_score", "liability_num_violations",
    "helix", "sheet", "loop",
    "bindsite_under_4rmsd", "bindsite_under_5rmsd", "bindsite_under_6rmsd", "bindsite_under_8rmsd",
]


def target_sequence():
    st = gemmi.read_structure(TARGET_PDB)
    st.setup_entities()
    return gemmi.one_letter_code([r.name for r in st[0]["A"]])


TARGET_SEQ = target_sequence()


def split_chains(path):
    """Return (binder_chain, target_chain) of a BoltzGen complex file (chain names differ from our convention)."""
    st = gemmi.read_structure(path)
    st.setup_entities()
    chains = list(st[0])
    tgt = [c for c in chains if gemmi.one_letter_code([r.name for r in c]) == TARGET_SEQ]
    if len(tgt) != 1:  # fallback: target is the 179-residue chain
        tgt = [c for c in chains if len(c) == len(TARGET_SEQ)]
    if len(tgt) != 1 or len(chains) != 2:
        raise ValueError(f"cannot identify target/binder chains in {path}: {[(c.name, len(c)) for c in chains]}")
    t = tgt[0]
    b = [c for c in chains if c.name != t.name][0]
    return b, t


def write_converted_pdb(src, dst):
    """chain A = target (mature numbering 306-484), chain B = binder (1..N)."""
    b, t = split_chains(src)
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    model = gemmi.Model("1")
    ct = gemmi.Chain("A")
    for i, r in enumerate(t, start=1):
        r2 = gemmi.Residue()
        r2.name = r.name
        r2.seqid = gemmi.SeqId(i + MATURE_OFFSET, " ")
        r2.het_flag = "A"
        for a in r:
            r2.add_atom(a)
        ct.add_residue(r2)
    cb = gemmi.Chain("B")
    for i, r in enumerate(b, start=1):
        r2 = gemmi.Residue()
        r2.name = r.name
        r2.seqid = gemmi.SeqId(i, " ")
        r2.het_flag = "A"
        for a in r:
            r2.add_atom(a)
        cb.add_residue(r2)
    model.add_chain(ct)
    model.add_chain(cb)
    st.add_model(model)
    st.remove_hydrogens()
    st.write_pdb(dst)


def hotspot_distances(pdb_path):
    """min heavy-atom distance binder (chain B) -> each target residue, from our converted PDB."""
    st = gemmi.read_structure(pdb_path)
    m = st[0]
    barr = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in m["B"] for a in r if a.element.name != "H"])
    out = {}
    for res in m["A"]:
        if res.seqid.num in ALL_HOTSPOTS:
            tarr = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"])
            out[res.seqid.num] = float(np.linalg.norm(barr[:, None] - tarr[None], axis=-1).min())
    # also: number of target residues with any heavy atom within 4.5 A of the binder (interface size)
    n_if = 0
    for res in m["A"]:
        tarr = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"])
        if (np.linalg.norm(barr[:, None] - tarr[None], axis=-1).min() <= CONTACT_CUTOFF):
            n_if += 1
    return out, n_if


def vhh_hits(seq):
    return sum(bool(re.search(p, seq)) for p in VHH_MOTIFS)


def ubq_hits(seq):
    return sum(bool(re.search(p, seq)) for p in UBQ_MOTIFS)


def parse_id(did):
    m = re.match(r"egfr_([A-Za-z0-9]+?)(?:_(S|L))?_(\d+)$", did)
    if not m:
        return None, None, None
    return m.group(1), m.group(2), int(m.group(3))


def metrics_table(run, mode):
    fr = f"{run}/final_ranked_designs"
    allf = f"{fr}/all_designs_metrics.csv"
    if not os.path.exists(allf):
        return None
    df_all = pd.read_csv(allf)
    if mode == "all":
        return df_all
    if mode == "passed":
        return df_all[df_all["pass_filters"] == True]  # noqa: E712
    fin = sorted(glob.glob(f"{fr}/final_designs_metrics_*.csv"))
    if not fin:
        return None
    fdf = pd.read_csv(fin[0])
    return df_all[df_all["id"].isin(fdf["id"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run dirs (default: all boltzgen/out/*, skipping smoke*/probe*)")
    ap.add_argument("--mode", default="final", choices=["final", "passed", "all"])
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--out", default=f"{ROOT}/designs_all.csv")
    ap.add_argument("--drop-vhh", action="store_true", help="drop designs flagged vhh_like or ubq_like (>=2 framework motifs)")
    args = ap.parse_args()

    runs = args.runs or sorted(glob.glob(f"{ROOT}/out/*"))
    if not args.include_smoke and not args.runs:
        runs = [r for r in runs if not re.search(r"/(smoke|probe)", r)]
    os.makedirs(f"{ROOT}/complexes", exist_ok=True)
    os.makedirs(f"{ROOT}/complexes_design", exist_ok=True)

    rows = []
    for run in runs:
        tag = os.path.basename(run.rstrip("/"))
        df = metrics_table(run, args.mode)
        if df is None:
            print(f"[skip] {tag}: no filtering output yet", file=sys.stderr)
            continue
        ifdir = f"{run}/intermediate_designs_inverse_folded"
        for _, r in df.iterrows():
            did = r["id"]
            hset, lclass, idx = parse_id(did)
            seq = r["designed_chain_sequence"] if "designed_chain_sequence" in r and isinstance(r["designed_chain_sequence"], str) else None
            refold = f"{ifdir}/refold_cif/{did}.cif"
            design_cif = f"{ifdir}/{did}.cif"
            if not os.path.exists(refold):
                print(f"[warn] missing {refold}", file=sys.stderr)
                continue
            name = f"bgen_{tag}_{idx}"
            cpdb = f"{ROOT}/complexes/{name}.pdb"
            dpdb = f"{ROOT}/complexes_design/{name}.pdb"
            write_converted_pdb(refold, cpdb)
            if os.path.exists(design_cif):
                write_converted_pdb(design_cif, dpdb)
            else:
                dpdb = ""
            dist, n_if = hotspot_distances(cpdb)
            hs = HOTSPOT_SETS.get(hset, [])
            row = {"name": name, "set": hset, "length_class": lclass, "run": tag, "boltzgen_id": did,
                   "sequence": seq, "length": len(seq) if seq else np.nan}
            for c in METRIC_COLS:
                if c in r.index:
                    row[c] = r[c]
            for res in ALL_HOTSPOTS:
                row[f"d{res}_refold"] = round(dist.get(res, np.nan), 2)
            row["n_set_contacts_refold"] = int(sum(dist.get(x, 99) <= CONTACT_CUTOFF for x in hs))
            row["n_target_res_in_interface_refold"] = n_if
            row["n_His"] = seq.count("H") if seq else np.nan
            row["n_Cys"] = seq.count("C") if seq else np.nan
            row["vhh_motif_hits"] = vhh_hits(seq) if seq else np.nan
            row["vhh_like"] = bool(row["vhh_motif_hits"] >= 2) if seq else False
            row["ubq_motif_hits"] = ubq_hits(seq) if seq else np.nan
            row["ubq_like"] = bool(row["ubq_motif_hits"] >= 2) if seq else False
            row["complex_pdb"] = cpdb
            row["design_pdb"] = dpdb
            row["complex_cif_boltz2_refold"] = refold
            rows.append(row)

    if not rows:
        print("no designs found", file=sys.stderr)
        return
    out = pd.DataFrame(rows)
    if args.drop_vhh:
        out = out[~out["vhh_like"] & ~out["ubq_like"]]
    out = out.sort_values(["set", "length_class", "final_rank"], na_position="last")
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} designs from {out['run'].nunique()} runs "
          f"(vhh_like: {int(out['vhh_like'].sum())}, ubq_like: {int(out['ubq_like'].sum())}, pass_filters: {int((out['pass_filters'] == True).sum())})")  # noqa: E712


if __name__ == "__main__":
    main()
