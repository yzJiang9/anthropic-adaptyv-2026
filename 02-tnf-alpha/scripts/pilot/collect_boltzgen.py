#!/usr/bin/env python
"""Collect BoltzGen results for the TNF-alpha campaign into one table and register every design with an immutable id.

usage:
  collect_boltzgen.py --run designs_raw/probe1 --specs configs/specs/probe --target targets/prepared_coord/human_trimer_D143.cif \
                      --out tables/probe1_designs.tsv [--register] [--stage refold|design]

For each BoltzGen design id '<spec_name>_<n>' (spec_name has a JSON sidecar written by make_specs.py):
  * sequence is read from BOTH the metrics table and the structure and must agree
  * output target chains are mapped back to original chains with boltzgen_io.map_target_chains (rule + RMSD verification)
  * hotspot distances, per-protomer contacts, bridging of donor+neighbour, C-terminus-in-interface flag are computed on the
    Boltz-2 REFOLDED complex (stage refold) or on the design-time complex (stage design)
  * memorised-scaffold motifs (antibody / ubiquitin frameworks) and sequence-level flags are added
Missing numbers stay empty (never 0). Nothing here decides pass/fail beyond BoltzGen's own pass_filters column.
"""
import argparse, glob, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
import gemmi

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import boltzgen_io as bi
import registry as rg
from seqflags import flag_sequence
from trimer_metrics import contacts_per_chain, is_placeholder

VHH_MOTIFS = [r"VQLVESGGG", r"VQLQESGGG", r"LRLS[CE]AAS", r"WFRQAPGKERE", r"WVRQAPGK", r"ADSVKGRF", r"RFTISRDNA", r"WGQGT[QL]VTVSS",
              r"YYC[AN]A", r"GSGTDFTL", r"RASQ", r"FGQGTK", r"WYQQKPG"]
UBQ_MOTIFS = [r"QIFVKT", r"TITLEVEPSDTIENVK", r"DYNIQKESTLHL", r"GKQLEDGRTL", r"IFAGKQLEDG"]
KEEP_COLS = ["final_rank", "quality_score", "pass_filters", "num_filters_passed", "design_to_target_iptm", "design_iptm", "iptm", "ptm",
             "design_ptm", "min_design_to_target_pae", "min_interaction_pae", "design_to_target_ipsae", "design_ipsae_min", "complex_plddt",
             "complex_iplddt", "filter_rmsd", "filter_rmsd_design", "designfolding-filter_rmsd", "plip_hbonds_refolded",
             "plip_saltbridge_refolded", "delta_sasa_refolded", "design_largest_hydrophobic_patch_refolded", "design_hydrophobicity",
             "liability_score", "liability_num_violations", "helix", "sheet", "loop", "bindsite_under_4rmsd", "bindsite_under_5rmsd",
             "bindsite_under_6rmsd", "bindsite_under_8rmsd",
             "pass_has_x_filter", "pass_filter_rmsd_filter", "pass_filter_rmsd_design_filter", "pass_designfolding-filter_rmsd_filter",
             "pass_ALA_fraction_filter", "pass_GLY_fraction_filter", "pass_GLU_fraction_filter", "pass_LEU_fraction_filter", "pass_VAL_fraction_filter"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def backbone_hash(model, chain="A"):
    ca = np.array([a.pos.tolist() for r in model[chain] for a in (r.find_atom("CA", "*"),) if a is not None])
    return hashlib.sha256(np.round(ca, 1).astype(np.float32).tobytes()).hexdigest()


def analyse_complex(cif, target, side, binder="A"):
    inc = list(side["include"])
    sets = {c: (None if rng is None else {i for a, b in rng for i in range(a, b + 1)}) for c, rng in side["include"].items()}
    sets = {c: (v if v is not None else set(range(1, 158))) for c, v in sets.items()}
    mp = bi.map_target_chains(cif, target, inc, resnum_sets=sets, strict=False)
    model = bi.read_structure(cif)[0]
    mapping = mp["mapping"]
    inv = {v: k for k, v in mapping.items()}
    donor, neigh = side["donor"], side["neighbor"]
    hd = bi.hotspot_min_dist(model, binder, mapping, side["hotspots"])
    cc = contacts_per_chain(model, binder, tuple(mapping))
    c_donor = cc[inv[donor]]["n_target_residues"]; c_neigh = cc[inv[neigh]]["n_target_residues"]
    third = side.get("third")
    c_third = cc[inv[third]]["n_target_residues"] if third in inv else 0
    n_hot = sum(1 for v in hd.values() if v == v and v <= 4.5)
    # last 2 residues of the binder within 4.0 A (heavy atoms) of the target? The lab appends a C-terminal tag (generic Adaptyv docs,
    # unverified for this challenge); a terminus that is buried in the interface would clash with it. 4.0 A / 2 residues is a deliberately
    # strict heuristic (4 residues at 5 A flagged every helical-bundle design in the first probe, i.e. was uninformative).
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 6).populate()
    cterm = list(model[binder])[-2:]
    c_in_if = False
    for r in cterm:
        for a in r:
            if is_placeholder(a):
                continue
            for mk in ns.find_atoms(a.pos, "\0", radius=4.0):
                cra = mk.to_cra(model)
                if cra.chain.name in mapping and a.pos.dist(cra.atom.pos) <= 4.0:
                    c_in_if = True
    out = dict(chain_map=json.dumps(mapping), chain_map_rmsd=round(mp["rmsd"], 3), chain_map_verified=bool(mp["verified"]), n_hotspots=len(hd), n_hotspots_contacted=n_hot,
               contact_res_donor=c_donor, contact_res_neighbor=c_neigh, contact_res_third=c_third,
               bridges_donor_neighbor=bool(c_donor >= 3 and c_neigh >= 3),
               cterm_in_interface=c_in_if)
    for (oc, rid), v in hd.items():
        out[f"d_{oc}{rid}"] = None if v != v else round(v, 2)
    return out, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--specs", required=True); ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--register", action="store_true")
    ap.add_argument("--stage", default="refold", choices=["refold", "design"])
    ap.add_argument("--generator-version", default="boltzgen 0.3.2")
    a = ap.parse_args()
    run = a.run.rstrip("/"); tag = os.path.basename(run)
    mt = f"{run}/final_ranked_designs/all_designs_metrics.csv"
    if os.path.exists(mt):
        df = pd.read_csv(mt)
    else:                                                       # filtering not done yet: enumerate design files
        ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{run}/intermediate_designs_inverse_folded/*.cif"))
        df = pd.DataFrame({"id": ids})
    rows, regrows = [], []
    for _, r in df.iterrows():
        did = r["id"]
        spec = did.rsplit("_", 1)[0]
        sidecar = f"{a.specs}/{spec}.json"
        if not os.path.exists(sidecar):
            print(f"[skip] {did}: no sidecar {sidecar}", file=sys.stderr); continue
        side = json.load(open(sidecar))
        dcif = f"{run}/intermediate_designs_inverse_folded/{did}.cif"
        rcif = f"{run}/intermediate_designs_inverse_folded/refold_cif/{did}.cif"
        cif = rcif if (a.stage == "refold" and os.path.exists(rcif)) else dcif
        if not os.path.exists(cif):
            print(f"[skip] {did}: missing {cif}", file=sys.stderr); continue
        seq_struct = bi.binder_sequence(dcif)
        seq_tab = r.get("designed_chain_sequence") if "designed_chain_sequence" in r.index and isinstance(r.get("designed_chain_sequence"), str) else None
        if seq_tab is not None and seq_tab != seq_struct:
            raise SystemExit(f"{did}: sequence in metrics table != sequence in design structure")
        row = dict(boltzgen_id=did, run_tag=tag, spec_name=spec, epitope_id=side["epitope"], groove=side["groove"], crop=side["crop"],
                   ss_condition=side["ss"], sequence=seq_struct, length=len(seq_struct), structure_stage=("refold" if cif == rcif else "design"))
        for c in KEEP_COLS:
            if c in r.index:
                row[c] = r[c]
        geo, model = analyse_complex(cif, a.target, side)
        row.update(geo)
        # backbone identity from the design-time (pre-refold) intermediate design
        d0 = f"{run}/intermediate_designs/{did}.cif"
        bb = backbone_hash(bi.read_structure(d0)[0]) if os.path.exists(d0) else ""
        fl = flag_sequence(seq_struct)
        row.update({k: v for k, v in fl["metrics"].items() if k in ("n_his", "n_cys", "pI", "charge_pH7.4", "charge_pH6.0", "gravy", "entropy_bits")})
        row["seq_flags"] = ";".join(n for n, _, _ in fl["flags"])
        row["vhh_motif_hits"] = sum(bool(re.search(p, seq_struct)) for p in VHH_MOTIFS)
        row["ubq_motif_hits"] = sum(bool(re.search(p, seq_struct)) for p in UBQ_MOTIFS)
        row["memorised_fold_flag"] = bool(row["vhh_motif_hits"] >= 2 or row["ubq_motif_hits"] >= 2)
        row["backbone_sha256"] = bb
        row["complex_cif"] = os.path.abspath(cif)
        rows.append(row)
        regrows.append(dict(sequence=seq_struct, generator="boltzgen", generator_version=a.generator_version, run_tag=tag, generator_native_id=did,
                            spec_name=spec, epitope_id=side["epitope"], groove=side["groove"], crop=side["crop"], ss_condition=side["ss"],
                            target_species_generation=side.get("species", "human"), target_file=side["target"], target_sha256=side["target_sha256"], parent_id="",
                            backbone_sha256=bb, seed_or_batch=f"batch_of_{side.get('binder_length')}", design_cif=os.path.abspath(d0) if os.path.exists(d0) else "",
                            refold_cif=os.path.abspath(rcif) if os.path.exists(rcif) else ""))
    out = pd.DataFrame(rows)
    if a.register and len(regrows):
        out.insert(0, "design_id", rg.register(regrows))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"wrote {a.out}: {len(out)} designs; memorised-fold flagged: {int(out['memorised_fold_flag'].sum()) if len(out) else 0}")


if __name__ == "__main__":
    main()
