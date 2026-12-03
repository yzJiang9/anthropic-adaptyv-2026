#!/usr/bin/env python
"""Computational sequence variants of OUR OWN pilot designs aimed at the acid-OFF direction (spec section 7; provenance recorded, parent_id kept).

Diagnosis comes from scripts/pilot/ph_complex.py (PROPKA bound vs free): groups whose pKa RISES on binding make binding stronger at pH 6.0
(wrong direction). Typical offenders in the BoltzGen pilot designs are buried binder Asp/Glu at the interface. Variants:
  A  : neutralise offending binder acids (Asp->Asn, Glu->Gln; same shape / H-bond acceptor, no charge) where the linkage contribution <= -0.10 kcal/mol
  H  : up to two single His substitutions at interface positions next to CONSERVED TNF cations (R32/K65/K90/K112) with no target carboxylate within 5 A
       (scripts/pilot/propose_his_variants.py)
  AH : A plus the best H site
Each variant keeps backbone, hotspots and parent; it must be RE-PREDICTED (nothing here claims binding or switching).
usage: make_variants.py PARENTS.tsv OUT.tsv   (PARENTS columns: design_id, sequence, complex_cif, spec_name)
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import propose_his_variants as ph
import registry as rg

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
THRESH = -0.10


def acid_sites(js_list):
    """union over all analysed complexes of the same design (the PROPKA diagnosis depends on the predicted pose: BoltzGen refold vs Boltz-2 trimer)."""
    best = {}
    for js in js_list:
        for g in js["titratable_groups_in_6A_shell"]["binder"]:
            if g["group"] in ("ASP", "GLU") and g["ddg_ph6_vs_7p4"] <= THRESH:
                key = (g["resnum"], g["group"])
                best[key] = min(best.get(key, 0.0), g["ddg_ph6_vs_7p4"])
    return sorted((k[0], k[1], v) for k, v in best.items())


def main(parents_tsv, out_tsv):
    parents = pd.read_csv(parents_tsv, sep="\t")
    rows, reg = [], []
    for p in parents.itertuples():
        jsons = [json.load(open(f)) for f in sorted(__import__("glob").glob(f"{PROJ}/designs/{p.design_id}/ph_analysis/ph_mechanism_*.json"))]
        side = json.load(open(f"{PROJ}/configs/specs/pilot/{p.spec_name}.json"))
        seq = p.sequence
        a_sites = acid_sites(jsons)
        a_seq = list(seq)
        for resnum, grp, _ in a_sites:
            assert seq[resnum - 1] == ("D" if grp == "ASP" else "E"), (p.design_id, resnum, grp)
            a_seq[resnum - 1] = "N" if grp == "ASP" else "Q"
        a_seq = "".join(a_seq)
        pos, hvars = ph.propose(p.design_id, seq, p.complex_cif, side, target_cif=f"{PROJ}/targets/prepared/human_trimer.cif", max_variants=8)
        singles = [v for v in hvars if v["n_his_added"] == 1][:2]
        cand = []
        if a_sites:
            cand.append(("A", a_seq, "acid->amide at " + ",".join(f"{('D' if g == 'ASP' else 'E')}{r}" for r, g, _ in a_sites)))
        for v in singles:
            cand.append(("H", v["sequence"], v["variant"]))
        if a_sites and singles:
            s = list(a_seq); site = int(singles[0]["sites"]); s[site - 1] = "H"
            cand.append(("AH", "".join(s), "acid->amide + " + singles[0]["variant"]))
        for kind, vseq, desc in cand:
            if vseq == seq:
                continue
            rows.append(dict(parent_id=p.design_id, variant_kind=kind, edit=desc, sequence=vseq, n_his=vseq.count("H"), spec_name=p.spec_name))
            reg.append(dict(sequence=vseq, generator="coordinator_variant_of_boltzgen_design", generator_version="make_variants.py v1", run_tag="variants1",
                            generator_native_id=f"{p.design_id}:{kind}", spec_name=p.spec_name, epitope_id=side["epitope"], groove=side["groove"], crop=side["crop"],
                            ss_condition=side["ss"], target_species_generation=side.get("species", "human"), target_file=side["target"], target_sha256=side["target_sha256"],
                            parent_id=p.design_id, notes=desc))
    out = pd.DataFrame(rows)
    out.insert(0, "design_id", rg.register(reg) if reg else [])
    out.to_csv(out_tsv, sep="\t", index=False)
    print(f"{len(out)} variants of {out.parent_id.nunique()} parents -> {out_tsv}")
    print(out.groupby("variant_kind").size().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
