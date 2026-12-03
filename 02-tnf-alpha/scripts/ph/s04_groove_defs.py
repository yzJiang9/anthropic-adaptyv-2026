#!/usr/bin/env python
"""TASK I: define the three inter-protomer receptor grooves (A-B, B-C, C-A) of the human and mouse trimers.

Outputs (targets/ph/):
  groove_footprint_epitope_sets.tsv  per human mature position: support in TNFR1 / TNFR2 receptor complexes (reference complex table) per face,
                                     union membership, own-3ALQ cross-check
  groove_footprint_3ALQ_own.tsv      own computation from references/complexes/raw/3ALQ.cif (4.5 A, 6 receptor copies)
  groove_chain_mapping.json          superposition RMSDs (6 chain permutations) and face_1/face_2 chain assignment per groove and model, sources + sha256
  groove_residues.tsv                per model/groove/chain: lining residues with mature + PDB-auth numbering, partner residue in the other species
Groove label X-Y follows the cyclic chain order A->B->C->A (Y = next(X)); protomer X supplies face_2 ('L'), protomer Y supplies face_1 ('R').
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groove_ph import *   # noqa

EXPECTED_FRAME = {"A-B": dict(face_2="A", face_1="B"), "B-C": dict(face_2="B", face_1="C"), "C-A": dict(face_2="C", face_1="A")}


def main():
    ft_own, gc = own_footprint_table()
    ft_own.to_csv(os.path.join(PH, "groove_footprint_3ALQ_own.tsv"), sep="\t", index=False)
    own = {f: set(ft_own[(ft_own.face == f) & ft_own.in_consensus_ge4of6].tnf_mature) for f in ("face_1", "face_2")}
    fp = epitope_set_footprints()
    source = "epitope_sets"
    if fp is None:
        print("WARNING: references/epitope_sets not available -> falling back to own 3ALQ footprint (TNFR2 only)")
        source = "own_3ALQ_fallback"
        fp = {"TNFR1": {"n_instances": 0, "pdbs": [], "face_1": {}, "face_2": {}},
              "TNFR2": {"n_instances": 6, "pdbs": ["3ALQ"], "face_1": {p: 1.0 for p in own["face_1"]}, "face_2": {p: 1.0 for p in own["face_2"]}},
              "source": "own", "sha256": None}
    union = footprint_sets(fp)
    t1 = footprint_sets(fp, "TNFR1")
    t2 = footprint_sets(fp, "TNFR2")
    # footprint table (human mature numbering)
    rows = []
    for face in ("face_1", "face_2"):
        for p in sorted(set(fp["TNFR1"][face]) | set(fp["TNFR2"][face]) | own[face]):
            rows.append(dict(face=face, side_in_epitope_sets=("R" if face == "face_1" else "L"), human_mature=p, human_aa=HUMAN_SEQ[p - 1],
                             frac_instances_TNFR1=round(fp["TNFR1"][face].get(p, 0.0), 3), frac_instances_TNFR2=round(fp["TNFR2"][face].get(p, 0.0), 3),
                             in_TNFR1_footprint=(p in t1[face]), in_TNFR2_footprint=(p in t2[face]), in_union=(p in union[face]),
                             in_own_3ALQ_consensus=(p in own[face])))
    ftab = pd.DataFrame(rows).sort_values(["face", "human_mature"])
    ftab.to_csv(os.path.join(PH, "groove_footprint_epitope_sets.tsv"), sep="\t", index=False)
    print(f"footprint source: {source}; union face_1 {sorted(union['face_1'])}; face_2 {sorted(union['face_2'])}")
    for face in ("face_1", "face_2"):
        print(f"  cross-check own 3ALQ vs epitope-sets TNFR2 ({face}): only own {sorted(own[face] - t2[face])}, only epitope_sets {sorted(t2[face] - own[face])}")

    pm = map_to_models()
    h2m, m2h = load_alignment()
    info = dict(footprint_source=source, epitope_sets_file=(fp.get("source") if isinstance(fp, dict) else None), epitope_sets_sha256=fp.get("sha256"),
                receptor_classes={k: dict(n_instances=fp[k]["n_instances"], pdbs=fp[k]["pdbs"]) for k in ("TNFR1", "TNFR2")},
                support_threshold_fraction_of_instances=SIDE_FRAC,
                union_human_mature={f: sorted(v) for f, v in union.items()}, TNFR1_human_mature={f: sorted(v) for f, v in t1.items()},
                TNFR2_human_mature={f: sorted(v) for f, v in t2.items()},
                own_3ALQ_consensus_human_mature={f: sorted(v) for f, v in own.items()},
                own_3ALQ_sha256=sha256(ALQ), own_contact_cutoff_A=CUT, own_min_receptor_copies_of_6=MIN_COPIES,
                alq_groove_face_chains=gc, expected_frame_complexes_agent="groove A-B: face_2 ('L') on A, face_1 ('R') on B (and cyclic)", models={})
    rows = []
    for model, (sp, stem) in MODELS.items():
        ga = groove_assignment(model, pm, gc)
        ok = all(ga[g]["face_1"] == EXPECTED_FRAME[g]["face_1"] and ga[g]["face_2"] == EXPECTED_FRAME[g]["face_2"] for g in EXPECTED_FRAME)
        info["models"][model] = dict(superposition=pm[model], grooves=ga, frame_agrees_with_complexes_agent=ok)
        print(model, "superposition best", pm[model]["best_perm"], pm[model]["rmsd"], "A; grooves", {g: (d["face_2"], d["face_1"]) for g, d in sorted(ga.items())}, "agrees with expected frame:", ok)
        assert ok, "unexpected groove orientation"
        for groove, d in sorted(ga.items()):
            for face in ("face_1", "face_2"):
                ch = d[face]
                for n_h in sorted(union[face]):
                    if sp == "human":
                        n_sp, aa = n_h, HUMAN_SEQ[n_h - 1]
                        partner_n, _, partner_aa = h2m[n_h]
                    else:
                        mm, h_aa, m_aa = h2m[n_h]
                        if mm is None:
                            continue            # no mouse counterpart (alignment gap)
                        n_sp, aa = mm, MOUSE_SEQ[mm - 1]
                        partner_n, partner_aa = n_h, h_aa
                    rows.append(dict(model=model, species=sp, groove=groove, chain=ch, face=face, side_in_epitope_sets=("R" if face == "face_1" else "L"),
                                     mature_position=n_sp, auth_resnum=pdb_auth_from_mature(sp, n_sp), residue=ONE2THREE[aa], aa1=aa,
                                     human_mature=n_h, partner_species="mouse" if sp == "human" else "human",
                                     partner_mature=partner_n if partner_n is not None else "NA", partner_aa1=partner_aa,
                                     identical_human_mouse=(aa == partner_aa), modelled_in_structure=True,
                                     in_TNFR1=(n_h in t1[face]), in_TNFR2=(n_h in t2[face]),
                                     support_TNFR1=round(fp["TNFR1"][face].get(n_h, 0.0), 3), support_TNFR2=round(fp["TNFR2"][face].get(n_h, 0.0), 3),
                                     in_own3ALQ=(n_h in own[face])))
    gdf = pd.DataFrame(rows)
    # modelled check: residue must exist in the structure file (human residues 1-5 are unmodelled; none in footprint)
    num = load_numbering()
    have = {(r.species, r.chain, int(r.mature_position)) for r in num.itertuples()}
    gdf["modelled_in_structure"] = [(r.species, r.chain, int(r.mature_position)) in have for r in gdf.itertuples()]
    gdf.to_csv(os.path.join(PH, "groove_residues.tsv"), sep="\t", index=False)
    dump_json(info, os.path.join(PH, "groove_chain_mapping.json"))
    for model in MODELS:
        g = gdf[gdf.model == model]
        print(model, "rows", len(g), "per groove", g.groupby("groove").size().to_dict(), "identical_human_mouse per groove", int(g.identical_human_mouse.sum() / 3),
              "not modelled:", int((~g.modelled_in_structure).sum()))
    sub = gdf[(gdf.model == "human") & (gdf.groove == "A-B")]
    print(sub[["chain", "face", "mature_position", "residue", "partner_aa1", "identical_human_mouse", "in_TNFR1", "in_TNFR2", "in_own3ALQ"]].to_string(index=False))


if __name__ == "__main__":
    main()
