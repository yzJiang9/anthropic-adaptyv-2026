#!/usr/bin/env python
"""D1 step 2/3: build panel 1 of the d36 family, write the pre-registration table (I5) and -- as a separate command --
register the sequences and write the id list used by the prediction launchers.

  build     checks every variant against the parents and the registry, writes tables/redesign_candidates_d36.tsv
            and work/redesign/d36/panel1_designs.tsv   (NO registry write, NO job submission)
  register  appends the new rows to tables/designs_registry.tsv under an exclusive flock (backup inside the lock),
            writes work/redesign/d36/ids_panel1.txt and work/redesign/d36/panel1_designs.tsv with the final ids

Mutations are in DESIGN NUMBERING (1-based along the binder). Every variant: 70-100 aa, no Cys.
usage: d36_panel.py build | d36_panel.py register
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rd_common as rc

PROJ = rc.PROJ
DB5 = "tnf_db5e518eb906"
FFC = "tnf_53fc93d7102e"

# (parent, mutations, role, rationale)  -- rationale references the step-1 audit tables by number
PANEL = [
    (DB5, "", "parent", "re-predicted in the same batch as its variants; P_off median +0.546, H11 site term +0.613 in all 3 independent source groups"),
    (FFC, "", "parent", "re-predicted in the same batch; P_off median +0.760, H11 +0.641 and H38 +0.314 in all 3 source groups"),

    # --- mechanism controls: remove the ionizability of H11 -------------------------------------------------
    (DB5, "H11Q", "noHis_polar", "polar isostere; H11 pocket is amide/hydroxyl rich (target A33 CB 3.26 A, N34 ND2 2.71-3.87 A, S147 CB/OG 3.09-3.58 A, N92 O 3.22-3.29 A); Gln 143.8 A^3 vs His 153.2 A^3 keeps the NE2-type H-bond to N92 O / N34 ND2; Asn (114.1 A^3) would leave a cavity in a 95-102 A^2 buried side chain"),
    (DB5, "H11L", "noHis_apolar", "apolar isostere of similar volume (Leu 166.7 A^3); removes both the H-bond and the ionizable group; Phe (189.9 A^3) would over-pack against target A33 at 3.26 A"),
    (FFC, "H11Q", "noHis_polar", "same geometry as db5 H11Q (identical pocket: A33/N34/S147/V91/N92 in all 3 sources); leaves H38 as the only ionizable His"),
    (FFC, "H11L", "noHis_apolar", "same as db5 H11L; leaves H38 as the only ionizable His"),

    # --- H11-environment variants (<=3 per parent) ---------------------------------------------------------
    (DB5, "S15E", "env_tune", "purpose: RAISE the free-state pKa of H11 (ceiling 0.60 at pKa_f 6.31 -> 1.22 at 7.0). S15 OG is 3.48-3.77 A from H11 NE2 in all 3 sources and has NO target charge within 8.7 A (nearest target cation R32 9.08-10.07 A, nearest carboxylate E146 8.74-10.28 A), so a carboxylate there titrates against H11 and not against the target. Risk: S15 buries 26 A^2 with 17 target contacts, and E15 is fully desolvated when bound (rSASA 0.23 -> 0.00), which can itself become a negative site"),
    (DB5, "K37R", "env_tune", "purpose: increase the desolvation of TARGET Lys65, an additional independent site. K37 is the binder residue nearest target K65 side of the interface (88 A^2 buried, 24.5 contacts); every d36 member that carries K37R shows a much larger target:K65 site term (cd47 +0.38..+1.06, cef5 +0.36..+1.22, f72a +0.10..+0.96, fbcd +0.79..+1.50 across 3 source groups) than db5 (+0.087, Boltz only). Conservative cation-preserving swap. CAVEAT: PROPKA moves a Lys pKa by 4-5 units here, a large uncalibrated extrapolation"),
    (FFC, "E8Q", "env_tune", "purpose: remove the largest reverse (acid-ON) contributor. binder:E8 is negative in 3/3 independent source groups of 53fc (-0.086/-0.083/-0.410, pKa 4.57->5.32..6.02, min dist to target 2.79-4.32 A); db5 already carries Q8 on the same backbone and has no E8 penalty. E8/Q8 buries only 26-30 A^2 with 5-7 contacts, so it is not a key neutral contact (reverse-audit rule a/b/c of design_strategy_v4 section 6 satisfied)"),
    (FFC, "K37R", "env_tune", "as db5 K37R, on the 53fc background (same purpose, same caveat)"),

    # --- second sites ---------------------------------------------------------------------------------------
    (DB5, "A38H", "second_site", "the task-mandated db5 counterpart of 53fc's H38. Position 38 is 4.52-5.79 A from target K65 NZ and 7.40-8.28 A from target D143, but buries only 2.8-13.5 A^2 and has NO target atom within 4.5 A, i.e. it FAILS filters F1/F2 of step 1e; this is exactly why 53fc's H38 only reaches +0.26..+0.40 of the +0.60 ceiling (bound pKa drops by 0.42-0.70 only). Included to isolate H38 on the db5 background"),
    (FFC, "H38A", "second_site", "task-mandated removal of the second His; isolates the H38 site term (+0.26..+0.40) from the other four db5/53fc differences"),
    (DB5, "Q27H", "second_site", "the only new position that passes ALL SIX pre-registered filters in 3/3 source groups of BOTH parents: side chain 2.50 A from the target, 65.5 A^2 buried on binding, target cation R138 NH1 4.62 A, nearest target carboxylate 9.19 A, rSASA 0.45 in the free binder, 11 contacts (< the key-contact cut). Gln->His is near-isosteric at an already polar position"),
    (FFC, "Q27H", "second_site", "same position on the 53fc background; gives three ionizable His (11, 27, 38)"),
    (DB5, "L44H", "second_site", "passes all six filters in 3/3 sources (38.5 A^2 buried, target cation R32 6.66 A, carboxylate 8.51 A, rSASA 0.34, only 3 contacts so little neutral binding is at risk). The same position as a Lys (L44K in tnf_c25a362d8ccb) gives +0.18..+0.52, so the position does respond"),
    (DB5, "I10H", "second_site", "the position with the CLOSEST target cation of the whole interface (R32 NH1/NH2 2.29-3.58 A, nearest carboxylate 10.4-11.7 A), passes all six filters. HIGH RISK: I10 buries 58 A^2 with 12 contacts and is the sequence neighbour of H11, so His-His coupling and loss of apolar contact are both possible"),
    (FFC, "I10H", "second_site", "same position on the 53fc background"),

    # --- combos ---------------------------------------------------------------------------------------------
    (DB5, "A38H;Q27H", "combo", "two second sites at two DIFFERENT target cations (K65 and R138); tests additivity of independent sites (strategy section 1: n sites add at most n-fold)"),
    (DB5, "Q27H;H11Q", "combo", "does the new site at 27 work without the H11 switch? separates 'second site' from 'H11 is doing everything'"),
    (DB5, "K37R;A38H", "combo", "target-K65 desolvation (K37R) plus the rim His at 38, both acting on the same target Lys"),
    (FFC, "E8Q;Q27H", "combo", "reverse-contribution fix plus the filter-passing second site, on the parent with the highest parent P"),
    (FFC, "H11Q;Q27H", "combo", "second site without the H11 switch on the 53fc background (H38 still present)"),

    # --- zero-His nulls ------------------------------------------------------------------------------------
    (FFC, "H11Q;H38A", "null_double", "zero-His null: distinguishes 'the interface was damaged' from 'the pH mechanism was removed'. Any residual |P| must come from non-His sites (target E146, binder E8/E28/E31/D66, target K65/H73)"),
    (DB5, "H11Q;S15E", "null_double", "db5 has no second His, so its zero-His null is H11Q itself (row 3); this row instead tests whether the pKa_free probe S15E creates a pH effect of its own WITHOUT any His"),
]


def apply_muts(seq, muts):
    if not muts:
        return seq, []
    s = list(seq)
    done = []
    for m in muts.split(";"):
        old, pos, new = m[0], int(m[1:-1]), m[-1]
        if s[pos - 1] != old:
            raise ValueError(f"mutation {m}: parent has {s[pos - 1]} at {pos}, not {old}")
        s[pos - 1] = new
        done.append(m)
    return "".join(s), done


def build(a):
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str)
    seq_of = dict(zip(reg.design_id, reg.sequence))
    id_of_seq = dict(zip(reg.sequence, reg.design_id))
    utc = rc.utc_now()
    rows, seen = [], {}
    for parent, muts, role, rationale in PANEL:
        pseq = seq_of[parent]
        seq, _ = apply_muts(pseq, muts)
        did = rc.make_id(seq)
        if len(seq) < 70 or len(seq) > 100:
            raise ValueError(f"{did}: length {len(seq)} outside 70-100")
        if "C" in seq:
            raise ValueError(f"{did}: contains Cys")
        if did in seen:
            raise ValueError(f"duplicate sequence in panel: {muts} == {seen[did]}")
        seen[did] = muts or "parent"
        already = id_of_seq.get(seq)
        rows.append(dict(design_id=did, sequence=seq, family="d36", panel="rd4_d36p1", role=role,
                         parent_id=parent, mutations=muts or "(none)", rationale=rationale,
                         pre_registered_utc=utc, registered=bool(already),
                         already_in_registry=already or "",
                         length=len(seq), tags_launched=""))
    df = pd.DataFrame(rows)
    assert df.design_id.is_unique
    rc.write_tsv(f"{PROJ}/tables/redesign_candidates_d36.tsv", df.to_dict("records"),
                 ["design_id", "sequence", "family", "panel", "role", "parent_id", "mutations", "rationale",
                  "pre_registered_utc", "registered", "already_in_registry", "length", "tags_launched"])
    df[["design_id", "sequence"]].to_csv(f"{PROJ}/work/redesign/d36/panel1_designs.tsv", sep="\t", index=False)
    with open(f"{PROJ}/work/redesign/d36/ids_panel1.txt", "w") as fh:
        fh.write("\n".join(df.design_id) + "\n")
    print(f"panel size {len(df)} (<=24)  roles: {df.role.value_counts().to_dict()}")
    print(df[["design_id", "role", "parent_id", "mutations", "already_in_registry"]].to_string(index=False))
    print("pre_registered_utc", utc)
    return df


def register(a):
    df = pd.read_csv(f"{PROJ}/tables/redesign_candidates_d36.tsv", sep="\t", dtype=str)
    new_rows = []
    for _, r in df.iterrows():
        if r.mutations == "(none)":
            continue                        # parents are already registered; never re-register
        new_rows.append(dict(sequence=r.sequence, generator="redesign_v4",
                             generator_version="scripts/redesign/d36_panel.py v1 (2026-10-10)",
                             run_tag="rd4_d36p1", generator_native_id=f"{r.parent_id}:{r.mutations}",
                             parent_id=r.parent_id, epitope_id="E2_lower", family_id="d36",
                             spec_name="mouse_E2_lower_BA_two_ssA", groove="BA", crop="two", ss_condition="A",
                             target_species_generation="mouse",
                             notes=f"redesign_v4 panel rd4_d36p1 role={r.role}; mutations {r.mutations} "
                                   f"(design numbering) on {r.parent_id}"))
    ids, n_new, backup = rc.register_rows_locked(new_rows, agent="d1")
    print(f"registry: {n_new} new rows appended, backup {backup}")
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str)
    missing = [d for d in df.design_id if d not in set(reg.design_id)]
    print("panel ids missing from registry:", missing)
    with open(f"{PROJ}/work/redesign/d36/ids_panel1.txt", "w") as fh:
        fh.write("\n".join(df.design_id) + "\n")
    df[["design_id", "sequence"]].to_csv(f"{PROJ}/work/redesign/d36/panel1_designs.tsv", sep="\t", index=False)
    print("ids ->", f"{PROJ}/work/redesign/d36/ids_panel1.txt", len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "register"])
    a = ap.parse_args()
    (build if a.cmd == "build" else register)(a)
