#!/usr/bin/env python
"""D2 step 4/5: validate, register and launch the pre-registered variant panel of the independent families.

The scientific decisions (which family, which position, which residue, why) live in
reports/redesign_20261010/D2_selection_preregistration.md part 2. This script only
  * applies the mutation list to the parent sequence and CHECKS it (parent residue matches, 70-100 aa, no Cys,
    sequence unique, design_id = tnf_+sha256(seq)[:12]),
  * registers the new sequences in tables/designs_registry.tsv under an exclusive lock (indep_common.locked_register),
  * writes tables/redesign_candidates_indep.tsv (I5) and tables/panel_rd4ind_variants.tsv (so that
    scripts/campaign/refresh_predictions.py finds the designs through its tables/panel*_variants.tsv glob),
  * writes work/redesign/indep/{panel1.tsv, ids_panel1.txt, panel1.fasta} for the launchers.

Nothing is predicted or submitted here (--launch only prints the commands; the caller submits them).

usage:
  indep_panel.py --spec work/redesign/indep/panel1_spec.tsv [--dry-run]
spec columns: family, panel, role, parent_id, mutations, rationale, intended_mechanism, failure_criterion,
              structural_evidence
mutations: ';'-separated, design numbering, e.g. 'T7H' or 'T7H;A32H'; empty for the parent row.
"""
import argparse
import os
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/redesign")
import indep_common as ic                                  # noqa: E402

WORK = f"{PROJ}/work/redesign/indep"


def apply_mutations(seq, muts):
    s = list(seq)
    for m in [x.strip() for x in str(muts).split(";") if x.strip()]:
        old, pos, new = m[0], int(m[1:-1]), m[-1]
        if not (1 <= pos <= len(s)):
            raise ValueError(f"{m}: position out of range (length {len(s)})")
        if s[pos - 1] != old:
            raise ValueError(f"{m}: parent residue at {pos} is {s[pos - 1]}, not {old}")
        if new not in ic.AA20:
            raise ValueError(f"{m}: {new} is not a canonical residue")
        s[pos - 1] = new
    return "".join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--run-tag", default="rd4_ind")
    ap.add_argument("--generator", default="redesign_v4")
    ap.add_argument("--generator-version", default="indep_panel.py v1 (2026-10-10); D2 pre-registered panel 1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    spec = pd.read_csv(a.spec, sep="\t", dtype=str).fillna("")
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t", dtype=str).fillna("").set_index("design_id")
    known_seqs = set(reg.sequence)
    utc = ic.utc()

    rows = []
    for r in spec.itertuples():
        pseq = reg.at[r.parent_id, "sequence"]
        seq = apply_mutations(pseq, r.mutations)
        did = ic.make_id(seq)
        if "C" in seq:
            raise SystemExit(f"{r.parent_id}:{r.mutations} introduces Cys - refused")
        if not (70 <= len(seq) <= 100):
            raise SystemExit(f"{r.parent_id}:{r.mutations} length {len(seq)} outside 70-100 aa - refused")
        if r.role != "parent" and (seq == pseq):
            raise SystemExit(f"{r.parent_id}:{r.mutations} produced the parent sequence - refused")
        rows.append(dict(design_id=did, sequence=seq, family=r.family, panel=r.panel, role=r.role,
                         parent_id=r.parent_id, mutations=r.mutations, length=len(seq),
                         his_count=seq.count("H"),
                         rationale=r.rationale, intended_mechanism=getattr(r, "intended_mechanism", ""),
                         failure_criterion=getattr(r, "failure_criterion", ""),
                         structural_evidence=getattr(r, "structural_evidence", ""),
                         already_registered=(seq in known_seqs),
                         pre_registered_utc=utc))
    d = pd.DataFrame(rows)
    dup = d[d.duplicated("sequence", keep=False)]
    if len(dup):
        raise SystemExit(f"duplicate sequences inside the panel:\n{dup[['design_id', 'mutations']]}")
    print(d[["design_id", "family", "role", "mutations", "length", "his_count", "already_registered"]].to_string(index=False))

    if a.dry_run:
        print("\n--dry-run: nothing registered or written")
        return

    new_rows = []
    for r in d.itertuples():
        if r.role == "parent":
            continue                                        # the parent is already registered by its own generator
        new_rows.append(dict(sequence=r.sequence, generator=a.generator, generator_version=a.generator_version,
                             run_tag=a.run_tag, generator_native_id=f"{r.parent_id}:{r.mutations}",
                             spec_name=reg.at[r.parent_id, "spec_name"],
                             epitope_id=reg.at[r.parent_id, "epitope_id"], groove=reg.at[r.parent_id, "groove"],
                             crop=reg.at[r.parent_id, "crop"], ss_condition=reg.at[r.parent_id, "ss_condition"],
                             target_species_generation=reg.at[r.parent_id, "target_species_generation"],
                             parent_id=r.parent_id, family_id=r.family,
                             notes=(f"D2 pre-registered panel {r.panel} (rd4_ind); mutations {r.mutations}; "
                                    f"role {r.role}; {r.rationale}")))
    ids, n_new, backup = ic.locked_register(new_rows, agent="d2")
    print(f"\nregistry: {n_new} new rows appended (backup {os.path.relpath(backup, PROJ) if backup else 'none'})")

    d["registered"] = True
    d["tags_launched"] = ""
    cols = ["design_id", "sequence", "family", "panel", "role", "parent_id", "mutations", "length", "his_count",
            "rationale", "intended_mechanism", "failure_criterion", "structural_evidence",
            "pre_registered_utc", "registered", "tags_launched", "already_registered"]
    ic.atomic_write_tsv(d[cols], f"{PROJ}/tables/redesign_candidates_indep.tsv")
    print(f"wrote tables/redesign_candidates_indep.tsv ({len(d)} rows)")

    # design table for scripts/campaign/refresh_predictions.py (glob tables/panel*_variants.tsv)
    pv = d[["design_id", "sequence", "parent_id", "mutations", "family", "panel", "role"]].copy()
    pv["epitope_id"] = [reg.at[p, "epitope_id"] for p in pv.parent_id]
    pv["spec_name"] = [reg.at[p, "spec_name"] for p in pv.parent_id]
    ic.atomic_write_tsv(pv, f"{PROJ}/tables/panel_rd4ind_variants.tsv")
    print("wrote tables/panel_rd4ind_variants.tsv")

    os.makedirs(WORK, exist_ok=True)
    # fixed ranks: parents keep the ranks already used for the seed runs (1..6), variants start at 11
    parent_rank = {"tnf_ede7a6b2112f": 1, "tnf_ce86350da214": 2, "tnf_30cc923b454a": 3,
                   "tnf_daad729a8463": 4, "tnf_95aef83b7414": 5, "tnf_203f5e28dd48": 6}
    launch, k = [], 11
    for r in d.itertuples():
        if r.role == "parent":
            launch.append(dict(design_id=r.design_id, sequence=r.sequence, rank=parent_rank.get(r.design_id, k)))
        else:
            launch.append(dict(design_id=r.design_id, sequence=r.sequence, rank=k))
            k += 1
    ld = pd.DataFrame(launch).drop_duplicates("design_id")
    ic.atomic_write_tsv(ld, f"{WORK}/panel1.tsv")
    open(f"{WORK}/ids_panel1.txt", "w").write("\n".join(ld.design_id) + "\n")
    with open(f"{WORK}/panel1.fasta", "w") as fh:
        for r in ld.itertuples():
            fh.write(f">{r.design_id}\n{r.sequence}\n")
    print(f"wrote {WORK}/panel1.tsv, ids_panel1.txt, panel1.fasta ({len(ld)} designs)")
    print("\nnext (submitted by the caller):")
    print("  Boltz-2 seeds 1-3: scripts/campaign/launch_boltz.py --designs work/redesign/indep/panel1.tsv "
          "--tag {rd4ind|zseed2rd4ind|zseed3rd4ind} --seed {1|2|3} --submit")
    print("  AF2:   sbatch -J af2_rd4ind_p1 -t 03:00:00 --export=ALL,DESIGNS=work/redesign/indep/panel1.tsv,"
          "TAG=rd4ind_p1,SEED=0 jobs/af2mm_check.sbatch")
    print("  ESMFold: sbatch -J esm_rd4ind_p1 --export=ALL,FASTA=work/redesign/indep/panel1.fasta,"
          "OUT=work/redesign/indep/esm scripts/shortlist/esmfold_monomer.sbatch")


if __name__ == "__main__":
    main()
