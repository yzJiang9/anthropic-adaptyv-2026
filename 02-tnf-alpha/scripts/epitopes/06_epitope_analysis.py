#!/usr/bin/env python
"""Step 06: contacts (4.5 A heavy-atom) AND per-residue dSASA (probe 1.4 A) of every TNF-alpha binder instance, mapped to HUMAN MATURE numbering.

Reads : references/complexes/raw/*.cif (original RCSB mmCIF), references/complexes/rcsb_rich_metadata.json,
        targets/{meta/uniprot_*.fasta, raw/1TNF.pdb} (read-only, produced by another agent)
Writes: references/epitope_sets/epitope_residues_by_complex.tsv      (one row per binder instance x TNF residue)
        references/epitope_sets/binder_instance_summary.tsv          (one row per binder instance)
        references/epitope_sets/protomer_contacts_by_instance.tsv    (one row per binder instance x TNF protomer)
        references/complexes/tnf_residue_mapping_all_chains.tsv      (every modeled TNF residue of every analysed chain)
        references/complexes/analysis_run_info.json
Run   : source environment/env.sh; $TNF_PY scripts/epitopes/06_epitope_analysis.py
"""
import os, sys, json, csv, time, datetime, platform, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import epitope_analysis as EA
import tnf_lib as L
from complex_config import CONFIG

OUT_EPI = f"{L.PROJ}/references/epitope_sets"
OUT_CPX = f"{L.PROJ}/references/complexes"
os.makedirs(OUT_EPI, exist_ok=True)

REQ_COLS = ["pdb_id", "binder_class", "binder_name", "tnf_chain", "tnf_protomer_role", "tnf_auth_resnum", "tnf_ins_code",
            "tnf_mature_position", "residue", "min_dist_A", "dSASA_A2", "n_contacts", "interface_partner_chain"]

def main():
    t0 = time.time()
    all_rec, inst_rows, prot_rows, map_rows = [], [], [], []
    entry_notes = {}
    for pid in CONFIG:
        E, out = EA.run_entry(pid)
        entry_notes[pid] = dict(species=E.species, tnf_accession=E.tnf_acc, tnf_chains_auth=sorted(E.tnf_chains),
                                entity_declared_mutations={k: v for k, v in E.ent_mut.items() if v},
                                ref_seq_dif_details=sorted({d[2] for d in E.dif}),
                                crystal_rebuild=getattr(E, "crystal_report", None), mode=CONFIG[pid]["mode"],
                                config_note=CONFIG[pid].get("note", ""))
        # ---- residue mapping table
        for cn, rm in E.resmaps.items():
            offs = collections.Counter((r["auth_resnum"] - r["native_mature"]) for r in rm.rows if r["native_mature"] is not None)
            for r in rm.rows:
                map_rows.append(dict(pdb_id=pid, tnf_species=E.species, tnf_chain=cn, tnf_auth_resnum=r["auth_resnum"],
                                     tnf_ins_code=r["ins_code"], label_seq_id=r["label_seq"], residue=r["resname"],
                                     uniprot_position=("" if r["uniprot_pos"] is None else r["uniprot_pos"]),
                                     native_mature_position=("" if r["native_mature"] is None else r["native_mature"]),
                                     human_mature_position=("" if r["human_mature"] is None else r["human_mature"]),
                                     official_residue=r["wt_aa"] or "", differs_from_official=int(r["mismatch"]),
                                     auth_minus_native_mature=("" if r["native_mature"] is None else r["auth_resnum"] - r["native_mature"]),
                                     chain_offset_mode=offs.most_common(1)[0][0] if offs else ""))
        # ---- binder rows
        for o in out:
            ins, res, fr = o["ins"], o["res"], o["frame"]
            all_rec.extend(o["records"])
            cx = res["cx"]
            majors = [u for u, p in ins["prot"].items() if p["major"]]
            inst_rows.append(dict(
                pdb_id=pid, assembly_id=res["label"], binder_class=ins["spec"]["cls"], binder_subclass=ins["spec"]["sub"],
                binder_name=ins["spec"]["name"], binder_instance=ins["inst"]["label"],
                binder_chains=",".join(ins["spec"]["chains"]) if ins["spec"]["kind"] == "poly" else ins["spec"]["resname"],
                tnf_species=E.species, binder_total_dSASA_on_TNF_A2=round(ins["total_dSASA"], 1),
                n_tnf_protomers_touched=len(ins["prot"]), n_major_protomers=len(majors),
                binding_mode=("trimer-centre (3 protomers)" if len(majors) >= 3 else ("inter-protomer groove (2 protomers)" if len(majors) == 2 else "single protomer")),
                primary_protomer=ins["primary"], major_protomers=",".join(majors),
                tnf_group_members=",".join(ins["group"]), tnf_group_size=len(ins["group"]),
                groove_L_protomer=(fr["L"] if fr else ""), groove_R_protomer=(fr["Rr"] if fr and fr["Rr"] is not None else ""),
                frame_mode=(fr["mode"] if fr else ""), frame_rmsd_CA_A=(round(fr["rmsd"], 2) if fr else ""),
                frame_n_CA_pairs=(fr["npairs"] if fr else ""),
                frame_protomer_labels=(";".join(f"{u}->{c}" for u, c in fr["labels"].items()) if fr else ""),
                frame_rotation=(json.dumps(np.round(fr["R"], 5).tolist()) if fr else ""),
                frame_translation=(json.dumps(np.round(fr["t"], 3).tolist()) if fr else ""),
                dSASA_on_other_TNF_groups_excluded_A2=round(sum(ins["outside_group_dSASA"].values()), 1),
                n_residues_listed=len(o["records"]),
                n_core_residues=sum(1 for r in o["records"] if r["epitope_class"] == "both")))
            for u, p in ins["prot"].items():
                prot_rows.append(dict(
                    pdb_id=pid, assembly_id=res["label"], binder_class=ins["spec"]["cls"], binder_name=ins["spec"]["name"],
                    binder_instance=ins["inst"]["label"], tnf_instance=u, tnf_chain=cx.units[u]["auth"],
                    tnf_protomer_role=ins["roles"][u], groove_side=EA.side_of(u, fr), frame_chain_1TNF=(fr["labels"].get(u, "") if fr else ""),
                    n_contact_residues_4p5=p["n_contact_res"], n_buried_residues_dSASA_ge1=p["n_buried_res"],
                    protomer_dSASA_A2=round(p["dSASA"], 1), n_atom_pairs_4p5=p["n_pairs"],
                    fraction_of_binder_dSASA=round(p["dSASA"] / ins["total_dSASA"], 3) if ins["total_dSASA"] else ""))
        print(f"{pid}: {len(out)} binder instances ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(all_rec)
    extra = [c for c in df.columns if c not in REQ_COLS]
    df = df[REQ_COLS + extra]
    df["_o"] = df["tnf_auth_resnum"]
    df = df.sort_values(["pdb_id", "assembly_id", "binder_instance", "tnf_instance", "_o", "tnf_ins_code"]).drop(columns="_o")
    df.to_csv(f"{OUT_EPI}/epitope_residues_by_complex.tsv", sep="\t", index=False)
    pd.DataFrame(inst_rows).to_csv(f"{OUT_EPI}/binder_instance_summary.tsv", sep="\t", index=False)
    pd.DataFrame(prot_rows).to_csv(f"{OUT_EPI}/protomer_contacts_by_instance.tsv", sep="\t", index=False)
    pd.DataFrame(map_rows).to_csv(f"{OUT_CPX}/tnf_residue_mapping_all_chains.tsv", sep="\t", index=False)
    import biotite, gemmi, scipy, Bio
    info = dict(
        script="scripts/epitopes/06_epitope_analysis.py", run_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        python=platform.python_version(), gemmi=gemmi.__version__, biotite=biotite.__version__, numpy=np.__version__,
        scipy=scipy.__version__, biopython=Bio.__version__, pandas=pd.__version__,
        parameters=dict(contact_cutoff_A=EA.CONTACT_CUTOFF, dSASA_min_A2=EA.DSASA_MIN, probe_A=1.4, sasa_points=1000,
                        sasa_algorithm="Shrake-Rupley (biotite.structure.sasa), ProtOr-style radii, element radii otherwise",
                        protomer_neighbour_min_pairs=EA.GROUP_MIN_PAIRS, dimer_min_pairs=EA.DIMER_MIN_PAIRS,
                        major_protomer_fraction=EA.MAJOR_FRAC, major_protomer_min_A2=EA.MAJOR_MIN_A2,
                        superposition="Cα (mature 12-155), iterative pruning cutoff 2.0 A, 5 cycles; reference targets/raw/1TNF.pdb chains A,B,C"),
        n_rows_epitope_table=int(len(df)), n_binder_instances=len(inst_rows), entries=entry_notes,
        runtime_s=round(time.time() - t0, 1))
    json.dump(info, open(f"{OUT_CPX}/analysis_run_info.json", "w"), indent=1, default=str)
    print("done", len(df), "rows;", round(time.time() - t0, 1), "s")

if __name__ == "__main__":
    main()
