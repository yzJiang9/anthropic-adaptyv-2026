#!/usr/bin/env python
"""Write designs/<design_id>/ph_analysis/ph_mechanism.json (spec section 7) from a predicted complex.

Content = what was actually computed: PROPKA 3 pKa of every titratable group within 6 A of the partner in the complex vs the rigidly separated
partners, the proton-linkage estimate DDG(pH 6.0 vs 7.4) summed over those groups (uncalibrated), the environment of every binder His
(nearest target cation/anion, polar atoms), neutral-state binder-target contacts, and explicit 'not_run' entries for everything not computed
(constant-pH, MD, tautomer scan, ablation controls, mouse environment unless a mouse complex is supplied).
usage: make_ph_json.py DESIGN_ID SEQUENCE COMPLEX_CIF SIDE_JSON TARGET_CIF OUTDIR [--mouse-cif MOUSE_COMPLEX_CIF --mouse-target MOUSE_TRIMER_CIF]
"""
import argparse, json, os, sys, tempfile
from datetime import datetime, timezone
import gemmi, numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import ph_complex as pc
from trimer_metrics import is_placeholder

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
THREE2ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def contacts_neutral(pdb_complex, cutoff=4.0):
    st = gemmi.read_structure(pdb_complex); m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    pairs = {}
    for r in m["Z"]:
        for a in r:
            if a.element.name == "H": continue
            for mk in ns.find_atoms(a.pos, "\0", radius=cutoff):
                cra = mk.to_cra(m)
                if cra.chain.name == "Z": continue
                d = a.pos.dist(cra.atom.pos)
                if d <= cutoff:
                    key = (r.seqid.num, THREE2ONE.get(r.name, "X"), cra.chain.name, cra.residue.seqid.num, THREE2ONE.get(cra.residue.name, "X"))
                    pairs[key] = min(pairs.get(key, 99.0), d)
    return [dict(binder_resnum=k[0], binder_aa=k[1], target_chain=k[2], target_mature=k[3], target_aa=k[4], min_dist_A=round(v, 2)) for k, v in sorted(pairs.items())]


def build(design_id, seq, cif, side, target_cif, mouse_cif=None, mouse_target=None, workdir=None, boltz_human=False):
    """boltz_human=True: `cif` is a Boltz-2 trimer prediction (binder chain Z, targets A/B/C) instead of a BoltzGen complex."""
    wd = workdir or tempfile.mkdtemp(prefix="phj_", dir=f"{PROJ}/environment/cache/tmp")
    kw = dict(mapping={"A": "A", "B": "B", "C": "C"}, binder_in="Z") if boltz_human else {}
    rows, mp = pc.analyse(cif, target_cif, side, workdir=wd, **kw)
    his_env = pc.his_environment(os.path.join(wd, "complex.pdb"))
    total = round(sum(r["ddg_ph6_vs_7p4"] for r in rows), 3)
    bind_rows = [r for r in rows if r["side"] == "binder"]; targ_rows = [r for r in rows if r["side"] == "target"]
    his_pos = [i + 1 for i, a in enumerate(seq) if a == "H"]
    risk = []
    for h in his_env:
        if h["nearest_target_anion_A"] <= 5.0 and h["nearest_target_anion_A"] <= h["nearest_target_cation_A"]:
            risk.append(f"binder His{h['resnum']} is within {h['nearest_target_anion_A']} A of a target carboxylate: protonation would STRENGTHEN the interaction (wrong direction)")
    for r in rows:
        if r["ddg_ph6_vs_7p4"] <= -0.3:
            risk.append(f"{r['side']} {r['group']}{r['resnum']}{r['chain']}: pKa shifts {r['pka_free']}->{r['pka_complex']} on binding; linkage contribution {r['ddg_ph6_vs_7p4']} kcal/mol (binding stronger at pH 6.0)")
    out = dict(
        design_id=design_id, created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sequence=seq,
        numbering="binder residues 1..N of the designed chain (chain Z in the analysis files); TNF residues in HUMAN MATURE numbering (chain names as in 1TNF labelling)",
        epitope=side["epitope"], designed_groove=dict(donor=side["donor"], neighbor=side["neighbor"], third=side["third"]), hotspots=side["hotspots"],
        method=dict(pKa="PROPKA 3.5.1 (empirical; typical error ~1 pKa unit; Proton-PottsMPNN reports PROPKA3 His pKa rank correlation only ~0.2)",
                    structures="rigid-body separation of one predicted complex into binder-alone and target-alone (identical coordinates, no relaxation, no repacking)",
                    linkage="K_obs(pH) ~ prod_i (1+10^(pKa_b,i-pH))/(1+10^(pKa_f,i-pH)); DDG = -RT ln[K_obs(6.0)/K_obs(7.4)], independent-site approximation; UNCALIBRATED estimate, not a Kd",
                    structure_source=cif),
        binder_his_positions=his_pos,
        interface_his_environment=his_env,
        titratable_groups_in_6A_shell=dict(binder=bind_rows, target=targ_rows),
        linkage_estimate=dict(ddg_ph6_vs_7p4_kcal_mol=total,
                              direction=("binding weaker at pH 6.0 (wanted direction)" if total > 0.05 else "binding stronger at pH 6.0 (wrong direction)" if total < -0.05 else "no net change"),
                              caveat="sum over groups within 6 A of the partner; sign convention: positive = weaker at pH 6.0"),
        neutral_state_contacts_4A=contacts_neutral(os.path.join(wd, "complex.pdb")),
        expected_change_on_acidification="computed only as the linkage estimate above; no structural relaxation, constant-pH sampling or MD was run",
        wrong_direction_flags=risk,
        alternative_protonation_states_robustness="not_run",
        free_binder_stability_at_pH6="not_run (no constant-pH or MD; binder-alone fold confidence at neutral pH only)",
        ablation_controls="not_run",
        mouse_environment=("not_run" if mouse_cif is None else None),
        evidence_for=[], evidence_against=[], main_uncertainties=["uncalibrated empirical pKa", "single predicted structure", "assay format/detection limit unknown", "avidity of the trimeric target"])
    if mouse_cif:
        mside = dict(side); mside["target"] = mouse_target
        mrows, _ = pc.analyse(mouse_cif, mouse_target, mside, workdir=wd + "_mouse", mapping={"A": "A", "B": "B", "C": "C"}, binder_in="Z")
        out["mouse_environment"] = dict(structure_source=mouse_cif, linkage_ddg_ph6_vs_7p4_kcal_mol=round(sum(r["ddg_ph6_vs_7p4"] for r in mrows), 3),
                                        note="mouse pH 6.0 is not an official objective; reported only as a diagnostic", groups=mrows)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("design_id"); ap.add_argument("sequence"); ap.add_argument("complex_cif"); ap.add_argument("side_json"); ap.add_argument("target_cif"); ap.add_argument("outdir")
    ap.add_argument("--mouse-cif"); ap.add_argument("--mouse-target")
    a = ap.parse_args()
    side = json.load(open(a.side_json))
    os.makedirs(a.outdir, exist_ok=True)
    js = build(a.design_id, a.sequence, a.complex_cif, side, a.target_cif, a.mouse_cif, a.mouse_target, workdir=os.path.join(a.outdir, "work"))
    json.dump(js, open(os.path.join(a.outdir, "ph_mechanism.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", os.path.join(a.outdir, "ph_mechanism.json"), "| linkage DDG(pH6.0 vs 7.4) =", js["linkage_estimate"])
