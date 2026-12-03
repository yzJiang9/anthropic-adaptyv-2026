#!/usr/bin/env python
"""Step 3b: audit of the 1TNF D143L difference + plan for restoring Asp143 in the DESIGN-TARGET human trimer.

Background (verified in s03): 1TNF's entity sequence / coordinates carry Leu at mature position 143 (UniProt 219) whereas the official
construct and UniProt P01375 have Asp143.  The design target must carry the official residue.  The plan: graft CG/OD1/OD2 of a
wild-type donor Asp143 onto the 1TNF residue 143 of each chain (A, B, C) after a local N/CA/C/CB superposition (CB-anchored, see
common.graft_asp), delete the Leu CG/CD1/CD2 atoms, rename LEU->ASP.

This script
  (A) writes the EVIDENCE table  d143_evidence.tsv : residue found at the position aligned to human mature 143 in every TNF chain of
      every structure available locally (targets/raw, targets/raw/donors, and - read-only - references/complexes/raw when present);
  (B) characterises every wild-type donor chain (resolution, B-factors, completeness, non-TNF contacts of the carboxylate) -> d143_donor_chains.tsv;
  (C) evaluates every (donor chain x 1TNF chain) graft: local RMSD, chi1/chi2, agreement with the observed Leu side-chain envelope,
      minimum heavy-atom distance to ALL other atoms of the 1TNF trimer, clash flag (< 2.8 A) -> d143_graft_candidates.tsv;
  (D) selects one donor per 1TNF chain by a documented rule -> d143_graft_plan.json (executed and re-verified by s04).

Selection rule (fixed before looking at the result):
  gate  : donor TNF chain >= 99 % identical to the official human sequence, residues 138-148 identical, Asp143 side chain complete,
          donor resolution <= 3.0 A, mean B(CG,OD1,OD2) <= 60 A^2, no non-TNF atom (binder/ligand/receptor; waters ignored) within 4.0 A of
          CG/OD1/OD2 (so the carboxylate conformation is not induced by a binder);
  clash : min distance of the grafted atoms to every atom of other residues in the 1TNF trimer >= 2.8 A (coordinator rule);
  rank  : among gate+clash-free candidates the smallest RMSD between the grafted {CG,OD1,OD2} and the observed Leu {CG,CD1,CD2}
          (i.e. the donor rotamer most consistent with the deposited 1TNF side-chain atoms of that very protomer).
  fallbacks are applied in the order: clash-free but failing the gate -> largest minimum distance (flagged).
"""
import glob
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import (GRAFT_ATOMS, LEU_REMOVED, OFFICIAL, PROJ, RAW, SPECIES, THREE2ONE, TV, atom_sasa, best_pairing_rmsd, biotite_atoms,  # noqa: E402
                    chain_atom_dicts, dihedral, graft_asp, kabsch, load_asu, max_asa_table, per_residue_sum, resolve_altlocs, sha256_file,
                    utc_now, write_tsv)

RES_MAX, B_MAX, CONTACT_R, CLASH_MIN = 3.0, 60.0, 4.0, 2.8
DONOR_DIR = RAW / "donors"
COMPLEXES_RAW = PROJ / "references" / "complexes" / "raw"
H = OFFICIAL["human"]
M = OFFICIAL["mouse"]
POS_H143 = 143
GRAFT_POS = POS_H143
POS_M142 = 142   # mouse residue aligned with human 143 (human T72 has no mouse partner, so mouse = human - 1 beyond 72)


def local_aligner():
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.mode = "local"
    al.open_gap_score = -10
    al.extend_gap_score = -0.5
    return al


AL = local_aligner()


def map_chain(pol, ref):
    """Align a polymer chain to the official sequence; returns (mapping mature->residue, n_aligned, n_identical)."""
    seq = gemmi.one_letter_code([r.name for r in pol])
    best = AL.align(ref, seq)[0]
    mp, nal, nid = {}, 0, 0
    for (h0, h1), (s0, s1) in zip(best.aligned[0], best.aligned[1]):
        for k in range(h1 - h0):
            mp[h0 + k + 1] = pol[s0 + k]
            nal += 1
            nid += ref[h0 + k] == seq[s0 + k]
    return mp, nal, nid


def tnf_chains(st, ref=H, min_id=0.9, min_al=100):
    out = {}
    for ch in st[0]:
        pol = ch.get_polymer()
        if len(pol) < min_al:
            continue
        mp, nal, nid = map_chain(pol, ref)
        if nal >= min_al and nid / nal >= min_id:
            out[ch.name] = (mp, nal, nid)
    return out


def xyz(a):
    return np.array([a.pos.x, a.pos.y, a.pos.z])


def res_atoms(res):
    kept, _, _ = resolve_altlocs(res)
    return {a.name: a for a in kept}



def context_check(parsed, donor_pdbs, st1):
    """Is the local environment of residue 143 in 1TNF comparable with wild-type structures?
    (a) relative SASA of residue 143 in 1TNF (Leu, as deposited) and of Asp143 in every donor chain (SASA of all TNF chains of the donor ASU,
        ProtOr radii, probe 1.4 A);  (b) CA RMSD of residues 138-150 after superposing the whole donor protomer on the best-matching 1TNF chain."""
    maxasa = max_asa_table()
    rows = []
    tgt = {c: {int(r.label_seq): r for r in st1[0][c].get_polymer()} for c in "ABC"}
    ca = lambda r: np.array(xyz(r["CA"][0]))
    atoms = {c: chain_atom_dicts(st1, c) for c in "ABC"}
    arr = biotite_atoms([a for c in "ABC" for a in atoms[c]])
    tri = per_residue_sum(arr, atom_sasa(arr))
    for c in "ABC":
        rows.append(dict(pdb="1TNF", chain=c, residue_at_143="LEU", context="1TNF trimer (as deposited)", sasa_143=tri[(c, GRAFT_POS)],
                         rsasa_143=tri[(c, GRAFT_POS)] / maxasa["LEU"], best_1TNF_chain="", protomer_CA_rmsd_vs_1TNF=None, n_common=None, CA_rmsd_138_150_vs_1TNF=None))
    for pid in donor_pdbs:
        st = parsed[pid]
        tn = tnf_chains(st)
        allatoms = []
        for cname in tn:
            for r in st[0][cname].get_polymer():
                kept, _, _ = resolve_altlocs(r)
                for a in kept:
                    allatoms.append(dict(chain=cname, res_id=int(r.seqid.num), res_name=r.name, atom_name=a.name, element=a.element.name, xyz=(a.pos.x, a.pos.y, a.pos.z)))
        arrd = biotite_atoms(allatoms)
        trid = per_residue_sum(arrd, atom_sasa(arrd))
        for cname, (mp, nal, nid) in tn.items():
            r143 = mp.get(GRAFT_POS)
            if r143 is None or r143.name != "ASP":
                continue
            best = None
            for tc in "ABC":
                common = [k for k in mp if k in tgt[tc]]
                P = np.array([ca(mp[k]) for k in common])
                Q = np.array([ca(tgt[tc][k]) for k in common])
                R, t, rm = kabsch(P, Q)
                loop = [k for k in range(138, 151) if k in mp and k in tgt[tc]]
                rl = float(np.sqrt((((np.array([ca(mp[k]) for k in loop]) @ R.T + t) - np.array([ca(tgt[tc][k]) for k in loop])) ** 2).sum(1).mean()))
                if best is None or rm < best[1]:
                    best = (tc, rm, rl, len(common))
            key = (cname, int(r143.seqid.num))
            rows.append(dict(pdb=pid, chain=cname, residue_at_143="ASP", context="donor ASU (all TNF chains)", sasa_143=trid[key], rsasa_143=trid[key] / maxasa["ASP"],
                             best_1TNF_chain=best[0], protomer_CA_rmsd_vs_1TNF=best[1], n_common=best[3], CA_rmsd_138_150_vs_1TNF=best[2]))
    return rows


def main():
    TV.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------------ (A) evidence table
    sources = {}
    sources["1TNF"] = RAW / "1TNF.cif"
    for f in sorted(glob.glob(str(DONOR_DIR / "*.cif"))):
        sources[Path(f).stem] = Path(f)
    if COMPLEXES_RAW.exists():
        for f in sorted(glob.glob(str(COMPLEXES_RAW / "*.cif"))):
            sources.setdefault(Path(f).stem, Path(f))   # my own copy wins when both exist (they are byte-identical, see s01)
    ev_rows, donor_chains = [], []
    parsed = {}
    for pid, f in sources.items():
        try:
            st = gemmi.read_structure(str(f))
        except Exception as e:  # pragma: no cover
            print("cannot read", f, e)
            continue
        st.remove_hydrogens()
        parsed[pid] = st
        sha = sha256_file(f)
        title = st.info["_struct.title"] if "_struct.title" in st.info else ""
        for cname, (mp, nal, nid) in tnf_chains(st).items():
            r = mp.get(POS_H143)
            ev_rows.append(dict(pdb=pid, species="human", source_file=str(f.relative_to(PROJ)), sha256=sha, resolution=st.resolution, title=title[:90],
                                chain=cname, n_aligned_to_official=nal, n_identical=nid, mature_position=POS_H143,
                                residue_at_position=(r.name if r else None), auth_seq_id=(r.seqid.num if r else None),
                                n_atoms_in_residue=(len(r) if r else None), mean_B=(float(np.mean([a.b_iso for a in r])) if r else None),
                                differs_from_official=(None if not r else THREE2ONE.get(r.name, "X") != H[POS_H143 - 1])))
    # mouse 2TNF: the residue aligned to human 143 is mouse mature 142
    st2 = load_asu("mouse")
    for cname, (mp, nal, nid) in tnf_chains(st2, ref=M).items():
        r = mp.get(POS_M142)
        ev_rows.append(dict(pdb="2TNF", species="mouse", source_file="targets/raw/2TNF.cif", sha256=sha256_file(RAW / "2TNF.cif"), resolution=st2.resolution,
                            title=st2.info["_struct.title"][:90], chain=cname, n_aligned_to_official=nal, n_identical=nid, mature_position=POS_M142,
                            residue_at_position=r.name, auth_seq_id=r.seqid.num, n_atoms_in_residue=len(r),
                            mean_B=float(np.mean([a.b_iso for a in r])), differs_from_official=(THREE2ONE[r.name] != M[POS_M142 - 1])))
    write_tsv(TV / "d143_evidence.tsv", ev_rows,
              ["pdb", "species", "source_file", "sha256", "resolution", "title", "chain", "n_aligned_to_official", "n_identical", "mature_position",
               "residue_at_position", "auth_seq_id", "n_atoms_in_residue", "mean_B", "differs_from_official"])
    by_res = {}
    for r in ev_rows:
        if r["species"] == "human":
            by_res.setdefault(r["residue_at_position"], set()).add(r["pdb"])

    # ------------------------------------------------------------------ (B) donor chains
    for pid in sorted(p for p in sources if sources[p].parent == DONOR_DIR):
        st = parsed[pid]
        tn = tnf_chains(st)
        ns = gemmi.NeighborSearch(st[0], st.cell, 5).populate()
        for cname, (mp, nal, nid) in tn.items():
            r = mp.get(POS_H143)
            if r is None or r.name != "ASP":
                continue
            ra = res_atoms(r)
            complete = all(n in ra for n in ("N", "CA", "C", "CB", "CG", "OD1", "OD2"))
            ident_local = all((mp.get(k) is not None and THREE2ONE.get(mp[k].name) == H[k - 1]) for k in range(138, 149))
            nontnf, tnf_other = set(), 0
            if complete:
                for n in GRAFT_ATOMS:
                    for mk in ns.find_atoms(ra[n].pos, "\0", radius=CONTACT_R):
                        cra = mk.to_cra(st[0])
                        rr = cra.residue
                        if rr.is_water():
                            continue
                        if mk.image_idx == 0 and cra.chain.name == cname and rr.seqid == r.seqid:
                            continue
                        is_tnf_poly = (rr.het_flag == "A" and cra.chain.name in tn)
                        if is_tnf_poly:
                            tnf_other += 1
                        else:
                            nontnf.add(f"{cra.chain.name}:{rr.name}{rr.seqid.num}")
            bsc = float(np.mean([ra[n].b_iso for n in GRAFT_ATOMS])) if complete else None
            gate = dict(identity=(nid / nal >= 0.99), local_identity_138_148=ident_local, complete=complete, resolution=(st.resolution <= RES_MAX),
                        bfactor=(bsc is not None and bsc <= B_MAX), no_nontnf_contacts=(complete and not nontnf))
            donor_chains.append(dict(
                pdb=pid, chain=cname, resolution=st.resolution, n_aligned=nal, n_identical=nid, auth_seq_id_at_143=r.seqid.num,
                side_chain_complete=complete, local_identity_138_148=ident_local, mean_B_CG_OD1_OD2=bsc,
                n_nontnf_atoms_within_4A=len(nontnf), nontnf_partners=";".join(sorted(nontnf)), n_tnf_neighbour_atoms_within_4A=tnf_other,
                chi1=(dihedral(xyz(ra["N"]), xyz(ra["CA"]), xyz(ra["CB"]), xyz(ra["CG"])) if complete else None),
                chi2=(dihedral(xyz(ra["CA"]), xyz(ra["CB"]), xyz(ra["CG"]), xyz(ra["OD1"])) if complete else None),
                gate_pass=all(gate.values()), gate_detail=",".join(k for k, v in gate.items() if not v) or "ok",
                source_file=str(sources[pid].relative_to(PROJ))))
    write_tsv(TV / "d143_donor_chains.tsv", donor_chains,
              ["pdb", "chain", "resolution", "n_aligned", "n_identical", "auth_seq_id_at_143", "side_chain_complete", "local_identity_138_148",
               "mean_B_CG_OD1_OD2", "n_nontnf_atoms_within_4A", "nontnf_partners", "n_tnf_neighbour_atoms_within_4A", "chi1", "chi2", "gate_pass",
               "gate_detail", "source_file"])

    # ------------------------------------------------------------------ (C) graft candidates on the three 1TNF protomers
    st1 = load_asu("human")
    ctx_rows = context_check(parsed, sorted({d["pdb"] for d in donor_chains}), st1)
    write_tsv(TV / "d143_context_check.tsv", ctx_rows, ["pdb", "chain", "residue_at_143", "context", "sasa_143", "rsasa_143", "best_1TNF_chain",
                                                         "protomer_CA_rmsd_vs_1TNF", "n_common", "CA_rmsd_138_150_vs_1TNF"])
    env = []
    for c in "ABC":
        for a in chain_atom_dicts(st1, c):
            env.append((c, a["res_id"], a["res_name"], a["atom_name"], np.array(a["xyz"])))
    env_xyz = np.array([e[4] for e in env])
    tree = cKDTree(env_xyz)
    cand_rows = []
    for tc in "ABC":
        tres = {int(r.label_seq): r for r in st1[0][tc].get_polymer()}[POS_H143]
        assert tres.name == "LEU", f"expected LEU143 in chain {tc}, found {tres.name}"
        ta = res_atoms(tres)
        t_xyz = {n: xyz(a) for n, a in ta.items()}
        chi1_leu = dihedral(t_xyz["N"], t_xyz["CA"], t_xyz["CB"], t_xyz["CG"])
        chi2_leu = dihedral(t_xyz["CA"], t_xyz["CB"], t_xyz["CG"], t_xyz["CD1"])
        for dc in donor_chains:
            if not dc["side_chain_complete"]:
                continue
            st = parsed[dc["pdb"]]
            mp = tnf_chains(st)[dc["chain"]][0]
            dr = res_atoms(mp[POS_H143])
            g = graft_asp(t_xyz, {n: xyz(a) for n, a in dr.items() if n in ("N", "CA", "C", "CB", "CG", "OD1", "OD2")})
            rms_leu, pairing = best_pairing_rmsd(g["new"], t_xyz)
            # min distance to ALL atoms of other residues of the trimer (other chains + own chain, excluding the target residue itself)
            dmin, partner = 9e9, None
            n32 = 0
            near_list = []
            for an, p in g["new"].items():
                for j in tree.query_ball_point(p, 6.0):
                    cc, rid, rn, atn, q = env[j]
                    if cc == tc and rid == POS_H143:
                        continue
                    dist = float(np.linalg.norm(p - q))
                    near_list.append(dist)
                    if dist < dmin:
                        dmin, partner = dist, f"{an}..{cc}:{THREE2ONE.get(rn, rn)}{rid}:{atn}"
            n32 = sum(d < 3.2 for d in near_list)
            chi1_g = dihedral(t_xyz["N"], t_xyz["CA"], t_xyz["CB"], g["new"]["CG"])
            chi2_g = dihedral(t_xyz["CA"], t_xyz["CB"], g["new"]["CG"], g["new"]["OD1"])
            cand_rows.append(dict(
                target_chain=tc, donor_pdb=dc["pdb"], donor_chain=dc["chain"], donor_resolution=dc["resolution"], donor_gate_pass=dc["gate_pass"],
                donor_gate_detail=dc["gate_detail"], donor_mean_B=dc["mean_B_CG_OD1_OD2"], local_rmsd_NCACB=g["local_rmsd4"],
                anchored_rmsd_NCAC=g["anchored_rmsd_NCAC"], chi1_graft=chi1_g, chi2_graft=chi2_g, chi1_leu_observed=chi1_leu, chi2_leu_observed=chi2_leu,
                rmsd_vs_observed_leu_CG_CD1_CD2=rms_leu, pairing=f"OD1~{pairing['OD1']},OD2~{pairing['OD2']}",
                min_dist_to_other_atoms=dmin, closest_partner=partner, n_atoms_lt_3p2=n32, clash_free=(dmin >= CLASH_MIN),
                CB_CG_bond=float(np.linalg.norm(t_xyz["CB"] - g["new"]["CG"])),
                CG_OD1_bond=float(np.linalg.norm(g["new"]["CG"] - g["new"]["OD1"])), CG_OD2_bond=float(np.linalg.norm(g["new"]["CG"] - g["new"]["OD2"]))))
    # ------------------------------------------------------------------ (D) selection
    plan = {}
    for tc in "ABC":
        cs = [r for r in cand_rows if r["target_chain"] == tc]
        ok = [r for r in cs if r["donor_gate_pass"] and r["clash_free"]]
        if ok:
            pick, tier = min(ok, key=lambda r: r["rmsd_vs_observed_leu_CG_CD1_CD2"]), "gate_and_clash_free"
        else:
            ok2 = [r for r in cs if r["clash_free"]]
            if ok2:
                pick, tier = min(ok2, key=lambda r: r["rmsd_vs_observed_leu_CG_CD1_CD2"]), "clash_free_but_failed_gate(FLAG)"
            else:
                pick, tier = max(cs, key=lambda r: r["min_dist_to_other_atoms"]), "NO_clash_free_donor(FLAG)"
        dpdb = pick["donor_pdb"]
        pick = dict(pick)
        pick["selection_tier"] = tier
        pick["donor_file"] = str((DONOR_DIR / f"{dpdb}.cif").relative_to(PROJ))
        pick["donor_file_sha256"] = sha256_file(DONOR_DIR / f"{dpdb}.cif")
        pick["n_candidates"] = len(cs)
        pick["n_gate_and_clash_free"] = len(ok)
        plan[tc] = pick
        for r in cs:
            r["selected"] = (r["donor_pdb"] == pick["donor_pdb"] and r["donor_chain"] == pick["donor_chain"])
    for r in cand_rows:
        r.setdefault("selected", False)
    cand_rows.sort(key=lambda r: (r["target_chain"], not r["selected"], r["rmsd_vs_observed_leu_CG_CD1_CD2"]))
    write_tsv(TV / "d143_graft_candidates.tsv", cand_rows,
              ["target_chain", "donor_pdb", "donor_chain", "donor_resolution", "donor_gate_pass", "donor_gate_detail", "donor_mean_B", "local_rmsd_NCACB",
               "anchored_rmsd_NCAC", "chi1_graft", "chi2_graft", "chi1_leu_observed", "chi2_leu_observed", "rmsd_vs_observed_leu_CG_CD1_CD2", "pairing",
               "min_dist_to_other_atoms", "closest_partner", "n_atoms_lt_3p2", "clash_free", "CB_CG_bond", "CG_OD1_bond", "CG_OD2_bond", "selected"])
    summary = dict(
        generated_utc=utc_now(), rule=dict(resolution_max=RES_MAX, mean_B_max=B_MAX, contact_radius=CONTACT_R, clash_min=CLASH_MIN),
        structures_scanned=sorted(parsed), n_human_tnf_chains_scanned=sum(1 for r in ev_rows if r["species"] == "human"),
        structures_by_residue_at_mature143={k: sorted(v) for k, v in by_res.items()},
        mouse_2TNF_residue_at_mature142={r["chain"]: r["residue_at_position"] for r in ev_rows if r["species"] == "mouse"},
        n_donor_chains=len(donor_chains), n_donor_chains_gate_pass=sum(d["gate_pass"] for d in donor_chains), plan=plan)
    json.dump(summary, open(TV / "d143_graft_plan.json", "w"), indent=2, default=str)
    print("structures with LEU at the position aligned to human 143:", sorted(by_res.get("LEU", [])))
    print("structures with ASP:", sorted(by_res.get("ASP", [])))
    print("other residues:", {k: sorted(v) for k, v in by_res.items() if k not in ("LEU", "ASP")})
    print("donor chains:", len(donor_chains), "gate-pass:", summary["n_donor_chains_gate_pass"])
    for tc, p in plan.items():
        print(f"chain {tc}: {p['donor_pdb']}:{p['donor_chain']} tier={p['selection_tier']} rmsd_vs_Leu={p['rmsd_vs_observed_leu_CG_CD1_CD2']:.2f} "
              f"min_dist={p['min_dist_to_other_atoms']:.2f} ({p['closest_partner']}) chi1={p['chi1_graft']:.0f} chi2={p['chi2_graft']:.0f} "
              f"[chi1_leu={p['chi1_leu_observed']:.0f}] candidates={p['n_candidates']} gate+clash_free={p['n_gate_and_clash_free']}")


if __name__ == "__main__":
    main()
