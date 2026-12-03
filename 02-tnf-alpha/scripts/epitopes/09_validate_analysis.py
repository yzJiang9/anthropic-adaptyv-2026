#!/usr/bin/env python
"""Step 09: independent self-checks of the complex / epitope analysis (agent 'complexes').

A  download integrity       sha256 vs log, gemmi parse, entity/sequence/resolution vs RCSB metadata, fresh re-download of 4 files (scratch dir)
B  numbering                (1) residue name at (chain, auth_resnum, icode) in the raw mmCIF == table residue for EVERY epitope row;
                            (2) official-sequence consistency of the mature position for every row (unless flagged engineered);
                            (3) motif-anchor test: positions of 6 unique sequence motifs located directly in each TNF chain sequence
                                (independent of the alignment code) == mapped mature positions;
                            (4) 15 random rows per complex dumped for manual inspection
C  contacts                 4.5 A contact sets recomputed through gemmi.make_assembly + gemmi.ContactSearch (a different code path) for 4 complexes
D  dSASA                    recomputed with Bio.PDB ShrakeRupley (independent implementation, Bondi-type radii) for 4 binder instances
E  published numbers        buried areas and residue lists of published structure papers vs this analysis
Outputs: references/complexes/download_verification.tsv, references/epitope_sets/validation_summary.json,
         validation_numbering_samples.tsv, validation_published_comparison.tsv
"""
import os, sys, json, hashlib, random, subprocess, time, collections, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import gemmi
import tnf_lib as L
import epitope_analysis as EA
from complex_config import CONFIG

PROJ = L.PROJ
RAW = L.RAW
EP = f"{PROJ}/references/epitope_sets"
CX = f"{PROJ}/references/complexes"
import tempfile
SCRATCH = os.environ.get("TNF_SCRATCH") or tempfile.gettempdir()
summary = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- A
def check_downloads():
    log = pd.read_csv(f"{RAW}/download_log.tsv", sep="\t")
    rich = EA.rich_meta()
    rows = []
    for f in sorted(os.listdir(RAW)):
        if not f.endswith(".cif"):
            continue
        pid = f[:-4]
        path = f"{RAW}/{f}"
        sh = sha256(path)
        lg = log[log.pdb_id == pid]
        st = gemmi.read_structure(path); st.setup_entities()
        e = rich[pid]
        # chains with polymer residues vs RCSB auth chain ids
        file_chains = {ch.name for ch in st[0] if len(ch.get_polymer()) > 0}
        rc_chains = {c for p in e["polymer_entities"] for c in p["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]}
        # sequence agreement entity-by-entity (canonical 1-letter, 'X' tolerant)
        seq_ok = True
        for p in e["polymer_entities"]:
            can = p["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "")
            auth0 = p["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"][0]
            ch = next((c for c in st[0] if c.name == auth0), None)
            if ch is None:
                seq_ok = False; continue
            ent = st.get_entity_of(ch.get_polymer())
            fs = L.entity_full_seq_one_letter(ent) if ent is not None else ""
            if len(fs) != len(can) or any(a != b and "X" not in (a, b) for a, b in zip(fs, can)):
                seq_ok = False
        res_rcsb = (e["rcsb_entry_info"]["resolution_combined"] or [None])[0]
        res_file = st.resolution if st.resolution else None
        rows.append(dict(pdb_id=pid, bytes=os.path.getsize(path), sha256=sh,
                         in_download_log=int(len(lg) > 0), sha256_matches_log=int(len(lg) > 0 and lg.sha256.iloc[-1] == sh),
                         log_http_status=(int(lg.http_status.iloc[-1]) if len(lg) else ""), log_utc=(lg.utc_time.iloc[-1] if len(lg) else ""),
                         gemmi_parse_ok=1, data_block_name_matches=int(st.name.upper() == pid), n_chains=len(st[0]),
                         polymer_chains_match_RCSB=int(file_chains == rc_chains), seqres_matches_RCSB_canonical=int(seq_ok),
                         resolution_file=res_file, resolution_RCSB=res_rcsb,
                         resolution_matches=("" if (res_file is None or res_rcsb is None) else int(abs(res_file - res_rcsb) < 0.05))))
    df = pd.DataFrame(rows)
    # fresh re-download of 4 files (default curl User-Agent; nothing identifying is sent)
    os.makedirs(SCRATCH, exist_ok=True)
    redo = {}
    for pid in ["3ALQ", "4G3Y", "3WD5", "7KPB"]:
        out = f"{SCRATCH}/redownload_{pid}.cif"
        subprocess.run(["curl", "-sS", "-m", "120", "-o", out, f"https://files.rcsb.org/download/{pid}.cif"], check=True)
        redo[pid] = sha256(out)
        os.remove(out)
        time.sleep(1.0)
    df["fresh_redownload_sha256_equal"] = [("" if p not in redo else int(redo[p] == s)) for p, s in zip(df.pdb_id, df.sha256)]
    df.to_csv(f"{CX}/download_verification.tsv", sep="\t", index=False)
    summary["A_downloads"] = dict(n_files=len(df), all_sha_match_log=bool(df.sha256_matches_log.all()), all_parse=True,
                                  polymer_chains_match_RCSB=int(df.polymer_chains_match_RCSB.sum()),
                                  seqres_match_RCSB=int(df.seqres_matches_RCSB_canonical.sum()),
                                  fresh_redownload_equal={p: bool(redo[p] == df.set_index("pdb_id").loc[p, "sha256"]) for p in redo})
    return df


# ----------------------------------------------------------------------------------------------- B
MOTIFS = ["PVAHVVANP", "LQWLNRRANALLANG", "SQVLFKGQGCP", "SRIAVSYQTKVNLLSAIKSP", "KPWYEPIYLGGVFQLEKGD", "NRPDYLDFAESGQVYFGIIAL"]


def mouse_to_human_rule(p):
    """independent rule (target summary): mouse_mature == human_mature for 1-71; T72 absent; mouse = human-1 for 73-157"""
    return p if p <= 71 else p + 1


def check_numbering(df_epi):
    rng = random.Random(20261005)
    samples = []
    fails = collections.Counter()
    checked = collections.Counter()
    rich = EA.rich_meta()
    st_cache = {}
    for pid, g in df_epi.groupby("pdb_id"):
        path = f"{RAW}/{pid}.cif"
        st = st_cache.setdefault(pid, gemmi.read_structure(path))
        model = st[0]
        sp = CONFIG[pid]["species"]
        ref = L.HUMAN_OFFICIAL if sp == "human" else L.MOUSE_OFFICIAL
        # (1)+(2) every row
        for r in g.itertuples():
            ch = next(c for c in model if c.name == r.tnf_chain)
            icode = r.tnf_ins_code if isinstance(r.tnf_ins_code, str) and r.tnf_ins_code else " "
            res = None
            for rr in ch:
                if rr.seqid.num == int(r.tnf_auth_resnum) and (rr.seqid.icode == icode or (icode == " " and rr.seqid.icode in (" ", ""))):
                    res = rr; break
            checked["row_residue_name"] += 1
            if res is None or res.name != r.residue:
                fails["row_residue_name"] += 1
            if r.differs_from_official == 0 and r.tnf_native_mature_position != "":
                checked["official_consistency"] += 1
                nm = int(r.tnf_native_mature_position)
                if ref[nm - 1] != L.one_letter(r.residue):
                    fails["official_consistency"] += 1
            if sp == "mouse" and r.tnf_native_mature_position != "":
                checked["mouse_to_human_rule"] += 1
                hp = r.tnf_mature_position
                exp = mouse_to_human_rule(int(r.tnf_native_mature_position))
                if hp == "" or int(hp) != exp:
                    fails["mouse_to_human_rule"] += 1
        # (3) motif anchors on each TNF chain
        E = EA.Entry(pid)
        for cn, rm in E.resmaps.items():
            seq = "".join(x["one"] for x in rm.rows)
            for mo in MOTIFS:
                official_start = ref.find(mo)
                if official_start < 0:
                    # motif absent in this species' official sequence (differs between human / mouse): try species-specific variant by skipping
                    continue
                start = seq.find(mo)
                if start < 0 or seq.count(mo) != 1:
                    continue
                checked["motif_anchor"] += 1
                for k in range(len(mo)):
                    row = rm.rows[start + k]
                    if row["native_mature"] != official_start + k + 1:
                        fails["motif_anchor"] += 1
                        break
        # (4) random rows
        rows = g.drop_duplicates(["tnf_instance", "tnf_auth_resnum", "tnf_ins_code"])
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        for i in idx[:15]:
            r = rows.iloc[i]
            samples.append(dict(pdb_id=pid, tnf_chain=r.tnf_chain, tnf_instance=r.tnf_instance, auth_resnum=r.tnf_auth_resnum, ins_code=r.tnf_ins_code,
                                residue_in_file=r.residue, native_mature=r.tnf_native_mature_position, human_mature=r.tnf_mature_position,
                                official_residue=r.official_residue, differs_from_official=r.differs_from_official,
                                offset_auth_minus_native_mature=(int(r.tnf_auth_resnum) - int(r.tnf_native_mature_position)) if r.tnf_native_mature_position != "" else ""))
    pd.DataFrame(samples).to_csv(f"{EP}/validation_numbering_samples.tsv", sep="\t", index=False)
    summary["B_numbering"] = {k: dict(checked=int(checked[k]), failed=int(fails[k])) for k in checked}
    # explicit anchors: Tyr87, Arg32, Asp143/Glu146 identity in a human structure and the mouse offset in 2TNF / 7KP7
    anchors = {}
    for pid, chain, mature, exp in [("3ALQ", "A", 87, "TYR"), ("3ALQ", "A", 32, "ARG"), ("3ALQ", "A", 143, "ASP"), ("3ALQ", "A", 146, "GLU"),
                                    ("7JRA", "A", 87, "TYR"), ("8ZUI", "A", 87, "TYR")]:
        E = EA.Entry(pid)
        rm = E.resmaps[chain]
        hit = [x for x in rm.rows if x["human_mature"] == mature]
        anchors[f"{pid}:{chain}:{mature}"] = dict(found=(hit[0]["resname"] if hit else None), expected=exp, auth_resnum=(hit[0]["auth_resnum"] if hit else None))
    summary["B_numbering"]["explicit_anchors"] = anchors


# ----------------------------------------------------------------------------------------------- C
def check_contacts_gemmi(df_epi):
    out = {}
    for pid, asm_name in [("4G3Y", "1"), ("3ALQ", "1"), ("5YOY", "1"), ("5M2I", "1")]:
        E = EA.Entry(pid)
        st = E.st
        asm = next(a for a in st.assemblies if a.name == asm_name)
        m2 = gemmi.make_assembly(asm, st[0], gemmi.HowToNameCopiedChain.AddNumber)
        ns = gemmi.NeighborSearch(m2, gemmi.UnitCell(), 6).populate()
        cs = gemmi.ContactSearch(4.5)
        cs.ignore = gemmi.ContactSearch.Ignore.SameChain
        res = cs.find_contacts(ns)
        # my table rows for this assembly
        g = df_epi[(df_epi.pdb_id == pid) & (df_epi.assembly_id == f"asm{asm_name}") & (df_epi.contact_4p5 == 1)]
        # my instance -> gemmi chain names: binder chains (spec chains) + op suffix; TNF instance 'X|op' -> 'X'+op
        mine = set(); theirs = set()
        for r in g.itertuples():
            tch, top = r.tnf_instance.split("|")[0], r.tnf_instance.split("|")[1]
            mine.add((r.binder_instance, tch + top, int(r.tnf_auth_resnum)))
        # gemmi: every contact between a TNF chain copy and a binder chain copy
        tnf_names = E.tnf_chains
        spec_chains = {c for s in CONFIG[pid]["binders"] for c in s["chains"]}
        # instance label from chain pair: group binder chains of one spec by op
        inst_of = {}
        for s in CONFIG[pid]["binders"]:
            for op in sorted({c.name[len(s["chains"][0]):] for c in m2 if c.name.startswith(s["chains"][0]) and c.name[len(s["chains"][0]):].isdigit()}):
                inst_of.update({ch + op: ("+".join(s["chains"]) + "|" + op) for ch in s["chains"]})
        for c in res:
            a, b = c.partner1, c.partner2
            if a.residue.is_water() or b.residue.is_water():
                continue
            for t, o in ((a, b), (b, a)):
                tn = t.chain.name; on = o.chain.name
                base_t = tn.rstrip("0123456789") if tn.rstrip("0123456789") else tn
                if base_t in tnf_names and on in inst_of:
                    theirs.add((inst_of[on], tn, t.residue.seqid.num))
        # restrict both to the instances present in my table
        insts = {x[0] for x in mine}
        theirs_f = {x for x in theirs if x[0] in insts}
        out[pid] = dict(n_mine=len(mine), n_gemmi=len(theirs_f), only_mine=len(mine - theirs_f), only_gemmi=len(theirs_f - mine))
    summary["C_contacts_vs_gemmi_ContactSearch"] = out


# ----------------------------------------------------------------------------------------------- D
def check_sasa_biopython(df_epi):
    from Bio.PDB.Structure import Structure
    from Bio.PDB.Model import Model
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue
    from Bio.PDB.Atom import Atom
    from Bio.PDB.SASA import ShrakeRupley
    out = {}
    for pid, pick in [("4G3Y", "H+L|1"), ("3ALQ", "R|1"), ("5M2I", "G|1"), ("2AZ5", "A|1|3071")]:
        E, recs = EA.run_entry(pid, with_frames=False)
        o = next(x for x in recs if x["ins"]["inst"]["label"] == pick)
        cx = o["res"]["cx"]
        T = o["res"]["T"]; B = o["ins"]["B"]
        def build(idx):
            s = Structure("x"); m = Model(0); s.add(m)
            chains = {}
            serial = 0
            keys = {}
            for i in idx:
                uid = cx.uid[i]
                ch = chains.get(uid)
                if ch is None:
                    ch = Chain(str(len(chains))); m.add(ch); chains[uid] = ch
                rk = int(cx.ridx[i])
                if rk not in keys:
                    r = Residue((" ", rk, " "), cx.resname[i], " "); ch.add(r); keys[rk] = r
                serial += 1
                keys[rk].add(Atom(cx.atom[i], cx.xyz[i], 0.0, 1.0, " ", f" {cx.atom[i]:<3s}", serial, element=cx.element[i].upper()))
            return s, keys
        sA, kA = build(T)
        ShrakeRupley(probe_radius=1.4, n_points=960).compute(sA, level="R")
        alone = {k: r.sasa for k, r in kA.items()}
        sB, kB = build(np.concatenate([T, B]))
        ShrakeRupley(probe_radius=1.4, n_points=960).compute(sB, level="R")
        withb = {k: kB[k].sasa for k in alone}
        d_bio = {k: alone[k] - withb[k] for k in alone}
        # mine
        d_mine = {}
        for r, md, npairs, partners, dS in o["ins"]["rows"]:
            d_mine[int(r)] = dS
        grp = set(o["ins"]["group"])
        in_grp = {int(r) for r in set(cx.ridx[T]) if cx.res_keys[int(r)][0] in grp}
        ks = [k for k in alone if k in in_grp and (d_bio[k] > 1.0 or d_mine.get(k, 0) > 1.0)]
        a = np.array([d_bio[k] for k in ks]); b = np.array([d_mine.get(k, 0.0) for k in ks])
        out[f"{pid}:{pick}"] = dict(n_residues=len(ks), pearson_r=float(np.corrcoef(a, b)[0, 1]), mean_abs_diff_A2=float(np.mean(np.abs(a - b))),
                                    total_bio=float(a.sum()), total_mine=float(b.sum()))
    summary["D_dSASA_vs_BioPDB_ShrakeRupley"] = out


# ----------------------------------------------------------------------------------------------- E
PUBLISHED = {
    # (pdb, binder name prefix) -> dict(list=[(letter, number)...], tolerance, source)
    "4G3Y": dict(src="Liang 2013 JBC PMID 23504311, Table of TNF-Fab contacts <=3.6 A", tol=0,
                 res=[("Q", 67), ("P", 70), ("S", 71), ("H", 73), ("T", 105), ("E", 107), ("A", 109), ("E", 110), ("N", 137), ("R", 138), ("D", 140), ("Y", 141)]),
    "3WD5": dict(src="Hu 2013 JBC PMID 23943614, epitope sentence (paper numbers P19,Q20,T71,H72,K89-N91 are one lower than PDB/mature numbering; +-1 tolerance applied)", tol=1,
                 res=[("P", 19), ("Q", 20), ("E", 23), ("K", 65), ("G", 66), ("Q", 67), ("E", 110), ("A", 111), ("K", 112), ("P", 113), ("Y", 141), ("A", 145), ("E", 146),
                      ("T", 71), ("H", 72), ("T", 77), ("T", 79), ("S", 81), ("K", 89), ("V", 90), ("N", 91), ("E", 135), ("I", 136), ("N", 137)]),
    "5WUX": dict(src="Lee 2017 Int J Mol Sci PMID 28124979, epitope sentence", tol=0,
                 res=[("G", 24), ("D", 45), ("Q", 47), ("T", 77), ("I", 83), ("V", 85), ("S", 86), ("Q", 88), ("T", 89), ("K", 90), ("R", 131), ("E", 135), ("N", 137), ("R", 138), ("P", 139), ("D", 140)]),
    "5YOY": dict(src="golimumab Fv paper Protein Sci 2018 PMID 29575262, epitope sentence", tol=0,
                 res=[("G", 24), ("K", 65), ("Q", 67), ("S", 71), ("E", 104), ("T", 105), ("P", 106), ("E", 107), ("G", 108), ("A", 111), ("R", 138), ("D", 140), ("Y", 141)]),
    "9DJW": dict(src="VNAR-D1 paper Nat Commun 2025 PMID 41318641, residues named in the text (paper uses UniProt numbering: converted to mature = UniProt - 76; e.g. Ser81->S5, Arg107->R31, Leu112->L36, Ala114->A38, Glu129->E53, Leu131->L55, Gln201->Q125, Glu203->E127, Ser162->S86)", tol=0,
                 res=[("S", 5), ("T", 7), ("S", 9), ("V", 13), ("R", 31), ("L", 36), ("A", 38), ("E", 53), ("L", 55), ("S", 86), ("Q", 125), ("E", 127)]),
    "3ALQ": dict(src="TNF-TNFR2 contact residues as summarised in PMID 29575262 (from 3ALQ; K90P is engineered in 3ALQ)", tol=0,
                 res=[("Q", 21), ("E", 23), ("R", 31), ("R", 32), ("A", 33), ("D", 143), ("S", 86), ("Y", 87), ("P", 90)]),
}
PUB_AREAS = [
    ("4G3Y", "infliximab Fab", "TNF-side buried area", 1035.0, "Liang 2013 PMID 23504311 (TNF contributes 1,035 A^2 of 1,977 A^2)", "tnf_side"),
    ("3WD5", "adalimumab Fab", "total interface (both sides)", 2340.0, "Hu 2013 PMID 23943614 (2,340 A^2)", "both_sides"),
    ("5WUX", "certolizumab Fab", "total buried (both sides)", 1887.0, "Lee 2017 PMID 28124979 (single Fab, 1,887 A^2)", "both_sides"),
    ("9BN7", "VNAR C4", "area on one protomer", 822.0, "VNAR paper Nat Commun 2025 PMID 41318641 (822 A^2)", "tnf_side"),
    ("9DJW", "VNAR D1", "TNF-side (634+336)", 970.0, "VNAR paper PMID 41318641 (970 A^2 on the trimer)", "tnf_side_max"),
    ("5M2M", "VHH3", "TNF accessible area covered", 736.0, "Beirnaert 2017 Front Immunol PMID 28824615 (736 A^2)", "tnf_side"),
]


def check_published(df_epi):
    rows = []
    for pid, spec in PUBLISHED.items():
        g = df_epi[(df_epi.pdb_id == pid) & (df_epi.contact_4p5 == 1)]
        # position sets by observed 1-letter residue (human mature numbering)
        have = {(L.one_letter(r.residue), int(r.tnf_mature_position)) for r in g.itertuples() if r.tnf_mature_position != ""}
        core = df_epi[(df_epi.pdb_id == pid) & (df_epi.epitope_class == "both")]
        have_core = {(L.one_letter(r.residue), int(r.tnf_mature_position)) for r in core.itertuples() if r.tnf_mature_position != ""}
        for label, hs in (("contact<=4.5A (any copy)", have), ("core (contact & dSASA>=1, any copy)", have_core)):
            n_ex = n_tol = 0
            miss = []
            for (a, n) in spec["res"]:
                exact = (a, n) in hs
                tol = any((a, n + d) in hs for d in range(-spec["tol"], spec["tol"] + 1))
                n_ex += int(exact); n_tol += int(tol)
                if not tol:
                    miss.append(f"{a}{n}")
            rows.append(dict(kind="residue_list", pdb_id=pid, source=spec["src"], my_set=label, n_published=len(spec["res"]),
                             n_recovered_exact=n_ex, n_recovered_with_tolerance=n_tol, tolerance_pm=spec["tol"], missing=" ".join(miss),
                             my_set_size=len(hs)))
    isum = pd.read_csv(f"{EP}/binder_instance_summary.tsv", sep="\t", keep_default_na=False)
    for pid, name, what, val, src, mode in PUB_AREAS:
        g = isum[(isum.pdb_id == pid)]
        t = g.binder_total_dSASA_on_TNF_A2.astype(float)
        mine = {"tnf_side": t.mean(), "both_sides": 2 * t.mean(), "tnf_side_max": t.max()}[mode]
        rows.append(dict(kind="buried_area", pdb_id=pid, source=src, my_set=f"{name}: {what}", n_published=val, n_recovered_exact=round(float(mine), 1),
                         n_recovered_with_tolerance=round(float(mine) / val, 3), tolerance_pm="", missing="ratio mine/published in column n_recovered_with_tolerance",
                         my_set_size=len(g)))
    pd.DataFrame(rows).to_csv(f"{EP}/validation_published_comparison.tsv", sep="\t", index=False)
    summary["E_published"] = [dict(r) for r in rows]


def main():
    t0 = time.time()
    check_downloads(); print("A done", round(time.time() - t0), "s", flush=True)
    df_epi = pd.read_csv(f"{EP}/epitope_residues_by_complex.tsv", sep="\t", keep_default_na=False)
    check_numbering(df_epi); print("B done", round(time.time() - t0), "s", flush=True)
    check_contacts_gemmi(df_epi); print("C done", round(time.time() - t0), "s", flush=True)
    check_sasa_biopython(df_epi); print("D done", round(time.time() - t0), "s", flush=True)
    check_published(df_epi); print("E done", round(time.time() - t0), "s", flush=True)
    summary["run_utc"] = pd.Timestamp.utcnow().isoformat()
    json.dump(summary, open(f"{EP}/validation_summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "E_published"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
