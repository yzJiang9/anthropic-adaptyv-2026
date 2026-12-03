#!/usr/bin/env python
"""v01_inventory.py - (a) chain / residue inventory of 1TNF and 2TNF re-derived from the RAW RCSB files.

Sources used (all raw, all parsed with own code): <ID>.cif (_atom_site, _entity_poly_seq, _pdbx_poly_seq_scheme, _pdbx_unobs_or_zero_occ_residues,
_pdbx_nonpoly_scheme, _struct_ref_seq), <ID>.pdb (ATOM/HETATM, SEQRES, REMARK 465/470, DBREF, SEQADV, CRYST1, MODEL), <ID>.pdb1 and <ID>-assembly1.cif.
Writes: results/inventory_<ID>_residues.tsv, results/inventory_summary.json, results/inventory_checks.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import *

CHECKS = []


def chk(name, ok, detail=""):
    CHECKS.append(dict(check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
    print(("PASS " if ok else "FAIL ") + name + ((" -> " + str(detail)) if detail and not ok else ""))
    return ok


def parse_pdb_header(path):
    seqres, rem465, rem470, dbref, seqadv, cryst, models = defaultdict(list), [], [], [], [], None, set()
    for line in open(path):
        if line.startswith("SEQRES"):
            seqres[line[11]] += line[19:70].split()
        elif line.startswith("REMARK 465") and len(line) > 20:
            t = line[10:].split()
            if len(t) == 3 and t[0] in AA3 and t[1] in "ABC" and t[2].lstrip("-").isdigit():
                rem465.append((t[1], int(t[2]), t[0]))
        elif line.startswith("REMARK 470") and len(line) > 20:
            t = line[10:].split()
            if len(t) >= 4 and t[0] in AA3 and t[1] in "ABC":
                rem470.append((t[1], int(t[2]), t[0], t[3:]))
        elif line.startswith("DBREF "):
            dbref.append(line.rstrip())
        elif line.startswith("SEQADV"):
            seqadv.append(line.rstrip())
        elif line.startswith("CRYST1"):
            cryst = line.rstrip()
        elif line.startswith("MODEL"):
            models.add(line.split()[1])
    return dict(seqres=dict(seqres), rem465=rem465, rem470=rem470, dbref=dbref, seqadv=seqadv, cryst=cryst, models=models)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for sp, pid in PDBID.items():
        print(f"\n===== {pid} ({sp}) =====")
        cif = RAW / f"{pid}.cif"
        pdb = RAW / f"{pid}.pdb"
        atoms, blk = read_atom_site(cif)
        patoms, _ = read_pdb_atoms(pdb)
        hdr = parse_pdb_header(pdb)
        ent_seq = entity_poly_seq(blk)
        assert len(ent_seq) == 1, ent_seq.keys()
        eseq3 = list(ent_seq.values())[0]
        eseq = seq_one_letter(eseq3)
        N = len(OFF[sp])
        chk(f"{pid}: _entity_poly_seq length == {N}", len(eseq) == N, len(eseq))
        diffs = [(i + 1, eseq[i], OFF[sp][i]) for i in range(min(len(eseq), N)) if eseq[i] != OFF[sp][i]]
        print(f"   entity sequence vs official: differences (mature position, entry, official) = {diffs}")
        summary[pid] = dict(entity_len=len(eseq), entity_vs_official_differences=diffs, entity_seq=eseq)
        # --- groups present
        poly = [a for a in atoms if a["group"] == "ATOM"]
        het = [a for a in atoms if a["group"] == "HETATM"]
        chains_atom = sorted({a["asym"] for a in poly})
        chk(f"{pid}: polymer atoms only in label_asym A,B,C", chains_atom == list("ABC"), chains_atom)
        chk(f"{pid}: auth_asym_id == label_asym_id for polymer atoms", all(a["asym"] == a["auth_asym"] for a in poly))
        chk(f"{pid}: single model", {a["model"] for a in atoms} == {1} and not hdr["models"])
        chk(f"{pid}: no alternate locations in atom_site", all(a["alt"] is None for a in atoms), Counter(a["alt"] for a in atoms))
        chk(f"{pid}: no insertion codes in atom_site", all(a["icode"] == "" for a in atoms), Counter(a["icode"] for a in atoms))
        chk(f"{pid}: occupancy == 1.0 for every atom", all(abs(a["occ"] - 1.0) < 1e-9 for a in atoms), Counter(a["occ"] for a in atoms))
        chk(f"{pid}: only the 20 standard amino-acid names in polymer atoms", {a["comp"] for a in poly} <= set(AA3), sorted({a["comp"] for a in poly} - set(AA3)))
        het_by = Counter((a["asym"], a["comp"]) for a in het)
        print(f"   HETATM groups: {dict(het_by)}")
        summary[pid]["hetatm_groups"] = {f"{k[0]}:{k[1]}": v for k, v in het_by.items()}
        # --- per chain residue inventory from atom_site
        res = {}   # (asym, label_seq) -> dict
        for a in poly:
            r = res.setdefault((a["asym"], a["label_seq"]), dict(comp=a["comp"], auth=a["auth_seq"], names=[], bs=[], occ=[]))
            assert r["comp"] == a["comp"] and r["auth"] == a["auth_seq"], (pid, a)
            r["names"].append(a["atom"])
            r["bs"].append(a["b"])
            r["occ"].append(a["occ"])
        # --- _pdbx_poly_seq_scheme: independent numbering source (includes unobserved residues)
        sch = blk.get_mmcif_category("_pdbx_poly_seq_scheme.", raw=True)
        scheme = {}
        for i in range(len(sch["asym_id"])):
            scheme[(sch["asym_id"][i], int(sch["seq_id"][i]))] = dict(mon=sch["mon_id"][i], pdb_seq=nz(sch["pdb_seq_num"][i]), auth_seq=nz(sch["auth_seq_num"][i]),
                                                                       pdb_mon=sch["pdb_mon_id"][i], icode=nz(sch["pdb_ins_code"][i]), hetero=sch["hetero"][i])
        unobs = blk.get_mmcif_category("_pdbx_unobs_or_zero_occ_residues.", raw=True)
        unobs_set = {(unobs["label_asym_id"][i], int(unobs["label_seq_id"][i])): (unobs["auth_comp_id"][i], unobs["auth_seq_id"][i], unobs["occupancy_flag"][i])
                     for i in range(len(unobs["id"]))}
        # --- per-residue table
        rows = []
        n_partial = []
        for c in CHAINS:
            for k in range(1, N + 1):
                sch_r = scheme[(c, k)]
                rr = res.get((c, k))
                modelled = rr is not None
                row = dict(pdb=pid, chain=c, label_seq_id=k, entity_resname=eseq3[k - 1], official_aa=OFF[sp][k - 1], entry_aa=eseq[k - 1],
                           modelled=modelled, scheme_pdb_seq_num=sch_r["pdb_seq"], scheme_auth_seq_num=sch_r["auth_seq"], scheme_icode=sch_r["icode"] or "")
                if modelled:
                    expected = EXPECTED_ATOMS[rr["comp"]]
                    missing = [x for x in expected if x not in rr["names"]]
                    extra = [x for x in rr["names"] if x not in expected and x != "OXT"]
                    row.update(atom_resname=rr["comp"], atom_auth_seq=rr["auth"], n_atoms=len(rr["names"]), missing_atoms=",".join(missing), extra_atoms=",".join(extra),
                               b_mean=round(float(np.mean(rr["bs"])), 2), occ_min=min(rr["occ"]))
                    if missing:
                        n_partial.append((c, k, rr["comp"], missing))
                else:
                    row.update(atom_resname="", atom_auth_seq="", n_atoms=0, missing_atoms="", extra_atoms="", b_mean="", occ_min="")
                    row["in_unobs_table"] = (c, k) in unobs_set
                rows.append(row)
        write_tsv(OUT / f"inventory_{pid}_residues.tsv", rows)
        # --- checks per chain
        for c in CHAINS:
            mod = sorted(k for (cc, k) in res if cc == c)
            miss = [k for k in range(1, N + 1) if (c, k) not in res]
            print(f"   chain {c}: modelled {len(mod)} residues (label_seq {mod[0]}-{mod[-1]}), missing label_seq {miss}")
            summary[pid][f"chain_{c}"] = dict(n_modelled=len(mod), first=mod[0], last=mod[-1], missing=miss,
                                              n_atoms=sum(len(res[(c, k)]["names"]) for k in mod),
                                              b_mean=round(float(np.mean([b for k in mod for b in res[(c, k)]["bs"]])), 2),
                                              b_min=min(b for k in mod for b in res[(c, k)]["bs"]), b_max=max(b for k in mod for b in res[(c, k)]["bs"]))
            chk(f"{pid} chain {c}: missing residues form a contiguous N-terminal block (no internal gaps)", miss == list(range(1, len(miss) + 1)) and mod == list(range(len(miss) + 1, N + 1)))
            # entity residue name vs atom residue name
            bad = [(k, eseq3[k - 1], res[(c, k)]["comp"]) for k in mod if res[(c, k)]["comp"] != eseq3[k - 1]]
            chk(f"{pid} chain {c}: modelled residue names == _entity_poly_seq residue names at every label_seq_id", not bad, bad[:3])
            # unobserved table <-> missing set
            u = sorted(k for (cc, k) in unobs_set if cc == c)
            chk(f"{pid} chain {c}: _pdbx_unobs_or_zero_occ_residues == residues without coordinates", u == miss, (u, miss))
            # REMARK 465 (PDB-format file) <-> missing set (author numbers)
            r465 = sorted(n for (cc, n, nm) in hdr["rem465"] if cc == c)
            auth_missing = sorted(int(scheme[(c, k)]["pdb_seq"]) for k in miss)
            chk(f"{pid} chain {c}: REMARK 465 (PDB file, author numbers) == author numbers of the missing residues from _pdbx_poly_seq_scheme", r465 == auth_missing, (r465, auth_missing))
            # SEQRES
            sres = seq_one_letter(hdr["seqres"][c])
            chk(f"{pid} chain {c}: PDB-file SEQRES == mmCIF _entity_poly_seq ({N} aa)", sres == eseq)
        # --- auth numbering vs label numbering
        jump = []
        for c in CHAINS:
            for k in range(1, N + 1):
                a_pdb = int(scheme[(c, k)]["pdb_seq"])
                if a_pdb != k:
                    jump.append((c, k, a_pdb))
        offs = Counter(a - k for _, k, a in jump)
        print(f"   author (pdb_seq_num) != label_seq_id for {len(jump)} (chain,residue) entries; offset histogram {dict(offs)}; first {jump[:2]}")
        summary[pid]["author_minus_label_offsets"] = {str(k): v for k, v in offs.items()}
        if jump:
            ks = sorted({k for _, k, _ in jump})
            summary[pid]["author_offset_label_range"] = (ks[0], ks[-1])
        # atom_site auth_seq vs scheme (modelled residues)
        bad = [(c, k) for (c, k), r in res.items() if str(r["auth"]) != scheme[(c, k)]["pdb_seq"]]
        chk(f"{pid}: atom_site auth_seq_id == _pdbx_poly_seq_scheme pdb_seq_num for every modelled residue", not bad, bad[:3])
        bad = [(c, k) for (c, k), r in res.items() if scheme[(c, k)]["auth_seq"] != scheme[(c, k)]["pdb_seq"]]
        chk(f"{pid}: scheme auth_seq_num == pdb_seq_num for every modelled residue", not bad, bad[:3])
        # --- PDB-format file vs mmCIF (coordinates, numbering, residue names), model-by-model
        pa = [a for a in patoms if a["group"] == "ATOM"]
        chk(f"{pid}: PDB file has the same number of ATOM records as mmCIF polymer atoms", len(pa) == len(poly), (len(pa), len(poly)))
        same = all((p["chain"], p["resseq"], p["comp"], p["atom"]) == (q["asym"], q["auth_seq"], q["comp"], q["atom"]) for p, q in zip(pa, poly))
        dev = max(max(abs(x - y) for x, y in zip(p["xyz"], q["xyz"])) for p, q in zip(pa, poly))
        bdev = max(abs(p["b"] - q["b"]) for p, q in zip(pa, poly))
        chk(f"{pid}: PDB file vs mmCIF polymer atoms: same chain/auth number/residue/atom order; max coord diff {dev:.4f} A, max B diff {bdev:.3f}", same and dev < 1.5e-3 and bdev < 1e-2)
        # --- HETATM details (waters / ligands) for 2TNF
        if het:
            bych = defaultdict(list)
            for a in het:
                bych[(a["asym"], a["comp"], a["auth_seq"])].append(a)
            print(f"   HETATM residues: {len(bych)} (waters {sum(1 for k in bych if k[1]=='HOH')}); ligands: {[ (k, len(v)) for k, v in bych.items() if k[1] != 'HOH']}")
            summary[pid]["hetatm_residues"] = len(bych)
            summary[pid]["ligands"] = [f"{k[1]} auth {k[2]} label_asym {k[0]} atoms {len(v)}" for k, v in bych.items() if k[1] != "HOH"]
            wat = Counter(k[0] for k in bych if k[1] == "HOH")
            summary[pid]["waters_per_label_asym"] = dict(wat)
            # which auth_asym do the waters belong to
            wa = Counter((a["asym"], a["auth_asym"]) for a in het if a["comp"] == "HOH")
            summary[pid]["water_asym_auth_asym_pairs"] = {f"{k[0]}/{k[1]}": v for k, v in wa.items()}
        # --- partial residues
        print(f"   residues with missing atoms: {[(c, k, n, m) for c, k, n, m in n_partial]}")
        summary[pid]["partial_residues"] = [f"{c}:{k}:{n}:missing {','.join(m)}" for c, k, n, m in n_partial]
        r470 = {(c, n): set(a) for c, n, nm, a in hdr["rem470"]}
        mine = {(c, k): set(m) for c, k, n, m in n_partial}
        chk(f"{pid}: residues with missing atoms == REMARK 470 of the PDB file (identical atom lists)", r470 == mine, (r470, mine))
        # --- B-factor stats per chain
        for c in CHAINS:
            bs = [b for (cc, k), r in res.items() if cc == c for b in r["bs"]]
            print(f"   chain {c}: atoms {len(bs)}  B mean {np.mean(bs):.2f}  min {min(bs):.1f} max {max(bs):.1f}")
        # --- disulfides: SG-SG distances
        sg = defaultdict(dict)
        for a in poly:
            if a["atom"] == "SG":
                sg[a["asym"]][a["label_seq"]] = np.array(a["xyz"])
        ss = {}
        for c in CHAINS:
            ks = sorted(sg[c])
            ds = [(ks[i], ks[j], float(np.linalg.norm(sg[c][ks[i]] - sg[c][ks[j]]))) for i in range(len(ks)) for j in range(i + 1, len(ks)) if np.linalg.norm(sg[c][ks[i]] - sg[c][ks[j]]) < 2.5]
            ss[c] = ds
        print(f"   disulfides (SG-SG < 2.5 A; label_seq numbering): {ss}")
        summary[pid]["disulfides"] = {c: [(i, j, round(d, 2)) for i, j, d in v] for c, v in ss.items()}
        # --- DBREF / SEQADV
        print("   DBREF:", hdr["dbref"][:1], "SEQADV:", hdr["seqadv"][:1])
        summary[pid]["dbref"] = hdr["dbref"][:3]
        summary[pid]["seqadv"] = hdr["seqadv"][:3]
        summary[pid]["cryst1"] = hdr["cryst"]
        # struct_ref_seq quirk
        rs = blk.get_mmcif_category("_struct_ref_seq.", raw=True)
        summary[pid]["struct_ref_seq"] = [dict(strand=rs["pdbx_strand_id"][i], seq_align_beg=rs["seq_align_beg"][i], seq_align_end=rs["seq_align_end"][i], db_beg=rs["db_align_beg"][i],
                                              db_end=rs["db_align_end"][i], auth_beg=rs["pdbx_auth_seq_align_beg"][i], auth_end=rs["pdbx_auth_seq_align_end"][i]) for i in range(len(rs["align_id"]))]
        print("   _struct_ref_seq:", summary[pid]["struct_ref_seq"][0])
    write_json(OUT / "inventory_summary.json", summary)
    write_tsv(OUT / "inventory_checks.tsv", CHECKS)
    nf = sum(c["result"] == "FAIL" for c in CHECKS)
    print(f"\nv01_inventory: {len(CHECKS) - nf} PASS, {nf} FAIL")
    return nf


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
