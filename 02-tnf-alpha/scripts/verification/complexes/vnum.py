"""Independent TNF numbering route for independent complex verification.

Primary route  : mmCIF `_struct_ref_seq` (PDB-supplied reference alignment): UniProt = db_align_beg + (label_seq_id - seq_align_beg),
                 valid only if the aligned segment has equal length on both sides (no gap); otherwise -> fallback.
Fallback route : global/semi-global alignment of the chain's residues against the UniProt sequence (fetched from rest.uniprot.org by this
                 agent) -- only used where the primary route is inconsistent.
Then mature = UniProt - 76 (human P01375) / UniProt - 79 (mouse P06804); human-equivalent position for mouse via vcommon.human_mouse_map.
Nothing here imports the primary analysis code.
"""
import gemmi, re, collections
import vcommon as v
from Bio import Align
from Bio.Align import substitution_matrices

_UNI = {}


def uniprot_seq(acc):
    if acc not in _UNI:
        st, txt, _ = v.fetch(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", tag=f"uniprot_{acc}_fasta")
        assert st == 200
        _UNI[acc] = "".join(l.strip() for l in txt.splitlines() if not l.startswith(">"))
    return _UNI[acc]


def check_official():
    h = uniprot_seq("P01375"); m = uniprot_seq("P06804")
    assert h[76:233] == v.HUMAN, "official human != UniProt P01375 77-233"
    assert m[79:235] == v.MOUSE, "official mouse != UniProt P06804 80-235"
    return True


def ref_tables(pid):
    """Return (struct_ref dict ref_id -> (db_code, accession, entity_id), list of struct_ref_seq rows as dicts, seq_dif rows)."""
    doc = gemmi.cif.read(f"{v.RAW}/{pid}.cif")
    b = doc.sole_block()
    refs = {}
    for r in b.find("_struct_ref.", ["id", "db_name", "db_code", "pdbx_db_accession", "entity_id"]):
        refs[r[0]] = dict(db=r[1], code=r[2], acc=r[3], entity=r[4])
    seqs = []
    cols = ["align_id", "ref_id", "pdbx_strand_id", "seq_align_beg", "seq_align_end", "pdbx_db_accession", "db_align_beg", "db_align_end",
            "pdbx_auth_seq_align_beg", "pdbx_auth_seq_align_end"]
    for r in b.find("_struct_ref_seq.", cols):
        seqs.append(dict(zip(cols, [x.strip("'") for x in r])))
    difs = []
    dcols = ["align_id", "pdbx_pdb_strand_id", "seq_num", "pdbx_auth_seq_num", "mon_id", "db_mon_id", "pdbx_seq_db_seq_num", "details"]
    try:
        for r in b.find("_struct_ref_seq_dif.", dcols):
            difs.append(dict(zip(dcols, [x.strip("'") for x in r])))
    except Exception:
        pass
    return refs, seqs, difs


def one(res):
    return v.THREE.get(res, "X")


def tnf_chain_numbering(pid, st=None):
    """dict auth_chain -> dict(species, acc, rows=[dict(auth, icode, resname, label_seq, uniprot, mature, human_mature, official, route)])
    for every chain whose `_struct_ref_seq` reference is P01375 / P06804.  Residues are the polymer residues in the coordinate file."""
    refs, seqs, difs = ref_tables(pid)
    st = st or gemmi.read_structure(f"{v.RAW}/{pid}.cif")
    st.setup_entities()
    h2m = v.human_mouse_map(); m2h = {m: h for h, m in h2m.items()}
    out = {}
    for sq in seqs:
        acc = sq["pdbx_db_accession"]
        if acc not in ("P01375", "P06804"):
            continue
        species = "human" if acc == "P01375" else "mouse"
        off = v.H_OFF if species == "human" else v.M_OFF
        uni = uniprot_seq(acc)
        chain = st[0][sq["pdbx_strand_id"]]
        sb, se = int(sq["seq_align_beg"]), int(sq["seq_align_end"])
        db, de = int(sq["db_align_beg"]), int(sq["db_align_end"])
        consistent = (se - sb) == (de - db)
        rows = []
        # fallback alignment (only if needed)
        poly = [r for r in chain if r.het_flag != "H" or r.name == "MSE"]
        fb = {}
        if not consistent:
            al = Align.PairwiseAligner(); al.substitution_matrix = substitution_matrices.load("BLOSUM62")
            al.mode = "global"; al.open_gap_score = -10; al.extend_gap_score = -0.5; al.end_gap_score = 0
            qs = "".join(one(r.name) for r in poly)
            aln = al.align(uni, qs)[0]
            for (t0, t1), (q0, q1) in zip(*aln.aligned):
                for k in range(t1 - t0):
                    fb[q0 + k] = t0 + k + 1
        for i, r in enumerate(poly):
            ls = r.label_seq
            if consistent and ls is not None and sb <= ls <= se:
                u = db + (ls - sb); route = "struct_ref_seq"
            elif i in fb:
                u = fb[i]; route = "alignment_fallback"
            else:
                u = None; route = "unmapped"
            mature = (u - off) if u is not None else None
            hm = None
            if mature is not None:
                hm = mature if species == "human" else m2h.get(mature)
            rows.append(dict(auth=r.seqid.num, icode=r.seqid.icode.strip(), resname=r.name, label_seq=ls, uniprot=u, mature=mature, human_mature=hm,
                             official=(uni[u - 1] if u is not None else None), observed=one(r.name), route=route))
        out[sq["pdbx_strand_id"]] = dict(species=species, acc=acc, rows=rows, consistent=consistent, seq_align=(sb, se, db, de),
                                         auth_align=(sq["pdbx_auth_seq_align_beg"], sq["pdbx_auth_seq_align_end"]))
    return out
