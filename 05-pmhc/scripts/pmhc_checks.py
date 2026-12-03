"""Reusable identity / numbering / integrity checks for the pMHC campaign (used by tests/ and by later pipeline stages).

Each check returns a list of human-readable problems ([] == pass).  Nothing here assumes chain letters or numbering offsets:
processed states always use A=HLA, B=B2M, C=peptide with label_seq_id == assay-construct position, and state_chain_map.json
maps every processed residue back to its source (pdb, auth chain, auth seq id, insertion code).
"""
from __future__ import annotations
import json
from pathlib import Path
import gemmi

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
RAW = ROOT / "data/raw"


def load_manifest(proc: Path = PROC) -> dict:
    return json.loads((proc / "target_manifest.json").read_text())


def chain_seq(st: gemmi.Structure, chain: str) -> str:
    return "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in st[0][chain])


def entity_sequences(path: Path) -> dict[str, str]:
    """subchain -> full SEQRES (entity_poly_seq) sequence of a processed/raw mmCIF."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out = {}
    for e in st.entities:
        if e.entity_type == gemmi.EntityType.Polymer:
            s = gemmi.one_letter_code(e.full_sequence)
            for sc in e.subchains:
                out[sc] = s
    return out


def check_peptide_pair(man: dict) -> list[str]:
    g, w = man["assay_construct"]["PEPTIDE_G12D"]["sequence"], man["assay_construct"]["PEPTIDE_WT"]["sequence"]
    p = []
    if len(g) != 10 or len(w) != 10:
        p.append(f"peptide lengths {len(g)},{len(w)} != 10")
    diff = [i + 1 for i, (a, b) in enumerate(zip(g, w)) if a != b]
    if diff != [6]:
        p.append(f"peptides differ at positions {diff}, expected [6]")
    elif not (g[5] == "D" and w[5] == "G"):
        p.append(f"position 6 is {g[5]}/{w[5]}, expected D/G")
    return p


def check_state_sequences(man: dict, state_id: str, proc: Path = PROC) -> list[str]:
    """Entity sequences of a processed state must equal the assay construct (HLA, B2M, and the state's peptide)."""
    s = man["states"][state_id]
    seqs = entity_sequences(proc / "structures" / f"{state_id}.cif")
    want = {"A": man["assay_construct"]["HLA"]["sequence"], "B": man["assay_construct"]["B2M"]["sequence"]}
    if s["variant"] == "pmhc":
        want["C"] = man["assay_construct"]["PEPTIDE_G12D" if s["peptide_state"] == "G12D" else "PEPTIDE_WT"]["sequence"]
    p = []
    for ch, ws in want.items():
        if seqs.get(ch) != ws:
            p.append(f"{state_id} chain {ch}: entity sequence != assay construct")
    if set(seqs) != set(want):
        p.append(f"{state_id}: chains {sorted(seqs)} != {sorted(want)}")
    return p


def check_coordinate_residues(man: dict, state_id: str, proc: Path = PROC) -> list[str]:
    """Every written residue must sit at its construct position with the construct residue type (label_seq_id == position)."""
    doc = gemmi.cif.read_file(str(proc / "structures" / f"{state_id}.cif")).sole_block()
    asym = doc.find_values("_atom_site.label_asym_id")
    lseq = doc.find_values("_atom_site.label_seq_id")
    comp = doc.find_values("_atom_site.label_comp_id")
    ac = man["assay_construct"]
    s = man["states"][state_id]
    ref = {"A": ac["HLA"]["sequence"], "B": ac["B2M"]["sequence"]}
    if s["variant"] == "pmhc":
        ref["C"] = ac["PEPTIDE_G12D" if s["peptide_state"] == "G12D" else "PEPTIDE_WT"]["sequence"]
    p = []
    seen = set()
    for a, l, c in zip(asym, lseq, comp):
        if (a, l) in seen:
            continue
        seen.add((a, l))
        try:
            pos = int(l)
        except ValueError:
            p.append(f"{state_id}: non-integer label_seq_id {l} in chain {a}")
            continue
        if a not in ref or not (1 <= pos <= len(ref[a])):
            p.append(f"{state_id}: residue {a}:{pos} outside construct")
            continue
        aa = gemmi.find_tabulated_residue(c).one_letter_code.upper()
        if aa != ref[a][pos - 1]:
            p.append(f"{state_id}: {a}:{pos} is {c}({aa}) but construct has {ref[a][pos - 1]}")
    return p


def check_roundtrip(man: dict, state_id: str, proc: Path = PROC, raw: Path = RAW, tol: float = 1e-3) -> list[str]:
    """processed (chain,label_seq_id) -> source (pdb,auth chain,auth seq,icode): same residue name and identical coordinates."""
    cmap = json.loads((proc / "state_chain_map.json").read_text())[state_id]
    s = man["states"][state_id]
    src = gemmi.read_structure(str(raw / "structures" / f"{s['source_pdb']}.cif"))
    src.remove_alternative_conformations()
    dst = gemmi.read_structure(str(proc / "structures" / f"{state_id}.cif"))
    p, n = [], 0
    for ch in dst[0]:
        for res in ch:
            key = f"{ch.name}:{res.seqid.num}"
            if key not in cmap:
                p.append(f"{state_id}: {key} has no entry in state_chain_map")
                continue
            m = cmap[key]
            sres = None
            for r in src[0][m["auth_asym_id"]]:
                if r.seqid.num == m["auth_seq_id"] and r.seqid.icode.strip() == m["ins_code"]:
                    sres = r
                    break
            if sres is None:
                p.append(f"{state_id}: {key} -> {m} not found in source")
                continue
            if sres.name != res.name:
                p.append(f"{state_id}: {key} name {res.name} != source {sres.name}")
            for at in res:
                sa = sres.find_atom(at.name, "*")
                if sa is None or sa.pos.dist(at.pos) > tol:
                    p.append(f"{state_id}: {key} atom {at.name} differs from source")
                    break
            n += 1
    if cmap and n != len(cmap):
        p.append(f"{state_id}: {n} residues written vs {len(cmap)} map entries")
    return p


def check_no_extras(state_id: str, proc: Path = PROC) -> list[str]:
    st = gemmi.read_structure(str(proc / "structures" / f"{state_id}.cif"))
    p = []
    for ch in st[0]:
        if ch.name not in ("A", "B", "C"):
            p.append(f"{state_id}: unexpected chain {ch.name}")
        for r in ch:
            if r.name in ("HOH", "WAT") or r.het_flag == "H":
                p.append(f"{state_id}: hetero/water residue {ch.name}:{r.seqid.num} {r.name}")
    return p


def min_dist(res_a: gemmi.Residue, atom_names_a, res_b: gemmi.Residue, atom_names_b) -> float:
    best = 1e9
    for an in atom_names_a:
        a = res_a.find_atom(an, "*")
        if a is None:
            continue
        for bn in atom_names_b:
            b = res_b.find_atom(bn, "*")
            if b is not None:
                best = min(best, a.pos.dist(b.pos))
    return best


def check_d6_environment(state_id: str, proc: Path = PROC) -> list[str]:
    """Challenge page: with the receptor bound (7OW6) the aspartate at peptide position 6 is tucked against Arg114 and Gln70 of the
    HLA (PDB numbering).  Verified from the coordinates: HLA construct position == PDB author number for the N-terminal 275 residues."""
    st = gemmi.read_structure(str(proc / "structures" / f"{state_id}.cif"))
    hla, pep = st[0]["A"], st[0]["C"]
    r = {x.seqid.num: x for x in hla}
    d6 = {x.seqid.num: x for x in pep}.get(6)
    p = []
    if d6 is None or d6.name != "ASP":
        return [f"{state_id}: peptide position 6 is not ASP"]
    if r[114].name != "ARG" or r[70].name != "GLN":
        p.append(f"{state_id}: HLA 114/70 are {r[114].name}/{r[70].name}, expected ARG/GLN")
    d114 = min_dist(d6, ["OD1", "OD2"], r[114], ["NE", "NH1", "NH2"])
    d70 = min_dist(d6, ["N", "OD1", "OD2"], r[70], ["OE1", "NE2", "N"])
    if d114 > 3.5:
        p.append(f"{state_id}: D6 carboxylate to R114 guanidinium {d114:.2f} A (> 3.5)")
    if d70 > 3.5:
        p.append(f"{state_id}: D6 to Q70 {d70:.2f} A (> 3.5)")
    return p


def no_covalent_link(path: Path, binder_chain: str, target_chains=("A", "B", "C"), cutoff: float = 1.9) -> list[str]:
    """No inter-chain heavy-atom pair closer than `cutoff` A between the binder and any target chain (no artificial covalent link)."""
    st = gemmi.read_structure(str(path))
    m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 4).populate()
    p = []
    for res in m[binder_chain]:
        for at in res:
            for mk in ns.find_atoms(at.pos, "\0", radius=cutoff):
                cra = mk.to_cra(m)
                if cra.chain.name in target_chains and at.pos.dist(cra.atom.pos) < cutoff:
                    p.append(f"{binder_chain}:{res.seqid.num}:{at.name} -- {cra.chain.name}:{cra.residue.seqid.num}:{cra.atom.name} {at.pos.dist(cra.atom.pos):.2f} A")
    return p


# ---------------------------------------------------------------------------------------------------------------- role identification
def _ungapped_identity(a: str, b: str) -> float:
    """best ungapped-offset identity of a against b, divided by min(len)."""
    best = 0
    for o in range(-12, 13):
        m = sum(1 for i, x in enumerate(a) if 0 <= i + o < len(b) and b[i + o] == x)
        best = max(best, m)
    return best / max(1, min(len(a), len(b)))


def identify_roles(chain_seqs: dict[str, str], man: dict | None = None) -> dict[str, str]:
    """chain id -> HLA | B2M | PEPTIDE | BINDER, from SEQUENCE only (tools re-letter chains: BoltzGen puts the designed chain first).
    Raises unless every target role present is unambiguous and exactly one chain is left over as the binder."""
    man = man or load_manifest()
    ac = man["assay_construct"]
    pep = {ac["PEPTIDE_G12D"]["sequence"], ac["PEPTIDE_WT"]["sequence"]}
    roles, rest = {}, []
    for ch, s in chain_seqs.items():
        if s in pep or (len(s) == 10 and sum(x == y for x, y in zip(s, ac["PEPTIDE_G12D"]["sequence"])) >= 8):     # incl. ablation variants (P6A, P6K)
            roles[ch] = "PEPTIDE"
        elif len(s) >= 90 and _ungapped_identity(s, ac["B2M"]["sequence"]) > 0.95 and len(s) <= 105:
            roles[ch] = "B2M"
        elif len(s) >= 200 and _ungapped_identity(s, ac["HLA"]["sequence"]) > 0.95:
            roles[ch] = "HLA"
        else:
            rest.append(ch)
    for role in ("HLA", "B2M"):
        if sum(1 for r in roles.values() if r == role) != 1:
            raise ValueError(f"role {role} not found exactly once in {chain_seqs.keys()}: {roles}")
    if sum(1 for r in roles.values() if r == "PEPTIDE") > 1:
        raise ValueError(f"more than one peptide chain: {roles}")
    if len(rest) != 1:
        raise ValueError(f"expected exactly one binder chain, found {rest}")
    roles[rest[0]] = "BINDER"
    return roles


def structure_roles(path: Path, man: dict | None = None) -> dict[str, str]:
    st = gemmi.read_structure(str(path))
    seqs = {c.name: "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in c if r.entity_type != gemmi.EntityType.Water) for c in st[0]}
    return identify_roles(seqs, man)


def boltz_pred_dir(boltz_run: Path, seed: int, key: str) -> Path:
    """Directory holding the predictions of one input.  Boltz 2.x writes <out_dir>/boltz_results_<input dir name>/predictions/<input stem>/ ;
    our input directory is always called `inputs`, hence boltz_results_inputs (verified against runs/R003_conformers on 2026-11-01)."""
    return Path(boltz_run) / f"seed_{seed}" / "boltz_out" / "boltz_results_inputs" / "predictions" / key


def check_target_integrity(path: Path, state: str, man: dict | None = None) -> list[str]:
    """The target chains of a generated/predicted complex must carry the ASSAY sequences: peptide EXACTLY the state's 10-mer (G12D or WT; absent for NOPEP),
    beta2m full length, HLA a contiguous piece of the 281-aa construct covering >= 270 residues (terminal trimming is recorded, internal deletions are not allowed).
    Chains are identified by length/identity, not by letter.  Returns problems ([] == intact).  Found necessary on 2026-11-01: BoltzGen silently drops unresolved
    INTERNAL target residues (7OW4 peptide 5-6)."""
    man = man or load_manifest(); ac = man["assay_construct"]
    st = gemmi.read_structure(str(path))
    seqs = {c.name: "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in c if r.entity_type != gemmi.EntityType.Water) for c in st[0]}
    probs = []
    pep_want = None if state == "NOPEP" else ac["PEPTIDE_G12D" if state == "G12D" else "PEPTIDE_WT"]["sequence"]
    hla = [c for c, s in seqs.items() if len(s) >= 200 and _ungapped_identity(s, ac["HLA"]["sequence"]) > 0.95]
    b2m = [c for c, s in seqs.items() if 90 <= len(s) <= 105 and _ungapped_identity(s, ac["B2M"]["sequence"]) > 0.95]
    short = [c for c, s in seqs.items() if len(s) <= 12]
    if len(hla) != 1: probs.append(f"HLA chains found: {hla}")
    else:
        s = seqs[hla[0]]
        if s not in ac["HLA"]["sequence"]: probs.append("HLA chain is not a contiguous piece of the construct (internal change or deletion)")
        if len(s) < 270: probs.append(f"HLA chain has only {len(s)} residues")
    if len(b2m) != 1: probs.append(f"B2M chains found: {b2m}")
    elif seqs[b2m[0]] != ac["B2M"]["sequence"]: probs.append("B2M chain differs from the 99-aa construct")
    if pep_want is None:
        if short: probs.append(f"peptide-free state but short chain(s) present: {short}")
    else:
        if len(short) != 1 or seqs[short[0]] != pep_want: probs.append(f"peptide chain {[seqs[c] for c in short]} != {pep_want}")
    return probs
