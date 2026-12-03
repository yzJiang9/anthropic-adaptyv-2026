#!/usr/bin/env python
"""Interface classification + strategy planning for the pH-motivated ProteinMPNN redesign (TASK mpnn).

Runs in the TNF analysis venv ($TNF_PY: gemmi, numpy, scipy, pandas, biotite, biopython). It never imports jax/colabdesign;
the sampling stage (mpnn_redesign.py sample) runs in the BindCraft-module python and only reads the JSON plans written here.

Direction convention (ACID-OFF, opposite to the EGFR project): binding must exist at pH 7.4 and vanish at pH 6.0.
  * a binder His facing a TARGET CATION (Arg/Lys) is neutral at 7.4 and becomes positively charged at 6.0 -> repelled      (wanted)
  * a binder His facing a TARGET CARBOXYLATE (Asp/Glu) would be ATTRACTED after protonation -> binding strengthens at 6.0 (unwanted, His forbidden there)
  * binder Asp/Glu facing a target cation form pH-independent salt bridges (pKa ~4): they cancel the His effect -> optionally forbidden there
  * binder Arg/Lys facing a target carboxylate: salt bridge at 7.4 that weakens if the target carboxylate is protonated (E146/D143 pKa shift, PROPKA, +-1 unit)
  * binder Arg/Lys facing target His (human His73, mouse Tyr72): repelled once His73 is protonated (human-specific)
Everything here is a hypothesis generator; nothing is validated against experiment.

Numbering used in this file (always stated in output columns):
  position      = 1-based index along the binder chain (= model-input numbering of the redesign; equals the residue number in the Boltz-2 / BoltzGen files)
  TNF partners  = mature numbering (human V=1 ... L=157, UniProt-76; mouse L=1 ... L=156, UniProt-79) as stored in seqid.num of the complex CIF
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import gemmi
from scipy.spatial import cKDTree

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pilot"))

THREE2ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M",
                 PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
ONE2THREE = {v: k for k, v in THREE2ONE.items()}
AA20 = "ACDEFGHIKLMNPQRSTVWY"
BACKBONE = ("N", "CA", "C", "O")
CATION_ATOMS = {"ARG": ("NE", "NH1", "NH2", "CZ"), "LYS": ("NZ",)}
CARBOXYLATE_ATOMS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
HIS_ATOMS = {"HIS": ("CG", "ND1", "CD2", "CE1", "NE2")}
HYDROPHOBIC_LARGE = "FWYILMV"

# official design-target sequences (page snapshot 2026-10-06T02:14Z, copied from the phase-2 preamble)
HUMAN_TNF = "VRSSSRTPSDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLTHTISRIAVSYQTKVNLLSAIKSPCQRETPEGAEAKPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL"
MOUSE_TNF = "LRSSSQNSSDKPVAHVVANHQVEEQLEWLSQRANALLANGMDLKDNQLVVPADGLYLVYSQVLFKGQGCPDYVLLTHTVSRFAISYQEKVNLLSAVKSPCPKDTPEGAELKPWYEPIYLGGVFQLEKGDQLSAEVNLPKYLDFAESGQVYFGVIAL"

DEFAULT_PARAMS = dict(
    iface_cut=5.0,            # heavy-atom contact cutoff binder<->target (A)
    reach=7.0,                # CB -> partner atom distance defining "facing" (A; same value as EGFR r2lib.classify_interface)
    cos_min=0.0,              # facing also requires cos(CA->CB, CB->partner atom) > cos_min (side chain points towards the partner); None = off
    placeholder_cb_cut=7.0,   # contact test for residues whose side chain is a (0,0,0) placeholder (BoltzGen design-time models): CB <= this
    apolar_shell=6.0,         # shell (A, around CB) used for the apolar/polar environment label
    apolar_frac=0.65,         # environment 'apolar' if >= this fraction of target heavy atoms in the shell are C/S
    partner_filter="conserved",   # 'conserved': only target cations/carboxylates identical in human and mouse count as partners; 'all'
    partner_min_resnum=9,     # target residues 1-8 (mature numbering) are disordered in 1TNF/2TNF (no coordinates for 1-5 / 1-8): predicted positions are not trusted as partners
    keep_gly_pro=True,        # parent Gly/Pro at interface positions stay fixed (backbone-critical)
    his_bias=2.0,             # added to MPNN logits; sampling uses (logit+bias)/T so the odds factor is exp(bias/T) (T=0.2: bias 1 -> x148, 2 -> x22000).
                              # Dose-response on the two test parents (tables/mpnn_sweep_hb*_comparison.tsv): bias 1 puts His at a cation-facing site in only 53-66% of
                              # sequences (parent 1) / 0% (parent 2); bias 2 in 100% (parent 1) -> default 2.0
    rk_bias=3.0,              # Arg/Lys facing target carboxylates are already MPNN's native choice (S0 ~1.8-2.0 per sequence); bias 2 changes nothing, 3 raises it to ~2.5, 4 to ~3.2
    hphob_penalty=1.0,        # S4: subtracted from F,W,Y,I,L,M,V at redesigned positions
    forbid_acid_at_cation=True,
    forbid_acid_at_carboxylate=True,
    forbid_his_at_carboxylate=True,
    s2_his_only_at_cation=True,   # S2/S3/S4: His forbidden at design positions that do not face a conserved target cation
)
STRATEGY_NAMES = {
    "S0": "control",
    "S1": "his_cation",
    "S2": "rk_carboxylate",
    "S3": "his_mixed",
    "S4": "small_interface",
    "S4c": "small_interface_control",
    "S5": "rk_target_his",
}
FORBID = -1.0e6


# ----------------------------------------------------------------------------------------------------------------------------
# species map (mature numbering)
# ----------------------------------------------------------------------------------------------------------------------------
def species_map():
    """Global alignment of the two official sequences -> dict human_mature -> mouse_mature (None for gap) and the reverse.
    The coordinator reports 124/156 identical positions (reports/epitope_strategy.md section 0); asserted by the unit test."""
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -10.0, -0.5
    aln = al.align(HUMAN_TNF, MOUSE_TNF)[0]
    h2m, m2h = {}, {}
    n_id = 0
    for (hs, he), (ms, me) in zip(*aln.aligned):
        for k in range(he - hs):
            h2m[hs + k + 1] = ms + k + 1
            m2h[ms + k + 1] = hs + k + 1
            n_id += HUMAN_TNF[hs + k] == MOUSE_TNF[ms + k]
    return h2m, m2h, n_id


def partner_conserved(species, aa1, resnum, _cache={}):
    """True if the target residue (mature numbering of `species`) has the identical residue at the aligned position of the other species."""
    if "maps" not in _cache:
        _cache["maps"] = species_map()
    h2m, m2h, _ = _cache["maps"]
    if species == "human":
        j = h2m.get(resnum)
        return j is not None and MOUSE_TNF[j - 1] == aa1
    j = m2h.get(resnum)
    return j is not None and HUMAN_TNF[j - 1] == aa1


# ----------------------------------------------------------------------------------------------------------------------------
# structure reading
# ----------------------------------------------------------------------------------------------------------------------------
def _is_placeholder(pos):
    return abs(pos.x) + abs(pos.y) + abs(pos.z) < 1e-6


def virtual_cb(n, ca, c):
    b, cc = ca - n, c - ca
    a = np.cross(b, cc)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def read_chain(model, name):
    """list of residue dicts: num (seqid.num), resname, aa, atoms {name: (xyz ndarray, element, is_placeholder)}; skips waters / hetero residues."""
    ch = model.find_chain(name)
    if ch is None:
        raise ValueError(f"chain {name} not found; available: {[c.name for c in model]}")
    out = []
    for r in ch:
        if r.het_flag == "H" or r.name not in THREE2ONE:
            continue
        atoms = {}
        for a in r:
            if a.altloc not in ("\0", "A", " "):
                continue
            if a.element.name == "H":
                continue
            if a.name in atoms:
                continue
            atoms[a.name] = (np.array(a.pos.tolist()), a.element.name, _is_placeholder(a.pos))
        out.append(dict(num=r.seqid.num, resname=r.name, aa=THREE2ONE[r.name], atoms=atoms))
    return out


def read_complex(cif, binder_chain, target_chains):
    st = gemmi.read_structure(cif)
    st.setup_entities()
    m = st[0]
    binder = read_chain(m, binder_chain)
    targets = {c: read_chain(m, c) for c in target_chains}
    return binder, targets


# ----------------------------------------------------------------------------------------------------------------------------
# interface classification
# ----------------------------------------------------------------------------------------------------------------------------
def target_atom_tables(targets, species, partner_filter="conserved", partner_min_resnum=9):
    """Heavy-atom array of the whole target + partner atom tables (cation / carboxylate / target-His)."""
    all_xyz, all_el = [], []
    part = {"cation": [], "carboxylate": [], "his": []}
    for ch, res in targets.items():
        for r in res:
            for an, (xyz, el, ph) in r["atoms"].items():
                if ph:
                    continue
                all_xyz.append(xyz)
                all_el.append(el)
            if r["num"] < partner_min_resnum:
                continue
            cons = partner_conserved(species, r["aa"], r["num"])
            label = f"{r['aa']}{r['num']}:{ch}"
            for kind, table in (("cation", CATION_ATOMS), ("carboxylate", CARBOXYLATE_ATOMS), ("his", HIS_ATOMS)):
                if r["resname"] not in table:
                    continue
                if kind != "his" and partner_filter == "conserved" and not cons:
                    continue
                for an in table[r["resname"]]:
                    if an in r["atoms"] and not r["atoms"][an][2]:
                        part[kind].append((r["atoms"][an][0], label, cons))
    return np.array(all_xyz), np.array(all_el), part


def classify_interface(binder, targets, species="human", params=None):
    """One row per binder position. See module docstring for the meaning of cation / carboxylate / his / mixed / neutral."""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    txyz, tel, part = target_atom_tables(targets, species, p["partner_filter"], p["partner_min_resnum"])
    tree = cKDTree(txyz)
    pxyz = {k: (np.array([x[0] for x in v]) if v else np.zeros((0, 3))) for k, v in part.items()}
    plab = {k: [x[1] for x in v] for k, v in part.items()}
    pcon = {k: [x[2] for x in v] for k, v in part.items()}
    rows = []
    for i, r in enumerate(binder, start=1):
        at = r["atoms"]
        have_bb = all(a in at and not at[a][2] for a in ("N", "CA", "C"))
        if not have_bb:
            raise ValueError(f"binder residue {i} ({r['resname']} {r['num']}) lacks real N/CA/C coordinates")
        n, ca, c = at["N"][0], at["CA"][0], at["C"][0]
        placeholder = any(v[2] for v in at.values())
        if "CB" in at and not at["CB"][2]:
            cb, cb_src = at["CB"][0], "real"
        else:
            cb, cb_src = virtual_cb(n, ca, c), "virtual"
        real = [(k, v[0]) for k, v in at.items() if not v[2]]
        rxyz = np.array([v for _, v in real])
        d, _ = tree.query(rxyz)
        min_d = float(d.min())
        nb = set()
        for lst in tree.query_ball_point(rxyz, p["iface_cut"]):
            nb.update(lst)
        cb_d = float(tree.query(cb)[0])
        if placeholder:
            bb = np.array([at[a][0] for a in BACKBONE if a in at and not at[a][2]])
            contact = bool(tree.query(bb)[0].min() <= p["iface_cut"] or cb_d <= p["placeholder_cb_cut"])
            mode = "backbone_cb(placeholder side chain)"
        else:
            contact = bool(min_d <= p["iface_cut"])
            mode = "all_atom"
        v_ca_cb = cb - ca
        v_ca_cb = v_ca_cb / np.linalg.norm(v_ca_cb)
        row = dict(position=i, file_resnum=r["num"], aa=r["aa"], contact=contact, contact_mode=mode, min_heavy_dist_A=round(min_d, 3),
                   n_target_atoms_5A=len(nb), cb_source=cb_src, cb_to_target_A=round(cb_d, 3))
        for kind in ("cation", "carboxylate", "his"):
            P = pxyz[kind]
            facing, best_d, best_lab, best_cos, best_con = False, float("nan"), "", float("nan"), None
            near_d, near_lab = float("nan"), ""
            if len(P):
                dv = P - cb
                dd = np.linalg.norm(dv, axis=1)
                cs = (dv / dd[:, None]) @ v_ca_cb
                k0 = int(dd.argmin())
                near_d, near_lab = float(dd[k0]), plab[kind][k0]
                ok = dd <= p["reach"]
                if p["cos_min"] is not None:
                    ok &= cs > p["cos_min"]
                if ok.any():
                    kk = int(np.where(ok, dd, 1e9).argmin())
                    facing, best_d, best_lab, best_cos, best_con = True, float(dd[kk]), plab[kind][kk], float(cs[kk]), pcon[kind][kk]
            row[f"facing_{kind}"] = facing
            row[f"{kind}_partner"] = best_lab
            row[f"{kind}_dist_A"] = None if math.isnan(best_d) else round(best_d, 3)
            row[f"{kind}_cos"] = None if math.isnan(best_cos) else round(best_cos, 3)
            row[f"{kind}_partner_conserved_in_other_species"] = best_con
            row[f"{kind}_nearest_any_A"] = None if math.isnan(near_d) else round(near_d, 3)
            row[f"{kind}_nearest_any_partner"] = near_lab
        nf = int(row["facing_cation"]) + int(row["facing_carboxylate"]) + int(row["facing_his"])
        if nf >= 2:
            row["kind"] = "mixed"
        elif row["facing_cation"]:
            row["kind"] = "cation"
        elif row["facing_carboxylate"]:
            row["kind"] = "carboxylate"
        elif row["facing_his"]:
            row["kind"] = "his"
        else:
            row["kind"] = "neutral"
        sh = tree.query_ball_point(cb, p["apolar_shell"])
        if sh:
            frac = float(np.mean([e in ("C", "S") for e in tel[sh]]))
            row["apolar_frac_shell"] = round(frac, 3)
            row["env"] = "apolar" if frac >= p["apolar_frac"] else "polar"
        else:
            row["apolar_frac_shell"], row["env"] = None, "none"
        rows.append(row)
    df = pd.DataFrame(rows)
    gp = df["aa"].isin(list("GP")) if p["keep_gly_pro"] else pd.Series(False, index=df.index)
    df["designable"] = df["contact"] & ~gp
    return df


# ----------------------------------------------------------------------------------------------------------------------------
# buried nonpolar area (quick Shrake-Rupley, biotite, ProtOr radii) and the per-residue-type reference
# ----------------------------------------------------------------------------------------------------------------------------
def _atom_array(entries):
    import biotite.structure as bs
    arr = bs.AtomArray(len(entries))
    arr.chain_id = np.array([e[0] for e in entries])
    arr.res_id = np.array([e[1] for e in entries])
    arr.res_name = np.array([e[2] for e in entries])
    arr.atom_name = np.array([e[3] for e in entries])
    arr.element = np.array([e[4] for e in entries])
    arr.coord = np.array([e[5] for e in entries], dtype=np.float32)
    return arr


def burial_table(binder, targets, binder_chain="B", point_number=400):
    """Per binder residue: free SASA (binder alone), complex SASA (binder in the complex), buried total and buried nonpolar (C,S) area, A^2.
    Residues with placeholder atoms cannot be evaluated (returns None)."""
    import biotite.structure as bs
    if any(v[2] for r in binder for v in r["atoms"].values()):
        return None
    ent_b = [(binder_chain, i, r["resname"], an, el, xyz) for i, r in enumerate(binder, 1) for an, (xyz, el, ph) in r["atoms"].items()]
    ent_t = [(ch, r["num"], r["resname"], an, el, xyz) for ch, res in targets.items() for r in res for an, (xyz, el, ph) in r["atoms"].items() if not ph]
    b = _atom_array(ent_b)
    cplx = _atom_array(ent_b + ent_t)
    free = bs.sasa(b, probe_radius=1.4, vdw_radii="ProtOr", point_number=point_number)
    inc = bs.sasa(cplx, probe_radius=1.4, vdw_radii="ProtOr", point_number=point_number)[: len(b)]
    npol = np.array([e in ("C", "S") for e in b.element])
    rows = []
    for i in range(1, len(binder) + 1):
        m = b.res_id == i
        rows.append(dict(position=i, sasa_free=float(np.nansum(free[m])), sasa_complex=float(np.nansum(inc[m])),
                         buried_total=float(np.nansum(free[m] - inc[m])), buried_nonpolar=float(np.nansum((free - inc)[m & npol]))))
    return pd.DataFrame(rows)


_NPREF = {}


def nonpolar_reference():
    """Side-chain nonpolar (C,S beyond CA/C) SASA of an isolated ideal residue (biotite CCD conformer, heavy atoms, ProtOr, 1.4 A probe):
    an upper-bound proxy for how much nonpolar area a residue type can bury. Not a measured quantity of the redesigned complex."""
    if _NPREF:
        return _NPREF
    import biotite.structure as bs
    import biotite.structure.info as info
    for aa in AA20:
        a = info.residue(ONE2THREE[aa])
        a = a[a.element != "H"]
        s = bs.sasa(a, probe_radius=1.4, vdw_radii="ProtOr", point_number=1000)
        sc = np.array([(e in ("C", "S")) and (n not in ("CA", "C")) for e, n in zip(a.element, a.atom_name)])
        _NPREF[aa] = float(np.nansum(s[sc]))
    return _NPREF


def estimate_delta_bnp(parent_seq, new_seq, burial):
    """crude: sum over changed positions of burial_fraction(parent residue) * (NPref(new) - NPref(old)); burial_fraction = buried_total / sasa_free (0..1)."""
    ref = nonpolar_reference()
    tot = 0.0
    for i, (a, b) in enumerate(zip(parent_seq, new_seq)):
        if a == b:
            continue
        row = burial.iloc[i]
        f = 0.0 if row.sasa_free < 5.0 else min(1.0, max(0.0, row.buried_total / row.sasa_free))
        tot += f * (ref[b] - ref[a])
    return tot


# ----------------------------------------------------------------------------------------------------------------------------
# strategies -> design positions + bias
# ----------------------------------------------------------------------------------------------------------------------------
def make_strategy(df, strategy, params=None):
    """Return dict(design_positions=[1-based], bias={position: {aa: delta}}, notes=str).
    Positions are the designable interface positions (contact, not parent Gly/Pro). Everything else (all target chains and the
    remaining binder positions) is fixed at its parent identity by the sampler."""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    D = df[df.designable]
    cat = set(D[D.facing_cation & ~D.facing_carboxylate].position)
    carb = set(D[D.facing_carboxylate & ~D.facing_cation].position)
    mixed = set(D[D.facing_cation & D.facing_carboxylate].position)
    thish = set(D[D.facing_his].position)
    design = set(D.position)
    bias = {}

    def add(pos, aa, delta):
        bias.setdefault(int(pos), {})
        bias[int(pos)][aa] = bias[int(pos)].get(aa, 0.0) + delta

    notes = []
    if strategy not in STRATEGY_NAMES:
        raise ValueError(f"unknown strategy {strategy}")
    if strategy in ("S4", "S4c"):
        keep = set(D[(D.kind != "neutral") | (D.env == "polar")].position)      # charge/His-facing or polar-environment positions only
        design = keep
        notes.append(f"subset: {len(design)}/{len(D)} interface positions (kind != neutral or polar environment); apolar-environment contacts stay at the parent residue")
        cat, carb, mixed, thish = cat & design, carb & design, mixed & design, thish & design
    if strategy in ("S1", "S3", "S4"):
        for pos in cat:
            add(pos, "H", p["his_bias"])
            if p["forbid_acid_at_cation"]:
                add(pos, "D", FORBID); add(pos, "E", FORBID)
        if p["forbid_his_at_carboxylate"]:
            for pos in carb | mixed:
                add(pos, "H", FORBID)
    if strategy in ("S2", "S3", "S4"):
        for pos in carb:
            add(pos, "R", p["rk_bias"]); add(pos, "K", p["rk_bias"])
            if p["forbid_acid_at_carboxylate"]:
                add(pos, "D", FORBID); add(pos, "E", FORBID)
            if p["forbid_his_at_carboxylate"]:
                add(pos, "H", FORBID)
        if p["forbid_his_at_carboxylate"]:
            for pos in mixed:
                add(pos, "H", FORBID)
        if p["s2_his_only_at_cation"]:
            for pos in design - cat:
                add(pos, "H", FORBID)
    if strategy == "S5":
        for pos in thish:
            add(pos, "R", p["rk_bias"]); add(pos, "K", p["rk_bias"])
            add(pos, "D", FORBID); add(pos, "E", FORBID)
    if strategy == "S4":
        for pos in design:
            for aa in HYDROPHOBIC_LARGE:
                add(pos, aa, -p["hphob_penalty"])
    # a forbidden residue stays forbidden even if a positive bias was also added
    for pos, d in bias.items():
        for aa, v in list(d.items()):
            if v < -1e5:
                d[aa] = FORBID
    return dict(design_positions=sorted(design), bias={str(k): v for k, v in sorted(bias.items())},
                sets=dict(cation=sorted(cat), carboxylate=sorted(carb), mixed=sorted(mixed), target_his=sorted(thish)),
                notes="; ".join(notes))


# ----------------------------------------------------------------------------------------------------------------------------
# backbone file for ColabDesign (N,CA,C,O only; MPNN reads nothing else) and plan files
# ----------------------------------------------------------------------------------------------------------------------------
def write_backbone_pdb(path, binder, binder_seq, targets, binder_chain):
    """Target chains first (original residue numbers, original names), binder last with the PARENT sequence (design-time BoltzGen files carry
    placeholder side chains / possibly wrong residue names for the binder, so the parent sequence is imposed)."""
    lines, serial = [], 1

    def emit(chain, resnum, resname, atoms):
        nonlocal serial
        for an in BACKBONE:
            xyz = atoms[an][0]
            el = an[0]
            lines.append("ATOM  %5d %-4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s" % (serial, f" {an}" if len(an) < 4 else an, resname, chain, resnum, *xyz, 1.0, 0.0, el))
            serial += 1

    chain_order = []
    for ch, res in targets.items():
        for r in res:
            if all(a in r["atoms"] and not r["atoms"][a][2] for a in BACKBONE):
                emit(ch, r["num"], r["resname"], r["atoms"])
        lines.append("TER")
        chain_order.append(ch)
    for i, (r, a) in enumerate(zip(binder, binder_seq), start=1):
        emit(binder_chain, i, ONE2THREE[a], r["atoms"])
    lines.append("TER")
    chain_order.append(binder_chain)
    lines.append("END")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return chain_order


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def seq_sha(seq):
    return hashlib.sha256(seq.encode()).hexdigest()


def make_id(seq):
    return "tnf_" + seq_sha(seq)[:12]


def build_plan(row, outdir, strategies, params=None):
    """row: dict(tag, complex_cif, binder_chain, target_chains (list), parent_id?, target_species?, binder_sequence?)"""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    tag = row["tag"]
    cif = row["complex_cif"] if os.path.isabs(row["complex_cif"]) else os.path.join(PROJ, row["complex_cif"])
    species = row.get("target_species") or "human"
    binder, targets = read_complex(cif, row["binder_chain"], row["target_chains"])
    file_seq = "".join(r["aa"] for r in binder)
    seq = row.get("binder_sequence") or file_seq
    if len(seq) != len(binder):
        raise ValueError(f"{tag}: binder_sequence length {len(seq)} != chain length {len(binder)}")
    placeholder = any(v[2] for r in binder for v in r["atoms"].values())
    if not placeholder and seq != file_seq:
        raise ValueError(f"{tag}: binder_sequence differs from the sequence in the all-atom complex file")
    pid = make_id(seq)
    if row.get("parent_id") and row["parent_id"] != pid:
        raise ValueError(f"{tag}: parent_id {row['parent_id']} != sha-based id {pid} of the binder sequence")
    for ch, res in targets.items():                      # target chains must match the declared species (cropped chains: subset check)
        ref = HUMAN_TNF if species == "human" else MOUSE_TNF
        bad = [r["num"] for r in res if ref[r["num"] - 1] != r["aa"]]
        if bad:
            raise ValueError(f"{tag}: target chain {ch} residues {bad[:5]} do not match the official {species} sequence (mature numbering)")
    df = classify_interface(binder, targets, species, p)
    bur = burial_table(binder, targets, row["binder_chain"])
    if bur is not None:
        df = df.merge(bur, on="position")
        ref = nonpolar_reference()
        df["np_ref_A2"] = [ref[a] for a in df.aa]
    for sub in ("classification", "backbones", "plans"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    ctsv = os.path.join(outdir, "classification", f"{tag}.tsv")
    df.to_csv(ctsv, sep="\t", index=False)
    bpdb = os.path.join(outdir, "backbones", f"{tag}.pdb")
    chain_order = write_backbone_pdb(bpdb, binder, seq, targets, row["binder_chain"])
    plan = dict(tag=tag, parent_id=pid, binder_sequence=seq, binder_length=len(seq), complex_cif=cif, complex_sha256=sha256_file(cif),
                binder_chain=row["binder_chain"], target_chains=list(targets), target_species=species, chain_order=chain_order,
                backbone_pdb=bpdb, classification_tsv=ctsv, params=p, side_chains_placeholder=placeholder,
                buried_nonpolar_parent_A2=None if bur is None else round(float(bur.buried_nonpolar.sum()), 1),
                strategies={})
    for s in strategies:
        st = make_strategy(df, s, p)
        if s == "S5" and not st["sets"]["target_his"]:
            st["design_positions"] = []
            st["notes"] = (st["notes"] + "; no binder position faces a target His").strip("; ")
        if not st["design_positions"]:
            st["notes"] = (st["notes"] + "; NO design positions: unit skipped").strip("; ")
        plan["strategies"][s] = st
    ppath = os.path.join(outdir, "plans", f"{tag}.json")
    with open(ppath + ".tmp", "w") as fh:
        json.dump(plan, fh, indent=1)
    os.replace(ppath + ".tmp", ppath)
    return plan, df


def read_complex_list(tsv):
    d = pd.read_csv(tsv, sep="\t", dtype=str).fillna("")
    rows = []
    for r in d.to_dict("records"):
        r["target_chains"] = [c for c in r["target_chains"].split(",") if c]
        rows.append(r)
    return rows


if __name__ == "__main__":
    # quick CLI: classification table for one complex
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cif"); ap.add_argument("--binder-chain", required=True); ap.add_argument("--target-chains", required=True)
    ap.add_argument("--species", default="human"); ap.add_argument("--out")
    a = ap.parse_args()
    b, t = read_complex(a.cif, a.binder_chain, a.target_chains.split(","))
    d = classify_interface(b, t, a.species)
    if a.out:
        d.to_csv(a.out, sep="\t", index=False)
    cols = ["position", "aa", "contact", "kind", "env", "cation_partner", "cation_dist_A", "carboxylate_partner", "carboxylate_dist_A", "his_partner", "min_heavy_dist_A"]
    print(d[d.contact][cols].to_string(index=False))
