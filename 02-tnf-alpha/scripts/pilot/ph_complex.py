#!/usr/bin/env python
"""pH-linkage analysis of a predicted binder-TNF complex with PROPKA 3 (spec section 7). CPU only.

For one complex (BoltzGen/Boltz-2 mmCIF) three PDB files with IDENTICAL coordinates are written (rigid-body separation, no relaxation):
    complex.pdb (binder = chain Z + target chains with their original names), binder_free.pdb, target_free.pdb
PROPKA 3 is run on each. For every titratable group within CONTACT_SHELL of the other partner we have pKa_complex and pKa_free.
Proton-linkage (single-site, independent-site approximation; valid for acids and bases because P counts protonation states only):
    K_obs(pH) = K_0 * prod_i [ (1 + 10^(pKa_b,i - pH)) / (1 + 10^(pKa_f,i - pH)) ]
    DDG_pH(6.0 vs 7.4) = -RT ln [K_obs(6.0)/K_obs(7.4)]      (positive = weaker binding at pH 6.0)
THIS IS AN UNCALIBRATED ESTIMATE from empirical pKa values (PROPKA accuracy ~1 pKa unit); it ignores conformational change, coupling
between sites and the state of the free species being different from the bound-conformation. It is NOT a Kd prediction.
"""
import json, math, os, subprocess, sys, tempfile
import numpy as np
import gemmi

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "ph"))
import boltzgen_io as bi
from trimer_metrics import is_placeholder
from propka_parse import parse_pka

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PROPKA = f"{PROJ}/environment/venv_analysis/bin/propka3"
RT_KCAL = 0.0019872 * 298.15
LN10 = math.log(10)
CONTACT_SHELL = 6.0
TITRATABLE = {"ASP", "GLU", "HIS", "CYS", "TYR", "LYS", "ARG", "N+", "C-"}


def export_pdbs(cif, mapping, outdir, binder_in="A", binder_out="Z"):
    """mapping: {output_chain: original_chain}. Writes complex/binder_free/target_free PDBs; returns paths."""
    st = gemmi.read_structure(cif); st.setup_entities(); st.remove_hydrogens()
    m = st[0]
    def clone(chains):
        s = gemmi.Structure(); s.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90); mm = gemmi.Model("1")
        for src_name, new_name in chains:
            ch = gemmi.Chain(new_name)
            for i, r in enumerate(m[src_name], start=1):
                r2 = gemmi.Residue(); r2.name = r.name
                r2.seqid = gemmi.SeqId((r.label_seq if (src_name != binder_in and r.label_seq) else i), " ")
                for a in r:
                    if is_placeholder(a): continue
                    r2.add_atom(a)
                ch.add_residue(r2)
            mm.add_chain(ch)
        s.add_model(mm); s.setup_entities(); return s
    both = [(binder_in, binder_out)] + [(oc, orig) for oc, orig in mapping.items()]
    paths = {}
    for name, chains in (("complex", both), ("binder_free", both[:1]), ("target_free", both[1:])):
        s = clone(chains); p = os.path.join(outdir, f"{name}.pdb"); s.write_pdb(p); paths[name] = p
    return paths


def run_propka(pdb):
    d = os.path.dirname(pdb)
    r = subprocess.run([PROPKA, os.path.basename(pdb)], cwd=d, capture_output=True, text=True)
    pka = pdb[:-4] + ".pka"
    if not os.path.exists(pka):
        raise RuntimeError(f"PROPKA failed for {pdb}: {r.stderr[-400:]}")
    return {(g["group"], g["resnum"], g["chain"]): g for g in parse_pka(pka)}


def linkage_ddg(pka_b, pka_f, ph_lo=6.0, ph_hi=7.4):
    """per-group contribution (kcal/mol) to DDG(pH_lo vs pH_hi); positive = binding weaker at pH_lo."""
    def logr(ph):
        return math.log10((1 + 10 ** (pka_b - ph)) / (1 + 10 ** (pka_f - ph)))
    return -RT_KCAL * LN10 * (logr(ph_lo) - logr(ph_hi))


def analyse(cif, target_cif, side, workdir=None, mapping=None, binder_in="A"):
    """mapping=None: BoltzGen design/refold complex (binder = chain A, target chains renamed, rule-based mapping).
    mapping={'A':'A','B':'B','C':'C'}, binder_in='Z': Boltz-2 prediction (chain names already original)."""
    if mapping is None:
        inc = list(side["include"])
        sets = {c: (None if rng is None else {i for a, b in rng for i in range(a, b + 1)}) for c, rng in side["include"].items()}
        sets = {c: (v if v is not None else set(range(1, 158))) for c, v in sets.items()}
        mp = bi.map_target_chains(cif, target_cif, inc, resnum_sets=sets)
    else:
        mp = dict(mapping=mapping, rmsd=0.0, verified=True)
    wd = workdir or tempfile.mkdtemp(prefix="phc_", dir=f"{PROJ}/environment/cache/tmp")
    os.makedirs(wd, exist_ok=True)
    paths = export_pdbs(cif, mp["mapping"], wd, binder_in=binder_in)
    pk = {k: run_propka(v) for k, v in paths.items()}
    st = gemmi.read_structure(paths["complex"]); m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    tchains = set(mp["mapping"].values())
    rows = []
    for (grp, rnum, chain), g in pk["complex"].items():
        if grp not in TITRATABLE:
            continue
        side_name = "binder" if chain == "Z" else "target"
        free = pk["binder_free" if chain == "Z" else "target_free"].get((grp, rnum, chain))
        if free is None:
            continue
        res = next((r for r in m[chain] if r.seqid.num == rnum), None)
        if res is None:
            continue
        other = (lambda c: c != "Z") if chain == "Z" else (lambda c: c == "Z")
        dmin = 99.0
        for a in res:
            for mk in ns.find_atoms(a.pos, "\0", radius=CONTACT_SHELL):
                cra = mk.to_cra(m)
                if other(cra.chain.name):
                    dmin = min(dmin, a.pos.dist(cra.atom.pos))
        if dmin > CONTACT_SHELL:
            continue
        dpka = g["pka"] - free["pka"]
        rows.append(dict(side=side_name, chain=chain, resnum=rnum, group=grp, pka_complex=g["pka"], pka_free=free["pka"], delta_pka=round(dpka, 2),
                         min_dist_to_partner=round(dmin, 2), buried_pct_complex=g["buried_pct"], ddg_ph6_vs_7p4=round(linkage_ddg(g["pka"], free["pka"]), 3)))
    return rows, mp


def his_environment(cif_pdb, binder_chain="Z"):
    """for every binder His: nearest target cation (Arg/Lys N) and anion (Asp/Glu O) distances, and number of target polar acceptors within 3.5 A."""
    st = gemmi.read_structure(cif_pdb); m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    out = []
    for r in m[binder_chain]:
        if r.name != "HIS":
            continue
        ring = [a for a in r if a.name in ("ND1", "CE1", "NE2", "CD2", "CG")]
        if not ring: continue
        cen = gemmi.Position(*np.mean([a.pos.tolist() for a in ring], axis=0))
        cat, an, acc = 99.0, 99.0, 0
        for mk in ns.find_atoms(cen, "\0", radius=8.0):
            cra = mk.to_cra(m)
            if cra.chain.name == binder_chain: continue
            d = cen.dist(cra.atom.pos)
            if cra.residue.name in ("ARG", "LYS") and cra.atom.name in ("NZ", "NH1", "NH2", "NE"): cat = min(cat, d)
            if cra.residue.name in ("ASP", "GLU") and cra.atom.name in ("OD1", "OD2", "OE1", "OE2"): an = min(an, d)
            if cra.atom.element.name in ("N", "O") and d <= 5.0: acc += 1
        out.append(dict(resnum=r.seqid.num, nearest_target_cation_A=round(cat, 1), nearest_target_anion_A=round(an, 1), polar_atoms_within_5A=acc))
    return out
