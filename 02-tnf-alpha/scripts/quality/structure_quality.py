#!/usr/bin/env python
"""structure_quality.py - physical-geometry quality gate for binder + TNF-trimer complexes (response to the independent review of 2026-10-08, section 2).

Input: a complex mmCIF/PDB with the binder in chain Z and the TNF protomers in chains A, B, C (mature numbering: human V=1 ... L=157, mouse L=1 ... L=156).
Everything is recomputed from the coordinates; nothing is read from other tables.  Heavy atoms only (H/D are ignored for every measure below).

MEASURES (all distances in Angstrom)
 (a) min_cross_chain_heavy_dist_A   smallest distance between any binder heavy atom and any TNF heavy atom (chains A,B,C).
     min_dist_excl_tail_A            same, ignoring TNF residues 1-8 (the N-terminal tail that is disordered in experimental TNF structures).
     n_cross_lt2A / n_cross_lt1p5A   number of binder-TNF atom pairs closer than 2.0 / 1.5 A (the quick alarm used by the review; NOT element aware).
 (b) CLASH RULE (element aware; applied to every pair of heavy atoms that is not covalently bonded):
        radii (Bondi): C 1.70, N 1.55, O 1.52, S 1.80, Se 1.90.   overlap = r_i + r_j - d_ij.
        non-polar pair (at least one atom is C or S)      : clash if overlap > 0.40 A     (i.e. C...C < 3.00, C...N < 2.85, C...O < 2.82, C...S < 3.10, S...S < 3.20)
        polar pair (both atoms are N or O: possible H-bond donor/acceptor or salt-bridge pair) : clash only if d < 2.50 A  (the plain 0.4 A overlap
                                                          criterion would be 2.64-2.70 A; polar pairs are tolerated down to 2.5 A)
        covalent bonds: a pair is skipped when (i) both atoms are in the same residue or in residues i, i+1 of the same chain (all bonded and 1-3/1-4 pairs
        of the peptide chain), or (ii) both are sulfur atoms closer than 2.3 A (disulfide).  Binder-TNF pairs are never covalently bonded.
     n_clash_pairs / worst_overlap_A / n_clash_pairs_excl_tail : binder-TNF pairs that satisfy the clash rule (and the same without TNF residues 1-8).
        worst_overlap_A = max(r_i + r_j - d) over the clash pairs (0.0 when there is none).
     n_clash_internal / worst_overlap_internal_A : the same rule for every other pair in the complex (TNF protomer-protomer pairs and pairs inside a chain
        that are >= 2 residues apart).  Diagnostic; the gate uses only the binder-TNF numbers.
 (c) n_peptide_breaks / max_cn_A   consecutive residues of a chain (file order) whose C(i)-N(i+1) distance is > 1.8 A (a real peptide bond is 1.33 A).
 (d) n_missing_heavy_atoms         heavy atoms of the 20 standard residues that are absent (OXT is not counted; see (e));  n_placeholder_atoms = atoms at
     exactly (0,0,0) (BoltzGen design-time placeholders for the side chains of the designed chain).
 (e) terminus_notes                OXT present / absent per chain, hydrogens present, first/last residues, TNF-tail contacts.  AF2 and Boltz-2 outputs contain NO OXT
     atom: PROPKA (which detects a C-terminus only through OXT) therefore sees no C-terminal carboxylate in any of these structures, but it does see an
     N-terminal NH3+ for the first residue of every chain (it starts a new N-terminus after every TER).

GATE (declared before looking at the data; not tuned):  gate_pass = True only if  n_clash_pairs == 0  AND  min_cross_chain_heavy_dist_A >= 2.0  AND
n_peptide_breaks == 0  AND  n_missing_heavy_atoms == 0  AND  n_placeholder_atoms == 0.   'flags' lists the failed criteria (CLASH, CROSS_LT2A, CROSS_LT1P5A,
BREAKS, MISSING_ATOMS, PLACEHOLDER) and the information tokens NO_OXT / NO_H.  A failed gate means "do not interpret electrostatics or pKa on these coordinates
as they are", not "the design cannot bind".
SEVERITY (same declaration, for reporting only): 'severe' = any of CROSS_LT2A, BREAKS, MISSING_ATOMS, PLACEHOLDER; 'minor_clash' = only CLASH (binder-TNF pairs with
overlap > 0.4 A but all distances >= 2.0 A); 'clean' = none.

usage:
  structure_quality.py check STRUCTURE [--binder Z] [--targets A,B,C] [--tail-max 8]       one structure, JSON to stdout
  structure_quality.py table [--out tables/structure_quality.tsv] [--extra LIST.tsv] [--no-ph-inputs]   research-set structures + the pH inputs
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

try:
    import gemmi
except ImportError:                                   # the OpenMM stage of the relaxation runs without gemmi; this module is then not imported
    gemmi = None
from scipy.spatial import cKDTree

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}
DEFAULT_RADIUS = 1.80
OVERLAP_CUT = 0.40            # A, non-polar pairs
POLAR_MIN_D = 2.50            # A, N/O...N/O pairs
CN_BREAK = 1.80               # A
SS_MAX = 2.30                 # A, S...S treated as a disulfide
TAIL_MAX = 8                  # TNF residues 1..8 = N-terminal tail
SEARCH_R = 3.3                # A, > max(r_i + r_j) - OVERLAP_CUT = 3.2

# heavy atoms of the 20 standard residues (backbone N, CA, C, O + side chain); OXT is deliberately not listed
_BB = ("N", "CA", "C", "O")
_SC = {"GLY": (), "ALA": ("CB",), "SER": ("CB", "OG"), "CYS": ("CB", "SG"), "VAL": ("CB", "CG1", "CG2"), "THR": ("CB", "OG1", "CG2"),
       "LEU": ("CB", "CG", "CD1", "CD2"), "ILE": ("CB", "CG1", "CG2", "CD1"), "MET": ("CB", "CG", "SD", "CE"), "PRO": ("CB", "CG", "CD"),
       "ASP": ("CB", "CG", "OD1", "OD2"), "ASN": ("CB", "CG", "OD1", "ND2"), "GLU": ("CB", "CG", "CD", "OE1", "OE2"),
       "GLN": ("CB", "CG", "CD", "OE1", "NE2"), "LYS": ("CB", "CG", "CD", "CE", "NZ"), "ARG": ("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
       "HIS": ("CB", "CG", "ND1", "CD2", "CE1", "NE2"), "PHE": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
       "TYR": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
       "TRP": ("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")}
HEAVY_TEMPLATE = {k: set(_BB) | set(v) for k, v in _SC.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_atoms(path):
    """Return dict of numpy arrays for the first model: chain, resnum, resname, aname, element, xyz (heavy atoms only; first alt-loc), plus
    the per-residue list (chain, resnum, resname, set of atom names incl. H) and the set of hydrogen atoms seen."""
    st = gemmi.read_structure(path)
    m = st[0]
    chain, resnum, resname, aname, elem, xyz = [], [], [], [], [], []
    res_list = []
    n_h = 0
    for ch in m:
        for r in ch:
            if r.name not in HEAVY_TEMPLATE:                 # waters, ligands, ions, modified residues are outside this check (AF2 / Boltz outputs contain none)
                continue
            names = set()
            for a in r:
                if a.altloc not in ("\0", "A", " "):
                    continue
                names.add(a.name)
                e = a.element.name.upper()
                if e in ("H", "D"):
                    n_h += 1
                    continue
                chain.append(ch.name)
                resnum.append(r.seqid.num)
                resname.append(r.name)
                aname.append(a.name)
                elem.append(e)
                xyz.append((a.pos.x, a.pos.y, a.pos.z))
            res_list.append((ch.name, r.seqid.num, r.name, names))
    return dict(chain=np.array(chain), resnum=np.array(resnum, dtype=int), resname=np.array(resname), aname=np.array(aname), elem=np.array(elem),
                xyz=np.array(xyz, dtype=float).reshape(-1, 3), residues=res_list, n_hydrogen=n_h)


def _radii(elem):
    return np.array([VDW.get(e, DEFAULT_RADIUS) for e in elem])


def _is_polar(e1, e2):
    return np.isin(e1, ["N", "O"]) & np.isin(e2, ["N", "O"])


def clash_pairs(xyz1, el1, xyz2, el2, skip=None):
    """All pairs (i in set1, j in set2) that satisfy the clash rule.  Returns (idx1, idx2, d, overlap).  skip(i, j) -> bool excludes bonded/near pairs."""
    if len(xyz1) == 0 or len(xyz2) == 0:
        z = np.zeros(0)
        return z.astype(int), z.astype(int), z, z
    t1, t2 = cKDTree(xyz1), cKDTree(xyz2)
    nb = t1.query_ball_tree(t2, SEARCH_R)
    ii = np.array([i for i, l in enumerate(nb) for _ in l], dtype=int)
    jj = np.array([j for l in nb for j in l], dtype=int)
    if len(ii) == 0:
        z = np.zeros(0)
        return z.astype(int), z.astype(int), z, z
    d = np.linalg.norm(xyz1[ii] - xyz2[jj], axis=1)
    ov = _radii(el1[ii]) + _radii(el2[jj]) - d
    pol = _is_polar(el1[ii], el2[jj])
    bad = np.where(pol, d < POLAR_MIN_D, ov > OVERLAP_CUT)
    # disulfide: S...S closer than 2.3 A is a covalent bond, not a clash
    ss = (el1[ii] == "S") & (el2[jj] == "S") & (d < SS_MAX)
    bad &= ~ss
    ii, jj, d, ov = ii[bad], jj[bad], d[bad], ov[bad]
    if skip is not None and len(ii):
        keep = np.array([not skip(i, j) for i, j in zip(ii, jj)], dtype=bool)
        ii, jj, d, ov = ii[keep], jj[keep], d[keep], ov[keep]
    return ii, jj, d, ov


def _label(A, i):
    return f"{A['chain'][i]}:{A['resname'][i]}{A['resnum'][i]}:{A['aname'][i]}"


def peptide_bonds(A):
    """C(i)-N(i+1) distances for consecutive residues of each chain.  Returns list of (chain, resnum_i, resnum_i1, distance, gap_in_numbering)."""
    # index atoms by (chain, resnum)
    idx = {}
    for k in range(len(A["chain"])):
        if A["aname"][k] in ("C", "N"):
            idx[(A["chain"][k], A["resnum"][k], A["aname"][k])] = k
    out = []
    by_chain = {}
    for ch, rn, name, names in A["residues"]:
        by_chain.setdefault(ch, []).append(rn)
    for ch, lst in by_chain.items():
        for a, b in zip(lst[:-1], lst[1:]):
            kc, kn = idx.get((ch, a, "C")), idx.get((ch, b, "N"))
            if kc is None or kn is None:
                continue
            out.append((ch, a, b, float(np.linalg.norm(A["xyz"][kc] - A["xyz"][kn])), b != a + 1))
    return out


def analyze_structure(path, binder="Z", targets=("A", "B", "C"), tail_max=TAIL_MAX):
    """Quality record (dict) for one complex file."""
    A = load_atoms(path)
    chain, resnum, elem, xyz = A["chain"], A["resnum"], A["elem"], A["xyz"]
    targets = tuple(targets)
    binders = tuple(binder.split(",")) if isinstance(binder, str) else tuple(binder)
    isb = np.isin(chain, binders)
    ist = np.isin(chain, targets)
    rec = dict(structure_sha256=sha256(path), chain_lengths=",".join(f"{c}:{sum(1 for r in A['residues'] if r[0] == c)}" for c in dict.fromkeys(r[0] for r in A["residues"])))
    flags = []
    if isb.sum() == 0 or ist.sum() == 0:
        rec.update(flags="NO_BINDER_OR_TARGET_CHAIN")
        return rec
    bi, ti = np.where(isb)[0], np.where(ist)[0]
    tail = resnum[ti] <= tail_max
    # (a) distances
    tree_t = cKDTree(xyz[ti])
    dmin, jmin = tree_t.query(xyz[bi])
    k = int(np.argmin(dmin))
    rec["min_cross_chain_heavy_dist_A"] = round(float(dmin[k]), 3)
    rec["min_pair"] = f"{_label(A, bi[k])}|{_label(A, ti[jmin[k]])}"
    core = ti[~tail]
    if len(core):
        dc, jc = cKDTree(xyz[core]).query(xyz[bi])
        kc = int(np.argmin(dc))
        rec["min_dist_excl_tail_A"] = round(float(dc[kc]), 3)
        rec["min_pair_excl_tail"] = f"{_label(A, bi[kc])}|{_label(A, core[jc[kc]])}"
    else:
        rec["min_dist_excl_tail_A"] = float("nan")
        rec["min_pair_excl_tail"] = ""
    nb_pairs = tree_t.query_ball_point(xyz[bi], 2.0)
    rec["n_cross_lt2A"] = int(sum(len(x) for x in nb_pairs))
    rec["n_cross_lt1p5A"] = int(sum(len(x) for x in cKDTree(xyz[ti]).query_ball_point(xyz[bi], 1.5)))
    # (b) clashes binder-TNF
    ii, jj, d, ov = clash_pairs(xyz[bi], elem[bi], xyz[ti], elem[ti])
    rec["n_clash_pairs"] = int(len(ii))
    rec["worst_overlap_A"] = round(float(ov.max()), 3) if len(ii) else 0.0
    notail = ~tail[jj] if len(jj) else np.zeros(0, dtype=bool)
    rec["n_clash_pairs_excl_tail"] = int(notail.sum())
    if len(ii):
        w = int(np.argmax(ov))
        rec["worst_pair"] = f"{_label(A, bi[ii[w]])}|{_label(A, ti[jj[w]])}|d={d[w]:.2f}"
    else:
        rec["worst_pair"] = ""
    # internal pairs (TNF protomer-protomer and intra-chain, |i-j| >= 2 residues)
    allidx = np.arange(len(chain))
    order_in_chain = {}
    for ch_name, rn, nm, names in A["residues"]:
        order_in_chain.setdefault(ch_name, []).append(rn)
    pos_of = {ch_name: {rn: p for p, rn in enumerate(lst)} for ch_name, lst in order_in_chain.items()}
    rpos = np.array([pos_of[c][r] for c, r in zip(chain, resnum)])

    def skip_internal(i, j):
        if (chain[i] in binders and chain[j] in targets) or (chain[j] in binders and chain[i] in targets):
            return True                                     # binder-TNF pairs are counted above
        return chain[i] == chain[j] and abs(rpos[i] - rpos[j]) <= 1

    # self-query (each unordered pair once)
    tree_all = cKDTree(xyz)
    pr = tree_all.query_pairs(SEARCH_R, output_type="ndarray")
    n_int, worst_int = 0, 0.0
    if len(pr):
        a, b = pr[:, 0], pr[:, 1]
        dd = np.linalg.norm(xyz[a] - xyz[b], axis=1)
        ovv = _radii(elem[a]) + _radii(elem[b]) - dd
        pol = _is_polar(elem[a], elem[b])
        bad = np.where(pol, dd < POLAR_MIN_D, ovv > OVERLAP_CUT) & ~((elem[a] == "S") & (elem[b] == "S") & (dd < SS_MAX))
        for p, q, o in zip(a[bad], b[bad], ovv[bad]):
            if not skip_internal(p, q):
                n_int += 1
                worst_int = max(worst_int, float(o))
    rec["n_clash_internal"] = int(n_int)
    rec["worst_overlap_internal_A"] = round(worst_int, 3)
    # (c) peptide bonds
    pb = peptide_bonds(A)
    cn = np.array([x[3] for x in pb]) if pb else np.zeros(0)
    brk = [x for x in pb if x[3] > CN_BREAK]
    rec["n_peptide_breaks"] = len(brk)
    rec["max_cn_A"] = round(float(cn.max()), 3) if len(cn) else float("nan")
    rec["break_list"] = ";".join(f"{c}:{a}-{b}:{d_:.2f}" for c, a, b, d_, g in brk[:6]) + ("..." if len(brk) > 6 else "")
    rec["n_numbering_gaps"] = int(sum(1 for x in pb if x[4]))
    # (d) missing heavy atoms / placeholders
    nmiss, unk = 0, 0
    for ch_name, rn, nm, names in A["residues"]:
        tmpl = HEAVY_TEMPLATE.get(nm)
        if tmpl is None:
            unk += 1
            continue
        nmiss += len(tmpl - names)
    rec["n_missing_heavy_atoms"] = int(nmiss)
    rec["n_unknown_residues"] = int(unk)
    rec["n_placeholder_atoms"] = int((np.abs(xyz).sum(axis=1) < 1e-6).sum())
    # (e) terminus handling
    chains = list(dict.fromkeys(r[0] for r in A["residues"]))
    oxt = [c for c in chains if any(r[0] == c and "OXT" in r[3] for r in A["residues"])]
    firsts = []
    for c in chains:
        rs = [r for r in A["residues"] if r[0] == c]
        firsts.append(f"{c}:{rs[0][2]}{rs[0][1]}..{rs[-1][2]}{rs[-1][1]}")
    n_tail_contacts = 0
    if np.any(tail):
        tt = cKDTree(xyz[ti[tail]])
        n_tail_contacts = int(sum(len(x) > 0 for x in tt.query_ball_point(xyz[bi], 4.5)))
    rec["n_binder_atoms_contacting_tail"] = n_tail_contacts
    rec["min_pair_in_tail"] = bool(len(ti) and tail[jmin[k]])
    rec["has_oxt"] = ",".join(oxt) if oxt else "none"
    rec["has_hydrogens"] = bool(A["n_hydrogen"] > 0)
    rec["terminus_notes"] = (f"OXT:{rec['has_oxt']}; H:{'yes' if A['n_hydrogen'] else 'no'}; termini {' '.join(firsts)}; "
                              f"binder atoms within 4.5A of TNF tail(1-{tail_max}): {n_tail_contacts}; min pair in tail: {'yes' if rec['min_pair_in_tail'] else 'no'}")
    # flags / gate
    if rec["n_clash_pairs"] > 0:
        flags.append("CLASH")
    if rec["min_cross_chain_heavy_dist_A"] < 2.0:
        flags.append("CROSS_LT2A")
    if rec["min_cross_chain_heavy_dist_A"] < 1.5:
        flags.append("CROSS_LT1P5A")
    if rec["n_peptide_breaks"] > 0:
        flags.append("BREAKS")
    if rec["n_missing_heavy_atoms"] > 0:
        flags.append("MISSING_ATOMS")
    if rec["n_placeholder_atoms"] > 0:
        flags.append("PLACEHOLDER")
    gate = not any(f in flags for f in ("CLASH", "CROSS_LT2A", "BREAKS", "MISSING_ATOMS", "PLACEHOLDER"))
    severe = any(f in flags for f in ("CROSS_LT2A", "BREAKS", "MISSING_ATOMS", "PLACEHOLDER"))
    rec["severity"] = "severe" if severe else ("minor_clash" if "CLASH" in flags else "clean")
    if not oxt:
        flags.append("NO_OXT")
    if A["n_hydrogen"] == 0:
        flags.append("NO_H")
    rec["gate_pass"] = bool(gate)
    rec["flags"] = ";".join(flags)
    return rec


REQUIRED_COLS = ["design_id", "source", "species", "structure", "structure_sha256", "min_cross_chain_heavy_dist_A", "min_dist_excl_tail_A", "n_clash_pairs",
                 "worst_overlap_A", "n_peptide_breaks", "max_cn_A", "n_missing_heavy_atoms", "flags"]
EXTRA_COLS = ["gate_pass", "severity", "min_pair", "min_pair_excl_tail", "n_cross_lt2A", "n_cross_lt1p5A", "n_clash_pairs_excl_tail", "worst_pair", "n_clash_internal",
              "worst_overlap_internal_A", "break_list", "n_numbering_gaps", "n_placeholder_atoms", "n_unknown_residues", "n_binder_atoms_contacting_tail",
              "min_pair_in_tail", "chain_lengths", "terminus_notes", "tool", "mode", "seed", "canonical", "ph_input", "research_set"]


def build_table(out, extra_list=None, include_ph_inputs=True, include_ct=True, quiet=False):
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import structure_index as si
    items = {}                                           # absolute path -> dict
    rs_ids = set(si.research_ids())
    for r in si.research_structures(include_ct=include_ct):
        if not r["exists"]:
            continue
        r = dict(r)
        r.update(ph_input=False, research_set=True)
        items[r["path"]] = r
    if include_ph_inputs:
        for r in si.ph_inputs():
            if not r["exists"]:
                continue
            if r["path"] in items:
                items[r["path"]]["ph_input"] = True
            else:
                r = dict(r)
                r.update(ph_input=True, research_set=r["design_id"] in rs_ids, canonical=True, seed=0)
                items[r["path"]] = r
    # restrained-relaxed structures (scripts/quality/relax_restrained.py): one row per relaxed CIF, source '<source>_relaxed'
    import glob
    for js in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.json")):
        try:
            rj = json.load(open(js))
        except Exception:
            continue
        cif = js[:-5] + ".cif"
        if not os.path.exists(cif) or rj.get("status") != "ok" or rj.get("design_id") not in rs_ids:
            continue
        items[cif] = dict(design_id=rj["design_id"], source=f"{rj['source']}_relaxed", species=rj["species"], path=cif, tool="openmm_relax", mode=rj.get("pose_status", ""),
                          seed="", canonical=True, ph_input=False, research_set=True)
    if extra_list:
        for ln in open(extra_list):
            t = ln.rstrip("\n").split("\t")
            if len(t) >= 4 and t[3] and os.path.exists(t[3]):
                items.setdefault(t[3], dict(design_id=t[0], source=t[1], species=t[2], path=t[3], tool="", mode="", seed="", canonical=True, ph_input=False,
                                            research_set=t[0] in rs_ids))
    rows = []
    for n, (p, r) in enumerate(sorted(items.items(), key=lambda kv: (kv[1]["design_id"], kv[1]["species"], kv[1]["source"], kv[0]))):
        q = analyze_structure(p)
        row = dict(design_id=r["design_id"], source=r["source"], species=r["species"], structure=os.path.relpath(p, PROJ) if p.startswith(PROJ) else p)
        row.update(q)
        row.update(tool=r.get("tool", ""), mode=r.get("mode", ""), seed=r.get("seed", ""), canonical=r.get("canonical", True), ph_input=bool(r.get("ph_input")),
                   research_set=bool(r.get("research_set")))
        rows.append(row)
        if not quiet and n % 50 == 0:
            print(f"  {n}/{len(items)} {r['design_id']} {r['source']} {r['species']}", flush=True)
    df = pd.DataFrame(rows)
    cols = REQUIRED_COLS + [c for c in EXTRA_COLS if c in df.columns]
    df = df[cols + [c for c in df.columns if c not in cols]]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, sep="\t", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("structure")
    c.add_argument("--binder", default="Z")
    c.add_argument("--targets", default="A,B,C")
    c.add_argument("--tail-max", type=int, default=TAIL_MAX)
    t = sub.add_parser("table")
    t.add_argument("--out", default=f"{PROJ}/tables/structure_quality.tsv")
    t.add_argument("--extra", default=None, help="TSV: design_id, source, species, path")
    t.add_argument("--no-ph-inputs", action="store_true")
    t.add_argument("--no-ct", action="store_true", help="skip chains_template (held-out protocol) AF2 structures")
    a = ap.parse_args()
    if a.cmd == "check":
        print(json.dumps(analyze_structure(a.structure, a.binder, tuple(a.targets.split(",")), a.tail_max), indent=1, default=str))
    else:
        df = build_table(a.out, a.extra, not a.no_ph_inputs, not a.no_ct)
        print(f"{len(df)} structures -> {a.out}")
        print(df.groupby("source").agg(n=("design_id", "size"), gate_pass=("gate_pass", "sum")).to_string())


if __name__ == "__main__":
    main()
