#!/usr/bin/env python
"""Step 06b: TNF-FAMILY REFERENCE ONLY - TNFR1 / lymphotoxin-alpha (TNF-beta, UniProt P01374) complex 1TNR.

1TNR is NOT a TNF-alpha complex (entity 1 maps to P01374).  It is analysed separately, with the same contact (4.5 A) and dSASA (probe 1.4 A) criteria,
only to (a) document the classical TNFR1 footprint and (b) test whether the structure-derived TNF-alpha/TNFR1 footprints are consistent with it.
LT-alpha residues are reported in the PDB (auth) numbering of 1TNR; the TNF-alpha-equivalent position comes from a STRUCTURE-based alignment
(Calpha superposition on 1TNF chain A + dynamic-programming alignment on Calpha distances), not from sequence identity (about 30 %).
These rows are never merged into epitope_residues_by_complex.tsv and never counted as TNF-alpha evidence.
Output: references/epitope_sets/epitope_residues_TNF_family_reference_1TNR.tsv
"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import gemmi
import tnf_lib as L

EP = f"{L.PROJ}/references/epitope_sets"
st = gemmi.read_structure(f"{L.RAW}/1TNR.cif"); st.setup_entities()
asm = next(a for a in st.assemblies if a.name == "1")
cx = L.build_complex(st, L.assembly_copies(asm), {"A"})
units = list(cx.units)
lta = [u for u, d in cx.units.items() if d["kind"] == "tnf"]       # LT-alpha protomers (copies of chain A)
rec = [u for u, d in cx.units.items() if d["kind"] == "binder_poly"]  # TNFR1 copies (chain R)
print("LTa protomers", lta, "TNFR1 copies", rec)

# ------------------------------------------------------------------ structure-based mapping LT-alpha chain A -> TNF-alpha mature numbering
chA = next(c for c in st[0] if c.name == "A")
lres = [r for r in chA.get_polymer() if r.find_atom("CA", "*") is not None]
lseq = "".join(L.one_letter(r.name) for r in lres)
lxyz = np.array([[r.find_atom("CA", "*").pos.x, r.find_atom("CA", "*").pos.y, r.find_atom("CA", "*").pos.z] for r in lres])
ref = gemmi.read_structure(L.REF_1TNF_PDB)
tres = [r for r in ref[0]["A"] if r.find_atom("CA", "*") is not None]
txyz = np.array([[r.find_atom("CA", "*").pos.x, r.find_atom("CA", "*").pos.y, r.find_atom("CA", "*").pos.z] for r in tres])
tmat = [r.seqid.num for r in tres]                     # mature numbering == auth numbering of 1TNF

# step 1: sequence alignment seeds the superposition
mp, _ = L.aligned_index_map(L.HUMAN_OFFICIAL, lseq, L.make_aligner(end_gap_free=True))
tidx = {m: i for i, m in enumerate(tmat)}
pairs = [(qi, tidx[ti + 1]) for qi, ti in mp.items() if (ti + 1) in tidx]
# step 2-4: iterate superposition <-> distance-based DP alignment
def nw(dmat, gap=-0.6):
    n, m = dmat.shape
    s = 2.0 / (1.0 + (dmat / 3.5) ** 2) - 0.6
    H = np.zeros((n + 1, m + 1)); T = np.zeros((n + 1, m + 1), dtype=int)
    H[:, 0] = np.arange(n + 1) * gap; H[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = [H[i - 1, j - 1] + s[i - 1, j - 1], H[i - 1, j] + gap, H[i, j - 1] + gap]
            k = int(np.argmax(c)); H[i, j] = c[k]; T[i, j] = k
    i, j = n, m; out = []
    while i > 0 and j > 0:
        if T[i, j] == 0:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif T[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]
for it in range(4):
    P = np.array([lxyz[a] for a, b in pairs]); Q = np.array([txyz[b] for a, b in pairs])
    R, t, rmsd, n = L.superpose_pruned(P, Q, cycles=5, cutoff=3.5)
    X = lxyz @ R.T + t
    dmat = np.linalg.norm(X[:, None, :] - txyz[None, :, :], axis=2)
    new = nw(dmat)
    pairs = [(a, b) for a, b in new if dmat[a, b] <= 4.0]
    print(f"iter {it}: pruned CA rmsd {rmsd:.2f} A over {n}; aligned pairs within 4 A: {len(pairs)}")
ltalpha_to_tnf = {}
for a, b in pairs:
    ltalpha_to_tnf[(lres[a].seqid.num, lres[a].seqid.icode.strip())] = (tmat[b], float(dmat[a, b]))
seq_ident = sum(1 for a, b in pairs if lseq[a] == L.HUMAN_OFFICIAL[tmat[b] - 1]) / max(1, len(pairs))
print(f"structure-based alignment: {len(pairs)} LTa residues mapped, sequence identity over mapped pairs {seq_ident:.2f}")

# ------------------------------------------------------------------ interface analysis (same criteria as step 06)
T = L.atoms_of_kind(cx, "tnf")
sasa_alone = L.sasa_per_atom(cx, T); alone = L.residue_sums(cx, T, sasa_alone)
rows = []
for ru in rec:
    B = L.unit_atom_idx(cx, [ru])
    rc = L.residue_contacts(cx, T, B, 4.5, 8.0)
    inc = np.concatenate([T, B]); sw = L.sasa_per_atom(cx, inc, compute_idx=T)
    withb = L.residue_sums(cx, inc[:len(T)], sw[:len(T)])
    prot = collections.defaultdict(float)
    sel = []
    for r in sorted(set(alone) | set(rc)):
        md, npairs, partners, nearest = rc.get(r, (None, 0, set(), ""))
        dS = alone.get(r, 0.0) - withb.get(r, alone.get(r, 0.0))
        if (md is not None and md <= 4.5) or dS >= 1.0:
            sel.append((r, md, npairs, partners, dS)); prot[cx.res_keys[r][0]] += max(dS, 0.0)
    order = sorted(prot, key=lambda u: -prot[u]); tot = sum(prot.values())
    for r, md, npairs, partners, dS in sel:
        uid, resnum, icode, resname = cx.res_keys[r]
        u = order.index(uid)
        role = "primary" if u == 0 else ("secondary" if prot[uid] >= 50 and prot[uid] / tot >= 0.2 else "minor")
        eq = ltalpha_to_tnf.get((resnum, icode))
        contact = md is not None and md <= 4.5; buried = dS >= 1.0
        rows.append(dict(pdb_id="1TNR", family_note="LYMPHOTOXIN-ALPHA (TNF-beta, P01374) - NOT TNF-alpha - reference only",
                         binder_class="receptor (TNFR1, TNF-family reference)", binder_instance=ru, ltalpha_instance=uid, ltalpha_chain="A",
                         protomer_role=role, ltalpha_auth_resnum_1TNR=resnum, ltalpha_ins_code=icode, ltalpha_residue=resname,
                         tnfalpha_equivalent_mature_position=(eq[0] if eq else ""), tnfalpha_equivalent_residue=(L.HUMAN_OFFICIAL[eq[0] - 1] if eq else ""),
                         structural_CA_distance_A=(round(eq[1], 2) if eq else ""), min_dist_A=("" if md is None else round(float(md), 2)),
                         dSASA_A2=round(float(dS), 1), n_contacts=int(npairs), interface_partner_chain=",".join(sorted(partners)),
                         epitope_class=("both" if contact and buried else "contact_only" if contact else "dSASA_only"),
                         binder_total_dSASA_A2=round(tot, 1)))
df = pd.DataFrame(rows)
df.to_csv(f"{EP}/epitope_residues_TNF_family_reference_1TNR.tsv", sep="\t", index=False)
print("rows", len(df), "; TNFR1 buried area on LTa per receptor copy:", sorted(set(df.binder_total_dSASA_A2)))

# ------------------------------------------------------------------ consistency with TNF-alpha/TNFR1 structures
fx = pd.read_csv(f"{EP}/functional_epitope_residues_human_mature.tsv", sep="\t", keep_default_na=False)
tnfr1 = set(fx[fx.n_TNFR1_structures_core.str.split("/").str[0].astype(int) >= 2].human_mature_position)
tnfr1_any = set(fx[fx.n_TNFR1_structures_core.str.split("/").str[0].astype(int) >= 1].human_mature_position)
core1 = df[(df.epitope_class == "both") & (df.tnfalpha_equivalent_mature_position != "")]
eqpos = {int(x) for x in core1.tnfalpha_equivalent_mature_position}
unm = df[(df.epitope_class == "both") & (df.tnfalpha_equivalent_mature_position == "")]
rep = dict(n_ltalpha_core_residues_mapped=len(eqpos), n_ltalpha_core_residues_unmapped=len({(r.ltalpha_auth_resnum_1TNR) for r in unm.itertuples()}),
           n_of_mapped_in_TNFalpha_TNFR1_consensus_ge2of3=len(eqpos & tnfr1), n_of_mapped_in_TNFalpha_TNFR1_any=len(eqpos & tnfr1_any),
           tnfalpha_TNFR1_consensus_size=len(tnfr1), tnfalpha_TNFR1_consensus_recovered_by_ltalpha_equivalents=len(tnfr1 & eqpos),
           mapped_positions=sorted(eqpos), not_in_tnfalpha_tnfr1_any=sorted(eqpos - tnfr1_any))
json.dump(rep, open(f"{EP}/epitope_residues_TNF_family_reference_1TNR.summary.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
