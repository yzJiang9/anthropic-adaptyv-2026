"""Build chain A (target) / chain B (His-containing partner) calibration complexes from raw RCSB PDB files.
Protein ATOM records only (waters, ligands, ions, glycans dropped), first altloc, residues renumbered 1..N within each output chain,
TER inserted at segment boundaries / chain gaps. Variable domains cropped to Fv where noted. Writes <id>_AB.pdb and <id>_AB.map.json
(new number -> source chain/number/resname) into round2/calib/.
usage: python build_calib.py            (module env needed for Biopython)"""
import os, re, json, warnings, numpy as np
warnings.filterwarnings("ignore")
from Bio import PDB
from Bio.SeqUtils import seq1

D = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib"
BB = ("N", "CA", "C", "O")

def residues(model, cid):
    return [r for r in model[cid] if r.id[0] == " " and all(a in r for a in ("N", "CA", "C"))]

def crop_fv(res, kind):
    """keep only the variable domain: VH ends ...WGxGTxVTVSS, VL ends ...FGxGTkvEIK / LTVL."""
    s = "".join(seq1(r.get_resname()) for r in res)
    pat = r"WG.GT.{1,4}TVS[SA]" if kind == "VH" else r"FG.GT.{1,3}(?:[LV]E[IL]K|LTVL)"
    m = re.search(pat, s)
    assert m, (kind, s)
    return res[:m.end()]

def fmt(atom, serial, resname, chain, resi):
    el = (atom.element or atom.get_id()[0]).strip().rjust(2)
    nm = atom.fullname
    if len(nm) < 4 and not nm.startswith(" "): nm = " " + nm
    nm = nm[:4].ljust(4)
    x, y, z = atom.coord
    return "ATOM  %5d %4s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n" % (serial, nm, resname, chain, resi, x, y, z, 1.00, atom.get_bfactor(), el)

def write_complex(out, A_segs, B_segs, mutate=None):
    """A_segs/B_segs: lists of residue lists. mutate: {(chain,new_resnum): ('THR','ALA')} (side chain truncated to CB)."""
    lines, mp, serial = [], {"A": [], "B": []}, 0
    for cid, segs in (("A", A_segs), ("B", B_segs)):
        n = 0
        for seg in segs:
            prev = None
            for r in seg:
                if prev is not None:
                    gap = np.linalg.norm(prev["C"].coord - r["N"].coord)
                    if gap > 2.2: lines.append("TER\n")
                n += 1; rn = r.get_resname(); atoms = list(r)
                if mutate and (cid, n) in mutate:
                    old, new = mutate[(cid, n)]; assert rn == old, (rn, old)
                    rn = new; atoms = [a for a in atoms if a.get_id() in BB + ("CB",)]
                mp[cid].append((n, r.get_parent().id, r.id[1], r.id[2].strip(), rn))
                for a in atoms:
                    serial += 1; lines.append(fmt(a, serial, rn, cid, n))
                prev = r
            lines.append("TER\n")
    lines.append("END\n")
    open(out, "w").writelines(lines)
    return mp

# spec: id -> (source, A segments, B segments); segment = (chain, crop) crop in {None,'VH','VL'}
S = lambda c, k=None: (c, k)
SPEC = {
 # ---- positives, acid-strengthened (expect ddG_pH < 0), B = His-bearing partner
 "4N0U_Fc":      ("4N0U", [S("A"), S("B")], [S("E")]),
 "1I1A_Fc":      ("1I1A", [S("A"), S("B")], [S("C")]),
 "1FRT_Fc":      ("1FRT", [S("A"), S("B")], [S("C")]),
 "4N0U_HSA":     ("4N0U", [S("A"), S("B")], [S("D")]),
 "4N0F_HSA":     ("4N0F", [S("A"), S("B")], [S("D")]),
 "4N0F_HSAc2":   ("4N0F", [S("K"), S("L")], [S("M")]),
 "4N0F_FcRn":    ("4N0F", [S("D")], [S("A"), S("B")]),
 "4K71_HSA":     ("4K71", [S("B"), S("C")], [S("A")]),
 "4K71_HSAc2":   ("4K71", [S("E"), S("F")], [S("D")]),
 "4K71_FcRn":    ("4K71", [S("A")], [S("B"), S("C")]),
 "7WN8_BC31M5":  ("7WN8", [S("A")], [S("L", "VL"), S("H", "VH")]),
 "7WN8_BC31M5c2": ("7WN8", [S("C")], [S("Q", "VL"), S("P", "VH")]),
 "7WN8_BC31M4mod": ("7WN8", [S("A")], [S("L", "VL"), S("H", "VH")]),     # + HCDR3 T108A (IMGT) modelled
 "3BPS_EGFA":    ("3BPS", [S("A"), S("P")], [S("E")]),
 # ---- positives, wrong direction (pH-dependent, binding weaker when His protonated; expect ddG_pH > 0)
 "5B71_Fv":      ("5B71", [S("E")], [S("A", "VL"), S("B", "VH")]),
 "5B71_C5":      ("5B71", [S("A", "VL"), S("B", "VH")], [S("E")]),
 "5B71_Fvc2":    ("5B71", [S("F")], [S("C", "VL"), S("D", "VH")]),
 "5B71_C5c2":    ("5B71", [S("C", "VL"), S("D", "VH")], [S("F")]),
 "1BRS_barnase": ("1BRS", [S("D")], [S("A")]),
 "1BRS_barnasec2": ("1BRS", [S("E")], [S("B")]),
 # ---- neutral / negative controls, no interface His (script returns blank for these)
 "3HFL_HyHEL10_HEL": ("3HFL", [S("Y")], [S("L", "VL"), S("H", "VH")]),
 "1YQV_HyHEL5_HEL": ("1YQV", [S("Y")], [S("L", "VL"), S("H", "VH")]),   # replaces obsolete 3HFL (HyHEL-10)
 "1ZVH_VHH_HEL": ("1ZVH", [S("L")], [S("A")]),
 "5IWL_5F9_CD47": ("5IWL", [S("D")], [S("A"), S("B")]),
 "1EMV_E9_Im9":  ("1EMV", [S("A")], [S("B")]),
 "1GRN_Cdc42_GAP": ("1GRN", [S("B")], [S("A")]),
 "1GCQ_SH3_SH3": ("1GCQ", [S("C")], [S("A")]),
 "4G0N_RBD_Ras": ("4G0N", [S("A")], [S("B")]),
 "1VFB_HEL_D13": ("1VFB", [S("A", "VL"), S("B", "VH")], [S("C")]),
 # ---- His-containing controls with weaker / no pH data (see CALIBRATION.md for the evidence level)
 "1ACB_chymotrypsin_eglin": ("1ACB", [S("I")], [S("E")]),
 "1L6X_Fc_ZprotA": ("1L6X", [S("B")], [S("A")]),
 "1FC2_Fc_ProtA": ("1FC2", [S("C")], [S("D")]),
 "7Q15_Fc_MSTHN": ("7Q15", [S("A"), S("B")], [S("E")]),
 "4G0N_Ras_RBD": ("4G0N", [S("B")], [S("A")]),
 "1VFB_D13_HEL": ("1VFB", [S("C")], [S("A", "VL"), S("B", "VH")]),
}

def build(i):
    src, A, B = SPEC[i]
    m = PDB.PDBParser(QUIET=True).get_structure("x", f"{D}/raw/{src}.pdb")[0]
    def segs(lst):
        out = []
        for c, k in lst:
            r = residues(m, c)
            out.append(crop_fv(r, k) if k else r)
        return out
    As, Bs = segs(A), segs(B)
    mut = None
    if i == "7WN8_BC31M4mod":
        h = Bs[1]; s = "".join(seq1(r.get_resname()) for r in h)
        k = s.index("CARGTVYFDY") + 4                 # IMGT T108 = Thr in ARG-T-VYFDY
        assert h[k].get_resname() == "THR"
        mut = {("B", len(Bs[0]) + k + 1): ("THR", "ALA")}
    out = f"{D}/{i}_AB.pdb"
    mp = write_complex(out, As, Bs, mut)
    json.dump(mp, open(f"{D}/{i}_AB.map.json", "w"))
    nA, nB = len(mp["A"]), len(mp["B"])
    hisB = [(n, c, o, rn) for n, c, o, ic, rn in mp["B"] if rn == "HIS"]
    print(f"{i:28s} src={src} A={nA:4d} B={nB:4d} His(B)={len(hisB)}", flush=True)

if __name__ == "__main__":
    for i in SPEC: build(i)
