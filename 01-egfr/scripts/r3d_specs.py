"""Write BoltzGen motif-scaffolding specs for docked poses (round2/tierD/docked/best.tsv rows) in several topologies.
usage: python r3d_specs.py <pose_pdb> <name> <topology> <outdir>      topology: C3 (motif + loop-helix-loop-helix), NC (helix-loop + motif + loop-helix), C2 (motif + loop-helix), NC_u (as NC with helix segments unspecified)"""
import sys, os
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3d_motif as M
TOPO = {   # list of (side, n_res, secondary_structure) in sequence order along the chain; N-side items listed from the motif outward are reversed below
    "C3": [("C", "3..5", "UNSPECIFIED"), ("C", "16..22", "HELIX"), ("C", "3..5", "UNSPECIFIED"), ("C", "16..22", "HELIX")],
    "NC": [("N", "16..22", "HELIX"), ("N", "3..5", "UNSPECIFIED"), ("C", "3..5", "UNSPECIFIED"), ("C", "16..22", "HELIX")],
    "NC_u": [("N", "16..22", "UNSPECIFIED"), ("N", "3..5", "UNSPECIFIED"), ("C", "3..5", "UNSPECIFIED"), ("C", "16..22", "UNSPECIFIED")],
    "NC_u_h": None,
    "C2": [("C", "3..5", "UNSPECIFIED"), ("C", "20..28", "HELIX")],
    "N2": [("N", "20..28", "HELIX"), ("N", "3..5", "UNSPECIFIED")],
}
def hints(pose_pdb, lo=5.0, hi=9.0, k=6):
    """target residues just beyond the docked helix (min heavy-atom distance lo..hi A): label_seq_id = mature number - 305; used as binding_types so the inserted helices add contacts around the helix."""
    import numpy as np
    from Bio import PDB
    m = PDB.PDBParser(QUIET=True).get_structure("x", pose_pdb)[0]
    bx = np.array([a.coord for r in m["B"] for a in r if a.element != "H"])
    import r2_geom as G
    gx = np.array([a.coord for a, _ in G.glyc]); full = {r.id[1]: r for r in G.full}          # 6ARU frame; the docked pdb numbers chain A 1..179 (= mature - 305)
    out = []
    for r in m["A"]:
        if r.id[0] != " ": continue
        d = min(np.linalg.norm(bx - a.coord, axis=1).min() for a in r if a.element != "H")
        dg = min(np.linalg.norm(gx - a.coord, axis=1).min() for a in full[r.id[1] + 305])
        if lo <= d <= hi and dg > 9.0 and r.get_resname() not in ("GLY", "PRO", "CYS"): out.append((d, r.id[1]))
    return [i for _, i in sorted(out)[:k]]

def spec_text(motif_pdb, L, design_pos, topo, name, total=(54, 80), hint=None):
    topo = {"NC_u_h": "NC_u"}.get(topo, topo); ins = ""
    for side, n, ss in TOPO[topo]:
        ins += f"        - insertion:\n            id: B\n            res_index: {1 if side == 'N' else L + 1}\n            num_residues: {n}\n            secondary_structure: {ss}\n"
    des = ",".join(map(str, design_pos))
    bt = f"      binding_types:\n        - chain:\n            id: A\n            binding: {','.join(map(str, sorted(hint)))}\n" if hint else ""
    return f"""# BoltzGen motif scaffolding ({topo}): docked His helix {name} fixed with EGFR D3 (structure group 1); designed residues = helix positions not touching the target + inserted segments.
entities:
  - file:
      path: {motif_pdb}
      include:
        - chain:
            id: A
        - chain:
            id: B
      design:
        - chain:
            id: B
            res_index: {des}
      design_insertions:
{ins}{bt}constraints:
  - total_len:
      min: {179 + total[0]}
      max: {179 + total[1]}
"""
if __name__ == "__main__":
    pose, name, topo, outd = sys.argv[1:5]; os.makedirs(outd, exist_ok=True)
    mp = f"{outd}/{name}_motif.pdb"; L, his, design, seq = M.make_motif(pose, mp)
    hint = hints(pose) if topo.endswith("_h") else None
    open(f"{outd}/{name}_{topo}.yaml", "w").write(spec_text(os.path.abspath(mp), L, design, topo.replace("_h", ""), name, hint=hint)); print(name, topo, L, his, design, seq, "hints", hint)
