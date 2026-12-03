#!/usr/bin/env python3
"""BoltzGen `protein-redesign` spec for a binder inside its Boltz-2 G12D complex: redesign ONLY binder residues near peptide position 6 (and neighbours), keep everything else.
    make_redesign_spec.py --complex model.cif --out-dir DIR [--radius 7.0] [--max-res 14] [--pep-positions 5 6 7]
Chains of the Boltz-2 complex are A=HLA(281), B=beta2m(99), C=peptide(10), D=binder (checked from sequences).  Designable binder residues = those with any heavy atom
within --radius of the Asp6 side chain (CG/OD1/OD2) or of backbone atoms of the other listed peptide positions, closest first, at most --max-res.
This is a SELF-BUILT loop ingredient: BoltzGen redesigns sequence/structure of the masked residues but has no WT-negative objective; WT/peptide-free selection happens afterwards
with Boltz-2 (scripts/boltz2_predict_pmhc.py) and every child carries parent_id.  Outputs: spec.yaml, complex.cif (copy), provenance.json."""
import argparse, json, hashlib, shutil, sys
from pathlib import Path
import numpy as np, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C
ap = argparse.ArgumentParser(); ap.add_argument("--complex", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--radius", type=float, default=7.0); ap.add_argument("--max-res", type=int, default=14); ap.add_argument("--pep-positions", type=int, nargs="+", default=[5, 6, 7])
a = ap.parse_args()
cif = Path(a.complex); st = gemmi.read_structure(str(cif)); m = st[0]
ident = C.structure_roles(cif); role = {x: c for c, x in ident.items()}
assert (role["HLA"], role["B2M"], role["PEPTIDE"], role["BINDER"]) == ("A", "B", "C", "D"), f"unexpected chain letters {role}"
assert not C.check_target_integrity(cif, "G12D"), C.check_target_integrity(cif, "G12D")
pep = {r.seqid.num: r for r in m["C"]}
probe = []
for pos in a.pep_positions:
    r = pep[pos]
    for at in r:
        if pos == 6 and at.name in ("CG", "OD1", "OD2"): probe.append(at.pos)          # Asp6 side chain
        elif pos != 6 and at.name in ("N", "CA", "C", "O"): probe.append(at.pos)
assert any(True for _ in probe) and pep[6].name == "ASP", "peptide position 6 must be Asp with side-chain atoms in the complex"
dist = {}
for r in m["D"]:
    best = min((at.pos.dist(p) for at in r for p in probe), default=99)
    if best <= a.radius: dist[r.seqid.num] = best
des = sorted(sorted(dist, key=lambda k: dist[k])[:a.max_res])
def rng(xs):
    parts, s = [], xs[0]
    for p, q in zip(xs, xs[1:] + [None]):
        if q != p + 1: parts.append(str(s) if s == p else f"{s}..{p}"); s = q
    return ",".join(parts)
spec = "\n".join(["entities:", "  - file:", "      path: complex.cif", "      include:", "        - chain:", "            id: A", "        - chain:", "            id: B", "        - chain:", "            id: C",
                  "        - chain:", "            id: D", "      design:", "        - chain:", "            id: D", f"            res_index: {rng(des)}"]) + "\n"
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); (out / "spec.yaml").write_text(spec); shutil.copyfile(cif, out / "complex.cif")
seqD = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in m["D"])
(out / "provenance.json").write_text(json.dumps(dict(parent_complex=str(cif), parent_complex_sha256=hashlib.sha256(cif.read_bytes()).hexdigest(), parent_binder_sequence=seqD, design_residues=des,
    nearest_distance_A={k: round(dist[k], 2) for k in des}, radius=a.radius, pep_positions=a.pep_positions, protocol="protein-redesign", note="self-built generate->WT-screen->redesign loop; BoltzGen has no negative-state objective"), indent=1))
print(f"design residues (n={len(des)}): {rng(des)}  | binder residues within {a.radius} A: {len(dist)} of {len(seqD)}")
