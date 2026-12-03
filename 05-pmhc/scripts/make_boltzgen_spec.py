#!/usr/bin/env python3
"""Write a BoltzGen design spec + provenance for a pMHC target file.

    make_boltzgen_spec.py --target <cif with chains A=HLA,B=B2M,C=peptide> --out-dir runs/<id>/input --mechanism direct|groove \
        --length 60..100 [--pep-pos 4 5 6 7 8] [--groove-cutoff 4.5] [--no-alpha3] [--target-name label]

Chain roles are re-identified from SEQUENCES in the target file and must be A=HLA, B=B2M, C=peptide (BoltzGen indexes chains/residues by label ids
of the file it reads; processed states and predicted-conformer files in this campaign use label_seq_id == assay-construct position).
  direct : binding = the listed peptide positions only (default 4..8, the TCR-facing centre); beta2m not_binding.
  groove : binding = peptide positions + every HLA residue with a heavy atom within --groove-cutoff of those peptide positions IN THIS TARGET FILE
           (so the epitope follows the conformer); beta2m not_binding.
  --no-alpha3 additionally marks HLA residues 182..275 (alpha3 domain) not_binding.
The designed chain is `D`.  Output: spec.yaml, target.cif (copy), provenance.json (target sha256, epitope residues, parameters).
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, gemmi
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C

ap = argparse.ArgumentParser()
ap.add_argument("--target", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--mechanism", choices=["direct", "groove"], required=True)
ap.add_argument("--length", default="60..100"); ap.add_argument("--pep-pos", type=int, nargs="+", default=[4, 5, 6, 7, 8])
ap.add_argument("--groove-cutoff", type=float, default=4.5); ap.add_argument("--no-alpha3", action="store_true"); ap.add_argument("--target-name", default="")
a = ap.parse_args()
tgt = Path(a.target); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
st = gemmi.read_structure(str(tgt)); m = st[0]
seqs = C.entity_sequences(tgt)      # full SEQRES/entity sequences (a state with unresolved residues still carries the complete construct)
man = C.load_manifest()["assay_construct"]
assert seqs.get("C") in (man["PEPTIDE_G12D"]["sequence"], man["PEPTIDE_WT"]["sequence"]), f"chain C is not the peptide: {seqs.get('C')}"
assert C._ungapped_identity(seqs["A"], man["HLA"]["sequence"]) > 0.95 and C._ungapped_identity(seqs["B"], man["B2M"]["sequence"]) > 0.95, "chains A/B are not HLA/B2M"
ns = gemmi.NeighborSearch(m, st.cell, 5).populate()
hla_res = set()
if a.mechanism == "groove":
    for r in m["C"]:
        if r.seqid.num in a.pep_pos:
            for at in r:
                for mk in ns.find_atoms(at.pos, "\0", radius=a.groove_cutoff):
                    cra = mk.to_cra(m)
                    if cra.chain.name == "A" and at.pos.dist(cra.atom.pos) <= a.groove_cutoff:
                        hla_res.add(cra.residue.seqid.num)
def rng(xs):
    xs = sorted(xs); parts, s = [], xs[0]
    for p, q in zip(xs, xs[1:] + [None]):
        if q != p + 1:
            parts.append(str(s) if s == p else f"{s}..{p}"); s = q
    return ",".join(parts)
# binding_types: one entry per chain (BoltzGen accepts a chain once), built structurally and serialised -- no string patching
bt = [("C", {"binding": rng(a.pep_pos)})]
a_entry = {}
if hla_res:
    a_entry["binding"] = rng(hla_res)
if a.no_alpha3:
    a_entry["not_binding"] = "182..275"
if a_entry:
    bt.append(("A", a_entry))
bt.append(("B", {"not_binding": '"all"'}))
lines = ["entities:", "  - protein:", "      id: D", f"      sequence: {a.length}", "  - file:", "      path: target.cif", "      include:",
         "        - chain:", "            id: A", "        - chain:", "            id: B", "        - chain:", "            id: C", "      binding_types:"]
for ch, ent in bt:
    lines += ["        - chain:", f"            id: {ch}"] + [f"            {k}: {v}" for k, v in ent.items()]
spec = "\n".join(lines) + "\n"
(out / "spec.yaml").write_text(spec)
shutil.copyfile(tgt, out / "target.cif")
prov = dict(target_source=str(tgt), target_sha256=hashlib.sha256(tgt.read_bytes()).hexdigest(), target_name=a.target_name or tgt.stem, mechanism=a.mechanism, length=a.length,
            peptide_binding_positions=a.pep_pos, hla_binding_residues=sorted(hla_res), hla_binding_rule=(f"HLA residues with a heavy atom <= {a.groove_cutoff} A of peptide positions {a.pep_pos} in the target file" if hla_res else "none"),
            beta2m="not_binding all", alpha3_not_binding=a.no_alpha3, numbering="label_seq_id == assay-construct position",
            peptide_sequence=seqs["C"], spec_sha256=hashlib.sha256(spec.encode()).hexdigest())
(out / "provenance.json").write_text(json.dumps(prov, indent=1))
print(spec); print("HLA binding residues:", rng(hla_res) if hla_res else "-")
