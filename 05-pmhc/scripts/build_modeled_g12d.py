#!/usr/bin/env python3
"""Build MODELED G12D targets on free-state WT crystal backbones: peptide position 6 Gly -> Asp, Cbeta placed with ideal geometry from N/CA/C,
CG/OD1/OD2 left ABSENT (unresolved).  Everything else is the experimental WT coordinates.  Output: data/processed/modeled/<name>.cif + modeled_states.json
(every file carries `modeled: true`; none of these is ever labelled experimental).

    build_modeled_g12d.py --src WT_7OW3_c1 --name G12Dm_7OW3_c1
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np, gemmi
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--name", required=True); a = ap.parse_args()
man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())
assert man["states"][a.src]["peptide_state"] == "WT", "source must be a WT state"
st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{a.src}.cif")); st.setup_entities()
pep = st[0]["C"]
r6 = [r for r in pep if r.seqid.num == 6]
assert r6 and r6[0].name == "GLY", "source has no resolved Gly6 (use a copy with all peptide residues)"
r = r6[0]
N, CA, C = (np.array(r.find_atom(n, "*").pos.tolist()) for n in ("N", "CA", "C"))
b, c = CA - N, C - CA; aa = np.cross(b, c)
CB = -0.58273431 * aa + 0.56802827 * b - 0.54067466 * c + CA      # standard ideal-geometry Cbeta (Rosetta / AlphaFold convention)
r.name = "ASP"
cb = gemmi.Atom(); cb.name = "CB"; cb.element = gemmi.Element("C"); cb.pos = gemmi.Position(*CB); cb.occ = 1.0; cb.b_iso = r.find_atom("CA", "*").b_iso
r.add_atom(cb)
g12d = man["assay_construct"]["PEPTIDE_G12D"]["sequence"]
for e in st.entities:
    if e.name == "PEPTIDE":
        e.full_sequence = list(gemmi.expand_one_letter_sequence(g12d, gemmi.ResidueKind.AA))
st.setup_entities(); st.assign_label_seq_id(force=True)
out = ROOT / "data/processed/modeled"; out.mkdir(parents=True, exist_ok=True)
fp = out / f"{a.name}.cif"; tmp = fp.with_suffix(".tmp"); st.make_mmcif_document().write_file(str(tmp)); tmp.replace(fp)
reg = out / "modeled_states.json"; d = json.loads(reg.read_text()) if reg.exists() else {}
d[a.name] = dict(modeled=True, source_state=a.src, edit="peptide position 6 Gly->Asp; CB placed (ideal geometry); CG/OD1/OD2 absent", path=str(fp.relative_to(ROOT)), sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),
                 peptide_sequence=g12d, cb_dist_to_arg114_NH=None)
# sanity: the modelled Cbeta must not clash with HLA/b2m (min distance to any non-peptide heavy atom)
ns = gemmi.NeighborSearch(st[0], st.cell, 5).populate()
near = [gemmi.Position(*CB).dist(m.to_cra(st[0]).atom.pos) for m in ns.find_atoms(gemmi.Position(*CB), "\0", radius=4.0) if m.to_cra(st[0]).chain.name in ("A", "B")]
d[a.name]["cb_min_dist_to_hla_b2m"] = round(float(min(near)), 2) if near else ">4.0 (exposed)"
dmin = min(near) if near else float("nan")
reg.write_text(json.dumps(d, indent=1)); print(a.name, "written; Cb min distance to HLA/b2m:", d[a.name]["cb_min_dist_to_hla_b2m"])
