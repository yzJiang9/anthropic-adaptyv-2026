#!/usr/bin/env python3
"""Binder knockout variants from the G12D Boltz-2 poses.   make_ablation_binders.py --binders ... --posneg ... --out-dir runs/E1a_ko [--n 6]
koPEP : the N binder residues that contact the peptide (<= 5 A) in the largest fraction of the binder's G12D models (ties by index; residues already Ala/Gly skipped) -> Ala
koCTL : N residues that never contact ANY target chain in any of those models (random, fixed by the binder name hash; no Cys, no Ala/Gly) -> Ala   (generic-destabilisation control)
Writes binders.tsv (name, sequence) and binders_provenance.tsv (parent, variant, mutations, contact frequencies)."""
import argparse, hashlib, random, sys
from pathlib import Path
import pandas as pd, gemmi
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C
ap = argparse.ArgumentParser(); ap.add_argument("--binders", nargs="+", required=True); ap.add_argument("--posneg", nargs="+", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--n", type=int, default=6); ap.add_argument("--template", default="none")
a = ap.parse_args()
d = pd.concat([pd.read_csv(p, sep="\t") for p in a.posneg], ignore_index=True)
d = d[(d.state == "G12D") & (d.template_mode == a.template) & d.binder.isin(a.binders) & d.status.isin(["ok", "ok_partial"])]
prov = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(ROOT.glob("runs/*/binders_provenance.tsv"))], ignore_index=True).drop_duplicates("name").set_index("name")
rows, pr = [], []
for b, g in d.groupby("binder"):
    seq = prov.loc[b, "sequence"]; n = 0; pep = {}; anyc = {}
    for _, r in g.iterrows():
        cif = Path(r["cif"]); cif = cif if cif.is_absolute() else ROOT / cif
        ident = C.structure_roles(cif); bch = [c for c, x in ident.items() if x == "BINDER"][0]; role = {x: c for c, x in ident.items()}
        st = gemmi.read_structure(str(cif)); m = st[0]; ns = gemmi.NeighborSearch(m, st.cell, 5).populate(); n += 1
        sp, sa = set(), set()
        for res in m[bch]:
            for at in res:
                for mk in ns.find_atoms(at.pos, "\0", radius=5.0):
                    cn = mk.to_cra(m).chain.name
                    if cn in (role["PEPTIDE"], role["HLA"], role["B2M"]): sa.add(res.seqid.num)
                    if cn == role["PEPTIDE"]: sp.add(res.seqid.num)
        for x in sp: pep[x] = pep.get(x, 0) + 1
        for x in sa: anyc[x] = anyc.get(x, 0) + 1
    assert seq == "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in gemmi.read_structure(str(ROOT / (g.iloc[0]["cif"])) if not Path(g.iloc[0]["cif"]).is_absolute() else g.iloc[0]["cif"])[0][[c for c, x in C.structure_roles(ROOT / g.iloc[0]["cif"]).items() if x == "BINDER"][0]]), f"{b}: provenance sequence != modelled binder"
    order = sorted(pep, key=lambda x: (-pep[x], x)); ko = [x for x in order if seq[x - 1] not in "AG"][:a.n]
    never = [i for i in range(1, len(seq) + 1) if i not in anyc and seq[i - 1] not in "ACG"]
    rnd = random.Random(int(hashlib.sha256(b.encode()).hexdigest()[:8], 16)); ctl = sorted(rnd.sample(never, min(a.n, len(never))))
    def mut(pos): s = list(seq); [s.__setitem__(i - 1, "A") for i in pos]; return "".join(s)
    for var, pos in (("koPEP", ko), ("koCTL", ctl)):
        rows.append(dict(name=f"{b}_{var}", sequence=mut(pos)))
        pr.append(dict(name=f"{b}_{var}", parent=b, variant=var, positions=",".join(map(str, pos)), mutations=",".join(f"{seq[i-1]}{i}A" for i in pos),
                       peptide_contact_freq=",".join(f"{i}:{pep.get(i, 0) / n:.2f}" for i in pos), n_models=n, n_never_contacting=len(never), sequence=mut(pos)))
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "binders.tsv", sep="\t", index=False); pd.DataFrame(pr).to_csv(out / "binders_provenance.tsv", sep="\t", index=False)
print(pd.DataFrame(pr)[["name", "mutations", "peptide_contact_freq", "n_never_contacting"]].to_string(index=False, max_colwidth=60))
