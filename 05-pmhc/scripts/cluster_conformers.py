#!/usr/bin/env python3
"""Cluster pMHC-only models (Boltz-2 predictions, R003) and the experimental crystal states by CENTRAL-PEPTIDE conformation.

    cluster_conformers.py --run runs/R003_conformers/boltz2 --out analysis/conformer_clusters_R003.tsv [--thr 1.0]

Per model: chains identified from SEQUENCES (HLA 281 / B2M 99 / peptide 10), HLA platform (construct 1-180 CA) superposed on the reference crystal
state, peptide CA positions 3-8 used as the clustering descriptor (RMSD, average-linkage, cut at --thr A), relative SASA of peptide position 6,
Boltz peptide pLDDT and pair-chain ipTM.  Crystal states are included as labelled members (never as 'predicted').  Representatives per
(peptide state, cluster) = best mean peptide pLDDT.  All coordinates of predicted members are PREDICTED; nothing is 'experimental' except crystal rows.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, gemmi
from scipy.cluster.hierarchy import linkage, fcluster
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pmhc_checks as C

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--thr", type=float, default=1.0)
ap.add_argument("--ref", default="G12D_7OW6_c1")
a = ap.parse_args()
man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())
ac = man["assay_construct"]


def xyz(at): return np.array([at.pos.x, at.pos.y, at.pos.z])


def target_roles(st):
    seqs = {c.name: "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in c) for c in st[0]}
    roles = {}
    for ch, s in seqs.items():
        if s in (ac["PEPTIDE_G12D"]["sequence"], ac["PEPTIDE_WT"]["sequence"]): roles["PEPTIDE"] = ch
        elif C._ungapped_identity(s, ac["B2M"]["sequence"]) > 0.95 and len(s) <= 105: roles["B2M"] = ch
        elif len(s) >= 200 and C._ungapped_identity(s, ac["HLA"]["sequence"]) > 0.95: roles["HLA"] = ch
    return roles, seqs


def descriptor(path, ref_hla):
    st = gemmi.read_structure(str(path)); st.setup_entities()
    roles, seqs = target_roles(st)
    if "HLA" not in roles: return None
    hla = {r.seqid.num: r for r in st[0][roles["HLA"]]}
    # predicted structures number residues 1..N in construct order, crystal states by construct position: both == construct position
    ids = [i for i in sorted(ref_hla) if i in hla and hla[i].find_atom("CA", "*")]
    P = np.array([xyz(hla[i].find_atom("CA", "*")) for i in ids]); Q = np.array([ref_hla[i] for i in ids])
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    fit = float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
    out = dict(path=str(path), fit_rmsd=fit, peptide=seqs.get(roles.get("PEPTIDE", ""), ""))
    if "PEPTIDE" in roles:
        pep = {r.seqid.num: r for r in st[0][roles["PEPTIDE"]]}
        ca = {i: (xyz(pep[i].find_atom("CA", "*")) - pc) @ R.T + qc for i in pep if pep[i].find_atom("CA", "*")}
        out["ca"] = ca
        out["pep_plddt"] = float(np.mean([a.b_iso for r in pep.values() for a in r]))
        # relative SASA of position 6 in this model (peptide chain inside the pMHC)
        try:
            import biotite.structure as bs, biotite.structure.io.pdbx as pdbx
            arr = pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1, use_author_fields=False); arr = arr[bs.filter_amino_acids(arr)]
            sa = bs.sasa(arr, vdw_radii="ProtOr", probe_radius=1.4); starts = bs.get_residue_starts(arr); res = bs.apply_residue_wise(arr, sa, np.nansum)
            for k, rs in enumerate(starts):
                if arr.chain_id[rs] == roles["PEPTIDE"] and int(arr.res_id[rs]) == 6:
                    mx = {"ASP": 193, "GLY": 104}.get(arr.res_name[rs], 150); out["pos6_resname"] = str(arr.res_name[rs]); out["pos6_rsasa"] = float(res[k] / mx)
        except Exception as e:  # noqa
            out["sasa_error"] = str(e)[:80]
    return out


ref_st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{a.ref}.cif"))
ref_hla = {r.seqid.num: xyz(r.find_atom("CA", "*")) for r in ref_st[0]["A"] if r.seqid.num <= 180 and r.find_atom("CA", "*")}
members = []
for sid, s in man["states"].items():
    if s["variant"] == "pmhc":
        d = descriptor(ROOT / f"data/processed/structures/{sid}.cif", ref_hla)
        if d: members.append(dict(kind="crystal", label=sid, peptide_state=s["peptide_state"], template_mode="", seed="", sample="", **d))
run = Path(a.run); mj = json.loads((run / "manifest.json").read_text())
for seed in mj["seeds"]:
    for it in mj["items"]:
        if it["state"] == "NOPEP": continue
        for smp in range(mj["diffusion_samples"]):
            cif = C.boltz_pred_dir(run, seed, it["key"]) / f"{it['key']}_model_{smp}.cif"
            conf = cif.with_name(f"confidence_{it['key']}_model_{smp}.json")
            if not (cif.exists() and cif.stat().st_size and conf.exists()): continue
            d = descriptor(cif, ref_hla)
            if d: members.append(dict(kind="predicted_boltz2", label=f"{it['key']}|s{seed}|m{smp}", peptide_state=it["state"], template_mode=it["template_mode"], seed=seed, sample=smp, **d))
df_m = [m for m in members if "ca" in m and all(i in m["ca"] for i in range(3, 9))]
print(f"{len(members)} members, {len(df_m)} with complete central peptide (3-8)")
X = np.array([[c for i in range(3, 9) for c in m["ca"][i]] for m in df_m])
# RMSD metric on the 6 CA: use Euclidean distance of the flattened coordinates / sqrt(6)
from scipy.spatial.distance import pdist
Z = linkage(pdist(X) / np.sqrt(6), "average")
cl = fcluster(Z, a.thr, criterion="distance")
rows = []
for m, c in zip(df_m, cl):
    rows.append(dict(kind=m["kind"], label=m["label"], peptide_state=m["peptide_state"], template_mode=m["template_mode"], seed=m["seed"], sample=m["sample"], cluster=int(c),
                     hla_fit_rmsd=round(m["fit_rmsd"], 2), pep_plddt=round(m.get("pep_plddt", float("nan")), 1), pos6_resname=m.get("pos6_resname", ""), pos6_rsasa=round(m.get("pos6_rsasa", float("nan")), 3), path=m["path"]))
df = pd.DataFrame(rows)
# nearest crystal state (peptide CA 3-8 RMSD) per member
cry = [(m["label"], np.array([m["ca"][i] for i in range(3, 9)])) for m in df_m if m["kind"] == "crystal"]
near = []
for m in df_m:
    P = np.array([m["ca"][i] for i in range(3, 9)])
    best = min(((lab, float(np.sqrt(((P - Q) ** 2).sum(1).mean()))) for lab, Q in cry), key=lambda t: t[1])
    near.append(best)
df["nearest_crystal"] = [n[0] for n in near]; df["rmsd_to_nearest_crystal"] = [round(n[1], 2) for n in near]
df.to_csv(a.out, sep="\t", index=False)
print(df.groupby(["peptide_state", "cluster"]).agg(n=("label", "size"), n_crystal=("kind", lambda x: (x == "crystal").sum()), pos6_rsasa=("pos6_rsasa", "median"), pep_plddt=("pep_plddt", "median")).to_string())
reps = df[df.kind != "crystal"].sort_values("pep_plddt", ascending=False).groupby(["peptide_state", "cluster"]).head(1)
reps.to_csv(Path(a.out).with_suffix(".reps.tsv"), sep="\t", index=False)
print("representatives ->", Path(a.out).with_suffix(".reps.tsv"))
