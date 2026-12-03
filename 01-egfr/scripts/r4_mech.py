"""Mechanism-driven review of one candidate (relaxed complex, chain A target, chain B binder): why could it still bind at pH 7.4, and which titratable residues really support the acidic gain?
Per candidate (Rosetta, fixed backbone, repack; NREP packs, lowest energy):
  baseline : alanine scan of every non-His interface residue in the NEUTRAL state (all gate His neutral): ddAla = E0(mutant) - E0(wt), > 0 means the residue holds the pH-independent interface together;
             residue class (hydrophobic / aromatic / salt bridge to target / polar), distance to the nearest gate His
  His      : per gate His: protonation contribution d_j (only His j protonated, others neutral), His->Ala contribution with the others neutral
  summary  : E0 (neutral), E_all (all protonated), pH-dependent share of the interface energy, share of E0 explained by the top-5 baseline residues
  variants : hypothesis H1 'weaken the pH-independent interface without touching the gate': the 2 and 3 strongest baseline contributors that are >= 6 A from every gate His (and are not Gly/Pro) -> Ala;
             predicted E0, S (r3b_shave.full_metric) of each variant; pose and sequence are written for AF2/Boltz validation.
Writes <outdir>/<name>.json and <outdir>/<name>_variants.tsv.     usage: python r4_mech.py <name> <relaxed pdb> <outdir>     env NREP (default 2), SEED"""
import sys, os, json, csv, numpy as np
sys.path.insert(0, "/gpfs/gibbs/pi/gerstein/yj329/EGFR/scripts")
import r3b_shave as S
h = S.h
HYD = set("AVILMFWYC"); ARO = set("FWY"); CHG = {"D": -1, "E": -1, "K": 1, "R": 1}
ONE2 = {"A": "ALA"}

def info(P, pose):
    ifc = S.iface(P, pose); his = S.gate_his_pose(P, pose, ifc)
    return ifc, his

def salt_to_target(P, pose, i):
    """binder charged residue with a charged group <= 4 A from an opposite-charge target group"""
    r = pose.residue(i); a = S.THREE2ONE.get(r.name3(), "X")
    if a not in CHG: return False
    names = {"D": ("OD1", "OD2"), "E": ("OE1", "OE2"), "K": ("NZ",), "R": ("NE", "NH1", "NH2")}[a]
    xs = np.array([S.v3(r.xyz(n)) for n in names])
    for j in P.A:
        t = P.pose.residue(j); b = S.THREE2ONE.get(t.name3(), "X")
        if b in CHG and CHG[b] != CHG[a]:
            tn = {"D": ("OD1", "OD2"), "E": ("OE1", "OE2"), "K": ("NZ",), "R": ("NE", "NH1", "NH2")}[b]
            ys = np.array([S.v3(t.xyz(n)) for n in tn])
            if np.linalg.norm(xs[:, None] - ys[None], axis=2).min() <= 4.0: return True
    return False

def E0_of(pose, his):
    return min(h.dG(pose, {i: t for i in his}, his) for t in ("HIS", "HIS_D"))

def main(name, pdb, outdir):
    os.makedirs(outdir, exist_ok=True)
    P = S.Parent(pdb); pose0 = P.pose; ifc, his = info(P, pose0)
    if not his: print("no gate His", name); return
    nd = pose0.pdb_info().number
    E0 = E0_of(pose0, his); Eall = h.dG(pose0, {i: "HIS_P" for i in his}, his)
    # His table
    dj, ko = {}, {}
    for i in his:
        e_p = min(h.dG(pose0, {**{j: t for j in his if j != i}, i: "HIS_P"}, [i]) for t in ("HIS", "HIS_D")) if len(his) > 1 else h.dG(pose0, {i: "HIS_P"}, [i])
        e_a = min(h.dG(pose0, {**{j: t for j in his if j != i}, i: "ALA"}, [i]) for t in ("HIS", "HIS_D")) if len(his) > 1 else h.dG(pose0, {i: "ALA"}, [i])
        dj[nd(i)] = round(e_p - E0, 2); ko[nd(i)] = round(e_a - E0, 2)
    # baseline Ala scan
    rows = []
    hxyz = {i: np.array([S.v3(pose0.residue(i).xyz(k)) for k in range(1, pose0.residue(i).natoms() + 1)]) for i in his}
    for d in ifc:
        if d["aa"] in ("H", "G", "P", "A", "C") or d["i"] in his: continue
        try: pose = S.repack_mut(P, pose0, {d["i"]: "ALA"}, tries=2)
        except Exception: continue
        e = E0_of(pose, his); r = pose0.residue(d["i"]); xs = np.array([S.v3(r.xyz(k)) for k in range(1, r.natoms() + 1)])
        dh = min(float(np.linalg.norm(xs[:, None] - hx[None], axis=2).min()) for hx in hxyz.values())
        cls = "aromatic" if d["aa"] in ARO else "hydrophobic" if d["aa"] in HYD else "salt-bridge(pH-independent)" if salt_to_target(P, pose0, d["i"]) else "charged" if d["aa"] in CHG else "polar"
        rows.append(dict(res=f"{d['aa']}{nd(d['i'])}", pose_idx=d["i"], ddAla=round(e - E0, 2), cls=cls, dist_to_gate_his=round(dh, 1)))
    rows.sort(key=lambda x: -x["ddAla"])
    top5 = sum(max(0, x["ddAla"]) for x in rows[:5]); tot_pos = sum(max(0, x["ddAla"]) for x in rows)
    out = dict(name=name, pdb=pdb, n_gate_his=len(his), gate_his=[nd(i) for i in his], E0=round(E0, 2), E_all=round(Eall, 2), pH_dependent_share=round((Eall - E0) / Eall, 3) if Eall else None,
               top5_baseline_ddAla_sum=round(top5, 2), top5_share_of_E0=round(top5 / abs(E0), 3), n_baseline_residues_gt1=sum(1 for x in rows if x["ddAla"] > 1.0),
               His_protonation_contrib=dj, His_to_Ala_minus_neutral=ko, baseline_top=rows[:10], baseline_class_sum={c: round(sum(max(0, x["ddAla"]) for x in rows if x["cls"] == c), 2) for c in set(x["cls"] for x in rows)})
    json.dump(out, open(f"{outdir}/{name}.json", "w"), indent=1)
    # hypothesis variants (H1)
    far = [x for x in rows if x["ddAla"] > 1.0 and x["dist_to_gate_his"] >= 6.0]
    base = S.full_metric(P, pose0); vr = []
    for k in (2, 3):
        sel = far[:k]
        if len(sel) < k: continue
        try:
            pose = S.repack_mut(P, pose0, {x["pose_idx"]: "ALA" for x in sel}, tries=3); m = S.full_metric(P, pose)
        except Exception: continue
        if not m: continue
        o = f"{outdir}/{name}_H1k{k}.pdb"; pose.dump_pdb(o)
        vr.append(dict(name=name, vid=f"H1k{k}", seq=S.seq_of(P, pose), parent_pdb=pdb, muts=",".join(x["res"] + "A" for x in sel), E0=round(m["E0"], 2), S_k05=round(m["S_k05"], 2), S_k1=round(m["S_k1"], 2),
                       Eapp65_k1=round(m["Eapp65_k1"], 2), Eapp74_k1=round(m["Eapp74_k1"], 2), parent_E0=round(base["E0"], 2) if base else "", parent_S_k05=round(base["S_k05"], 2) if base else "", pose=o))
    if vr:
        with open(f"{outdir}/{name}_variants.tsv", "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(vr[0]), delimiter="\t"); w.writeheader(); w.writerows(vr)
    print(name, "E0", out["E0"], "pH-dep share", out["pH_dependent_share"], "top5 share", out["top5_share_of_E0"], "variants", len(vr), flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
