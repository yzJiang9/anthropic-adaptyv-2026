#!/usr/bin/env python
"""Second independent layer: tip containment (pointwise cavity-region test from the documented definition) and orientation angle / reversal by vector, re-derived from raw CIFs
for the sampled cells with own code; compared with the stored values and used to rebuild the full pose-matched flag except the membrane-exterior atom count."""
import importlib.util, json
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from scipy.spatial import cKDTree
spec = importlib.util.spec_from_file_location("vr", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R/scripts/template_dependence_verify/verify_raw.py")
vr = importlib.util.module_from_spec(spec); spec.loader.exec_module(vr)
ROOT = vr.ROOT

class Ref2:
    def __init__(self, model):
        self.ref = vr.Ref(model)
        d = vr.SP / model
        rl = self.ref.regions["reference_ligand"]
        self.act_ids = [int(x) for x in rl["segmentation"]["activation_core"]]
        st = gemmi.read_structure(str(d / "receptor_only.cif"))
        xyz, rad = [], []
        for ch in st[0]:
            for res in ch:
                for a in res:
                    if a.element.name == "H" or a.occ <= 0: continue
                    xyz.append([a.pos.x, a.pos.y, a.pos.z]); rad.append(vr.BONDI.get(a.element.name.upper(), 1.80))
        self.rxyz, self.rrad = np.array(xyz), np.array(rad)
        self.rtree = cKDTree(self.rxyz)
        st2 = gemmi.read_structure(str(d / "reference_only/reference_complex.cif")); st2.setup_entities()
        ch = [c for c in st2[0] if c.name == rl["auth_asym_id"] and len(c.get_polymer()) > 0][0]
        self.lig_res = list(ch)
        lat = []
        for res in self.lig_res:
            if res.label_seq in self.act_ids:
                for a in res:
                    if a.element.name != "H" and a.occ > 0: lat.append([a.pos.x, a.pos.y, a.pos.z])
        self.ligtree = cKDTree(np.array(lat))
        self.n_lig = len(self.lig_res)
        self.lig_ca = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in self.lig_res for a in res if a.name == "CA"])
    def margin(self, pts):
        best = np.full(len(pts), np.inf)
        # min over receptor atoms of (d - r - probe 1.0); neighbours within 6 A suffice (r<=1.9, probe 1.0, dilation 1.0 => any atom closer than margin -1)
        for i, p in enumerate(pts):
            idx = self.rtree.query_ball_point(p, 8.0)
            if idx:
                d = np.linalg.norm(self.rxyz[idx] - p, axis=1)
                best[i] = np.min(d - self.rrad[idx] - 1.0)
            else:
                best[i] = 99.0
        return best
    def contained(self, pts, radius=4.0, dilation=1.0):
        dl, _ = self.ligtree.query(pts, k=1)
        return (dl <= radius + dilation) & (self.margin(pts) >= -dilation)

def seg_vec(ca, L):
    """tip = first 8; linker = next max(3, round(0.2 L)); anchor = the rest; vector tip centroid -> anchor centroid (CA)."""
    nl = max(3, int(round(0.2 * L)))
    tip = ca[:8].mean(0); anc = ca[8 + nl:].mean(0)
    return anc - tip

def main():
    cells = json.loads((vr.OUT / "random_cells.json").read_text())["cells"] + [
        {"model": "6X18_active", "arm": "none", "binder": "CTRL-GLP1-7-36NH2"}, {"model": "6X18_active", "arm": "soft", "binder": "G1R-PEP1-defab2c10f24"}, {"model": "7KI0_active", "arm": "soft", "binder": "CTRL-GLP1-9-36NH2"}]
    idx = pd.read_csv(vr.RUN / "predictions_index.tsv", sep="\t", low_memory=False)
    pub = pd.read_csv(ROOT / "reports/template_dependence_per_structure.tsv", sep="\t", low_memory=False).set_index("prediction_id")
    refs = {}
    rows = []
    for c in cells:
        R2 = refs.setdefault(c["model"], Ref2(c["model"]))
        nat_vec = seg_vec(R2.lig_ca, R2.n_lig)
        sub = idx[(idx.receptor_model_id == c["model"]) & (idx.arm == c["arm"]) & (idx.binder_id == c["binder"])]
        for _, r in sub.iterrows():
            L = int(r.binder_length)
            st = gemmi.read_structure(r.structure_path); A, B = st[0]["A"], st[0]["B"]
            ups = [23 + i for i in range(1, len(A) + 1)]
            qca = {u: np.array([a.pos.x, a.pos.y, a.pos.z]) for u, res in zip(ups, A) for a in res if a.name == "CA"}
            arr = vr.arrangement(qca, R2.ref)
            Rc, tc = arr["_Rc"], arr["_tc"]
            dres = list(B)[:L]
            tip_atoms = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in dres[:8] for a in res if a.element.name != "H" and a.occ > 0])
            tip_ref = tip_atoms @ Rc.T + tc
            cont = float(R2.contained(tip_ref).mean())
            dca = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in dres for a in res if a.name == "CA"]) @ Rc.T + tc
            v = seg_vec(dca, L)
            ang = float(np.degrees(np.arccos(np.clip(v @ nat_vec / (np.linalg.norm(v) * np.linalg.norm(nat_vec)), -1, 1))))
            s = pub.loc[r.prediction_id]
            rows.append(dict(prediction_id=r.prediction_id, binder=c["binder"], model=c["model"], arm=c["arm"], my_contain=cont, st_contain=s.geom_tip_containment, my_angle=ang, st_angle=s.geom_orientation_angle_deg,
                             my_rbv=ang > 90.0, st_rbv=str(s.geom_reverse_by_vector) == "True", st_t_forward=bool(s.t_forward), st_t_contain=bool(s.t_tip_contain), st_t_noext=bool(s.t_no_exterior),
                             st_t_tip=bool(s.t_tip_contact), st_t_dual=bool(s.t_dual), st_frame=bool(s.frame_valid), st_ret=bool(s.retained), st_ext=s.geom_mem_atoms_exterior_n))
    df = pd.DataFrame(rows)
    df.to_csv(vr.OUT / "raw_rederivation2.tsv", sep="\t", index=False)
    print("containment: max|diff| =", (df.my_contain - df.st_contain).abs().max(), " n>5e-4:", int(((df.my_contain - df.st_contain).abs() > 5e-4).sum()), "/", len(df))
    print("orientation angle: max|diff| =", (df.my_angle - pd.to_numeric(df.st_angle, errors='coerce')).abs().max())
    print("reverse_by_vector mismatches:", int((df.my_rbv != df.st_rbv).sum()))
    # flag-level
    print("T_TIP_CONTAINMENT (own value >= 0.94) vs stored flag mismatches:", int(((df.my_contain >= 0.94) != df.st_t_contain).sum()))
    # forward = not (by_vector or by_order); my_by_order from raw_rederivation.tsv
    r1 = pd.read_csv(vr.OUT / "raw_rederivation.tsv", sep="\t").set_index("prediction_id")
    rbo = df.prediction_id.map(lambda p: str(r1.loc[p, "my_reverse_by_order"]) == "True")
    fwd = ~(df.my_rbv | rbo)
    print("T_FORWARD (own by-vector OR by-order) vs stored mismatches:", int((fwd != df.st_t_forward).sum()))
    # full own pose-matched except exterior-atom count (stored)
    tip_ok = df.prediction_id.map(lambda p: r1.loc[p, "my_tip_frac"] >= 0.66)
    dual = df.prediction_id.map(lambda p: bool(r1.loc[p, "my_dual"]))
    core_ok = df.prediction_id.map(lambda p: r1.loc[p, "my_rec_core_rmsd_A"] <= 3.0)
    ret = tip_ok & dual & fwd & (df.my_contain >= 0.94) & df.st_t_noext & core_ok
    print("retained rebuilt from own values (dual, tip fraction, containment, forward, frame; only the exterior-atom flag is the stored one) vs stored retained: mismatches =", int((ret != df.st_ret).sum()), "of", len(df))
    near = ((df.my_contain - 0.94).abs() < 0.01).sum()
    out = {"n_structures": len(df), "containment_max_abs_diff": float((df.my_contain - df.st_contain).abs().max()), "containment_n_gt_5e-4": int(((df.my_contain - df.st_contain).abs() > 5e-4).sum()),
           "orientation_angle_max_abs_diff_deg": float((df.my_angle - pd.to_numeric(df.st_angle, errors="coerce")).abs().max()), "reverse_by_vector_mismatches": int((df.my_rbv != df.st_rbv).sum()),
           "t_tip_containment_flag_mismatches": int(((df.my_contain >= 0.94) != df.st_t_contain).sum()), "t_forward_mismatches": int((fwd != df.st_t_forward).sum()),
           "retained_rebuilt_mismatches": int((ret != df.st_ret).sum()), "n_within_0.01_of_containment_threshold": int(near)}
    (vr.OUT / "raw2_check.json").write_text(json.dumps(out, indent=1))
    print("structures with own containment within 0.01 of the 0.94 threshold:", int(near))
    print(df.groupby(["binder","model","arm"]).agg(ret_stored=("st_ret","mean")).assign(ret_mine=ret.groupby([df.binder,df.model,df.arm]).mean()).round(3).to_string())
main()
