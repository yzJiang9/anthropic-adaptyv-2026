#!/usr/bin/env python
"""TASK I step 4: Poisson-Boltzmann electrostatics of the free human and mouse TNF trimers at the PROPKA protonation states of pH 7.4 and 6.0.

Method: PDB2PQR 3.7.1 (PARSE force field; --with-ph + --titration-state-method propka, i.e. PROPKA 3.5.1 pKa -> crisp protonation state at each pH;
        missing heavy atoms are rebuilt by PDB2PQR: human Arg6 side chain, NOT experimental)
        -> APBS 1.4.2.1 (module APBS/1.4.2.1-1-linux64 + libreadline soname shim; linearised PBE, mg-auto focusing, 161^3 fine grid, 0.15 M 1:1 salt,
        ion radius 2.0 A, pdie 2, sdie 78.54, molecular surface srad 1.4, T 298.15 K, sdh boundary)
        -> potential (kT/e) interpolated at solvent-accessible-surface (SAS = probe-centre surface, probe 1.4 A, PARSE radii) points.
SAS points are generated ONCE per (model, N-terminus variant) from the pH 7.4 structure and the potential of BOTH pH grids is evaluated at the same points
(paired difference dPhi = Phi(6.0) - Phi(7.4)); statistics are area-weighted (each point carries 4*pi*(r+1.4)^2/N A^2).
Primary N-terminus treatment: neutral (--neutraln) because the first modelled residue (human 6, mouse 9) is NOT a real terminus; sensitivity run with the
PDB2PQR default charged N-terminus.  Only the primary models (human, mouse) are run with both; the two human sensitivity models only with neutral N-terminus.
Groove surface patches: P1_* = SAS points on atoms of the groove-lining residues (union / TNFR1 / TNFR2 footprints); P2 = SAS points within CONTACT A of
a heavy atom of the TNFR2 copy (3ALQ U/V/W) that binds the groove in the trimer superposition.
Outputs (targets/ph/): electrostatics_groove_summary.tsv, electrostatics_groove_residue_potential.tsv; raw files in targets/ph/electrostatics/
"""
import os
import sys
import subprocess
import numpy as np
import pandas as pd
import gemmi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_ph import *      # noqa
from groove_ph import groove_sets, ALQ
from apbs_run import run_apbs, apbs_version
from dx_io import read_dx, interp

PDB2PQR = os.path.join(PROJ, "environment", "venv_analysis", "bin", "pdb2pqr")
PQR_DIR = os.path.join(ELEC, "pqr")
APBS_DIR = os.path.join(ELEC, "apbs")
CONTACT = 4.0
PROBE_SAS = 1.4
NPTS = 240
SALT = 0.150
DIME = 161
os.makedirs(PQR_DIR, exist_ok=True)
os.makedirs(APBS_DIR, exist_ok=True)


def run_pdb2pqr(pdb, pqr, ph, neutraln):
    cmd = [PDB2PQR, "--ff=PARSE", "--keep-chain", "--with-ph", str(ph), "--titration-state-method", "propka"]
    if neutraln:
        cmd.append("--neutraln")
    cmd += [pdb, pqr]
    with open(pqr.replace(".pqr", ".log"), "w") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=PQR_DIR)
    return p.returncode, " ".join(cmd)


def read_pqr(path):
    rows = []
    for l in open(path):
        if l.startswith(("ATOM", "HETATM")):
            t = l.split()
            rows.append(dict(name=t[2], resname=t[3], chain=t[4], resnum=int(t[5]), x=float(t[6]), y=float(t[7]), z=float(t[8]), q=float(t[9]), r=float(t[10])))
    return pd.DataFrame(rows)


def sas_points(df, probe=PROBE_SAS, npts=NPTS):
    """Shrake-Rupley points on the probe-centre surface: (coords, atom_index, area weight per point in A^2)."""
    xyz = df[["x", "y", "z"]].values
    rad = df.r.values + probe
    i = np.arange(npts) + 0.5
    phi = np.arccos(1 - 2 * i / npts)
    th = np.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    tree = cKDTree(xyz)
    pts, idx, wts = [], [], []
    rmax = rad.max()
    for a in range(len(df)):
        p = xyz[a] + unit * rad[a]
        nb = [j for j in tree.query_ball_point(xyz[a], rad[a] + rmax) if j != a]
        keep = np.ones(len(p), bool)
        for j in nb:
            keep &= np.linalg.norm(p - xyz[j], axis=1) >= rad[j] - 1e-6
        pts.append(p[keep]); idx.append(np.full(keep.sum(), a)); wts.append(np.full(keep.sum(), 4 * np.pi * rad[a] ** 2 / npts))
    return np.vstack(pts), np.concatenate(idx), np.concatenate(wts)


def apbs_input(pqr_name, name, extent, conc=SALT, eq="lpbe"):
    fg = float(np.ceil(extent + 20.0))
    cg = float(np.ceil(1.7 * fg))
    return f"""read
    mol pqr {pqr_name}
end
elec name {name}
    mg-auto
    dime {DIME} {DIME} {DIME}
    cglen {cg} {cg} {cg}
    fglen {fg} {fg} {fg}
    cgcent mol 1
    fgcent mol 1
    mol 1
    {eq}
    bcfl sdh
    pdie 2.0
    sdie 78.54
    srfm smol
    chgm spl2
    srad 1.4
    swin 0.3
    sdens 10.0
    ion charge 1 conc {conc} radius 2.0
    ion charge -1 conc {conc} radius 2.0
    temp 298.15
    calcenergy total
    calcforce no
    write pot dx {name}_pot
end
quit
""", fg, cg


def receptor_atoms_in_model_frame(model, perm, groove_info):
    """Heavy atoms of the TNFR2 copy that binds each groove (3ALQ U/V/W), moved into the frame of `model` by the trimer superposition."""
    st = gemmi.read_structure(ALQ)
    st.setup_entities()
    st.remove_ligands_and_waters()
    m = st[0]
    h2m, m2h = load_alignment()
    sp, stem = MODELS[model]
    mst = gemmi.read_structure(os.path.join(INP, stem + ".pdb"))
    mca = {c: {r.seqid.num: np.array(r["CA"][0].pos.tolist()) for r in mst[0][c]} for c in CHAINS}
    alq_ca = {c: {r.seqid.num: np.array(r["CA"][0].pos.tolist()) for r in m[c]} for c in "DEF"}
    P, Q = [], []
    for myc in CHAINS:
        ac = perm[myc]
        for n_h, ca_a in alq_ca[ac].items():
            if n_h < 9 or n_h in range(70, 76):
                continue
            n_my = n_h if sp == "human" else h2m[n_h][0]
            if n_my is None or n_my not in mca[myc]:
                continue
            P.append(mca[myc][n_my]); Q.append(ca_a)
    R, t, rmsd = kabsch(P, Q)
    out = {}
    for groove, d in groove_info.items():
        xyz = np.array([a.pos.tolist() for r in m[d["alq_receptor"]] for a in r])
        out[groove] = xyz @ R.T + t
    return out, rmsd


def wpercentile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return float(np.interp(q / 100.0, c, v))


def wstats(v, w, prefix=""):
    ok = ~np.isnan(v)
    v, w = v[ok], w[ok]
    if len(v) == 0:
        return {}
    mean = float((v * w).sum() / w.sum())
    return {prefix + "mean": mean, prefix + "median": wpercentile(v, w, 50), prefix + "sd": float(np.sqrt((w * (v - mean) ** 2).sum() / w.sum())),
            prefix + "p10": wpercentile(v, w, 10), prefix + "p90": wpercentile(v, w, 90)}


def main(models=("human", "mouse", "human_deposited", "human_mouseD143"), phs=(7.4, 6.0)):
    info = load_json(os.path.join(PH, "groove_chain_mapping.json"))
    sum_rows, res_rows = [], []
    meta = dict(utc=utc_now(), apbs=apbs_version(), pdb2pqr="pdb2pqr 3.7.1", dime=DIME, salt_M=SALT, runs=[])
    for model in models:
        sp, stem = MODELS[model]
        grooves = info["models"][model]["grooves"]
        perm = info["models"][model]["superposition"]["best_perm"]
        rec_xyz, rec_rmsd = receptor_atoms_in_model_frame(model, perm, grooves)
        gsets = {s: groove_sets(model, subset=s) for s in ("union", "TNFR1", "TNFR2")}
        nterms = ("neutralN", "chargedN") if model in PRIMARY_MODELS else ("neutralN",)
        for nt in nterms:
            dfs, grids = {}, {}
            for ph in phs:
                tag = f"{model}_pH{ph:.1f}_{nt}"
                pqr = os.path.join(PQR_DIR, tag + ".pqr")
                rc, cmd = run_pdb2pqr(os.path.join(INP, stem + ".pdb"), pqr, ph, nt == "neutralN")
                if rc != 0 or not os.path.exists(pqr):
                    print("pdb2pqr FAILED", tag, rc)
                    meta["runs"].append(dict(tag=tag, step="pdb2pqr", rc=rc, cmd=cmd))
                    break
                df = read_pqr(pqr)
                ext = max(df.x.max() - df.x.min(), df.y.max() - df.y.min(), df.z.max() - df.z.min())
                inp_txt, fg, cg = apbs_input(os.path.basename(pqr), tag, ext)
                with open(os.path.join(APBS_DIR, os.path.basename(pqr)), "w") as fh:
                    fh.write(open(pqr).read())
                with open(os.path.join(APBS_DIR, tag + ".in"), "w") as fh:
                    fh.write(inp_txt)
                dx = os.path.join(APBS_DIR, tag + "_pot.dx")
                if os.path.exists(dx) or os.path.exists(dx + ".gz"):
                    rc2, dt = 0, 0.0
                else:
                    rc2, dt = run_apbs(tag + ".in", APBS_DIR, os.path.join(APBS_DIR, tag + ".log"))
                meta["runs"].append(dict(tag=tag, pdb2pqr_cmd=cmd, n_atoms=len(df), net_charge=round(float(df.q.sum()), 3), extent_A=round(float(ext), 1),
                                         fglen=fg, cglen=cg, dime=DIME, apbs_rc=rc2, apbs_seconds=round(dt, 1)))
                print(tag, "atoms", len(df), "charge %.2f" % df.q.sum(), "apbs rc", rc2, "%.0f s" % dt, flush=True)
                if rc2 != 0:
                    break
                dfs[ph] = df
                grids[ph] = read_dx(dx)
            if len(grids) != len(phs):
                continue
            ref = dfs[7.4]
            pts, aidx, wts = sas_points(ref)
            key = list(zip(ref.chain.values[aidx], ref.resnum.values[aidx]))
            phi = {ph: interp(grids[ph], pts) for ph in phs}
            dphi = phi[6.0] - phi[7.4]
            np.save(os.path.join(APBS_DIR, f"{model}_{nt}_sas_points_phi74_phi60.npy"), np.column_stack([pts, phi[7.4], phi[6.0], wts, ref.resnum.values[aidx], aidx]))
            patches = {}
            for groove in ("A-B", "B-C", "C-A"):
                for sname, label in (("union", "P1_lining_union_SAS"), ("TNFR1", "P1_lining_TNFR1_SAS"), ("TNFR2", "P1_lining_TNFR2_SAS")):
                    lining = set(gsets[sname][groove]["lining"].keys())
                    patches[(groove, label)] = np.array([k in lining for k in key])
                tr = cKDTree(rec_xyz[groove])
                dmin, _ = tr.query(pts)
                patches[(groove, "P2_TNFR2_contact_SAS(3ALQ superposition)")] = dmin <= CONTACT
            patches[("whole_trimer", "all_SAS_points")] = np.ones(len(pts), bool)
            for (groove, label), mask in patches.items():
                row = dict(model=model, nterm=nt, groove=groove, patch=label, n_points=int(mask.sum()), area_A2=float(wts[mask].sum()))
                row.update(wstats(phi[7.4][mask], wts[mask], "phi_pH7p4_"))
                row.update(wstats(phi[6.0][mask], wts[mask], "phi_pH6p0_"))
                row.update(wstats(dphi[mask], wts[mask], "dphi_6p0_minus_7p4_"))
                if mask.sum():
                    w = wts[mask]
                    row["frac_area_positive_pH7p4"] = float(w[phi[7.4][mask] > 0].sum() / w.sum())
                    row["frac_area_positive_pH6p0"] = float(w[phi[6.0][mask] > 0].sum() / w.sum())
                sum_rows.append(row)
            # per-residue potential over the lining residues (union)
            keyarr_c = ref.chain.values[aidx]
            keyarr_r = ref.resnum.values[aidx]
            for groove in ("A-B", "B-C", "C-A"):
                for (c, rpos), face in sorted(gsets["union"][groove]["lining"].items()):
                    m = (keyarr_c == c) & (keyarr_r == rpos)
                    if m.sum() == 0:
                        continue
                    w = wts[m]
                    res_rows.append(dict(model=model, nterm=nt, groove=groove, chain=c, face=face, mature_position=rpos,
                                         auth_resnum=pdb_auth_from_mature(sp, rpos), residue=ref[(ref.chain == c) & (ref.resnum == rpos)].resname.iloc[0],
                                         sas_area_A2=float(w.sum()), phi_pH7p4_mean=float((phi[7.4][m] * w).sum() / w.sum()),
                                         phi_pH6p0_mean=float((phi[6.0][m] * w).sum() / w.sum()), dphi_mean=float((dphi[m] * w).sum() / w.sum())))
            # protonation-state differences between the two pH values (from PQR charges per residue)
            def per_res(df):
                return df.groupby(["chain", "resnum", "resname"]).q.sum().round(2)
            q74, q60 = per_res(dfs[7.4]), per_res(dfs[6.0])
            diff = (q60 - q74)
            changed = diff[diff.abs() > 0.05]
            meta.setdefault("protonation_changes_6p0_vs_7p4", {})[f"{model}_{nt}"] = {f"{c}:{rn}{n}": float(v) for (c, n, rn), v in changed.items()}
    pd.DataFrame(sum_rows).round(4).to_csv(os.path.join(PH, "electrostatics_groove_summary.tsv"), sep="\t", index=False)
    pd.DataFrame(res_rows).round(4).to_csv(os.path.join(PH, "electrostatics_groove_residue_potential.tsv"), sep="\t", index=False)
    dump_json(meta, os.path.join(ELEC, "electrostatics_run_meta.json"))


if __name__ == "__main__":
    main()
