#!/usr/bin/env python
"""D4 probe: parse the fixed-protonation-state Boltz-2 predictions into tables/prot_probe_runs_v1.tsv.

Readouts are exactly the ones pre-registered in reports/redesign_20261010/D4_preregistration.md section 4
(sha256 d4dcb9cd1e69f37c68757e4abd433c4a968adcde17430df329c4e7153ce24616, frozen 2026-10-10T01:50:15Z,
before the first job 12666761 was submitted at 01:52:21Z).

A fixed-protonation input is NOT a pH 6.0 prediction. These rows never enter tables/ph_*, tables/unified_candidates.tsv
or the v4 selection lists.

PRIMARY (used for the 'responds' verdict): ipsae_binder_to_target, interface_pae_median, pose_rmsd_c3_A, his_bb9_rmsd_local_A
SECONDARY (exploratory): everything else.

usage: probe_parse.py [--val validation/probe] [--out tables/prot_probe_runs_v1.tsv]
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import gemmi
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
from trimer_metrics import ipsae_pair, interface_pae, contacts_per_chain, c3_pose_rmsd, kabsch  # noqa: E402
from parse_boltz import token_table  # noqa: E402

TARGETS = ("A", "B", "C")
BINDER = "Z"
HIS_NAMES = {"HIS", "HNEU", "HCAT"}
RING = ("CG", "ND1", "CD2", "CE1", "NE2")
SIDECHAIN = ("CB",) + RING
MAXASA_HIS = 194.0
# arm -> the expected residue name at each binder position (verification of what actually reached the model)
EXPECT = {"base": "HIS", "cat": "HCAT", "neu": "HNEU"}
# reference arm per design (the HNEU arm); 6f77 has no His -> its own baseline is the reference (pure seed noise)
REF_ARM = {"db5": "h11neu", "bf56": "h11neu", "53fc": "h11neu_h38neu", "6f77": "base"}
HIS_POS = {"db5": [11], "bf56": [11], "53fc": [11, 38], "6f77": []}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return float(math.degrees(math.atan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))))


def expected_names(arm):
    """arm -> {position: expected residue name}"""
    if arm == "base":
        return {}
    out = {}
    for part in arm.split("_"):
        pos = int(part[1:-3])
        out[pos] = EXPECT[part[-3:]]
    return out


def parse_stem(stem):
    # rd4probe_<short>_<arm>_s<seed>__<design_id>__probecx|probemono
    left, did, suffix = stem.split("__")
    body = left[len("rd4probe_"):]
    short, rest = body.split("_", 1)
    arm, seed = rest.rsplit("_s", 1)
    return dict(short=short, arm=arm, seed=int(seed), design_id=did,
                kind="complex" if suffix == "probecx" else "mono")


def ca_array(chain):
    return np.array([a.pos.tolist() for a in (r.find_atom("CA", "*") for r in chain) if a is not None])


def local_window_rmsd(ref_chain, mob_chain, centre, half=4, global_frame=None):
    """CA RMSD over residues centre-half .. centre+half (1-based ordinals, clipped).
    global_frame=(R,t): apply this transform to the mobile window (pose-inclusive); None: Kabsch on the window only."""
    rl, ml = [r for r in ref_chain], [r for r in mob_chain]
    lo, hi = max(1, centre - half), min(len(rl), centre + half)
    P, Q = [], []
    for i in range(lo, hi + 1):
        ra, ma = rl[i - 1].find_atom("CA", "*"), ml[i - 1].find_atom("CA", "*")
        if ra is None or ma is None:
            continue
        Q.append(ra.pos.tolist()); P.append(ma.pos.tolist())
    P, Q = np.array(P), np.array(Q)
    if len(P) < 3:
        return None, len(P)
    if global_frame is None:
        R, t = kabsch(P, Q)
    else:
        R, t = global_frame
    return float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1)))), len(P)


def his_geometry(model, pos, has_target):
    """Local geometry of the binder His at 1-based ordinal `pos` (SECONDARY readouts)."""
    res = [r for r in model[BINDER]]
    out = {}
    if pos > len(res):
        return {"note": f"ordinal {pos} > chain length {len(res)}"}
    r = res[pos - 1]
    out[f"h{pos}_resname"] = r.name
    sc = {a.name: np.array(a.pos.tolist()) for a in r if a.element.name != "H"}
    try:
        out[f"h{pos}_chi1_deg"] = round(dihedral(sc["N"], sc["CA"], sc["CB"], sc["CG"]), 1)
        out[f"h{pos}_chi2_deg"] = round(dihedral(sc["CA"], sc["CB"], sc["CG"], sc["ND1"]), 1)
    except KeyError:
        out[f"h{pos}_chi1_deg"] = out[f"h{pos}_chi2_deg"] = None
    ring = [sc[n] for n in RING if n in sc]
    cen = np.mean(ring, axis=0) if len(ring) == len(RING) else None
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 7).populate()
    n6, partners, tgt = 0, [], []
    seen = set()
    for n in SIDECHAIN:
        if n not in sc:
            continue
        p = gemmi.Position(*sc[n])
        for mk in ns.find_atoms(p, "\0", radius=6.0):
            cra = mk.to_cra(model)
            if cra.atom.element.name == "H":
                continue
            if cra.chain.name == BINDER and int(cra.residue.seqid.num) == int(r.seqid.num):
                continue
            d = p.dist(cra.atom.pos)
            if d > 6.0:
                continue
            key = (cra.chain.name, int(cra.residue.seqid.num), cra.atom.name)
            if key not in seen:
                seen.add(key); n6 += 1
            if cra.chain.name in TARGETS:
                tgt.append(d)
    for n in ("ND1", "NE2"):
        if n not in sc:
            continue
        p = gemmi.Position(*sc[n])
        for mk in ns.find_atoms(p, "\0", radius=3.5):
            cra = mk.to_cra(model)
            if cra.atom.element.name not in ("N", "O"):
                continue
            if cra.chain.name == BINDER and int(cra.residue.seqid.num) == int(r.seqid.num):
                continue
            d = p.dist(cra.atom.pos)
            if d <= 3.5:
                partners.append(f"{cra.chain.name}:{cra.residue.name}{cra.residue.seqid.num}:{cra.atom.name}:{d:.2f}")
    out[f"h{pos}_n_heavy_within_6A"] = n6
    out[f"h{pos}_polar_partners_3.5A"] = ";".join(sorted(partners)) or "none"
    out[f"h{pos}_n_polar_partners"] = len(partners)
    if has_target:
        if cen is not None:
            ns2 = ns
            mind = None
            p = gemmi.Position(*cen)
            for mk in ns2.find_atoms(p, "\0", radius=12.0):
                cra = mk.to_cra(model)
                if cra.chain.name not in TARGETS or cra.atom.element.name == "H":
                    continue
                d = p.dist(cra.atom.pos)
                mind = d if mind is None or d < mind else mind
            out[f"h{pos}_ring_min_dist_target_A"] = round(mind, 2) if mind is not None else None
        out[f"h{pos}_sc_min_dist_target_A"] = round(min(tgt), 2) if tgt else None
    return out


def his_sasa(path, model, pos):
    try:
        f = pdbx.CIFFile.read(path)
        arr = pdbx.get_structure(f, model=1)
        arr = arr[~np.isin(arr.element, ["H", "D"])]
        s = bs.sasa(arr, vdw_radii="Single", point_number=200)
        res = [r for r in model[BINDER]]
        rid = int(res[pos - 1].seqid.num)
        m = (arr.chain_id == BINDER) & (arr.res_id == rid)
        tot = float(np.nansum(s[m]))
        return round(tot, 1), round(tot / MAXASA_HIS, 3)
    except Exception as e:
        return None, f"ERR:{str(e)[:40]}"


def read_one(stem, pdir):
    cif = f"{pdir}/{stem}_model_0.cif"
    conf_p = f"{pdir}/confidence_{stem}_model_0.json"
    pae_p = f"{pdir}/pae_{stem}_model_0.npz"
    plddt_p = f"{pdir}/plddt_{stem}_model_0.npz"
    meta = parse_stem(stem)
    row = dict(stem=stem, **meta, cif=os.path.relpath(cif, PROJ))
    if not os.path.exists(cif) or not os.path.exists(conf_p):
        row["status"] = "MISSING_FILES"
        return row, None
    row["structure_sha256"] = sha256_file(cif)
    st = gemmi.read_structure(cif); st.setup_entities()
    model = st[0]
    chain_names = [c.name for c in model]
    has_target = all(t in chain_names for t in TARGETS)
    conf = json.load(open(conf_p))
    row.update(iptm=conf.get("iptm"), ptm=conf.get("ptm"), complex_plddt=conf.get("complex_plddt"),
               complex_iplddt=conf.get("complex_iplddt"), confidence_score=conf.get("confidence_score"))
    # --- verification: did the intended chemistry reach the model?
    exp = expected_names(meta["arm"])
    res = [r for r in model[BINDER]]
    bad = []
    for p, name in exp.items():
        got = res[p - 1].name if p <= len(res) else "?"
        row[f"verify_pos{p}"] = got
        if got != name:
            bad.append(f"{p}:{got}!={name}")
    for p in HIS_POS[meta["short"]]:
        if p not in exp:
            got = res[p - 1].name if p <= len(res) else "?"
            row[f"verify_pos{p}"] = got
            if got not in HIS_NAMES:
                bad.append(f"{p}:{got}!=HIS")
    row["verify_binder_len"] = len(res)
    if len(res) != 80:
        bad.append(f"binder_len={len(res)}")
    chains, cbxyz = token_table(model, chain_names)
    if os.path.exists(pae_p):
        pae = np.load(pae_p)["pae"]
        row["n_tokens"] = len(chains); row["pae_dim"] = int(pae.shape[0])
        if pae.shape[0] != len(chains):
            bad.append(f"pae {pae.shape} != tokens {len(chains)}")
        elif has_target:
            for tc in TARGETS:
                row[f"ipsae_Z_to_{tc}"] = round(ipsae_pair(pae, chains, BINDER, tc)["a_to_b"], 4)
            ra = ipsae_pair(pae, chains, BINDER, TARGETS)
            row["ipsae_binder_to_target"] = round(ra["a_to_b"], 4)
            row["ipsae_target_to_binder"] = round(ra["b_to_a"], 4)
            # SECONDARY, added at analysis time (not in the pre-registered PRIMARY set, never used for a verdict):
            # ipSAE with the modified / His position(s) removed from the binder token set, so that the
            # HCAT-base artefact contrast is not driven by the PAE row of the modified token itself.
            ex = chains.astype(object).copy()
            zidx = np.where(chains == BINDER)[0]
            for p in HIS_POS[meta["short"]]:
                if p <= len(zidx):
                    ex[zidx[p - 1]] = "X"
            row["ipsae_binder_to_target_exclhis"] = round(ipsae_pair(pae, ex, BINDER, TARGETS)["a_to_b"], 4)
            ip = interface_pae(pae, chains, cbxyz, BINDER, TARGETS)
            row["interface_pae_median"] = None if ip["n_pairs"] == 0 else round(ip["median"], 3)
            row["interface_pae_mean"] = None if ip["n_pairs"] == 0 else round(ip["mean"], 3)
            row["interface_pairs"] = ip["n_pairs"]
    if os.path.exists(plddt_p):
        pl = np.load(plddt_p)["plddt"]
        pl = pl * 100.0 if np.nanmax(pl) <= 1.0 else pl
        if len(pl) == len(chains):
            row["binder_plddt_median"] = round(float(np.median(pl[chains == BINDER])), 2)
            for p in HIS_POS[meta["short"]]:
                idx = np.where(chains == BINDER)[0]
                if p <= len(idx):
                    row[f"h{p}_plddt"] = round(float(pl[idx[p - 1]]), 2)
    if has_target:
        cc = contacts_per_chain(model, BINDER, TARGETS)
        row.update({f"contacts_{c}": cc[c]["n_target_residues"] for c in TARGETS})
        best = max(((frozenset((x, y)), min(cc[x]["n_target_residues"], cc[y]["n_target_residues"]))
                    for x in TARGETS for y in TARGETS if x < y), key=lambda z: z[1])
        row["groove_pair"] = "".join(sorted(best[0])); row["groove_min_contacts"] = best[1]
    for p in HIS_POS[meta["short"]]:
        row.update(his_geometry(model, p, has_target))
        s, rs = his_sasa(cif, model, p)
        row[f"h{p}_sasa_A2"], row[f"h{p}_rsasa"] = s, rs
    row["status"] = "OK" if not bad else "VERIFY_FAIL:" + ",".join(bad)
    return row, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=f"{PROJ}/validation/probe")
    ap.add_argument("--out", default=f"{PROJ}/tables/prot_probe_runs_v1.tsv")
    ap.add_argument("--index", default=f"{PROJ}/work/redesign/probe/yaml_index.tsv")
    a = ap.parse_args()

    # expected stems from the frozen YAML index (so that a missing prediction shows up as a row with status MISSING)
    expected = []
    with open(a.index) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            expected.append(r["stem"])

    rows, models = [], {}
    for stem in expected:
        pdir = f"{a.val}/boltz_results_{stem}/predictions/{stem}"
        row, model = read_one(stem, pdir)
        rows.append(row)
        if model is not None:
            models[stem] = model
    print(f"{len(rows)} expected stems; {sum(1 for r in rows if r['status']=='OK')} OK, "
          f"{sum(1 for r in rows if r['status']=='MISSING_FILES')} missing, "
          f"{sum(1 for r in rows if str(r['status']).startswith('VERIFY_FAIL'))} verify-fail")

    # ---- reference medoid per (short, kind) from the pre-registered reference arm, then pose / local RMSDs
    by = {}
    for r in rows:
        if r["status"] != "OK":
            continue
        by.setdefault((r["short"], r["kind"]), []).append(r)
    for (short, kind), group in sorted(by.items()):
        ref_arm = REF_ARM[short]
        refs = [g for g in group if g["arm"] == ref_arm]
        if len(refs) < 2:
            for g in group:
                g["pose_ref"] = "none"
            continue

        def binder_rmsd(x, y):
            if kind == "complex":
                return c3_pose_rmsd(models[x["stem"]], models[y["stem"]], TARGETS)["best_rmsd"]
            P, Q = ca_array(models[y["stem"]][BINDER]), ca_array(models[x["stem"]][BINDER])
            R, t = kabsch(P, Q)
            return float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1))))

        # full pairwise binder-RMSD matrix over ALL arms of this (design, kind): lets the summary compute a
        # reference-free statistic (between-arm mean pairwise RMSD vs within-arm mean pairwise RMSD), because
        # "distance to the HNEU medoid" is biased in favour of the HNEU arm by construction.
        pw = []
        for i in group:
            for j in group:
                if i is j:
                    continue
                pw.append(dict(short=short, kind=kind, stem_a=i["stem"], arm_a=i["arm"], seed_a=i["seed"],
                               stem_b=j["stem"], arm_b=j["arm"], seed_b=j["seed"], rmsd_A=round(binder_rmsd(i, j), 4)))
        pwp = f"{PROJ}/work/redesign/probe/pairwise_rmsd_{short}_{kind}.tsv"
        with open(pwp + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pw[0].keys()), delimiter="\t")
            w.writeheader(); w.writerows(pw)
        os.replace(pwp + ".tmp", pwp)

        sums = {}
        for i in refs:
            sums[i["stem"]] = sum(binder_rmsd(i, j) for j in refs if j is not i)
        medoid = min(sums, key=sums.get)
        med_model = models[medoid]
        med_row = next(g for g in refs if g["stem"] == medoid)
        print(f"  {short}/{kind}: reference arm {ref_arm}, medoid {medoid} (sum RMSD {sums[medoid]:.3f}; "
              f"within-ref-arm pairwise mean {np.mean([binder_rmsd(i,j) for i in refs for j in refs if i is not j]):.3f} A)")
        for g in group:
            g["pose_ref"] = medoid
            g["pose_ref_arm"] = ref_arm
            mm = models[g["stem"]]
            try:
                if kind == "complex":
                    c3 = c3_pose_rmsd(med_model, mm, TARGETS)
                    g["pose_rmsd_c3_A"] = round(c3["best_rmsd"], 4)
                    g["pose_c3_shift"] = c3["best_shift"]
                    # transform that superposes this structure's target onto the medoid's target (best shift)
                    g["pose_rmsd_mono_A"] = None
                else:
                    P, Q = ca_array(mm[BINDER]), ca_array(med_model[BINDER])
                    R, t = kabsch(P, Q)
                    g["pose_rmsd_mono_A"] = round(float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1)))), 4)
                    g["pose_rmsd_c3_A"] = None
            except Exception as e:
                g["pose_note"] = str(e)[:80]
            for p in HIS_POS[short]:
                loc, n = local_window_rmsd(med_model[BINDER], mm[BINDER], p)
                g[f"h{p}_bb9_rmsd_local_A"] = round(loc, 4) if loc is not None else None
                g[f"h{p}_bb9_n_ca"] = n
                if kind == "complex":
                    # same window after TARGET superposition (pose-inclusive); reuse the best C3 shift
                    try:
                        shift = g.get("pose_c3_shift", 0)
                        ref_ca = {c: {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist())
                                      for r in med_model[c] if r.find_atom("CA", "*") is not None} for c in TARGETS}
                        mob_ca = {c: {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist())
                                      for r in mm[c] if r.find_atom("CA", "*") is not None} for c in TARGETS}
                        P, Q = [], []
                        for rc in TARGETS:
                            mc = TARGETS[(TARGETS.index(rc) + shift) % 3]
                            common = sorted(set(ref_ca[rc]) & set(mob_ca[mc]))
                            P += [mob_ca[mc][i] for i in common]; Q += [ref_ca[rc][i] for i in common]
                        R, t = kabsch(np.array(P), np.array(Q))
                        gl, _ = local_window_rmsd(med_model[BINDER], mm[BINDER], p, global_frame=(R, t))
                        g[f"h{p}_bb9_rmsd_global_A"] = round(gl, 4) if gl is not None else None
                    except Exception as e:
                        g[f"h{p}_bb9_rmsd_global_A"] = None
                        g["pose_note"] = str(e)[:80]
        med_row["is_pose_reference_medoid"] = True

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    head = ["stem", "design_id", "short", "arm", "kind", "seed", "status", "ipsae_binder_to_target",
            "interface_pae_median", "pose_rmsd_c3_A", "pose_rmsd_mono_A", "h11_bb9_rmsd_local_A", "h38_bb9_rmsd_local_A"]
    cols = [c for c in head if c in cols] + [c for c in cols if c not in head]
    tmp = a.out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, a.out)
    print(f"wrote {len(rows)} rows x {len(cols)} cols -> {os.path.relpath(a.out, PROJ)}")


if __name__ == "__main__":
    sys.exit(main())
