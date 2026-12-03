#!/usr/bin/env python
"""Step 07: summary matrices (mature position x binder), binder 'sites', groove occupancy and footprint overlaps in the 1TNF frame.

Re-runs the interface analysis in memory (needs binder coordinates for the steric comparison) and reads nothing else.
Outputs (references/epitope_sets/):
  binder_sites.tsv                    binder instance -> footprint-cluster ('site') assignment
  epitope_matrix_by_binder_core.tsv   rows = HUMAN mature positions 1..157, columns = binder group/site, value = fraction of the group's instances in
                                      which the position is a CORE residue (contact <= 4.5 A AND dSASA >= 1 A^2) on any protomer
  epitope_matrix_by_binder_any.tsv    same, residue counted if contact OR dSASA criterion
  epitope_matrix_by_class.tsv         rows = positions, columns = binder classes (receptor_TNFR1, receptor_TNFR2, antibody, nanobody, small_molecule, other_binder):
                                      number of binder group/sites of that class touching the position (core) ; plus n_classes_core / n_classes_any (4 required classes)
  footprint_overlap_pairs.tsv         pairwise footprint overlap + steric overlap of binder group/sites in the common 1TNF frame
  groove_occupancy.tsv                per complex: which TNF protomer pairs (grooves) each binder copy occupies
"""
import os, sys, json, itertools, collections, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import epitope_analysis as EA
import tnf_lib as L
from complex_config import CONFIG, SUPPLEMENTARY

OUT = f"{L.PROJ}/references/epitope_sets"
REQ_CLASSES = ["receptor", "antibody", "nanobody", "small_molecule"]       # the four classes asked for in the figure
JACC_SITE = 0.30
SPORADIC_MAX_N = 2


def class_label(cls, sub):
    if cls == "receptor":
        return "receptor_" + ("TNFR2" if "TNFR2" in sub else "TNFR1")
    return cls


def fp_sets(records, which="core"):
    """Footprint of one instance: dict frame_chain -> set(human mature positions);  also position-only set."""
    f = collections.defaultdict(set)
    allpos = set()
    for r in records:
        if r["tnf_mature_position"] == "" or r["frame_chain_1TNF"] == "":
            continue
        ok = (r["epitope_class"] == "both") if which == "core" else True
        if ok:
            f[r["frame_chain_1TNF"]].add(int(r["tnf_mature_position"]))
            allpos.add(int(r["tnf_mature_position"]))
    return dict(f), allpos


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 0.0


def main():
    t0 = time.time()
    items = []
    for pid in CONFIG:
        if not CONFIG[pid]["binders"]:
            continue
        E, out = EA.run_entry(pid)
        for o in out:
            ins = o["ins"]; fr = o["frame"]
            cls = class_label(ins["spec"]["cls"], ins["spec"]["sub"])
            core, corepos = fp_sets(o["records"], "core")
            anyf, anypos = fp_sets(o["records"], "any")
            majors = [u for u, p in ins["prot"].items() if p["major"]]
            items.append(dict(pid=pid, asm=o["res"]["label"], inst=ins["inst"]["label"], name=ins["spec"]["name"], cls=cls,
                              base_cls=ins["spec"]["cls"], sub=ins["spec"]["sub"], total=ins["total_dSASA"], n_major=len(majors),
                              core=core, corepos=corepos, anyf=anyf, anypos=anypos, o=o, fr=fr))
    print("instances", len(items), f"{time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ sites (footprint clusters inside each pdb x binder name)
    groups = collections.defaultdict(list)
    for i, it in enumerate(items):
        groups[(it["pid"], it["name"])].append(i)
    for key, idx in groups.items():
        # leader clustering (no chaining): instances sorted by buried area; an instance joins the first cluster whose leader
        # has Jaccard >= JACC_SITE on position-level core sets, otherwise it founds a new cluster (a new 'site')
        comp = collections.defaultdict(list)
        leaders = []
        for i in sorted(idx, key=lambda j: -items[j]["total"]):
            for lead in leaders:
                if jacc(items[i]["corepos"], items[lead]["corepos"]) >= JACC_SITE:
                    comp[lead].append(i); break
            else:
                leaders.append(i); comp[i].append(i)
        ordered = sorted(comp.values(), key=lambda m: (-len(m), -max(items[i]["total"] for i in m)))
        for k, members in enumerate(ordered):
            sporadic = len(members) <= SPORADIC_MAX_N and len(ordered) > 1 and len(members) < 0.25 * len(idx)
            for i in members:
                items[i]["site"] = f"site{k + 1}"
                items[i]["sporadic"] = bool(sporadic)
                items[i]["site_n"] = len(members)
    for it in items:
        it["gkey"] = (f"{it['pid']}:{it['name']}" + (f" [{it['site']}]" if len({x['site'] for x in items if x['pid'] == it['pid'] and x['name'] == it['name']}) > 1 else "")
                      + (" (supplementary)" if it["pid"] in SUPPLEMENTARY else ""))
        it["in_class_aggregate"] = (it["pid"] not in SUPPLEMENTARY) and it["site"] == "site1" and not it["sporadic"]
    pd.DataFrame([dict(pdb_id=it["pid"], assembly_id=it["asm"], binder_instance=it["inst"], binder_name=it["name"], binder_class=it["cls"],
                       site=it["site"], n_instances_in_site=it["site_n"], sporadic_site_excluded_from_matrices=int(it["sporadic"]),
                       counted_in_class_aggregates=int(it["in_class_aggregate"]),
                       group_key=it["gkey"], total_dSASA_A2=round(it["total"], 1), n_core_positions=len(it["corepos"]),
                       core_positions=" ".join(map(str, sorted(it["corepos"])))) for it in items]
                 ).to_csv(f"{OUT}/binder_sites.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------ matrices
    gk = collections.OrderedDict()
    for it in items:
        if it["sporadic"]:
            continue
        gk.setdefault(it["gkey"], []).append(it)
    pos = list(range(1, 158))
    core_m = pd.DataFrame(0.0, index=pos, columns=list(gk))
    any_m = pd.DataFrame(0.0, index=pos, columns=list(gk))
    for g, its in gk.items():
        for it in its:
            for p in it["corepos"]:
                if 1 <= p <= 157:
                    core_m.loc[p, g] += 1.0 / len(its)
            for p in it["anypos"]:
                if 1 <= p <= 157:
                    any_m.loc[p, g] += 1.0 / len(its)
    core_m = core_m.round(2); any_m = any_m.round(2)
    for m, nm in ((core_m, "core"), (any_m, "any")):
        mm = m.copy()
        mm.insert(0, "human_residue", [L.HUMAN_OFFICIAL[p - 1] for p in pos])
        mm.index.name = "human_mature_position"
        mm.to_csv(f"{OUT}/epitope_matrix_by_binder_{nm}.tsv", sep="\t")
    classes = ["receptor_TNFR1", "receptor_TNFR2", "antibody", "nanobody", "small_molecule", "other_binder"]
    cls_core = pd.DataFrame(0, index=pos, columns=classes)
    cls_any = pd.DataFrame(0, index=pos, columns=classes)
    gcls = {g: its[0]["cls"] for g, its in gk.items()}
    agg_groups = [g for g, its in gk.items() if its[0]["in_class_aggregate"]]
    for g in agg_groups:
        cls_core[gcls[g]] += (core_m[g] > 0).astype(int)
        cls_any[gcls[g]] += (any_m[g] > 0).astype(int)
    def merge_req(df):
        r = pd.DataFrame(index=pos)
        r["receptor"] = ((df["receptor_TNFR1"] + df["receptor_TNFR2"]) > 0).astype(int)
        for c in ("antibody", "nanobody", "small_molecule"):
            r[c] = (df[c] > 0).astype(int)
        return r.sum(axis=1)
    out = pd.DataFrame({"human_residue": [L.HUMAN_OFFICIAL[p - 1] for p in pos]}, index=pos)
    for c in classes:
        out[f"n_groups_core_{c}"] = cls_core[c]
    for c in classes:
        out[f"n_groups_any_{c}"] = cls_any[c]
    out["n_classes_core_of4"] = merge_req(cls_core)
    out["n_classes_any_of4"] = merge_req(cls_any)
    out["n_classes_core_of5_with_other"] = out["n_classes_core_of4"] + (cls_core["other_binder"] > 0).astype(int)
    # human -> mouse aligned residue (own global alignment of the official mature sequences; mouse position without human partner is omitted)
    m2h = L.human_mouse_map()
    h2m = {h: m for m, h in m2h.items()}
    out["mouse_mature_position_aligned"] = [h2m.get(p, "") for p in pos]
    out["mouse_residue_aligned"] = [L.MOUSE_OFFICIAL[h2m[p] - 1] if p in h2m else "-" for p in pos]
    out["human_mouse_identical"] = [int(p in h2m and L.MOUSE_OFFICIAL[h2m[p] - 1] == L.HUMAN_OFFICIAL[p - 1]) for p in pos]
    out.index.name = "human_mature_position"
    out.to_csv(f"{OUT}/epitope_matrix_by_class.tsv", sep="\t")

    # ------------------------------------------------------------------ 1TNF-frame overlaps
    ref = EA.ref1tnf()
    def chain_fit(src, dst):
        P = np.array([ref[src][m] for m in sorted(ref[src]) if m in ref[dst]])
        Q = np.array([ref[dst][m] for m in sorted(ref[src]) if m in ref[dst]])
        R, t = L.kabsch(P, Q)
        return R, t
    rot = {0: (np.eye(3), np.zeros(3)), 1: chain_fit("A", "B"), 2: chain_fit("A", "C")}   # rho: A->A, A->B, A->C (3-fold copies in 1TNF)
    chain_of_rho = {0: "A", 1: "B", 2: "C"}

    def medoid(its):
        best = None
        for it in its:
            s = np.mean([jacc(it["corepos"], o["corepos"]) for o in its])
            key = (s, it["total"])
            if best is None or key > best[0]:
                best = (key, it)
        return best[1]

    reps = {g: medoid(its) for g, its in gk.items()}

    def atoms_frame(it):
        cx = it["o"]["res"]["cx"]
        B = it["o"]["ins"]["B"]
        fr = it["fr"]
        X = cx.xyz[B] @ fr["R"].T + fr["t"]
        # interface-proximal atoms: within 8 A of any TNF atom of the same complex
        T = it["o"]["res"]["T"]
        tr = L.cKDTree(cx.xyz[T])
        d, _ = tr.query(cx.xyz[B])
        return X, d <= 8.0

    CH = "ABC"
    def rotate_fp(f, rho):
        """Cyclic relabelling A->B->C of a footprint (the same binder bound to another protomer/groove of the trimer)."""
        return {CH[(CH.index(c) + rho) % 3]: set(v) for c, v in f.items()}

    def overlap(fx, fy):
        sx = {(c, p) for c, s in fx.items() for p in s}
        sy = {(c, p) for c, s in fy.items() for p in s}
        sh = sx & sy
        return len(sh), len(sx), len(sy), (len(sh) / len(sx | sy) if (sx | sy) else 0.0), sh

    frame_atoms = {}
    def atoms_cached(it):
        k = id(it)
        if k not in frame_atoms:
            frame_atoms[k] = atoms_frame(it)
        return frame_atoms[k]

    rows = []
    gl = list(reps)
    for ga, gb in itertools.combinations(gl, 2):
        a = reps[ga]; b = reps[gb]
        best = None            # best residue overlap
        bestc = None           # largest steric overlap over the placements that can touch the common groove (rho 0 or 1)
        for (x, y, xname) in ((a, b, "A"), (b, a, "B")):
            # the binder x may be moved to another protomer/groove of the trimer (rho) only when it contacts essentially ONE protomer
            rhos = [0, 1, 2] if x["n_major"] <= 1 else [0]
            for rho in rhos:
                n, nx, ny, jj, sh = overlap(rotate_fp(x["core"], rho), y["core"])
                X, px = atoms_cached(x); Y, py = atoms_cached(y)
                if rho > 0:
                    Rr, tr_ = rot[rho]; X = X @ Rr.T + tr_
                tY = L.cKDTree(Y[py]); dd, _ = tY.query(X[px])
                n25 = int(np.sum(dd < 2.5)); f30 = float(np.mean(dd < 3.0)) if len(dd) else 0.0
                cand = dict(n=n, jj=jj, rho=rho, moved=xname, nx=nx, ny=ny, sh=sh, n25=n25, f30=f30)
                if best is None or (cand["n"], cand["jj"]) > (best["n"], best["jj"]):
                    best = cand
                if rho in (0, 1) and (bestc is None or cand["n25"] > bestc["n25"]):
                    bestc = cand
        sizeA = best["nx"] if best["moved"] == "A" else best["ny"]
        sizeB = best["ny"] if best["moved"] == "A" else best["nx"]
        rows.append(dict(binder_A=ga, class_A=a["cls"], binder_B=gb, class_B=b["cls"],
                         shared_footprint_residues=best["n"], size_A=sizeA, size_B=sizeB, jaccard=round(best["jj"], 3),
                         frac_of_smaller_shared=round(best["n"] / max(1, min(sizeA, sizeB)), 3),
                         placement=("single-protomer binder " + best["moved"] + " moved by rho=" + str(best["rho"]) if best["rho"] else "common groove (rho=0)"),
                         steric_atom_pairs_lt2p5A=bestc["n25"], frac_interface_atoms_of_moved_within_3A=round(bestc["f30"], 3),
                         steric_placement=("single-protomer binder " + bestc["moved"] + " moved by rho=" + str(bestc["rho"]) if bestc["rho"] else "common groove (rho=0)"),
                         shared_frameChain_positions=" ".join(f"{c}{p}" for c, p in sorted(best["sh"], key=lambda t: (t[0], t[1])))))
    pd.DataFrame(rows).to_csv(f"{OUT}/footprint_overlap_pairs.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------ groove occupancy
    ROLE_DEF = ("L/R protomer roles (common 1TNF frame): the groove is the interface between two adjacent protomers; R = cyclic successor of L in the A->B->C order of the 1TNF trimer "
                "(L is superposed on 1TNF chain A, R on chain B). R = face-1 DONOR: the protomer that supplies the AA'-loop / C-D / E-F / G-H surface (approx. positions 20-35, 65-67, 110-115, 143-149; "
                "the 'primary' receptor footprint, e.g. TNFR2 CRD2/3 contacts Q21,E23,R31,R32,A33,D143 on it). L = face-2 NEIGHBOUR: the adjacent protomer that supplies the D-E strand/loop and "
                "neighbouring surface (approx. positions 71-98 and 127-138; e.g. S86,Y87,P90). Single-protomer binders have L = the one contacted protomer and no R.")
    occ = []
    by_complex = collections.defaultdict(list)
    for it in items:
        by_complex[(it["pid"], it["asm"], it["name"])].append(it)
    for (pid, asm, name), its in by_complex.items():
        Ls, Rs = [], []
        for it in its:
            fr = it["fr"]
            ins = it["o"]["ins"]
            if it["n_major"] >= 2 and fr and fr["Rr"] is not None:
                Ls.append(str(fr["L"])); Rs.append(str(fr["Rr"]))
            elif it["n_major"] <= 1:
                Ls.append(str(ins["primary"])); Rs.append("-")
            else:   # three major protomers (trimer-centre binder): L = primary, R = its cyclic successor
                Ls.append(str(fr["L"] if fr else ins["primary"])); Rs.append(str(fr["Rr"]) if fr and fr["Rr"] is not None else "-")
        pairs_ = {f"{l}/{r}" for l, r in zip(Ls, Rs)}
        occ.append(dict(pdb_id=pid, assembly_id=asm, binder_name=name, binder_class=its[0]["cls"], n_copies=len(its),
                        binding_mode=("inter-protomer groove" if all(i["n_major"] == 2 for i in its) else ("trimer centre" if all(i["n_major"] >= 3 for i in its) else ("single protomer (+minor)" if all(i["n_major"] <= 1 for i in its) else "mixed"))),
                        n_distinct_grooves_or_protomers=len(pairs_),
                        L_protomer_face2_neighbour_per_copy=";".join(Ls), R_protomer_face1_donor_per_copy=";".join(Rs),
                        groove_pairs_L_over_R=";".join(f"{l}/{r}" for l, r in zip(Ls, Rs)),
                        frame_mode=its[0]["fr"]["mode"] if its[0]["fr"] else "", role_definition=ROLE_DEF))
    pd.DataFrame(occ).to_csv(f"{OUT}/groove_occupancy.tsv", sep="\t", index=False)
    print("done", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
