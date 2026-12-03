#!/usr/bin/env python
"""Parse Boltz-2 trimer+binder predictions (human or mouse, same settings) into one row per (design, species).

For every prediction <name> = [r###__]<design_id>__<species>__<mode> under validation/<tag>/boltz_results_<name>/predictions/<name>/ :
  confidence json (iptm, ptm, complex_plddt, pair_chains_iptm), PAE matrix (npz), per-residue pLDDT (npz), structure (mmCIF)
  -> ipSAE (binder->target, target->binder, per target protomer), interface PAE (CB-CB <= 8 A), binder pLDDT, contacts per protomer,
     the groove (protomer pair) the binder occupies, hotspot distances in THAT groove (roles donor/neighbour), and the C3-aware binder
     pose RMSD against the BoltzGen refolded complex of the same design (target aligned first; minimum over the 3 cyclic relabellings).
Missing files give empty cells and a 'missing' note - never zeros.
usage: parse_boltz.py --val validation/val1 --designs tables/pilot1_tiers.tsv --specs configs/specs/pilot --out tables/val1_predictions.tsv
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
import gemmi

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
import boltzgen_io as bi
import make_specs as ms
from trimer_metrics import ipsae_pair, interface_pae, contacts_per_chain, c3_pose_rmsd, is_placeholder

GROOVES = {frozenset("AC"): ("A", "C"), frozenset("CB"): ("C", "B"), frozenset("BA"): ("B", "A")}      # (donor face-1 chain, neighbour face-2 chain), 1TNF labelling
TARGETS = ("A", "B", "C")


def contact_positions(model, binder="Z", targets=TARGETS, cutoff=4.5):
    """set of (chain, mature position) of target residues with any heavy atom within `cutoff` A of a binder heavy atom"""
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 6).populate()
    out = set()
    for r in model[binder]:
        for a in r:
            if a.element.name == "H" or is_placeholder(a):
                continue
            for mk in ns.find_atoms(a.pos, "\0", radius=cutoff):
                cra = mk.to_cra(model)
                if cra.chain.name in targets:
                    out.add((cra.chain.name, int(cra.residue.label_seq if cra.residue.label_seq is not None else cra.residue.seqid.num)))
    return out


def mouse_to_human_pos(m):
    return m if m <= 71 else m + 1


def load_arrays(pdir, name):
    def one(pat):
        g = glob.glob(os.path.join(pdir, pat)); return g[0] if g else None
    return dict(cif=one(f"{name}_model_0.cif"), conf=one(f"confidence_{name}_model_0.json"), pae=one(f"pae_{name}_model_0.npz"), plddt=one(f"plddt_{name}_model_0.npz"))


def token_table(model, chain_order):
    ch, cb, ca_idx = [], [], []
    for cname in chain_order:
        for r in model[cname]:
            a = r.find_atom("CB", "*") or r.find_atom("CA", "*")
            ch.append(cname); cb.append(a.pos.tolist())
    return np.array(ch), np.array(cb)


def analyse(name, pdir, design_row, side, boltzgen_refold_cif, target_cif, pred_species="human"):
    f = load_arrays(pdir, name)
    out = dict(prediction=name)
    if f["cif"] is None or f["conf"] is None:
        out["note"] = "missing prediction files"; return out
    model = bi.read_structure(f["cif"])[0]
    conf = json.load(open(f["conf"]))
    chain_order = [c.name for c in model]
    out.update(iptm=conf.get("iptm"), ptm=conf.get("ptm"), complex_plddt=conf.get("complex_plddt"), complex_iplddt=conf.get("complex_iplddt"))
    chains, cbxyz = token_table(model, chain_order)
    if f["pae"] is not None:
        pae = np.load(f["pae"])["pae"]
        if pae.shape[0] == len(chains):
            for tc in TARGETS:
                r = ipsae_pair(pae, chains, "Z", tc); out[f"ipsae_Z_to_{tc}"] = round(r["a_to_b"], 4)
            r_all = ipsae_pair(pae, chains, "Z", TARGETS)
            out["ipsae_binder_to_target"] = round(r_all["a_to_b"], 4); out["ipsae_target_to_binder"] = round(r_all["b_to_a"], 4)
            # same metric with the unresolved N-terminal tail (mature 1-8) removed from the target token set: the tail is disordered in the crystals,
            # differs between human and mouse, and Boltz-2 places it arbitrarily (both val1 human-supported designs contacted V1/R2/S3)
            ex = chains.astype(object).copy(); pos = np.concatenate([np.arange(1, int((chains == c).sum()) + 1) for c in chain_order])
            ex[(pos <= 8) & np.isin(chains, list(TARGETS))] = "N"
            out["ipsae_binder_to_target_noNterm"] = round(ipsae_pair(pae, ex, "Z", TARGETS)["a_to_b"], 4)
            ip = interface_pae(pae, chains, cbxyz, "Z", TARGETS)
            out["interface_pae_median"] = None if ip["n_pairs"] == 0 else round(ip["median"], 2); out["interface_pairs"] = ip["n_pairs"]
        else:
            out["note"] = f"pae shape {pae.shape} != tokens {len(chains)}"
    if f["plddt"] is not None:
        pl = np.load(f["plddt"])["plddt"]; pl = pl * 100.0 if np.nanmax(pl) <= 1.0 else pl
        if len(pl) == len(chains):
            out["binder_plddt_median"] = round(float(np.median(pl[chains == "Z"])), 1)
    cp = contact_positions(model, "Z", TARGETS)
    hp = [(c, mouse_to_human_pos(p) if pred_species == "mouse" else p) for c, p in cp]
    bad = ms.nonconserved_positions("human")
    out["n_contacts_nterm_tail"] = sum(1 for c, p in hp if p <= 8)
    out["n_contacts_nonconserved"] = sum(1 for c, p in hp if p in bad and p > 8)
    out["n_contact_residues_total"] = len(cp)
    cc = contacts_per_chain(model, "Z", TARGETS)
    out.update({f"contacts_{c}": cc[c]["n_target_residues"] for c in TARGETS})
    # groove occupied = pair of protomers with the largest min(contacts)
    best = max(((frozenset((a, b)), min(cc[a]["n_target_residues"], cc[b]["n_target_residues"])) for a in TARGETS for b in TARGETS if a < b), key=lambda x: x[1])
    out["groove_pair"] = "".join(sorted(best[0])); out["groove_min_contacts"] = best[1]
    donor, neigh = GROOVES[best[0]]
    out["groove_donor"], out["groove_neighbor"] = donor, neigh
    out["bridges_two_protomers"] = bool(best[1] >= 3)
    if side is None:                      # calibration sequences have no designed epitope: report the generic interface metrics only
        return out
    # hotspots = the epitope's residues written in the numbering of the PREDICTED species (human mature, or mouse mature through the alignment map)
    ep = ms.EPITOPES[side["epitope"]]
    ep = ms.mouse_hotspots(ep) if pred_species == "mouse" else ep
    hot = {donor: ep["donor"], neigh: ep["neighbor"]}
    # NB: the spec's hotspot dict is keyed by the ORIGINAL chain names of the designed groove; roles transfer to whichever groove is occupied
    hd = bi.hotspot_min_dist(model, "Z", {c: c for c in TARGETS}, hot)
    for (oc, rid), v in hd.items():
        out[f"d_{oc}{rid}"] = None if v != v else round(v, 2)
    out["n_hotspots_contacted"] = int(sum(1 for v in hd.values() if v == v and v <= 4.5))
    # pose consistency against the BoltzGen refolded complex (C3-aware)
    side_species = side.get("species", "human")
    if isinstance(boltzgen_refold_cif, str) and boltzgen_refold_cif and os.path.exists(boltzgen_refold_cif) and side_species == pred_species:   # cross-species poses are compared by compare_species.py instead
        inc = list(side["include"]); sets = {c: (None if rng is None else {i for a, b in rng for i in range(a, b + 1)}) for c, rng in side["include"].items()}
        sets = {c: (v if v is not None else set(range(1, 158))) for c, v in sets.items()}
        mp = bi.map_target_chains(boltzgen_refold_cif, f"{os.path.dirname(os.path.dirname(os.path.abspath(target_cif)))}/prepared/{side_species}_trimer.cif", inc, resnum_sets=sets)
        ref = bi.read_structure(boltzgen_refold_cif)[0]
        # rename chains of the reference model to original names (binder A -> Z)
        st = gemmi.Structure(); mm = gemmi.Model("1")
        for src, new in [("A", "Z")] + list(mp["mapping"].items()):
            ch = gemmi.Chain(new)
            for r in ref[src]:
                r2 = gemmi.Residue(); r2.name = r.name; r2.seqid = gemmi.SeqId((r.label_seq if src != "A" else r.seqid.num), " ")
                for a in r:
                    if not is_placeholder(a): r2.add_atom(a)
                ch.add_residue(r2)
            mm.add_chain(ch)
        st.add_model(mm)
        pr = c3_pose_rmsd(st[0], model, ref_chains=tuple(mp["mapping"].values()))
        out["pose_rmsd_vs_boltzgen_refold_A"] = round(pr["best_rmsd"], 2); out["pose_best_shift"] = pr["best_shift"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True); ap.add_argument("--designs", required=True); ap.add_argument("--specs", required=True)
    ap.add_argument("--target", default="/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/targets/prepared/human_trimer.cif"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.designs, sep="\t").set_index("design_id", drop=False)
    rows = []
    for pdir in sorted(glob.glob(f"{a.val}/boltz_results_*/predictions/*")):
        name = os.path.basename(pdir)
        m = re.match(r"(?:r\d+__)?((?:tnf|cal)_[0-9a-f]{12})__(human|mouse)__(trimer|two)$", name)
        if not m: continue
        did, sp, mode = m.groups()
        if did not in d.index: continue
        row = d.loc[did]
        has_spec = "spec_name" in row.index and isinstance(row.get("spec_name"), str)
        side = None
        if has_spec:
            cand = [f"{sd}/{row.spec_name}.json" for sd in a.specs.split(",")]       # --specs may list several directories (comma-separated)
            side = json.load(open(next(c for c in cand if os.path.exists(c))))
        res = analyse(name, pdir, row, side, row.get("complex_cif") if has_spec else None, a.target, pred_species=sp)
        res.update(design_id=did, species=sp, mode=mode, epitope_id=row.get("epitope_id") if has_spec else "calibration")
        rows.append(res)
    out = pd.DataFrame(rows)
    tmp = a.out + f".tmp{os.getpid()}"
    out.to_csv(tmp, sep="\t", index=False); os.replace(tmp, a.out)             # atomic: concurrent readers never see a half-written table
    print(f"wrote {a.out}: {len(out)} predictions")


if __name__ == "__main__":
    main()
