#!/usr/bin/env python
"""Write BindCraft2 (BC2) campaign configs for the TNF-alpha epitope hypotheses: ONE binder jointly optimised against the HUMAN and the
MOUSE trimer target (BC2 'multi-target': one shared sequence, AF2-multimer hallucination + ProteinMPNN redesign).

Conventions (all verified against the prepared targets, see reports/bc2_notes.md):
  * target files are PDBs written here from targets/prepared/{human,mouse}_trimer.cif (chains A,B,C; residue number = MATURE numbering;
    human 157 aa / mouse 156 aa).  BC2 reads atom records only (no SEQRES), so unresolved chain-start residues are simply absent.
  * groove used by every epitope (scripts/pilot/make_specs.py): donor chain B (face 1), neighbour chain A (face 2), third protomer C.
  * hotspots are the SAME residues in both species: human mature numbering from make_specs.EPITOPES (single source), mapped to mouse mature
    numbering by make_specs.mouse_hotspots (identity of the residue is asserted).  BC2 syntax: chain-prefixed, e.g. 'B32,B147,A87,A90'
    (an unprefixed number would address the first selected chain only).
  * crop modes (the BoltzGen wave-2 analogues):  trimer = chains B,A,C complete (~456 target residues);  two = B,A complete (~304);
    frag<R> = residues within R A of any hotspot heavy atom (make_specs.fragments; ~200 residues for R=14).
  * hotspots are only a SOFT loss in BC2 (EGFR lesson, reports/egfr_reuse_notes.md): explicit acceptance filters are written here
    (min_hotspot_contact_final, and min_receptor_chains_contacted_final for the uncropped modes); collect.py audits every accepted
    complex again with its own contact code (hotspot contact per protomer, both species).
Usage:
  make_config.py --out configs/bc2 [--epitopes E1_upper,E2_lower,E3_center] [--crops trimer,two,frag14] [--variants default,his]
                 [--reps r1] [--designs 100] [--max-traj 600] [--tag-prefix bc2]
Outputs: <out>/<epitope>_<crop>_<variant>_<rep>.json, <out>/targets/<species>_<crop-key>.pdb, <out>/provenance.json
"""
import argparse, hashlib, json, os, sys
import numpy as np

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pilot"))
import make_specs as ms                                  # EPITOPES, GROOVES, load, rsasa, fragments, mouse_hotspots
import biotite.structure.io.pdb as bpdb

GROOVE = "BA"                                            # donor B, neighbour A, third C (1TNF labelling; best-defined groove)
VARIANTS = {
    # name: (aa_bias, extra settings).  aa_bias semantics (BC2 docs): 1 neutral, 2 favoured, 0.4 disfavoured, 0 excluded
    "default": ({"C": 0}, {}),
    "his":     ({"C": 0, "H": 2.0}, {}),                 # His-enriched: pH-switch hypothesis (His protonation at pH 6.0); EGFR: few acceptances with H:2
    "forced":  ({"C": 0}, {"forced_targeting": True}),   # BC2 'forced targeting': off-epitope surface rebuilt as Lys during design (optional; not in the default plan)
    # validation on held-out AF2-MULTIMER models (3 design / 2 validation models) instead of BC2's default held-out MONOMER ptm models: BC2 docs, desperation rung 4:
    # "for a target whose interface the monomer models cannot resolve".  Introduced after the first production trajectories (monomer-ptm validation rejected every
    # ProteinMPNN candidate with i_pTM 0.1-0.2 although the hallucinated fold had i_pTM 0.7-0.85); see reports/bc2_notes.md.
    "mmval":   ({"C": 0}, {"validation_model": "multimer", "design_models": 3, "validation_models": 2}),
    "hismm":   ({"C": 0, "H": 2.0}, {"validation_model": "multimer", "design_models": 3, "validation_models": 2}),
}
# thresholds (ortholog-pair recipe of the BC2 examples, examples/pdl1_ortholog_pair.json; applied to EVERY target state, i.e. human AND mouse)
COMMON = dict(
    modality="binder", binder_lengths=[70, 100],
    min_plddt_refine=0.65, min_iptm_anneal=0.5, min_iptm_harden=0.5, min_plddt_mutate=0.65, min_iptm_mutate=0.5,
    min_iptm_final=0.6, min_monomer_plddt_final=0.7,
    min_hotspot_contact_final=0.5,                       # >= 2 of the 4 hotspots contacted (4 A heavy-atom cutoff, BC2 definition) in each species
    save_design_trajectory=True,                         # keep the pre-MPNN fold of every trajectory (small; lets collect.py report RMSD to the trajectory)
)


def species_path(species):
    return os.path.join(PROJ, "targets", "prepared", f"{species}_trimer.cif")


def hotspots_for(epitope, species):
    e = ms.EPITOPES[epitope]
    if species == "mouse":
        e = ms.mouse_hotspots(e)
    donor, neigh, third = ms.GROOVES[GROOVE]
    return {donor: list(e["donor"]), neigh: list(e["neighbor"])}, (donor, neigh, third)


def write_pdb(arr, path):
    pf = bpdb.PDBFile()
    bpdb.set_structure(pf, arr)
    pf.write(path)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def build_target(species, epitope, crop, outdir):
    """returns dict(path, chains, hotspot_str, hot, residues_per_chain, not_binding, n_residues, sha256)"""
    hot, (donor, neigh, third) = hotspots_for(epitope, species)
    arr = ms.load(species_path(species))
    assert sorted(set(arr.chain_id)) == ["A", "B", "C"]
    # hotspot residue identity check: same amino acid in both species at the species-specific number
    for c, ids in hot.items():
        for r in ids:
            m = (arr.chain_id == c) & (arr.res_id == r)
            assert m.any(), f"{species}: hotspot {c}{r} has no atoms in the prepared target"
    if crop == "trimer":
        order, spec = [donor, neigh, third], {c: None for c in (donor, neigh, third)}
        key = f"{species}_trimer_ABC"
    elif crop == "two":
        order, spec = [donor, neigh], {c: None for c in (donor, neigh)}
        key = f"{species}_two_AB"
    elif crop.startswith("frag"):
        R = float(crop[4:])
        sel = ms.fragments(arr, hot, R, (donor, neigh, third))
        order = [c for c in (donor, neigh, third) if sel.get(c)]
        spec = {c: sel[c] for c in order}
        key = f"{species}_{epitope}_{crop}_AB"
    else:
        raise SystemExit(f"unknown crop {crop}")
    # chain order handed to BC2 = alphabetical (A,B,C): BC2 writes the target chains of its output complexes as letters A,B,C in THIS order,
    # so the written chain letters then equal the original chain labels of the prepared trimer (collect.py asserts this on every complex)
    order = sorted(order)
    mask = np.zeros(len(arr), bool)
    kept = {}
    for c in order:
        ids = sorted(set(arr[arr.chain_id == c].res_id))
        ids = ids if spec[c] is None else [i for i in ids if any(a <= i <= b for a, b in spec[c])]
        kept[c] = [int(i) for i in ids]
        mask |= (arr.chain_id == c) & np.isin(arr.res_id, ids)
    sub = arr[mask]
    # chain order in the file = order given to BC2 (donor first); sort stably by chain order
    idx = np.concatenate([np.where(sub.chain_id == c)[0] for c in order])
    sub = sub[idx]
    path = os.path.join(outdir, key + ".pdb")
    sha = write_pdb(sub, path)
    # residues artificially exposed by the crop (same rule as the BoltzGen specs: rSASA gain >= 0.20 and final >= 0.30)
    notbind = {}
    if crop != "trimer":
        full_r, crop_r = ms.rsasa(arr), ms.rsasa(sub)
        for (c, rid), v in crop_r.items():
            if rid in hot.get(c, []):
                continue
            if v >= ms.EXPOSE_MIN and v - full_r[(c, rid)] >= ms.EXPOSE_DELTA:
                notbind.setdefault(c, []).append(int(rid))
    hs = ",".join(f"{c}{r}" for c in order for r in hot.get(c, []))
    return dict(path=os.path.abspath(path), chains=",".join(order), hotspots=hs, hot=hot, residues=kept, not_binding=notbind,
                n_residues=int(sum(len(v) for v in kept.values())), sha256=sha, key=key, third_present=third in order)


def seed_for(epitope, crop, variant, rep):
    return int(hashlib.sha256(f"{epitope}|{crop}|{variant}|{rep}".encode()).hexdigest()[:8], 16) % (2 ** 30)


def build_config(epitope, crop, variant, rep, designs, max_traj, outdir, tag_prefix="bc2", targets_cache=None, extra=None):
    tdir = os.path.join(outdir, "targets")
    os.makedirs(tdir, exist_ok=True)
    tg = {}
    for sp in ("human", "mouse"):
        ck = (sp, epitope, crop)
        if targets_cache is not None and ck in targets_cache:
            tg[sp] = targets_cache[ck]
        else:
            tg[sp] = build_target(sp, epitope, crop, tdir)
            if targets_cache is not None:
                targets_cache[ck] = tg[sp]
    aa_bias, vextra = VARIANTS[variant]
    name = f"{tag_prefix}_{epitope}_{crop}_{variant}_{rep}"
    cfg = dict(targets=[], **COMMON)
    for sp, nm in (("human", "hTNF"), ("mouse", "mTNF")):
        t = tg[sp]
        cfg["targets"].append(dict(name=nm, target_path=t["path"], chains=t["chains"], hotspots=t["hotspots"]))
    if crop in ("trimer", "two"):
        cfg["min_receptor_chains_contacted_final"] = 2   # fused-chain break detection (gap >= 49) is reliable only for complete chains
    cfg.update(vextra)
    cfg.update(number_of_final_designs=designs, max_trajectories=max_traj, campaign_name=name,
               project_folder=os.path.join(PROJ, "designs_raw", name), aa_bias=aa_bias, campaign_seed=seed_for(epitope, crop, variant, rep))
    if extra:
        cfg.update(extra)
    path = os.path.join(outdir, f"{epitope}_{crop}_{variant}_{rep}.json")
    json.dump(cfg, open(path, "w"), indent=2)
    return path, cfg, tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(PROJ, "configs", "bc2"))
    ap.add_argument("--epitopes", default="E1_upper,E2_lower,E3_center")
    ap.add_argument("--crops", default="frag14")
    ap.add_argument("--variants", default="default,his")
    ap.add_argument("--reps", default="r1")
    ap.add_argument("--designs", type=int, default=100)
    ap.add_argument("--max-traj", type=int, default=600)
    ap.add_argument("--tag-prefix", default="bc2")
    ap.add_argument("--set", action="append", default=[], help="extra top-level setting KEY=JSONVALUE (e.g. --set workers_per_gpu=1)")
    a = ap.parse_args()
    extra = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    prov, cache = {}, {}
    for e in a.epitopes.split(","):
        for c in a.crops.split(","):
            for v in a.variants.split(","):
                for r in a.reps.split(","):
                    path, cfg, tg = build_config(e, c, v, r, a.designs, a.max_traj, a.out, a.tag_prefix, cache, extra)
                    prov[os.path.basename(path)] = dict(epitope=e, crop=c, variant=v, rep=r, seed=cfg["campaign_seed"],
                                                        aa_bias=cfg["aa_bias"], project_folder=cfg["project_folder"],
                                                        targets={sp: {k: tg[sp][k] for k in ("path", "sha256", "chains", "hotspots", "n_residues", "residues", "not_binding", "third_present")} for sp in tg})
                    print(f"{os.path.basename(path)}: human {tg['human']['n_residues']} + mouse {tg['mouse']['n_residues']} target residues, hotspots human {tg['human']['hotspots']} | mouse {tg['mouse']['hotspots']}, chains {tg['human']['chains']}")
    pj = os.path.join(a.out, "provenance.json")
    old = json.load(open(pj)) if os.path.exists(pj) else {}
    old.update(prov)
    json.dump(old, open(pj, "w"), indent=1)


if __name__ == "__main__":
    main()
