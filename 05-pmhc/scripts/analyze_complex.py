#!/usr/bin/env python3
"""Per-model analysis of a binder + pMHC prediction: interface metrics split by target chain (HLA / B2M / PEPTIDE), kept apart from the
pMHC-internal interfaces.  Missing inputs give explicit nulls listed in `missing` -- never 0, never a pass.

    analyze_complex.py --cif model.cif [--pae pae.npz] [--conf confidence.json] --binder-chain D --chain-roles A=HLA,B=B2M,C=PEPTIDE \
                       [--ipsae-script tools/src/ipsae/ipsae.py] [--out row.json]

Definitions (all distances Angstrom, heavy atoms):
  contact       binder atom within `--contact` (default 5.0) of a target-chain atom
  interface res residue with >= 1 contact; `if_res_*` are counted per binder and per target chain
  dSASA         SASA(binder) + SASA(target chain) - SASA(binder + that chain) in the SAME model (ProtOr radii, probe 1.4 A), whole chain, no cropping
  local PAE     mean PAE over (binder residue, target residue) pairs where the pair is an interface pair, both directions; global PAE means are also given
  ipSAE         from the official DunbrackLab script, per chain pair, cutoffs `--ipsae-cutoff`; for the 10-residue peptide it is reported but NOT thresholded
                (short chains: d0 / normalisation caveat, PLAN section 3)
"""
from __future__ import annotations
import argparse, json, math, subprocess, sys, re
from pathlib import Path
import numpy as np
import gemmi

KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
HYDROPHOBIC = set("AVILMFWY")


def seq_features(seq: str) -> dict:
    """Sequence-level descriptors.  Non-standard letters (e.g. X from an undesigned backbone) are excluded from the averages and counted in n_unknown."""
    known = "".join(a for a in seq if a in KD)
    n = len(known)
    if n == 0:
        return dict(length=len(seq), n_unknown=len(seq), mean_kyte_doolittle=None, net_charge_ph7=None, frac_hydrophobic=None, n_cys=None,
                    max_single_aa_frac=None, longest_homopolymer=None, min_window12_entropy=None)
    kd = sum(KD[a] for a in known) / n
    pos = known.count("K") + known.count("R") + 0.1 * known.count("H")
    neg = known.count("D") + known.count("E")
    top = max(known.count(a) for a in set(known)) / n
    rep = max((len(m.group(0)) for m in re.finditer(r"(.)\1+", known)), default=1)
    ent = []
    for i in range(0, max(1, n - 11)):
        w = known[i:i + 12]
        p = np.array([w.count(a) for a in set(w)], float) / len(w)
        ent.append(float(-(p * np.log2(p)).sum()))
    return dict(length=len(seq), n_unknown=len(seq) - n, mean_kyte_doolittle=round(kd, 4), net_charge_ph7=round(pos - neg, 2),
                frac_hydrophobic=round(sum(a in HYDROPHOBIC for a in known) / n, 3), n_cys=known.count("C"), max_single_aa_frac=round(top, 3),
                longest_homopolymer=rep, min_window12_entropy=round(min(ent), 3))


def target_similarity(binder_seq: str, targets: dict[str, str]) -> dict:
    """Local-alignment similarity of the binder to each target chain sequence (HLA, B2M, peptide): identity over the aligned segment and the fraction of
    the BINDER covered.  A binder that is a near copy of a target chain (e.g. beta2m) reads the partner, not the peptide, and is also not de novo."""
    from Bio import Align
    al = Align.PairwiseAligner(); al.mode = "local"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -4; al.extend_gap_score = -1
    out = {}
    for role, t in targets.items():
        if len(t) < 20:
            continue
        a = al.align(binder_seq, t)[0]
        ident = sum(1 for (b0, b1), (t0, t1) in zip(*a.aligned) for x, y in zip(binder_seq[b0:b1], t[t0:t1]) if x == y)
        alen = sum(b1 - b0 for b0, b1 in a.aligned[0])
        out[role] = dict(identity=float(round(ident / alen, 3)) if alen else 0.0, aligned_len=int(alen), binder_cover=float(round(alen / len(binder_seq), 3)))
    return out


def chain_seq(ch: gemmi.Chain) -> str:
    return "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in ch if r.entity_type != gemmi.EntityType.Water)


def sasa_of(struct_path: Path, chains: list[str]) -> float | None:
    import biotite.structure as bs
    import biotite.structure.io.pdbx as pdbx
    f = pdbx.CIFFile.read(str(struct_path))
    arr = pdbx.get_structure(f, model=1, use_author_fields=False)
    arr = arr[bs.filter_amino_acids(arr)]
    sel = np.isin(arr.chain_id, chains)
    if not sel.any():
        return None
    return float(np.nansum(bs.sasa(arr[sel], vdw_radii="ProtOr", probe_radius=1.4)))


IPSAE_COLS = ["chn1", "chn2", "pae", "dist", "type", "ipsae", "ipsae_d0chn", "ipsae_d0dom", "iptm_af", "iptm_d0chn", "pdockq", "pdockq2", "lis",
              "n0res", "n0chn", "n0dom", "d0res", "d0chn", "d0dom", "nres1", "nres2", "dist1", "dist2"]


def parse_ipsae_txt(text: str) -> list[dict]:
    """Parse the per-chain-pair table of ipsae.py (header `Chn1 Chn2 PAE Dist Type ipSAE ...`); columns are located by NAME from the header line."""
    rows, header = [], None
    for ln in text.splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "Chn1":
            header = [h.lower() for h in p]; continue
        if header and len(p) >= len(header) - 1 and p[4] in ("asym", "max"):
            d = dict(zip(header, p))
            rows.append(dict(chn1=d["chn1"], chn2=d["chn2"], type=d["type"], ipsae=float(d["ipsae"]), ipsae_d0chn=float(d["ipsae_d0chn"]), ipsae_d0dom=float(d["ipsae_d0dom"]),
                             iptm_af=float(d["iptm_af"]), n0res=int(d["n0res"]), nres1=int(d["nres1"]), nres2=int(d["nres2"])))
    if header is None:
        raise ValueError("ipsae output has no header line")
    return rows


def run_ipsae(script: Path, pae: Path, cif: Path, cutoff: int) -> list[dict]:
    cif, pae, script = Path(cif).resolve(), Path(pae).resolve(), Path(script).resolve()    # ipsae.py writes next to the given path: never pass relative paths
    r = subprocess.run([sys.executable, str(script), str(pae), str(cif), str(cutoff), str(cutoff)], capture_output=True, text=True, cwd=cif.parent)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])
    txt = cif.parent / f"{cif.stem}_{cutoff}_{cutoff}.txt"
    return parse_ipsae_txt(txt.read_text())


def analyze(cif: Path, pae: Path | None, conf: Path | None, binder: str, roles: dict[str, str], contact: float = 5.0, ipsae_script: Path | None = None, ipsae_cutoff: int = 10) -> dict:
    missing, out = [], dict(cif=str(cif), binder_chain=binder, roles=roles)
    st = gemmi.read_structure(str(cif)); st.setup_entities(); m = st[0]
    names = [c.name for c in m]
    if binder not in names:
        raise ValueError(f"binder chain {binder} not in {names}")
    targets = {c: r for c, r in roles.items() if c in names}
    out["target_chains_present"] = sorted(targets)
    bch = m[binder]
    out["binder_sequence"] = chain_seq(bch)
    out["binder_features"] = seq_features(out["binder_sequence"])
    tseq = {r: chain_seq(m[c]) for c, r in roles.items() if c in names}
    out["target_similarity"] = target_similarity(out["binder_sequence"], tseq)
    out["target_copy_flag"] = any(v["identity"] >= 0.5 and v["binder_cover"] >= 0.5 for v in out["target_similarity"].values())   # >= 50 % identical over >= 50 % of the binder
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    # ---- contacts per target chain
    iface = {c: {"b": set(), "t": set(), "pairs": 0} for c in targets}
    pep_min6 = None
    for res in bch:
        for at in res:
            for mk in ns.find_atoms(at.pos, "\0", radius=contact):
                cra = mk.to_cra(m)
                c = cra.chain.name
                if c not in targets:
                    continue
                iface[c]["pairs"] += 1
                iface[c]["b"].add(res.seqid.num); iface[c]["t"].add(cra.residue.seqid.num)
    tot_pairs = sum(v["pairs"] for v in iface.values())
    for c, v in iface.items():
        role = targets[c]
        out[f"contact_pairs_{role}"] = v["pairs"]
        out[f"if_res_binder_{role}"] = len(v["b"])
        out[f"if_res_target_{role}"] = len(v["t"])
        out[f"contact_share_{role}"] = round(v["pairs"] / tot_pairs, 4) if tot_pairs else None
    out["binder_interface_residues_total"] = len(set().union(*[v["b"] for v in iface.values()])) if iface else 0
    # ---- distance of binder to each peptide position (peptide chain, label numbering == assay-construct position)
    pep = [c for c, r in targets.items() if r == "PEPTIDE"]
    if pep:
        per_pos = {}
        for r in m[pep[0]]:
            best = 99.0
            for at in r:
                for mk in ns.find_atoms(at.pos, "\0", radius=8.0):
                    cra = mk.to_cra(m)
                    if cra.chain.name == binder:
                        best = min(best, at.pos.dist(cra.atom.pos))
            per_pos[r.seqid.num] = round(best, 2)
        out["binder_min_dist_to_peptide_pos"] = per_pos
        out["binder_contacts_peptide_pos6"] = bool(per_pos.get(6, 99) <= contact)   # ANY atom of residue 6 (backbone included) -- see the split below
        # position 6 split: the Asp/Gly side chain is what differs between G12D and WT; backbone contact alone cannot discriminate them
        bb_names = {"N", "CA", "C", "O", "OXT"}
        d6 = {"sidechain": None, "backbone": None}
        r6 = [r for r in m[pep[0]] if r.seqid.num == 6]
        if r6:
            for at in r6[0]:
                key = "backbone" if at.name in bb_names else "sidechain"
                for mk in ns.find_atoms(at.pos, "\0", radius=8.0):
                    cra = mk.to_cra(m)
                    if cra.chain.name == binder:
                        dd = at.pos.dist(cra.atom.pos)
                        d6[key] = dd if d6[key] is None else min(d6[key], dd)
            out["pos6_residue"] = r6[0].name
            out["pos6_min_dist_sidechain"] = None if d6["sidechain"] is None else round(d6["sidechain"], 2)   # None for Gly (no side chain) or > 8 A
            out["pos6_min_dist_backbone"] = None if d6["backbone"] is None else round(d6["backbone"], 2)
            out["binder_contacts_pos6_sidechain"] = bool(d6["sidechain"] is not None and d6["sidechain"] <= contact)
        out["peptide_positions_in_contact"] = sorted(p for p, d in per_pos.items() if d <= contact)
    else:
        out["binder_min_dist_to_peptide_pos"] = None; out["binder_contacts_peptide_pos6"] = None; out["peptide_positions_in_contact"] = None
    # ---- buried SASA per target chain (same model)
    try:
        sb = sasa_of(cif, [binder])
        for c, role in targets.items():
            st_ = sasa_of(cif, [c]); sc = sasa_of(cif, [binder, c])
            out[f"dSASA_binder_{role}"] = round(sb + st_ - sc, 1)
    except Exception as e:  # noqa
        missing.append(f"dSASA ({type(e).__name__}: {e})")
    # ---- PAE, confidence
    if pae is not None and Path(pae).exists():
        P = np.load(pae)["pae"]
        P = P[0] if P.ndim == 3 else P
        # token order == polymer residue order of the chains in the cif (Boltz writes one token per residue for proteins)
        order, idx = [], {}
        for c in m:
            idx[c.name] = (len(order), len(order) + len(c)); order += [c.name] * len(c)
        if P.shape[0] != len(order):
            missing.append(f"pae shape {P.shape} != {len(order)} residues")
        else:
            bi0, bi1 = idx[binder]
            for c, role in targets.items():
                t0, t1 = idx[c]
                bt = P[bi0:bi1, t0:t1]; tb = P[t0:t1, bi0:bi1]
                rb = sorted(r - m[binder][0].seqid.num for r in iface[c]["b"]); rt = sorted(r - m[c][0].seqid.num for r in iface[c]["t"])
                rb = [i for i in rb if 0 <= i < bi1 - bi0]; rt = [i for i in rt if 0 <= i < t1 - t0]
                out[f"pae_mean_binder_to_{role}"] = round(float(bt.mean()), 2)
                out[f"pae_mean_{role}_to_binder"] = round(float(tb.mean()), 2)
                if rb and rt:
                    out[f"pae_if_mean_{role}"] = round(float((bt[np.ix_(rb, rt)].mean() + tb[np.ix_(rt, rb)].mean()) / 2), 2)
                    out[f"pae_if_min_{role}"] = round(float(min(bt[np.ix_(rb, rt)].min(), tb[np.ix_(rt, rb)].min())), 2)
                else:
                    out[f"pae_if_mean_{role}"] = None; out[f"pae_if_min_{role}"] = None
                    missing.append(f"no interface pairs with {role}")
            if ipsae_script is not None:
                try:
                    out["ipsae"] = [r for r in run_ipsae(Path(ipsae_script), Path(pae), cif, ipsae_cutoff) if binder in (r["chn1"], r["chn2"])]
                except Exception as e:  # noqa
                    missing.append(f"ipsae ({e})")
    else:
        missing.append("pae file")
    if conf is not None and Path(conf).exists():
        cj = json.loads(Path(conf).read_text())
        keys = ["confidence_score", "ptm", "iptm", "protein_iptm", "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde"]
        out["boltz_conf"] = {k: cj.get(k) for k in keys}
        # pair_chains_iptm keys are chain indices in YAML order; map by position in the cif
        chains_order = [c.name for c in m]
        pc = cj.get("pair_chains_iptm") or {}
        bidx = str(chains_order.index(binder))
        out["pair_iptm_binder_to"] = {targets[c]: pc.get(bidx, {}).get(str(chains_order.index(c))) for c in targets}
        out["pair_iptm_to_binder"] = {targets[c]: pc.get(str(chains_order.index(c)), {}).get(bidx) for c in targets}
        out["pMHC_internal_pair_iptm"] = {f"{targets[a]}-{targets[b]}": pc.get(str(chains_order.index(a)), {}).get(str(chains_order.index(b)))
                                          for a in targets for b in targets if a < b}
    else:
        missing.append("confidence json")
    # ---- per-residue pLDDT of the binder (Boltz writes pLDDT into B-factor, 0-100)
    bf = [np.mean([a.b_iso for a in r]) for r in bch]
    out["binder_plddt_mean"] = round(float(np.mean(bf)), 2) if bf else None
    out["missing"] = missing
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif", required=True); ap.add_argument("--pae"); ap.add_argument("--conf")
    ap.add_argument("--binder-chain", default="auto"); ap.add_argument("--chain-roles", default="auto",
                    help="'auto' = identify HLA/B2M/PEPTIDE/BINDER from the chain SEQUENCES (tools re-letter chains); or e.g. A=HLA,B=B2M,C=PEPTIDE")
    ap.add_argument("--contact", type=float, default=5.0); ap.add_argument("--ipsae-script"); ap.add_argument("--ipsae-cutoff", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.chain_roles == "auto" or a.binder_chain == "auto":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pmhc_checks
        ident = pmhc_checks.structure_roles(Path(a.cif))
        binder = [c for c, r in ident.items() if r == "BINDER"][0]
        roles = {c: r for c, r in ident.items() if r != "BINDER"}
        a.binder_chain = binder
    else:
        roles = dict(kv.split("=") for kv in a.chain_roles.split(","))
    row = analyze(Path(a.cif), Path(a.pae) if a.pae else None, Path(a.conf) if a.conf else None, a.binder_chain, roles, a.contact, Path(a.ipsae_script) if a.ipsae_script else None, a.ipsae_cutoff)
    s = json.dumps(row, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s)
    else:
        print(s)


if __name__ == "__main__":
    main()
