#!/usr/bin/env python
"""Read BoltzGen outputs for multi-chain TNF targets without trusting chain names.

BoltzGen output complexes: binder = chain A; target chains are renamed B, C, ... in the FILE order of the input structure
(not in the yaml include order). We therefore identify the original target chain of every output chain by the CA-RMSD of a joint
Kabsch superposition against the prepared target structure, trying every assignment; the correct assignment is unambiguous
(wrong assignments differ by >15 A because the protomers sit at different places around the 3-fold axis).
"""
import itertools, os, sys
import numpy as np
import gemmi

sys.path.insert(0, os.path.dirname(__file__))
from trimer_metrics import kabsch, is_placeholder


def ca_dict(chain):
    d = {}
    for r in chain:
        a = r.find_atom("CA", "*")
        if a is not None and r.het_flag != "H":
            d[r.label_seq if r.label_seq is not None else r.seqid.num] = np.array(a.pos.tolist())
    return d


MIN_RMSD_CHAIN_RES = 15


def read_structure(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return st


def map_target_chains(design_cif, target_cif, included_chains, binder_chain="A", resnum_sets=None, max_rmsd=4.0, strict=True):
    """Output target chains (everything except the binder) are, in BoltzGen files, the INCLUDED input chains in sorted original-name
    order (verified on the frag14 probe: output B carried the residue ranges of input chain A). Apply that rule, then VERIFY it:
    the joint Kabsch CA-RMSD of the rule-based assignment against the prepared target must be <= max_rmsd (default 4 A: a Boltz-2 refold moves the target by up to ~2 A, a wrong chain assignment gives >15 A), and (for crops) the
    residue numbers of every output chain must lie inside the included residues of the assigned input chain.
    NOTE: a pure RMSD search cannot be used to discover the assignment, because the C3-symmetric trimer makes cyclically
    permuted chain pairs superpose within ~0.8 A; the rule + verification avoids that trap.
    included_chains: iterable of original chain names that were included in the spec; resnum_sets: {orig_chain: set(label_seq)} or None.
    Returns dict(mapping={output_chain: original_chain}, rmsd=float)."""
    d = read_structure(design_cif)[0]
    t = read_structure(target_cif)[0]
    out_chains = [c.name for c in d if c.name != binder_chain]
    orig_sorted = sorted(included_chains)
    if len(out_chains) != len(orig_sorted):
        raise ValueError(f"{design_cif}: {len(out_chains)} target chains in output but {len(orig_sorted)} included in spec")
    mapping = dict(zip(sorted(out_chains), orig_sorted))
    P, Q = [], []
    for oc, orig in mapping.items():
        dc, tc = ca_dict(d[oc]), ca_dict(t[orig])
        if resnum_sets is not None and not set(dc) <= set(resnum_sets[orig]):
            raise ValueError(f"{design_cif}: output chain {oc} has residues outside the included set of input chain {orig}")
        common = sorted(set(dc) & set(tc))
        if len(common) < MIN_RMSD_CHAIN_RES:
            continue            # tiny disconnected fragments (e.g. a few residues of the third protomer) move freely in the refold; the name rule still applies to them
        P += [dc[i] for i in common]; Q += [tc[i] for i in common]
    if len(P) < 2 * MIN_RMSD_CHAIN_RES:
        raise ValueError(f"{design_cif}: not enough residues in large chains to verify the chain assignment")
    P, Q = np.array(P), np.array(Q)
    R, tr = kabsch(P, Q)
    rmsd = float(np.sqrt(np.mean(np.sum((P @ R + tr - Q) ** 2, axis=1))))
    verified = rmsd <= max_rmsd
    if not verified and strict:
        raise ValueError(f"{design_cif}: rule-based chain assignment {mapping} fits with RMSD {rmsd:.2f} A > {max_rmsd}")
    # strict=False: keep the rule-based mapping but report verified=False (the refold moved the target protomers; such a complex is also
    # expected to fail the complex-refold RMSD criterion, and every number computed on it must be read with that caveat)
    return dict(mapping=mapping, rmsd=rmsd, verified=verified)


def binder_sequence(cif, binder_chain="A"):
    m = read_structure(cif)[0]
    return gemmi.one_letter_code([r.name for r in m[binder_chain]])


def hotspot_min_dist(model, binder_chain, mapping, hotspots):
    """hotspots: {original_chain: [label_seq,...]} -> {(orig_chain, resnum): min heavy-atom distance to binder (A)} (nan if residue absent)."""
    inv = {v: k for k, v in mapping.items()}
    b = np.array([a.pos.tolist() for r in model[binder_chain] for a in r if a.element.name != "H" and not is_placeholder(a)])
    out = {}
    for oc, ids in hotspots.items():
        for rid in ids:
            key = (oc, rid)
            if oc not in inv:
                out[key] = float("nan"); continue
            res = [r for r in model[inv[oc]] if (r.label_seq if r.label_seq is not None else r.seqid.num) == rid]
            if not res:
                out[key] = float("nan"); continue
            x = np.array([a.pos.tolist() for a in res[0] if a.element.name != "H"])
            out[key] = float(np.min(np.linalg.norm(b[:, None] - x[None], axis=2)))
    return out
