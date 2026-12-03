#!/usr/bin/env python
"""Interface metrics for binder + homotrimeric TNF predictions (spec sections 8.2 / 8.3).

Everything here is tool-agnostic: inputs are (a) a PAE matrix over residues (rows = scored/aligned residue, cols = error
residue; Boltz-2 / AF-style) with a per-residue chain-id vector, and (b) coordinates read with gemmi.
  * ipSAE (Dunbrack 2025, d0res variant, PAE cutoff 10 A) - per direction and per target protomer
  * interface PAE over residue pairs in contact (CB-CB <= 8 A)
  * heavy-atom contact counts per target protomer -> which groove (protomer pair) the binder occupies
  * C3-symmetry-aware binder RMSD: align the target of the prediction onto the reference target under every cyclic chain
    relabelling (A->B->C->A etc.), measure the binder deviation after target superposition, return the minimum
    (a binder in an equivalent groove is NOT a pose error; only cyclic permutations are valid symmetry operations of a
    homotrimer - reflections/reversals are not).
"""
import itertools
import numpy as np
import gemmi


# ---------------------------------------------------------------- ipSAE ---------------------------------------------
def calc_d0(L, min_d0=1.0):
    L = max(float(L), 19.0)
    return max(1.24 * (L - 15.0) ** (1.0 / 3.0) - 1.8, min_d0)


def ipsae_directional(pae, row_mask, col_mask, pae_cutoff=10.0):
    """For every residue i in rows: d0 from the number of column residues with PAE(i,j) < cutoff; score = mean TM-like term over
    those columns. Returns (max over rows, per-row array)."""
    rows = np.where(row_mask)[0]
    byres = np.zeros(len(rows))
    for k, i in enumerate(rows):
        valid = col_mask & (pae[i] < pae_cutoff)
        n0 = int(valid.sum())
        if n0 == 0:
            continue
        d0 = calc_d0(n0)
        byres[k] = float(np.mean(1.0 / (1.0 + (pae[i][valid] / d0) ** 2)))
    return (float(byres.max()) if len(rows) else 0.0), byres


def ipsae_pair(pae, chain_ids, a, b, pae_cutoff=10.0):
    chain_ids = np.asarray(chain_ids)
    ma, mb = np.isin(chain_ids, list(a) if not isinstance(a, str) else [a]), np.isin(chain_ids, list(b) if not isinstance(b, str) else [b])
    ab, _ = ipsae_directional(pae, ma, mb, pae_cutoff)
    ba, _ = ipsae_directional(pae, mb, ma, pae_cutoff)
    return dict(a_to_b=ab, b_to_a=ba, max=max(ab, ba), min=min(ab, ba))


# ------------------------------------------------------------ geometry --------------------------------------------
def is_placeholder(atom):
    """BoltzGen design-time complexes store side-chain atoms of the designed chain as (0,0,0) placeholders (backbone-only coordinates).
    Such atoms must never enter contact/distance statistics."""
    return abs(atom.pos.x) + abs(atom.pos.y) + abs(atom.pos.z) < 1e-6


def residues_with_cb(chain):
    out = []
    for r in chain:
        if r.het_flag == "H":
            continue
        at = r.find_atom("CB", "*") or r.find_atom("CA", "*")
        if at is not None:
            out.append((r, np.array(at.pos.tolist())))
    return out


def interface_pae(pae, chain_ids, coords_cb, binder, targets, cb_cutoff=8.0):
    """median / mean PAE over (binder residue, target residue) pairs whose CB atoms are within cb_cutoff (both directions pooled)."""
    chain_ids = np.asarray(chain_ids)
    bi = np.where(chain_ids == binder)[0]
    ti = np.where(np.isin(chain_ids, list(targets)))[0]
    d = np.linalg.norm(coords_cb[bi][:, None] - coords_cb[ti][None], axis=2)
    ii, jj = np.where(d <= cb_cutoff)
    if len(ii) == 0:
        return dict(n_pairs=0, median=np.nan, mean=np.nan)
    vals = np.concatenate([pae[bi[ii], ti[jj]], pae[ti[jj], bi[ii]]])
    return dict(n_pairs=int(len(ii)), median=float(np.median(vals)), mean=float(np.mean(vals)))


def contacts_per_chain(model, binder, targets, cutoff=4.5):
    """number of binder heavy atoms within cutoff of each target chain, and number of distinct target residues touched."""
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 6).populate()
    res = {t: set() for t in targets}
    atoms = {t: 0 for t in targets}
    for r in model[binder]:
        for a in r:
            if a.element.name == "H" or is_placeholder(a):
                continue
            for mk in ns.find_atoms(a.pos, "\0", radius=cutoff):
                cra = mk.to_cra(model)
                if cra.chain.name in targets and cra.atom.element.name != "H":
                    if a.pos.dist(cra.atom.pos) <= cutoff:
                        atoms[cra.chain.name] += 1
                        res[cra.chain.name].add(cra.residue.seqid.num)
    return {t: dict(n_atom_contacts=atoms[t], n_target_residues=len(res[t]), residues=sorted(res[t])) for t in targets}


def kabsch(P, Q):
    """rotation R and translation t such that P @ R + t ~ Q (rows are points)"""
    Pc, Qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - Pc).T @ (Q - Qc))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, d])
    R = U @ D @ Vt
    return R, Qc - Pc @ R


def _ca_by_index(chain):
    return {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in chain if r.find_atom("CA", "*") is not None}


def cyclic_permutations(chains):
    chains = list(chains)
    return [tuple(chains[(i + k) % len(chains)] for i in range(len(chains))) for k in range(len(chains))]


def c3_aligned_binder_rmsd(ref_model, mob_model, targets=("A", "B", "C"), ref_binder="Z", mob_binder="Z"):
    """Return dict(best_rmsd, best_perm, rmsd_by_perm) where perm maps ref target chain i -> mob target chain perm[i].
    Target CA atoms are matched by residue number within chain; binder CAs by order (identical sequences required)."""
    ref_ca = {c: _ca_by_index(ref_model[c]) for c in targets}
    mob_ca = {c: _ca_by_index(mob_model[c]) for c in targets}
    rb = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in ref_model[ref_binder]) if a is not None])
    mb = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in mob_model[mob_binder]) if a is not None])
    if len(rb) != len(mb):
        raise ValueError(f"binder length mismatch {len(rb)} vs {len(mb)}")
    out = {}
    for perm in cyclic_permutations(targets):
        P, Q = [], []
        for rc, mc in zip(targets, perm):
            common = sorted(set(ref_ca[rc]) & set(mob_ca[mc]))
            P += [mob_ca[mc][i] for i in common]
            Q += [ref_ca[rc][i] for i in common]
        R, t = kabsch(np.array(P), np.array(Q))
        mb_aligned = mb @ R + t
        out[perm] = float(np.sqrt(np.mean(np.sum((mb_aligned - rb) ** 2, axis=1))))
    best = min(out, key=out.get)
    return dict(best_rmsd=out[best], best_perm=best, rmsd_by_perm=out)


def c3_pose_rmsd(ref_model, mob_model, ref_chains, cycle=("A", "B", "C"), ref_binder="Z", mob_binder="Z"):
    """Binder CA RMSD after superposing the TARGET, minimised over the 3 proper rotations of the homotrimer (cyclic relabellings).

    ref_chains: the target chains present in the reference (a crop may contain only two protomers); cycle: the three chain names of the
    full trimer in the order in which the 3-fold rotation permutes them. For rotation k every ref chain X is matched to chain
    cycle[(index(X)+k) % 3] of the mobile model. Target CAs are matched by residue number, binder CAs by order.
    Returns dict(best_rmsd, best_shift, rmsd_by_shift, n_target_ca)."""
    ref_ca = {c: _ca_by_index(ref_model[c]) for c in ref_chains}
    mob_ca = {c: _ca_by_index(mob_model[c]) for c in cycle}
    rb = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in ref_model[ref_binder]) if a is not None])
    mb = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in mob_model[mob_binder]) if a is not None])
    if len(rb) != len(mb):
        raise ValueError(f"binder length mismatch {len(rb)} vs {len(mb)}")
    out, nres = {}, {}
    for k in range(len(cycle)):
        P, Q = [], []
        for rc in ref_chains:
            mc = cycle[(cycle.index(rc) + k) % len(cycle)]
            common = sorted(set(ref_ca[rc]) & set(mob_ca[mc]))
            P += [mob_ca[mc][i] for i in common]
            Q += [ref_ca[rc][i] for i in common]
        R, t = kabsch(np.array(P), np.array(Q))
        out[k] = float(np.sqrt(np.mean(np.sum(((mb @ R + t) - rb) ** 2, axis=1)))); nres[k] = len(P)
    best = min(out, key=out.get)
    return dict(best_rmsd=out[best], best_shift=best, rmsd_by_shift=out, n_target_ca=nres[best])
