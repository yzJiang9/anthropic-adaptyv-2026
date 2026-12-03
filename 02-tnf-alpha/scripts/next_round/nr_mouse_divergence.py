#!/usr/bin/env python
"""NR_mouse step 2: human-vs-mouse pose comparison of the SAME predictor / SAME replicate (AF2 model 1,2; Boltz-2 seeds 1,2,3).

For every (design, predictor, replicate) with BOTH a human and a mouse complex:
  * ipSAE (binder->target) and interface PAE median ('ipAE') for both species, read from the frozen per-prediction tables
    (tables/af2mm_*.tsv for AF2, tables/<tag>_predictions.tsv for Boltz-2) - NOT recomputed here.
  * binder CA RMSD of the mouse complex against the human complex after superposing the TARGET only, minimised over the three
    cyclic relabellings of the homotrimer (C3; same logic as scripts/campaign/pose_consistency.py / trimer_metrics.c3_pose_rmsd),
    with human<->mouse residue correspondence taken from targets/human_mouse_alignment_table.tsv (one gap: human Thr72 has no
    mouse partner; mouse m -> human m for m<=71, m+1 for m>=72).
  * fraction of the human-complex interface target residues (4.5 A heavy-atom contacts, mature numbering, chain-aware under the
    best C3 relabelling) that are also contacted in the mouse complex.
Nothing here is binding evidence: these are structural descriptors of two predictors' outputs.

usage: nr_mouse_divergence.py [--out tables/nr_mouse_divergence.tsv]
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
from trimer_metrics import kabsch, is_placeholder

CYCLE = ("A", "B", "C")
DESIGNS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906",
           "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0"]
# Boltz-2 tag families actually present for each design (seed 1 = base tag, seed N = zseedN<tag>); the seeds actually
# available per (design, species) are listed in tables/nr_mouse_protocol_audit.tsv ("seeds available for the 8 designs")
BOLTZ_FAMILY = {"tnf_710d8f6b6048": "rd4d36p1", "tnf_d966d65a9354": "rd4d36p1", "tnf_db5e518eb906": "rd4d36p1",
                "tnf_53fc93d7102e": "rd4d36p1", "tnf_7c24a9f4c502": "rd4d36p1",
                "tnf_ce93a0f593a3": "rd4ind", "tnf_ce86350da214": "rd4ind", "tnf_6f7731a6dde0": ("panel2", "rs4")}


# ------------------------------------------------------------------ numbering
def load_alignment():
    h2m, m2h = {}, {}
    with open(f"{PROJ}/targets/human_mouse_alignment_table.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["human_mature"] and r["mouse_mature"]:
                h, m = int(r["human_mature"]), int(r["mouse_mature"])
                h2m[h] = m; m2h[m] = h
    return h2m, m2h


H2M, M2H = load_alignment()


def to_human(pos, species):
    return pos if species == "human" else M2H.get(pos)


# ------------------------------------------------------------------ structures
def read_model(path):
    st = gemmi.read_structure(path); st.setup_entities(); return st[0]


def ca_by_pos(chain):
    out = {}
    for r in chain:
        a = r.find_atom("CA", "*")
        if a is not None and not is_placeholder(a):
            out[int(r.seqid.num)] = np.array([a.pos.x, a.pos.y, a.pos.z])
    return out


def binder_ca(model):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for a in (r.find_atom("CA", "*") for r in model["Z"]) if a is not None])


def contact_set(model, cutoff=4.5):
    """{(chain, mature_pos)} of target residues with a heavy atom within cutoff of a binder heavy atom"""
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 6).populate()
    out = set()
    for r in model["Z"]:
        for a in r:
            if a.element.name == "H" or is_placeholder(a):
                continue
            for mk in ns.find_atoms(a.pos, "\0", radius=cutoff):
                cra = mk.to_cra(model)
                if cra.chain.name in CYCLE and cra.atom.element.name != "H" and a.pos.dist(cra.atom.pos) <= cutoff:
                    out.add((cra.chain.name, int(cra.residue.seqid.num)))
    return out


def c3_cross_species(hum, mou, min_human_pos=9):
    """binder CA RMSD (mouse onto human) after target-only superposition, minimised over the 3 cyclic relabellings.
    Target CAs are paired through the human<->mouse alignment; human Thr72 (no mouse partner) and the disordered
    N-terminal tail (human positions < min_human_pos) are excluded from the fit."""
    hca = {c: ca_by_pos(hum[c]) for c in CYCLE}
    mca = {c: ca_by_pos(mou[c]) for c in CYCLE}
    hb, mb = binder_ca(hum), binder_ca(mou)
    if len(hb) != len(mb):
        raise ValueError(f"binder length mismatch {len(hb)} vs {len(mb)}")
    res = {}
    for k in range(3):
        P, Q = [], []
        for i, hc in enumerate(CYCLE):
            mc = CYCLE[(i + k) % 3]
            for hp, hxyz in sorted(hca[hc].items()):
                if hp < min_human_pos or hp not in H2M:
                    continue
                mp = H2M[hp]
                if mp in mca[mc]:
                    P.append(mca[mc][mp]); Q.append(hxyz)
        R, t = kabsch(np.array(P), np.array(Q))
        res[k] = dict(rmsd=float(np.sqrt(np.mean(np.sum(((mb @ R + t) - hb) ** 2, axis=1)))), n=len(P),
                      target_rmsd=float(np.sqrt(np.mean(np.sum(((np.array(P) @ R + t) - np.array(Q)) ** 2, axis=1)))))
    best = min(res, key=lambda k: res[k]["rmsd"])
    return best, res


def interface_recovery(hum, mou, shift):
    """fraction of the human-complex interface target residues that are also contacted in the mouse complex under
    chain relabelling `shift` (human chain CYCLE[i] <-> mouse chain CYCLE[(i+shift)%3]) and the human<->mouse alignment."""
    hset = contact_set(hum)
    mset = contact_set(mou)
    m_mapped = set()
    for c, p in mset:
        hp = M2H.get(p)
        if hp is None:
            continue
        i = CYCLE.index(c)
        hc = CYCLE[(i - shift) % 3]
        m_mapped.add((hc, hp))
    # human residues whose mouse partner exists at all (human Thr72 can never be recovered)
    recoverable = {(c, p) for c, p in hset if p in H2M}
    shared = recoverable & m_mapped
    return dict(n_human_contacts=len(hset), n_mouse_contacts=len(mset), n_human_recoverable=len(recoverable),
                n_shared=len(shared), frac_recovered=round(len(shared) / len(recoverable), 3) if recoverable else None,
                human_contacts=";".join(f"{c}{p}" for c, p in sorted(hset, key=lambda x: (x[0], x[1]))),
                mouse_contacts_in_human_numbering=";".join(f"{c}{p}" for c, p in sorted(m_mapped, key=lambda x: (x[0], x[1]))))


# ------------------------------------------------------------------ score lookup
def af2_rows():
    """design -> (species, model) -> row, from all frozen tables/af2mm_*.tsv (fused_template, seed 0; seed noted)"""
    out = {}
    for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_*.tsv")):
        if "_agg" in f:
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["design_id"] in DESIGNS and r["mode"] == "fused_template":
                    out.setdefault(r["design_id"], {})[(r["species"], r["model"], r["seed"])] = dict(r, _table=os.path.basename(f))
    return out


def boltz_rows():
    out = {}
    for f in sorted(glob.glob(f"{PROJ}/tables/*_predictions.tsv")):
        tag = os.path.basename(f)[: -len("_predictions.tsv")]
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                did = r.get("design_id") or ""
                if did in DESIGNS:
                    out.setdefault(did, {})[(tag, r.get("species"))] = dict(r, _table=os.path.basename(f))
    return out


def boltz_cif(design, species, seed):
    fams = BOLTZ_FAMILY[design]
    fams = fams if isinstance(fams, tuple) else (fams,)
    for fam in fams:
        tag = fam if seed == 1 else f"zseed{seed}{fam}"
        g = [p for p in glob.glob(f"{PROJ}/validation/{tag}/boltz_results_*{design}__{species}__trimer/predictions/*/*_model_0.cif")]
        if g:
            return tag, sorted(g)[0]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{PROJ}/tables/nr_mouse_divergence.tsv")
    ap.add_argument("--contacts-out", default=f"{PROJ}/work/next_round/mouse/contact_sets.json")
    a = ap.parse_args()
    af2 = af2_rows(); bz = boltz_rows()
    rows, contacts = [], {}
    for d in DESIGNS:
        # ---------------- AF2 (fused_template, seed 0, models 1 and 2)
        for mi in (1, 2):
            mn = f"model_{mi}_multimer_v3"
            h = af2.get(d, {}).get(("human", mn, "0")); m = af2.get(d, {}).get(("mouse", mn, "0"))
            rec = dict(design_id=d, predictor="AF2-multimer-v3", replicate=f"model_{mi}", seed="0", mode="fused_template")
            if not (h and m):
                rec["note"] = "missing human or mouse prediction at seed 0"; rows.append(rec); continue
            rec.update(human_table=h["_table"], mouse_table=m["_table"],
                       human_ipsae=h["ipsae_binder_to_target"], mouse_ipsae=m["ipsae_binder_to_target"],
                       human_ipsae_noNterm=h["ipsae_binder_to_target_noNterm"], mouse_ipsae_noNterm=m["ipsae_binder_to_target_noNterm"],
                       human_ipae_median=h["interface_pae_median"], mouse_ipae_median=m["interface_pae_median"],
                       human_iptm=h["iptm"], mouse_iptm=m["iptm"],
                       human_binder_plddt=h["binder_plddt_median"], mouse_binder_plddt=m["binder_plddt_median"],
                       human_groove=h["groove_pair"], mouse_groove=m["groove_pair"],
                       human_cif=h["cif"], mouse_cif=m["cif"])
            try:
                hm, mm = read_model(f"{PROJ}/{h['cif']}"), read_model(f"{PROJ}/{m['cif']}")
                shift, res = c3_cross_species(hm, mm)
                ir = interface_recovery(hm, mm, shift)
                rec.update(binder_ca_rmsd_mouse_vs_human=round(res[shift]["rmsd"], 2), c3_shift=shift,
                           n_target_ca_fit=res[shift]["n"], target_ca_rmsd_fit=round(res[shift]["target_rmsd"], 2),
                           rmsd_by_shift=";".join(f"{k}:{res[k]['rmsd']:.2f}" for k in sorted(res)),
                           **{k: v for k, v in ir.items() if k not in ("human_contacts", "mouse_contacts_in_human_numbering")})
                contacts[f"{d}|AF2|model_{mi}"] = ir
            except Exception as e:
                rec["note"] = f"pose comparison failed: {type(e).__name__}: {e}"[:160]
            rows.append(rec)
        # ---------------- Boltz-2 (seeds 1,2,3)
        for seed in (1, 2, 3):
            rec = dict(design_id=d, predictor="Boltz-2", replicate=f"seed_{seed}", seed=str(seed), mode="trimer")
            htag, hcif = boltz_cif(d, "human", seed); mtag, mcif = boltz_cif(d, "mouse", seed)
            rec.update(human_tag=htag or "", mouse_tag=mtag or "")
            if not (hcif and mcif):
                rec["note"] = "missing human or mouse Boltz prediction at this seed"; rows.append(rec); continue
            hr = bz.get(d, {}).get((htag, "human")); mr = bz.get(d, {}).get((mtag, "mouse"))
            if hr and mr:
                rec.update(human_table=hr["_table"], mouse_table=mr["_table"],
                           human_ipsae=hr["ipsae_binder_to_target"], mouse_ipsae=mr["ipsae_binder_to_target"],
                           human_ipsae_noNterm=hr["ipsae_binder_to_target_noNterm"], mouse_ipsae_noNterm=mr["ipsae_binder_to_target_noNterm"],
                           human_ipae_median=hr["interface_pae_median"], mouse_ipae_median=mr["interface_pae_median"],
                           human_iptm=hr["iptm"], mouse_iptm=mr["iptm"],
                           human_binder_plddt=hr.get("binder_plddt_median"), mouse_binder_plddt=mr.get("binder_plddt_median"),
                           human_groove=hr.get("groove_pair"), mouse_groove=mr.get("groove_pair"))
            else:
                rec["note"] = "scores not found in a frozen *_predictions.tsv"
            rec.update(human_cif=os.path.relpath(hcif, PROJ), mouse_cif=os.path.relpath(mcif, PROJ))
            try:
                hm, mm = read_model(hcif), read_model(mcif)
                shift, res = c3_cross_species(hm, mm)
                ir = interface_recovery(hm, mm, shift)
                rec.update(binder_ca_rmsd_mouse_vs_human=round(res[shift]["rmsd"], 2), c3_shift=shift,
                           n_target_ca_fit=res[shift]["n"], target_ca_rmsd_fit=round(res[shift]["target_rmsd"], 2),
                           rmsd_by_shift=";".join(f"{k}:{res[k]['rmsd']:.2f}" for k in sorted(res)),
                           **{k: v for k, v in ir.items() if k not in ("human_contacts", "mouse_contacts_in_human_numbering")})
                contacts[f"{d}|Boltz2|seed_{seed}"] = ir
            except Exception as e:
                rec["note"] = (rec.get("note", "") + f" | pose comparison failed: {type(e).__name__}: {e}")[:200]
            rows.append(rec)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + f".tmp{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, a.out)
    os.makedirs(os.path.dirname(a.contacts_out), exist_ok=True)
    json.dump(contacts, open(a.contacts_out, "w"), indent=1)
    print(f"wrote {a.out}: {len(rows)} rows; contact sets -> {a.contacts_out}")


if __name__ == "__main__":
    main()
