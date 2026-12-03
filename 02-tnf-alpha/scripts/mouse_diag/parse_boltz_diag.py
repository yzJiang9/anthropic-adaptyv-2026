#!/usr/bin/env python
"""Track 'mouse': parse Boltz-2 trimer+binder predictions of ONE run directory into a long table, one row per (prediction, diffusion sample).

Same metric code as the campaign parser (scripts/pilot/parse_boltz.py -> trimer_metrics.ipsae_pair / interface_pae / contacts_per_chain; target tokens =
chains A,B,C, binder = chain Z) but (i) every sample model_<k> is read (the campaign parser reads model_0 only) and (ii) there is no design/spec table: the
design id and species are taken from the prediction name  <design_id>__<species>__trimer  (an optional r###__ prefix is accepted).
Missing files give a 'note' and empty cells, never zeros.

usage: parse_boltz_diag.py --val validation/mouse_diag/<tag> --out work/mouse_diag/parsed/<tag>.tsv [--protocol B0_s1]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, f"{PROJ}/scripts/pilot")
import boltzgen_io as bi                                                  # noqa: E402  (read-only helper module of the pilot track)
from trimer_metrics import ipsae_pair, interface_pae, contacts_per_chain, kabsch  # noqa: E402
from parse_boltz import token_table                                       # noqa: E402

TARGETS = ("A", "B", "C")
_REF = {}


def campaign_template(species):
    """CA coordinates {chain: {resnum: xyz}} of the campaign template targets/prepared/<species>_trimer.cif (common reference for every protocol, including the template-free one)"""
    import gemmi
    if species not in _REF:
        m = gemmi.read_structure(f"{PROJ}/targets/prepared/{species}_trimer.cif")[0]
        _REF[species] = {c: {int(r.seqid.num): np.array(r.find_atom("CA", "*").pos.tolist()) for r in m[c] if r.find_atom("CA", "*") is not None} for c in TARGETS}
    return _REF[species]


def target_rmsd_vs_template(model, species):
    """joint CA RMSD (A) of the predicted target trimer (chains A,B,C; identity pairing) against the campaign template after one Kabsch superposition"""
    ref = campaign_template(species)
    P, Q = [], []
    for c in TARGETS:
        for r in model[c]:
            a = r.find_atom("CA", "*")
            n = int(r.seqid.num)
            if a is not None and n in ref[c]:
                P.append(a.pos.tolist()); Q.append(ref[c][n])
    P, Q = np.array(P), np.array(Q)
    R, t = kabsch(P, Q)
    return float(np.sqrt(np.mean(np.sum(((P @ R + t) - Q) ** 2, axis=1))))


NAME_RE = re.compile(r"(?:r\d+__)?(cal_[0-9a-f]{12})__(human|mouse)__trimer$")


def sample_files(pdir, name, k):
    def one(pat):
        g = glob.glob(os.path.join(pdir, pat))
        return g[0] if g else None
    return dict(cif=one(f"{name}_model_{k}.cif"), conf=one(f"confidence_{name}_model_{k}.json"), pae=one(f"pae_{name}_model_{k}.npz"), plddt=one(f"plddt_{name}_model_{k}.npz"))


def analyse_sample(name, pdir, k, species="human"):
    f = sample_files(pdir, name, k)
    out = dict(sample=k)
    if f["cif"] is None or f["conf"] is None or f["pae"] is None:
        out["note"] = "missing prediction files"
        return out
    model = bi.read_structure(f["cif"])[0]
    conf = json.load(open(f["conf"]))
    chain_order = [c.name for c in model]
    out.update(iptm=conf.get("iptm"), ptm=conf.get("ptm"), confidence_score=conf.get("confidence_score"), complex_plddt=conf.get("complex_plddt"),
               complex_iplddt=conf.get("complex_iplddt"))
    chains, cbxyz = token_table(model, chain_order)
    pae = np.load(f["pae"])["pae"]
    if pae.shape[0] != len(chains):
        out["note"] = f"pae shape {pae.shape} != tokens {len(chains)}"
        return out
    for tc in TARGETS:
        out[f"ipsae_Z_to_{tc}"] = round(ipsae_pair(pae, chains, "Z", tc)["a_to_b"], 4)
    r_all = ipsae_pair(pae, chains, "Z", TARGETS)
    out["ipsae_binder_to_target"] = round(r_all["a_to_b"], 4)
    out["ipsae_target_to_binder"] = round(r_all["b_to_a"], 4)
    ex = chains.astype(object).copy()
    pos = np.concatenate([np.arange(1, int((chains == c).sum()) + 1) for c in chain_order])
    ex[(pos <= 8) & np.isin(chains, list(TARGETS))] = "N"
    out["ipsae_binder_to_target_noNterm"] = round(ipsae_pair(pae, ex, "Z", TARGETS)["a_to_b"], 4)
    ip = interface_pae(pae, chains, cbxyz, "Z", TARGETS)
    out["interface_pae_median"] = None if ip["n_pairs"] == 0 else round(ip["median"], 2)
    out["interface_pairs"] = ip["n_pairs"]
    if f["plddt"] is not None:
        pl = np.load(f["plddt"])["plddt"]
        pl = pl * 100.0 if np.nanmax(pl) <= 1.0 else pl
        if len(pl) == len(chains):
            out["binder_plddt_median"] = round(float(np.median(pl[chains == "Z"])), 1)
    out["target_ca_rmsd_vs_campaign_template"] = round(target_rmsd_vs_template(model, species), 2)
    cc = contacts_per_chain(model, "Z", TARGETS)
    out.update({f"contacts_{c}": cc[c]["n_target_residues"] for c in TARGETS})
    best = max(((frozenset((a, b)), min(cc[a]["n_target_residues"], cc[b]["n_target_residues"])) for a in TARGETS for b in TARGETS if a < b), key=lambda x: x[1])
    out["groove_pair"] = "".join(sorted(best[0]))
    out["groove_min_contacts"] = best[1]
    out["cif"] = os.path.relpath(f["cif"], PROJ)
    return out


def parse_dir(val, protocol=""):
    rows = []
    for pdir in sorted(glob.glob(f"{val}/boltz_results_*/predictions/*")):
        name = os.path.basename(pdir)
        m = NAME_RE.match(name)
        if not m:
            continue
        did, sp = m.groups()
        ks = sorted({int(re.search(r"_model_(\d+)\.cif$", p).group(1)) for p in glob.glob(os.path.join(pdir, f"{name}_model_*.cif"))})
        if not ks:
            rows.append(dict(protocol=protocol, design_id=did, species=sp, prediction=name, sample=-1, note="no structure"))
            continue
        for k in ks:
            r = analyse_sample(name, pdir, k, sp)
            r.update(protocol=protocol, design_id=did, species=sp, prediction=name)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="")
    a = ap.parse_args()
    df = parse_dir(a.val, a.protocol)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + f".tmp{os.getpid()}"
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(df)} sample rows from {df.prediction.nunique() if len(df) else 0} predictions")


if __name__ == "__main__":
    main()
