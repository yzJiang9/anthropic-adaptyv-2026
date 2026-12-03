#!/usr/bin/env python
"""NR_mouse step 3: conservation of the HUMAN-complex contacted interface, per design.

One row per (design, human target residue contacted in at least one human complex):
  * which predictor/replicates contact it, and in how many of them (AF2 seed-0 models 1+2; Boltz-2 seeds 1-3)
  * the aligned mouse residue (targets/human_mouse_alignment_table.tsv; human Thr72 has NO mouse partner, and every human
    position >= 73 maps to mouse position - 1), identity, conserved_class, BLOSUM62
  * whether the residue is recovered as a contact in the MOUSE complex of the same predictor/replicate
    (chain-aware, under the C3 relabelling chosen in tables/nr_mouse_divergence.tsv)
  * flags: non_conserved_contact, in_h73_region (human 71-74), in_143_147_region, nterm_tail (<= 8)
Source of the contact sets: work/next_round/mouse/contact_sets.json written by nr_mouse_divergence.py.

usage: nr_mouse_conserved_interface.py [--out tables/nr_mouse_conserved_interface.tsv]
"""
import argparse, csv, json, os, collections

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
DESIGNS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906",
           "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0"]


def load_alignment():
    aln = {}
    with open(f"{PROJ}/targets/human_mouse_alignment_table.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["human_mature"]:
                aln[int(r["human_mature"])] = dict(human_aa=r["human_aa"], mouse_mature=r["mouse_mature"],
                                                   mouse_aa=r["mouse_aa"], conserved_class=r["conserved_class"], blosum62=r["blosum62"])
    return aln


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contacts", default=f"{PROJ}/work/next_round/mouse/contact_sets.json")
    ap.add_argument("--out", default=f"{PROJ}/tables/nr_mouse_conserved_interface.tsv")
    a = ap.parse_args()
    aln = load_alignment()
    cs = json.load(open(a.contacts))
    rows = []
    for d in DESIGNS:
        keys = sorted(k for k in cs if k.startswith(d + "|"))
        hum = {k: set(tuple([x[0], int(x[1:])]) for x in cs[k]["human_contacts"].split(";") if x) for k in keys}
        mou = {k: set(tuple([x[0], int(x[1:])]) for x in cs[k]["mouse_contacts_in_human_numbering"].split(";") if x) for k in keys}
        # union of contacted human positions (position-level; chains are C3-equivalent)
        pos_chains = collections.defaultdict(set)
        for k in keys:
            for c, p in hum[k]:
                pos_chains[p].add(c)
        for p in sorted(pos_chains):
            A = aln.get(p, {})
            n_h = sum(1 for k in keys if any(pp == p for _, pp in hum[k]))
            n_m = sum(1 for k in keys if any(pp == p for _, pp in mou[k]))
            nh_af2 = sum(1 for k in keys if "|AF2|" in k and any(pp == p for _, pp in hum[k]))
            nm_af2 = sum(1 for k in keys if "|AF2|" in k and any(pp == p for _, pp in mou[k]))
            nh_bz = sum(1 for k in keys if "|Boltz2|" in k and any(pp == p for _, pp in hum[k]))
            nm_bz = sum(1 for k in keys if "|Boltz2|" in k and any(pp == p for _, pp in mou[k]))
            mm = A.get("mouse_mature", "")
            rows.append(dict(design_id=d, human_mature=p, human_aa=A.get("human_aa", "?"),
                             mouse_mature=mm if mm else "none(gap)", mouse_aa=A.get("mouse_aa", ""),
                             identical=("" if not mm else str(A.get("human_aa") == A.get("mouse_aa"))),
                             conserved_class=A.get("conserved_class", ""), blosum62=A.get("blosum62", ""),
                             n_human_replicates_contacting=n_h, n_replicates_total=len(keys),
                             n_human_af2=nh_af2, n_human_boltz=nh_bz,
                             n_mouse_replicates_recovering=n_m, n_mouse_af2=nm_af2, n_mouse_boltz=nm_bz,
                             chains_contacted=",".join(sorted(pos_chains[p])),
                             non_conserved_contact=str(A.get("conserved_class") in ("different", "similar", "gap")),
                             nonidentical_contact=str(A.get("conserved_class") != "identical"),
                             in_h73_region=str(71 <= p <= 74), in_143_147_region=str(143 <= p <= 147), nterm_tail=str(p <= 8)))
    cols = list(rows[0].keys())
    tmp = a.out + f".tmp{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(rows)} rows")
    # short console summary
    for d in DESIGNS:
        rs = [r for r in rows if r["design_id"] == d]
        core = [r for r in rs if r["n_human_replicates_contacting"] >= 3]
        nid = [r for r in core if r["nonidentical_contact"] == "True"]
        print(f"{d[-4:]}: contacted positions {len(rs)}, core(>=3 human replicates) {len(core)}, non-identical in core {len(nid)}: "
              + ",".join(f"{r['human_aa']}{r['human_mature']}->{r['mouse_aa']}{r['mouse_mature']}" for r in nid))


if __name__ == "__main__":
    main()
