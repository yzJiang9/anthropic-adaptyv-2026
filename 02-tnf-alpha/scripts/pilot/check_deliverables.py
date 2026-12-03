#!/usr/bin/env python
"""Deliverable consistency checks (spec section 12) - small tests that can FAIL, written against the files, not against the code that made them.

For every design in tables/candidates.csv (and the variants table, if given):
  C1 sequence legal (20 canonical letters), length equals len(sequence), design_id == 'tnf_'+sha256(sequence)[:12], no duplicate sequences
  C2 the binder sequence read back from every structure we hold (generation model chain A, binder-alone refold, BoltzGen cropped refold chain A,
     Boltz-2 full-trimer chain Z for human and mouse) equals the registered sequence
  C3 the Boltz-2 input YAMLs of the human and the mouse prediction contain the SAME binder sequence and the OFFICIAL target sequence of the species
  C4 the target chains in the Boltz-2 prediction CIFs equal the official human (157) / mouse (156) sequences
  C5 candidates.csv numbers equal the numbers in the source tables; missing evidence stays empty; cross_species_bottleneck == min(human, mouse)
Exit code 1 if any check fails; report written to reports/verification/deliverables_check.md
usage: check_deliverables.py [--val validation/val1 ...] [--inputs boltz_inputs/val1 ...] [--out reports/verification/deliverables_check.md]
"""
import argparse, glob, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
AA = set("ACDEFGHIKLMNPQRSTVWY")
HUMAN = open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", "")
MOUSE = open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", "")


def chain_seq(path, chain):
    st = gemmi.read_structure(path); st.setup_entities()
    return gemmi.one_letter_code([r.name for r in st[0][chain] if r.het_flag != "H"])


def yaml_seqs(path):
    txt = open(path).read()
    seqs = re.findall(r"sequence: ([A-Z]+)", txt)
    return seqs  # [target, binder]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="append", default=[]); ap.add_argument("--inputs", action="append", default=[])
    ap.add_argument("--cands", default=f"{PROJ}/tables/candidates.csv"); ap.add_argument("--out", default=f"{PROJ}/reports/verification/deliverables_check.md")
    a = ap.parse_args()
    c = pd.read_csv(a.cands)
    fails, notes, n_checks = [], [], 0
    def chk(ok, msg):
        nonlocal n_checks
        n_checks += 1
        if not ok: fails.append(msg)
    seen = {}
    for r in c.to_dict("records"):
        did, seq = r["design_id"], r["sequence"]
        chk(bool(seq) and not (set(seq) - AA), f"{did}: illegal characters in sequence")
        chk(len(seq) == int(r["length"]), f"{did}: length column {r['length']} != {len(seq)}")
        chk(did == "tnf_" + hashlib.sha256(seq.encode()).hexdigest()[:12], f"{did}: id is not the sequence-hash id")
        chk(seq not in seen, f"{did}: duplicate sequence of {seen.get(seq)}"); seen[seq] = did
        chk(seq != HUMAN and seq != MOUSE, f"{did}: sequence equals a target sequence")
        d = f"{PROJ}/designs/{did}"
        fa = open(f"{d}/sequence.fasta").read().split("\n", 1)[1].replace("\n", "") if os.path.exists(f"{d}/sequence.fasta") else None
        chk(fa == seq, f"{did}: sequence.fasta differs from candidates.csv")
        for rel, ch in (("generation_model.cif", "A"), ("monomer/binder_alone_boltz2_refold.cif", "A"), ("human_complex/boltzgen_cropped_refold.cif", "A")):
            p = f"{d}/{rel}"
            if os.path.exists(p):
                chk(chain_seq(p, ch) == seq, f"{did}: binder sequence in {rel} differs from registered sequence")
        for sp, tgt in (("human", HUMAN), ("mouse", MOUSE)):
            sub = "human_complex" if sp == "human" else "mouse_complex"
            for p in glob.glob(f"{d}/{sub}/boltz2_full_trimer_*_{sp}.cif"):
                chk(chain_seq(p, "Z") == seq, f"{did}: binder in {os.path.relpath(p, PROJ)} differs")
                for tc in "ABC":
                    chk(chain_seq(p, tc) == tgt, f"{did}: target chain {tc} in {os.path.relpath(p, PROJ)} is not the official {sp} sequence")
        # C3 inputs
        for inp in a.inputs:
            hs = glob.glob(f"{PROJ}/{inp}/*{did}__human__trimer.yaml"); ms = glob.glob(f"{PROJ}/{inp}/*{did}__mouse__trimer.yaml")
            if hs and ms:
                (ht, hb), (mt, mb) = yaml_seqs(hs[0]), yaml_seqs(ms[0])
                chk(hb == mb == seq, f"{did}: human/mouse YAML binder sequences differ from each other or from the registry")
                chk(ht == HUMAN and mt == MOUSE, f"{did}: YAML target sequences are not the official human/mouse sequences")
        # C5
        hs, ms, bn = r.get("human_support"), r.get("mouse_support"), r.get("cross_species_bottleneck")
        if pd.notna(hs) and pd.notna(ms):
            chk(abs(min(hs, ms) - bn) < 1e-9, f"{did}: cross_species_bottleneck != min(human, mouse)")
        else:
            chk(pd.isna(bn), f"{did}: bottleneck filled although human or mouse evidence is missing")
    # C5b numbers vs source tables
    for v in a.val:
        tag = os.path.basename(v)
        pt = f"{PROJ}/tables/{tag}_predictions.tsv"
        if os.path.exists(pt):
            p = pd.read_csv(pt, sep="\t")
            for sp, col in (("human", "human_support"), ("mouse", "mouse_support")):
                for row in p[p.species == sp].to_dict("records"):
                    m = c[c.design_id == row["design_id"]]
                    if len(m) and pd.notna(row["ipsae_binder_to_target"]) and tag == "val1":
                        chk(abs(float(m.iloc[0][col]) - float(row["ipsae_binder_to_target"])) < 1e-9, f"{row['design_id']}: {col} in candidates.csv != {tag}_predictions.tsv")
    # registry sanity
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t")
    chk(reg.sequence.is_unique, "registry has duplicate sequences")
    chk(all(reg.design_id == ("tnf_" + reg.sequence.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]))), "registry ids are not sequence-hash ids")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(f"# Deliverables check ({pd.Timestamp.utcnow():%Y-%m-%dT%H:%M:%SZ})\n\n{n_checks} checks over {len(c)} candidate rows; **{len(fails)} failed**.\n\n")
        fh.write("Checks: C1 sequence legality/length/hash id/uniqueness; C2 binder sequence in every structure file equals the registry; C3 human and mouse Boltz-2 inputs carry the same binder and the official target sequences; C4 target chains in predictions equal official sequences; C5 candidates.csv numbers equal source tables and the bottleneck is min(human, mouse) with missing evidence left empty.\n\n")
        for f in fails: fh.write(f"- FAIL {f}\n")
        if not fails: fh.write("- no failures\n")
    print(f"{n_checks} checks, {len(fails)} failures -> {a.out}")
    for f in fails[:20]: print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
