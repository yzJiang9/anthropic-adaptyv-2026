#!/usr/bin/env python
"""Write Boltz-2 YAML inputs that evaluate the SAME binder sequence on the human and the mouse TNF-alpha target with identical settings.

  * target chains: official sequences (human 157 aa, mouse 156 aa), single-sequence mode (msa: empty) for target AND binder, so the two
    species differ only through the target sequence/template (no species-specific MSA advantage)
  * target structure enters only through a FORCED template (force: true, threshold 2 A) taken from the prepared trimer of that species
  * modes: 'trimer' (chains A,B,C) or 'two' (the two protomers that form the groove, default B+A)
  * binder chain id Z; one yaml per (design_id, species, mode): <design_id>__<species>__<mode>.yaml
usage: make_boltz_inputs.py designs.tsv OUTDIR --mode trimer [--species human mouse] [--groove BA]
designs.tsv needs columns design_id,sequence (optional 'rank' integer column sets the run order via a file-name prefix r###__; extra columns ignored). Sequences are checked (20 canonical residues only).
"""
import argparse, os, sys
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HUMAN = open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", "")
MOUSE = open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", "")
TEMPLATES = {"human": f"{PROJ}/targets/prepared/human_trimer.cif", "mouse": f"{PROJ}/targets/prepared/mouse_trimer.cif"}
SEQS = {"human": HUMAN, "mouse": MOUSE}
GROOVES = {"AC": ("A", "C"), "CB": ("C", "B"), "BA": ("B", "A")}
AA = set("ACDEFGHIKLMNPQRSTVWY")


def write_yaml(path, species, binder, mode, groove, template=None):
    chains = ["A", "B", "C"] if mode == "trimer" else sorted(GROOVES[groove])
    tmpl = template or TEMPLATES[species]
    ids = "[" + ", ".join(chains) + "]"
    text = f"""version: 1
sequences:
  - protein:
      id: {ids}
      sequence: {SEQS[species]}
      msa: empty
  - protein:
      id: Z
      sequence: {binder}
      msa: empty
templates:
  - cif: {tmpl}
    chain_id: {ids}
    template_id: {ids}
    force: true
    threshold: 2
"""
    open(path, "w").write(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("designs"); ap.add_argument("outdir")
    ap.add_argument("--mode", default="trimer", choices=["trimer", "two"])
    ap.add_argument("--species", nargs="+", default=["human", "mouse"])
    ap.add_argument("--groove", default="BA", choices=list(GROOVES))
    a = ap.parse_args()
    assert len(HUMAN) == 157 and len(MOUSE) == 156 and not (set(HUMAN) | set(MOUSE)) - AA
    df = pd.read_csv(a.designs, sep=None, engine="python")
    os.makedirs(a.outdir, exist_ok=True)
    seen = set()
    for r in df.itertuples():
        seq = str(r.sequence).strip()
        if not seq or set(seq) - AA:
            raise SystemExit(f"illegal binder sequence for {r.design_id}")
        if r.design_id in seen:
            raise SystemExit(f"duplicate design_id {r.design_id}")
        seen.add(r.design_id)
        prefix = f"r{int(r.rank):03d}__" if hasattr(r, "rank") and pd.notna(r.rank) else ""      # optional 'rank' column fixes the run order (round-robin over epitopes)
        for sp in a.species:
            write_yaml(f"{a.outdir}/{prefix}{r.design_id}__{sp}__{a.mode}.yaml", sp, seq, a.mode, a.groove)
    print(f"wrote {len(seen) * len(a.species)} yaml files in {a.outdir} (mode={a.mode}, species={a.species})")
