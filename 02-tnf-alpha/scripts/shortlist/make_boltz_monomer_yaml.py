#!/usr/bin/env python
"""One Boltz-2 YAML per design for the SINGLE-SEQUENCE MONOMER prediction (binder alone, msa: empty, no templates, no target).
The chain id is Z (as in the complexes) so that chains of the monomer and of the complex are named alike.

usage: make_boltz_monomer_yaml.py --designs work/shortlist/inputs/designs.tsv --outdir work/shortlist/boltz_monomer/yaml
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    d = pd.read_csv(a.designs, sep="\t")
    for _, r in d.iterrows():
        name = f"{r.design_id}__monomer"
        with open(os.path.join(a.outdir, name + ".yaml"), "w") as f:
            f.write("version: 1\nsequences:\n  - protein:\n      id: Z\n" f"      sequence: {r.sequence}\n      msa: empty\n")
    print(f"{len(d)} YAML files in {a.outdir}")


if __name__ == "__main__":
    main()
