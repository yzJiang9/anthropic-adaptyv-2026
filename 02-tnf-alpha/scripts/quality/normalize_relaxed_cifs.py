#!/usr/bin/env python
"""normalize_relaxed_cifs.py - give legacy relaxed CIFs (written before relax_restrained.set_label_seq_ids existed) a populated label_seq_id, like the input CIFs.
Coordinates / atoms are untouched; the JSON record gets the new relaxed_sha256 and keeps the old one as relaxed_sha256_before_label_seq_id.  Idempotent."""
import glob
import hashlib
import json
import os
import sys

import gemmi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import relax_restrained as rr

PROJ = rr.PROJ


def main():
    n = 0
    for js in sorted(glob.glob(f"{PROJ}/structures_relaxed/*/*_relaxed.json")):
        cif = js[:-5] + ".cif"
        if not os.path.exists(cif):
            continue
        first = next((ln.split() for ln in open(cif) if ln.startswith("ATOM")), None)
        if first is None or first[8] != ".":                              # token 8 of an atom_site line = label_seq_id ('.' = missing)
            continue
        st = gemmi.read_structure(cif)
        rr.set_label_seq_ids(st)
        st.make_mmcif_document().write_file(cif)
        j = json.load(open(js))
        j["relaxed_sha256_before_label_seq_id"] = j.get("relaxed_sha256")
        j["relaxed_sha256"] = rr.sha256(cif)
        json.dump(j, open(js, "w"), indent=1, default=str)
        n += 1
    print(f"{n} relaxed CIFs normalised")


if __name__ == "__main__":
    main()
