"""x1fuse: run with the BoltzGen venv python. Parses design specs with BoltzGen's own YamlDesignParser (CPU) and dumps, in STRUCTURE residue order, the per-residue design mask,
secondary-structure type, binding type and structure group, to verify that the flags are aligned with the residues they were specified for."""
import sys, json, os
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from boltzgen.data import const
from boltzgen.data.mol import load_canonicals
from boltzgen.data.parse.schema import YamlDesignParser

MOL = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/cache_boltzgen/models/datasets--boltzgen--inference-data/snapshots/c3d36fd276e9caf098c75d4113c6d5eb320b1a4c/mols.zip"
moldir = Path(MOL)
mols = load_canonicals(moldir=moldir)
inv_ss = {v: k for k, v in const.ss_type_ids.items()}
out = {}
for spec in sys.argv[2:]:
    parser = YamlDesignParser(moldir)
    parsed = parser.parse_yaml(Path(spec), mols, moldir)
    st, di = parsed.structure, parsed.design_info
    rows = []
    for ch in st.chains:
        s, n = int(ch["res_idx"]), int(ch["res_num"])
        name = str(ch["name"])
        seq = ""
        for i in range(s, s + n):
            r = st.residues[i]
            seq += const.prot_token_to_letter.get(str(r["name"]), "X") if hasattr(const, "prot_token_to_letter") else str(r["name"])[:1]
        design = "".join("D" if di.res_design_mask[i] else "." for i in range(s, s + n))
        ss = "".join({"UNSPECIFIED": "u", "LOOP": "L", "HELIX": "H", "SHEET": "S"}.get(inv_ss.get(int(di.res_ss_types[i]), "?"), "?") for i in range(s, s + n))
        bind = "".join({0: ".", 1: "B", 2: "N"}.get(int(di.res_binding_type[i]), "?") for i in range(s, s + n))
        grp = "".join(str(int(di.res_structure_groups[i])) for i in range(s, s + n))
        present = "".join("1" if st.residues[i]["is_present"] else "0" for i in range(s, s + n))
        rows.append({"chain": name, "n": n, "res_idx_first": int(st.residues[s]["res_idx"]), "seq": seq, "design": design, "ss": ss, "binding": bind, "group": grp, "present": present})
    out[spec] = {"n_res_total": len(st.residues), "n_design": int(di.res_design_mask.sum()), "chains": rows}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
