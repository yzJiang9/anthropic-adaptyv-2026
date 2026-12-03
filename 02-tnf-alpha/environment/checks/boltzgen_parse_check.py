#!/usr/bin/env python
"""boltzgen_parse_check.py -- CPU-only verification of how BoltzGen 0.3.2 parses a design spec (tools audit, 2026-10-06).

Why this exists
  `boltzgen check spec.yaml` only prints "unresolved residue" totals and writes a CIF. For a homo-trimer target the
  parse of a *PDB* file silently produced chains B and C with res_num=157 but ZERO resolved residues (observed on 1TNF.pdb,
  environment/audit/42_boltzgen_parse_pdb_vs_cif.txt); the same structure given as mmCIF parsed all three chains
  (152 resolved residues each). Cause found by code reading: boltzgen/data/parse/pdb_parser.py assigns label_seq only to
  entity.subchains[0], i.e. the first chain of each entity. Use mmCIF (label_asym_id A/B/C, label_seq_id present for
  every chain) for any target with identical chains, and run this script before every GPU job.

What it prints, per chain of the parsed structure: chain name, entity id, residues, resolved ("present") residues,
  designed residues, number of binding / not_binding flagged residues, structure-group values, secondary-structure codes
  (ss: 0 unspecified, 1 loop, 2 helix, 3 sheet).
Exit status: 0 = every non-designed chain has >= --min-present-frac resolved residues; 2 = at least one target chain is
  (almost) empty (the PDB homo-oligomer failure above); 3 = spec could not be parsed.

Usage (needs no GPU, ~15 s, ~0.7 GB RAM):
  source /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/environment/gpu_env.sh
  "$BOLTZGEN_PY" /gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/environment/checks/boltzgen_parse_check.py SPEC.yaml
Numbering: YAML residue indices are 1-based label_seq_id positions inside each chain of the *file* (SEQRES order, counting
  unresolved residues); leading/trailing unresolved residues are removed from the model but keep their index.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def default_moldir() -> Path:
    import os
    models = Path(os.environ.get("BOLTZGEN_MODELS", ""))
    hits = sorted(models.glob("datasets--boltzgen--inference-data/snapshots/*/mols.zip"))
    if not hits:
        raise SystemExit("mols.zip not found under $BOLTZGEN_MODELS; source environment/gpu_env.sh or pass --moldir")
    return hits[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--moldir", type=Path, default=None, help="mols.zip (default: from $BOLTZGEN_MODELS)")
    ap.add_argument("--min-present-frac", type=float, default=0.9)
    a = ap.parse_args()

    from boltzgen.data.mol import load_canonicals
    from boltzgen.data.parse.schema import YamlDesignParser

    moldir = a.moldir or default_moldir()
    mols = load_canonicals(moldir=moldir)
    try:
        parsed = YamlDesignParser(moldir).parse_yaml(a.spec, mols, moldir)
    except Exception as e:  # noqa: BLE001
        print(f"PARSE_FAILED {type(e).__name__}: {e}")
        return 3
    st, di = parsed.structure, parsed.design_info
    print(f"spec={a.spec} moldir={moldir}")
    print(f"n_chains={len(st.chains)} n_residues={len(st.residues)}")
    bad = []
    for c in st.chains:
        s, n = int(c["res_idx"]), int(c["res_num"])
        res = st.residues[s:s + n]
        present = int(res["is_present"].sum())
        design = int(di.res_design_mask[s:s + n].sum())
        bind = int((di.res_binding_type[s:s + n] == 1).sum())
        nbind = int((di.res_binding_type[s:s + n] == 2).sum())
        groups = sorted(set(di.res_structure_groups[s:s + n].tolist()))
        ss = sorted(set(np.asarray(di.res_ss_types[s:s + n]).astype(int).tolist()))
        print(f"chain {c['name']!s:>3}  entity={int(c['entity_id'])}  res={n:4d}  present={present:4d}  designed={design:4d}  "
              f"binding={bind:3d}  not_binding={nbind:3d}  structure_groups={groups}  ss={ss}")
        if design == 0 and n > 0 and present < a.min_present_frac * n:
            bad.append(str(c["name"]))
    if bad:
        print(f"TARGET_CHAIN_EMPTY chains={bad}: resolved residues below {a.min_present_frac:.0%}. "
              "If the target is a PDB with identical chains, convert to mmCIF (see docstring).")
        return 2
    print("PARSE_OK every non-designed chain is resolved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
