#!/usr/bin/env python
"""Parse structure files with BoltzGen's OWN parsers (CPU only, read-only) and dump what BoltzGen reads.

Run with the BoltzGen venv python (it needs boltzgen/torch/rdkit, which are NOT in the TNF analysis venv):
    EGFR=/gpfs/gibbs/pi/gerstein/yj329/EGFR
    $EGFR/tools/boltzgen_venv/bin/python boltzgen_parse_probe.py <mols.zip> <out.json> <file1.cif|pdb> [file2 ...]

For every chain BoltzGen creates it reports: chain name, residue count (full construct incl. unresolved residues), the residue-name
sequence, which positions are present (resolved), the res_idx used by BoltzGen (0-based; the YAML index is res_idx+1 = label_seq_id), and
a residue-by-residue comparison with the same file read by gemmi (names and coordinates of every present atom).
Nothing is written except the JSON output; set PYTHONDONTWRITEBYTECODE=1 and redirect caches before calling.
"""
import json
import sys
import traceback
from importlib.metadata import version

import gemmi
import numpy as np

from boltzgen.data.mol import load_canonicals
from boltzgen.data.parse.mmcif import parse_mmcif
from boltzgen.data.parse.pdb_parser import parse_pdb

T2O = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F",
           PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def ranges(nums):
    nums = sorted(nums)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}-{nums[j]}" if j > i else str(nums[i]))
        i = j + 1
    return ",".join(out)


def main():
    mols_zip, out_json, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    mols = load_canonicals(moldir=mols_zip)
    result = dict(boltzgen_version=version("boltzgen"), gemmi_version=gemmi.__version__, files={})
    for path in files:
        entry = dict(parser="parse_pdb" if path.endswith(".pdb") else "parse_mmcif")
        try:
            ps = (parse_pdb if path.endswith(".pdb") else parse_mmcif)(path, mols=mols, moldir=mols_zip, use_assembly=False)
            S = ps.data
            g = gemmi.read_structure(path)
            g.setup_entities()
            chains = {}
            for c in S.chains:
                name = str(c["name"])
                r0, rn = int(c["res_idx"]), int(c["res_num"])
                res = S.residues[r0:r0 + rn]
                names = [str(r["name"]) for r in res]
                idxs = [int(r["res_idx"]) for r in res]
                present = [bool(r["is_present"]) for r in res]
                # compare with gemmi (chain of the same name; for CIF the label_asym_id == chain id in our prepared files)
                gch = None
                for ch in g[0]:
                    if ch.name == name:
                        gch = ch
                gres = {}
                if gch is not None:
                    for r in gch.get_polymer():
                        # CIF: label_seq_id (= position in _entity_poly_seq); PDB has no label_seq_id, the prepared PDB files carry
                        # the mature position as residue number, so resSeq is used for the comparison there
                        key = int(r.seqid.num) if path.endswith(".pdb") else int(r.label_seq)
                        gres[key] = r
                n_name_mismatch = n_coord_checked = 0
                max_dev = 0.0
                n_present_in_boltzgen_not_in_file = 0
                n_arg_nh_swapped = 0
                for r, nm, ix in zip(res, names, idxs):
                    pos = ix + 1
                    if not bool(r["is_present"]):
                        continue
                    gr = gres.get(pos)
                    if gr is None:
                        n_present_in_boltzgen_not_in_file += 1
                        continue
                    if gr.name != nm:
                        n_name_mismatch += 1
                    atoms = S.atoms[int(r["atom_idx"]):int(r["atom_idx"]) + int(r["atom_num"])]
                    bg = {str(a["name"]): np.array(a["coords"], float) for a in atoms if bool(a["is_present"])}
                    fl = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in gr}
                    skip = set()
                    if nm == "ARG" and {"NH1", "NH2"} <= set(bg) and {"NH1", "NH2"} <= set(fl):
                        # BoltzGen swaps NH1/NH2 of Arg when NH2 is closer to CD than NH1 (documented behaviour in parse_polymer):
                        # compare the pair as an unordered set
                        straight = max(np.abs(bg["NH1"] - fl["NH1"]).max(), np.abs(bg["NH2"] - fl["NH2"]).max())
                        swapped = max(np.abs(bg["NH1"] - fl["NH2"]).max(), np.abs(bg["NH2"] - fl["NH1"]).max())
                        max_dev = max(max_dev, float(min(straight, swapped)))
                        n_coord_checked += 2
                        if swapped < straight:
                            n_arg_nh_swapped += 1
                        skip = {"NH1", "NH2"}
                    for an, xyz_b in bg.items():
                        if an in skip or an not in fl:
                            continue
                        max_dev = max(max_dev, float(np.abs(xyz_b - fl[an]).max()))
                        n_coord_checked += 1
                n_atoms_present = int(sum(bool(a["is_present"]) for a in S.atoms[int(c["atom_idx"]):int(c["atom_idx"]) + int(c["atom_num"])]))
                chains[name] = dict(
                    n_residues=rn, sequence="".join(T2O.get(n, "X") for n in names), res_idx_first_last=[idxs[0], idxs[-1]],
                    res_idx_is_0_to_n_minus_1=(idxs == list(range(rn))), present_positions_1based=ranges([i + 1 for i, p in zip(idxs, present) if p]),
                    unresolved_positions_1based=ranges([i + 1 for i, p in zip(idxs, present) if not p]), n_atoms_present=n_atoms_present,
                    names_mismatch_vs_gemmi=n_name_mismatch, coords_checked=n_coord_checked, max_abs_coord_deviation_vs_gemmi=max_dev,
                    present_in_boltzgen_but_absent_in_file=n_present_in_boltzgen_not_in_file, arg_NH1_NH2_swapped_by_boltzgen=n_arg_nh_swapped,
                    residue_name_by_position={str(i + 1): n for i, n in zip(idxs, names) if (i + 1) in (6, 9, 32, 72, 73, 142, 143, 145, 146, 156, 157)})
            entry["chains"] = chains
            entry["chain_names"] = list(chains)
            entry["parsed_sequences_dict"] = {k: v for k, v in ps.sequences.items()}
        except Exception as e:  # report instead of crashing: used for the negative control
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
        result["files"][path] = entry
    json.dump(result, open(out_json, "w"), indent=1)
    print(f"probe done: {len(files)} files -> {out_json}")


if __name__ == "__main__":
    main()
