#!/usr/bin/env python3
"""make_boltz_hip_yaml.py -- rewrite a Boltz-2 input YAML so that chosen BINDER histidines are given as
per-residue ``modifications`` (``- position: N / ccd: CODE``) of the binder protein entity.

Everything else in the YAML (target entities, ``msa: empty``, templates, ...) is preserved; target chains are never touched.

IMPORTANT CAVEATS (evidence: environment/audit/ph_boltz_hip_*.txt, reports/ph_boltz_hip_feasibility.md)
  * CCD code ``HIP`` in the Boltz-2 CCD cache (and in the PDB CCD) is ND1-PHOSPHONOHISTIDINE (phospho-His, has a P atom),
    NOT the Amber/CHARMM "doubly protonated His". The same applies to NEP (N1-phosphonohistidine); HID/HIE in the cache are
    unrelated small molecules. By default this script therefore REFUSES --ccd HIP/NEP/HID/HIE (exit code 2); pass
    --allow-non-his-ccd only if you really want that chemistry.
  * The standard Boltz-2 HIS reference molecule is ALREADY the imidazolium cation (ND1 formal charge +1, both ring N-H).
    A neutral-His input needs a CUSTOM pickle in a PRIVATE mols directory (see work/ph/boltz_hip_test/build_private_his_cache.py)
    and ``boltz predict --cache <private cache>``.
  * A modified residue is tokenised with res_type = UNK and modified = True (Boltz-2 tokenizer), so the model no longer sees a
    HIS token at that position. The model has NO pH input: a modified-His prediction is a fixed-protonation-state input, never
    a pH 6.0 prediction.

Usage examples
  python make_boltz_hip_yaml.py --in boltz_inputs/val1/r005__...human__trimer.yaml --out out.yaml --binder-chain-id Z \
         --positions 42,72 --ccd HNEU --mols-dir <private_cache>/mols
  python make_boltz_hip_yaml.py --in X.yaml --out Y.yaml --binder-chain-id Z --all-his --ccd HNEU --mols-dir <private_cache>/mols
  python make_boltz_hip_yaml.py --in X.yaml --out Y.yaml --binder-chain-id Z --his-near-target pred_model_0.cif --cutoff 5.0 \
         --ccd HNEU --mols-dir <private_cache>/mols

Runs with the project analysis python ($TNF_PY: pyyaml; gemmi only needed for --his-near-target). If rdkit is importable
(Boltz venv python) the chemistry of the chosen CCD code is verified to be histidine-like; otherwise only a block list and a
file-existence check are applied (a note is printed).

Exit codes: 0 ok, 2 refusal / invalid request.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import yaml

DEFAULT_MOLS_DIR = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/boltz_cache/mols"
# CCD codes that are NOT protonation states of histidine in the Boltz-2 mols cache (chemistry read from the pickles, see audit 03,
# and RCSB chemcomp records, audit 04).
NOT_PROTONATED_HIS = {
    "HIP": "ND1-PHOSPHONOHISTIDINE (phospho-His; heavy atoms N CA CB CG CD2 NE2 CE1 ND1 P O1P O2P O3P C O OXT)",
    "NEP": "N1-PHOSPHONOHISTIDINE (phospho-His)",
    "HID": "a 5-hydroxyindole-3-acetic-acid-like small molecule (not a histidine tautomer)",
    "HIE": "a drug-like CF3-pyrazole small molecule (not a histidine tautomer)",
}
HIS_SIDECHAIN = ("CB", "CG", "ND1", "CD2", "CE1", "NE2")


class Refusal(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_of(entity_body):
    ids = entity_body["id"]
    return [ids] if isinstance(ids, str) else [str(x) for x in ids]


def strip_mods(doc, idx):
    d = copy.deepcopy(doc)
    d["sequences"][idx][next(iter(d["sequences"][idx]))].pop("modifications", None)
    return d


def find_binder_entity(doc, binder_ids):
    """Return (index, entity_body) of the protein entity holding the binder chain(s); refuse on any ambiguity."""
    hits = []
    for i, item in enumerate(doc["sequences"]):
        etype = next(iter(item.keys())).lower()
        body = item[next(iter(item.keys()))]
        ids = ids_of(body)
        overlap = set(ids) & set(binder_ids)
        if overlap:
            hits.append((i, etype, body, ids))
    if not hits:
        raise Refusal(f"binder chain id(s) {sorted(binder_ids)} not found in any entity of the input YAML")
    if len(hits) > 1:
        raise Refusal(f"binder chain ids {sorted(binder_ids)} are spread over {len(hits)} entities; use one entity")
    i, etype, body, ids = hits[0]
    if etype != "protein":
        raise Refusal(f"entity of chain(s) {ids} is of type '{etype}', not 'protein'")
    extra = set(ids) - set(binder_ids)
    if extra:
        raise Refusal(
            f"binder entity also contains chain ids {sorted(extra)} that were not declared as binder chains "
            f"(--binder-chain-id): refusing to touch what could be target chains"
        )
    return i, body


def check_ccd(code, mols_dir, allow_non_his):
    notes = []
    if code in NOT_PROTONATED_HIS and not allow_non_his:
        raise Refusal(
            f"CCD '{code}' = {NOT_PROTONATED_HIS[code]} in the Boltz-2 CCD cache -- NOT a protonated histidine. "
            f"Refusing (use a custom code from a private mols dir, e.g. HNEU, or pass --allow-non-his-ccd)."
        )
    if code in NOT_PROTONATED_HIS:
        notes.append(f"WARNING: --allow-non-his-ccd given; CCD '{code}' = {NOT_PROTONATED_HIS[code]}")
    mols_dir = Path(mols_dir) if mols_dir else None
    if mols_dir is None or not mols_dir.is_dir():
        notes.append(f"WARNING: mols dir '{mols_dir}' not found; existence/chemistry of CCD '{code}' NOT checked")
        return notes
    pkl = mols_dir / f"{code}.pkl"
    if not pkl.exists():
        raise Refusal(
            f"CCD component '{code}' not found in {mols_dir} (boltz would stop with 'CCD component {code} not found!'; "
            f"compute nodes have no internet to fetch it)"
        )
    try:
        import pickle
        from rdkit import Chem  # noqa: F401  (needed to unpickle)
        mol = pickle.load(open(pkl, "rb"))
        names = sorted(a.GetProp("name") for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
        his = pickle.load(open(mols_dir / "HIS.pkl", "rb"))
        his_names = sorted(a.GetProp("name") for a in his.GetAtoms() if a.GetAtomicNum() > 1)
        charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        if names != his_names and not allow_non_his:
            raise Refusal(
                f"CCD '{code}' heavy-atom names {names} differ from HIS {his_names}: not histidine-like "
                f"(pass --allow-non-his-ccd to override)"
            )
        notes.append(f"chemistry check ok: CCD '{code}' has the same {len(names)} heavy-atom names as HIS; net formal charge {charge:+d}")
    except ImportError:
        notes.append("note: rdkit not importable in this interpreter -> CCD chemistry NOT verified (file exists only). "
                     "Run with the boltz venv python to verify.")
    return notes


def residues_near_target(cif, binder_ids, target_ids, his_positions, cutoff):
    """Binder His (1-based, label_seq_id order) with any side-chain heavy atom within `cutoff` A of any target heavy atom."""
    import gemmi
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    model = st[0]
    binder = None
    targets = []
    for ch in model:
        if ch.name in binder_ids and binder is None:
            binder = ch
        elif ch.name in target_ids:
            targets.append(ch)
    if binder is None:
        raise Refusal(f"binder chain {sorted(binder_ids)} not found in {cif}")
    if not targets:
        raise Refusal(f"no target chains {sorted(target_ids)} found in {cif}")
    ns = gemmi.NeighborSearch(model, st.cell, 6.0 + cutoff).populate()  # populate all atoms
    tset = {t.name for t in targets}
    result, detail = [], {}
    polymer = binder.get_polymer()
    for idx, res in enumerate(polymer, start=1):
        if idx not in his_positions:
            continue
        if res.name != "HIS":
            raise Refusal(f"residue {idx} of chain {binder.name} in {cif} is {res.name}, YAML says H (numbering mismatch?)")
        best = None
        for atom in res:
            if atom.name not in HIS_SIDECHAIN:
                continue
            for mark in ns.find_atoms(atom.pos, "\0", radius=cutoff):
                cra = mark.to_cra(model)
                if cra.chain.name in tset and cra.atom.element.name != "H":
                    d = atom.pos.dist(cra.atom.pos)
                    if best is None or d < best[0]:
                        best = (d, atom.name, cra.chain.name, cra.residue.name, cra.residue.seqid.num, cra.atom.name)
        if best is not None:
            result.append(idx)
            detail[idx] = best
    return result, detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="existing Boltz-2 YAML")
    ap.add_argument("--out", required=True, help="new YAML (must not exist unless --overwrite)")
    ap.add_argument("--binder-chain-id", required=True, help="binder chain id (comma-separated if the binder entity has several copies)")
    sel = ap.add_argument_group("His selection (exactly one)")
    sel.add_argument("--positions", help="comma-separated 1-based positions in the BINDER sequence (model-input numbering)")
    sel.add_argument("--all-his", action="store_true", help="every H of the binder")
    sel.add_argument("--his-near-target", metavar="CIF", help="binder His with a side-chain heavy atom within --cutoff A of a target heavy atom in this predicted complex (gemmi)")
    ap.add_argument("--cutoff", type=float, default=5.0, help="distance (A) for --his-near-target (default 5.0)")
    ap.add_argument("--target-chains", help="target chain ids in the CIF for --his-near-target (default: all other protein chains of the YAML)")
    ap.add_argument("--ccd", default="HIP", help="CCD code written into 'modifications' (default HIP = the task default, REFUSED unless --allow-non-his-ccd, see caveats)")
    ap.add_argument("--mols-dir", default=DEFAULT_MOLS_DIR, help="Boltz mols directory used for the CCD existence/chemistry check (default: shared EGFR cache, read-only)")
    ap.add_argument("--allow-non-his-ccd", action="store_true", help="skip the histidine-likeness check of the CCD code")
    ap.add_argument("--allow-non-his-residue", action="store_true", help="allow --positions that are not H in the YAML sequence")
    ap.add_argument("--overwrite", action="store_true", help="overwrite --out if it exists")
    a = ap.parse_args(argv)

    try:
        nsel = sum(bool(x) for x in (a.positions, a.all_his, a.his_near_target))
        if nsel != 1:
            raise Refusal("give exactly one of --positions / --all-his / --his-near-target")
        inp, out = Path(a.inp), Path(a.out)
        if inp.resolve() == out.resolve():
            raise Refusal("--out must differ from --in")
        if out.exists() and not a.overwrite:
            raise Refusal(f"{out} exists (use --overwrite)")
        with open(inp) as fh:
            doc = yaml.safe_load(fh)
        original = yaml.safe_load(open(inp))  # independent copy for the preservation check
        if not isinstance(doc, dict) or "sequences" not in doc:
            raise Refusal("input is not a Boltz YAML with a 'sequences' list")
        binder_ids = [x.strip() for x in a.binder_chain_id.split(",") if x.strip()]

        ent_idx, body = find_binder_entity(doc, binder_ids)
        seq = str(body["sequence"])
        # entities with the same sequence are merged by Boltz (grouping key = type+sequence): refuse if binder seq equals another protein
        for j, item in enumerate(doc["sequences"]):
            if j != ent_idx and next(iter(item.keys())).lower() == "protein" and str(item["protein"]["sequence"]) == seq:
                raise Refusal("another protein entity has the identical sequence; Boltz would merge them and apply the modifications to both")

        his_positions = [i + 1 for i, c in enumerate(seq) if c == "H"]
        detail = {}
        if a.positions:
            try:
                chosen = sorted({int(x) for x in a.positions.split(",") if x.strip()})
            except ValueError:
                raise Refusal(f"--positions not parseable: {a.positions}")
            for p in chosen:
                if not 1 <= p <= len(seq):
                    raise Refusal(f"position {p} outside binder sequence 1..{len(seq)}")
                if seq[p - 1] != "H" and not a.allow_non_his_residue:
                    raise Refusal(f"binder residue {p} is {seq[p-1]}, not H (use --allow-non-his-residue to force)")
        elif a.all_his:
            chosen = his_positions
        else:
            target_ids = None
            if a.target_chains:
                target_ids = {x.strip() for x in a.target_chains.split(",")}
            else:
                target_ids = set()
                for j, item in enumerate(doc["sequences"]):
                    if j != ent_idx and next(iter(item.keys())).lower() == "protein":
                        target_ids |= set(ids_of(item["protein"]))
            if set(binder_ids) & target_ids:
                raise Refusal("binder and target chain sets overlap")
            chosen, detail = residues_near_target(a.his_near_target, set(binder_ids), target_ids, set(his_positions), a.cutoff)
        if not chosen:
            raise Refusal("no His selected (binder has %d His; selection empty)" % len(his_positions))

        notes = check_ccd(a.ccd, a.mols_dir, a.allow_non_his_ccd)

        mods = list(body.get("modifications") or [])
        existing = {int(m["position"]): m["ccd"] for m in mods}
        for p in chosen:
            if p in existing and existing[p] != a.ccd:
                raise Refusal(f"position {p} already carries modification {existing[p]}; refusing to replace it with {a.ccd}")
        for p in chosen:
            if p not in existing:
                mods.append({"position": int(p), "ccd": a.ccd})
        mods.sort(key=lambda m: int(m["position"]))
        body["modifications"] = mods

        # preservation check: apart from the binder entity's 'modifications', the document must equal the input
        if strip_mods(doc, ent_idx) != strip_mods(original, ent_idx):
            raise Refusal("internal check failed: rewritten YAML differs from the input outside the binder 'modifications'")

        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            fh.write(f"# rewritten by make_boltz_hip_yaml.py from {inp.name}: binder chain(s) {','.join(binder_ids)}, "
                     f"modifications ccd={a.ccd} at {','.join(map(str, chosen))} (binder numbering, 1-based)\n")
            fh.write("# NOTE: fixed-protonation-state INPUT only; Boltz-2 has no pH input. Not a pH 6.0 prediction.\n")
            yaml.safe_dump(doc, fh, sort_keys=False, default_flow_style=None, width=10 ** 9)

        # verify by re-reading
        check = yaml.safe_load(open(out))
        cbody = check["sequences"][ent_idx][next(iter(check["sequences"][ent_idx].keys()))]
        assert [int(m["position"]) for m in cbody["modifications"]] == [int(m["position"]) for m in mods]

        summary = {
            "input": str(inp), "input_sha256": sha256_file(inp),
            "output": str(out), "output_sha256": sha256_file(out),
            "binder_chain_ids": binder_ids, "binder_entity_index": ent_idx, "binder_length": len(seq),
            "binder_His_positions_all": his_positions,
            "positions_modified": chosen, "residue_letters": [seq[p - 1] for p in chosen],
            "ccd": a.ccd, "n_target_entities_untouched": len(doc["sequences"]) - 1,
            "modifications_now": mods,
            "his_near_target_detail": {str(k): {"dist_A": round(v[0], 2), "binder_atom": v[1], "target_chain": v[2],
                                               "target_res": f"{v[3]}{v[4]}", "target_atom": v[5]} for k, v in detail.items()},
            "notes": notes,
        }
        print(json.dumps(summary, indent=2))
        print("# Boltz-2 tokenises a modified residue as res_type=UNK + modified=True; the sequence letter stays H only in the entity "
              "sequence. Fixed-protonation-state input, NOT pH 6.0.", file=sys.stderr)
        return 0
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
