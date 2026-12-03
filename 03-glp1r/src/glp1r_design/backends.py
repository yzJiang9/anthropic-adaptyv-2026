"""Backend adapters for the real design / prediction tools: pinned config, validated input builders, command builders, parsers.

Scope (task `tooling_backends`; evidence and open questions are in reports/backends.md):

* ``load_backends()``                      -- pinned versions / paths / checkpoint hashes / licence summary from ``configs/backends.yaml``;
* ``boltzgen_spec()``                      -- BoltzGen 0.3.2 design-spec builder; refuses anything the installed schema does not accept;
* ``boltzgen_command()`` / ``boltz2_command()`` -- argv builders that reject flags absent from the installed ``--help``;
* ``boltz2_input()``                       -- Boltz-2 2.2.1 input builder (receptor + binder, empty MSA, explicit template ids);
* ``parse_boltz2_prediction()``            -- one JSON record per prediction with explicit nulls for missing fields;
* ``parse_boltzgen_metrics()``             -- BoltzGen ``all_designs_metrics.csv`` / ``aggregate_metrics_*.csv`` rows;
* ``ipsae_from_pae()`` etc.                -- confidence/geometry helpers shared by the predictors.

Rules enforced here: only documented YAML keys and CLI flags; the native reference ligand can never enter
a generation input (a receptor-chain ``include`` is mandatory); failed or missing outputs are ``None``, never 0; predictor outputs are
labelled computational predictions.  Nothing in this module runs a GPU model; commands are only *built* (and optionally executed on CPU
by the explicitly named ``run_boltzgen_check`` helper).
"""
from __future__ import annotations

import ast
import glob
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import common, paths

BACKENDS_YAML = paths.CONFIGS / "backends.yaml"
SCHEMA_ID = "glp1r.backends.v1"
USABLE_VALUES = ("yes", "no", "needs_user_decision")
CANONICAL20 = "ACDEFGHIKLMNPQRSTVWY"

BOLTZGEN_STEPS = ("design", "inverse_folding", "design_folding", "folding", "affinity", "analysis", "filtering")
BOLTZGEN_PROTOCOLS = ("protein-anything", "peptide-anything", "protein-small_molecule", "nanobody-anything", "antibody-anything", "protein-redesign")
# keys the BoltzGen parser reads but rejects (not in its allow-list) or that Boltz-2 style specs would need; see reports/backends.md 3.2
BOLTZGEN_UNSUPPORTED_KEYS = {
    "contact": "no residue-residue contact conditioning exists in BoltzGen 0.3.2 (the featurizer hard-codes contact_conditioning=UNSPECIFIED)",
    "pocket": "Boltz-2 style pocket constraints are not accepted by the BoltzGen design-spec parser",
    "modifications": "modified residues are read by the code but the key is not in yaml_keys, so the spec is rejected",
    "add_cyclization": "read by the code but not in yaml_keys, so the spec is rejected (use protein.cyclic)",
    "hotspots": "not a BoltzGen key; use file.binding_types",
}
# keys that are accepted at the Boltz-2 YAML level (verified in boltz/data/parse/schema.py); anything else is silently ignored by Boltz-2 and
# is therefore rejected HERE
BOLTZ2_ALLOWED_KEYS = {
    "top": {"version", "sequences", "constraints", "templates", "properties"},
    "sequences.protein": {"id", "sequence", "msa", "modifications", "cyclic"},
    "sequences.ligand": {"id", "ccd", "smiles", "cyclic"},
    "modifications": {"position", "ccd"},
    "constraints.bond": {"atom1", "atom2"},
    "constraints.pocket": {"binder", "contacts", "max_distance", "force"},
    "constraints.contact": {"token1", "token2", "max_distance", "force"},
    "templates": {"cif", "pdb", "chain_id", "template_id", "force", "threshold"},
}
SPEC_NAME_FORBIDDEN = re.compile(r"_\d+\.yaml$")


class BackendConfigError(ValueError):
    """configs/backends.yaml is malformed or a backend is not allowed for the requested use."""


class SpecError(ValueError):
    """A design spec / backend input would be rejected by (or silently mis-handled by) the installed backend."""


class UnsupportedFeature(SpecError):
    """A requested constraint cannot be expressed in the target backend; use an explicit post-generation filter instead."""


# ------------------------------------------------------------------------------------------------------------------ config
def load_backends(path: str | os.PathLike | None = None) -> dict:
    """Load and validate ``configs/backends.yaml``."""
    cfg = common.load_yaml(path or BACKENDS_YAML)
    validate_backends_config(cfg)
    return cfg


def validate_backends_config(cfg: Mapping[str, Any]) -> None:
    if not isinstance(cfg, Mapping) or cfg.get("schema") != SCHEMA_ID:
        raise BackendConfigError(f"backends config must declare schema: {SCHEMA_ID}")
    backends = cfg.get("backends")
    if not isinstance(backends, Mapping) or not backends:
        raise BackendConfigError("backends config has no 'backends' mapping")
    for name, b in backends.items():
        if not isinstance(b, Mapping):
            raise BackendConfigError(f"backend {name}: entry is not a mapping")
        u = b.get("usable_for_submission_design")
        if u not in USABLE_VALUES:
            raise BackendConfigError(f"backend {name}: usable_for_submission_design must be one of {USABLE_VALUES}, got {u!r}")
        if not b.get("licence_summary"):
            raise BackendConfigError(f"backend {name}: licence_summary is required")
        if u == "yes" and not (b.get("licence") or {}).get("evidence"):
            raise BackendConfigError(f"backend {name}: 'yes' requires licence.evidence (source + retrieval date)")
        for ck_name, ck in (b.get("checkpoints") or {}).items():
            if not isinstance(ck, Mapping):
                continue
            h = ck.get("sha256")
            if h is not None and not re.fullmatch(r"[0-9a-f]{64}", str(h)):
                raise BackendConfigError(f"backend {name}: checkpoint {ck_name} has a malformed sha256")


def usable_for_submission_design(name: str, cfg: Mapping[str, Any] | None = None) -> str:
    cfg = cfg or load_backends()
    try:
        return cfg["backends"][name]["usable_for_submission_design"]
    except KeyError as e:
        raise BackendConfigError(f"unknown backend {name!r}") from e


def assert_usable_for_submission_design(name: str, cfg: Mapping[str, Any] | None = None) -> None:
    """Raise unless the backend is cleared (``yes``) for designing submission candidates; ``needs_user_decision`` and ``no`` both raise."""
    u = usable_for_submission_design(name, cfg)
    if u != "yes":
        raise BackendConfigError(f"backend {name!r} is not cleared for submission design (usable_for_submission_design={u})")


# ------------------------------------------------------------------------------------------------------------ chain helpers
@dataclass
class PolymerChain:
    """One polymer chain of an mmCIF addressed by label_asym_id (never by author chain letters)."""

    path: str
    label_asym_id: str
    auth_asym_id: str
    entity_id: str
    seqres: str                                  # one-letter SEQRES ('X' for non-canonical); index i <-> label_seq_id i+1
    resolved: list[bool]                         # per SEQRES position: has a CA atom
    ca: np.ndarray                               # (L, 3) float; NaN where unresolved
    auth_seq_id: list[int | None]                # per SEQRES position
    atoms: dict[int, dict[str, tuple[float, float, float]]] = field(default_factory=dict)  # label_seq_id -> atom name -> xyz

    def __len__(self) -> int:
        return len(self.seqres)


def read_polymer_chain(cif_path: str | os.PathLike, label_asym_id: str, *, with_atoms: bool = False) -> PolymerChain:
    """Read one polymer chain by label_asym_id with gemmi; raises with the list of available label ids (and their author ids)."""
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    st.remove_alternative_conformations()        # first conformer only, as BoltzGen / Boltz-2 do
    st.setup_entities()
    model = st[0]
    avail: dict[str, str] = {}
    for ch in model:
        for r in ch:
            avail.setdefault(r.subchain, ch.name)
    if label_asym_id not in avail:
        hint = ", ".join(f"label {k} (auth {v})" for k, v in sorted(avail.items()))
        raise SpecError(f"chain {label_asym_id!r} is not a label_asym_id of {cif_path}; available: {hint}")
    ent = None
    for e in st.entities:
        if label_asym_id in list(e.subchains):
            ent = e
            break
    if ent is None or ent.entity_type != gemmi.EntityType.Polymer:
        raise SpecError(f"label_asym_id {label_asym_id!r} of {cif_path} is not a polymer chain")
    seq = []
    for name in ent.full_sequence:
        info = gemmi.find_tabulated_residue(gemmi.Entity.first_mon(name))
        one = info.one_letter_code.upper() if info is not None and info.one_letter_code.strip() else "X"
        seq.append(one if one in CANONICAL20 else "X")
    seqres = "".join(seq)
    L = len(seqres)
    ca = np.full((L, 3), np.nan)
    resolved = [False] * L
    auth_ids: list[int | None] = [None] * L
    atoms: dict[int, dict[str, tuple[float, float, float]]] = {}
    auth = avail[label_asym_id]
    for ch in model:
        if ch.name != auth:
            continue
        for r in ch:
            if r.subchain != label_asym_id or r.label_seq is None or not (1 <= r.label_seq <= L):
                continue
            i = r.label_seq - 1
            auth_ids[i] = r.seqid.num
            a = r.find_atom("CA", "*")
            if a is not None:
                ca[i] = (a.pos.x, a.pos.y, a.pos.z)
                resolved[i] = True
            if with_atoms:
                atoms[r.label_seq] = {at.name: (at.pos.x, at.pos.y, at.pos.z) for at in r}
    return PolymerChain(str(cif_path), label_asym_id, auth, str(ent.name), seqres, resolved, ca, auth_ids, atoms)


def parse_residue_ranges(spec: str | Sequence[int] | None, max_index: int | None = None) -> list[int]:
    """'39..41,44,45' (BoltzGen syntax, 1-based inclusive) or a list of ints -> sorted unique list of ints. Zero or out-of-range raises."""
    if spec is None:
        return []
    out: list[int] = []
    if isinstance(spec, str):
        for part in [p.strip() for p in spec.split(",") if p.strip()]:
            if re.fullmatch(r"\d+", part):
                out.append(int(part))
            elif re.fullmatch(r"\d+\.\.\d+", part):
                a, b = (int(x) for x in part.split(".."))
                if b < a:
                    raise SpecError(f"descending range {part!r}")
                out.extend(range(a, b + 1))
            else:
                raise SpecError(f"malformed residue range {part!r} (use 'a..b,c')")
    else:
        out = [int(x) for x in spec]
    if any(x < 1 for x in out):
        raise SpecError("residue indices are 1-based (label_seq_id); found <= 0")
    if max_index is not None and any(x > max_index for x in out):
        raise SpecError(f"residue index above the chain length {max_index}: {[x for x in out if x > max_index][:5]}")
    return sorted(set(out))


def compress_ranges(values: Iterable[int]) -> str:
    """[39,40,41,44] -> '39..41,44' (inverse of parse_residue_ranges)."""
    vals = sorted(set(int(v) for v in values))
    parts: list[str] = []
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        parts.append(str(vals[i]) if i == j else f"{vals[i]}..{vals[j]}")
        i = j + 1
    return ",".join(parts)


# ------------------------------------------------------------------------------------------------------------------ BoltzGen
def installed_boltzgen_yaml_keys(schema_py: str | os.PathLike | None = None) -> list[str]:
    """Read ``yaml_keys`` from the installed BoltzGen ``data/parse/schema.py`` WITHOUT importing it (no torch/rdkit needed)."""
    if schema_py is None:
        cfg = load_backends()
        venv = Path(cfg["backends"]["boltzgen"]["venv"])
        hits = sorted(glob.glob(str(venv / "lib" / "python3*" / "site-packages" / "boltzgen" / "data" / "parse" / "schema.py")))
        if not hits:
            raise BackendConfigError(f"BoltzGen schema.py not found under {venv}")
        schema_py = hits[0]
    tree = ast.parse(Path(schema_py).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "yaml_keys" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise BackendConfigError(f"yaml_keys not found in {schema_py}")


def boltzgen_allowed_keys(cfg: Mapping[str, Any] | None = None) -> frozenset[str]:
    cfg = cfg or load_backends()
    return frozenset(cfg["backends"]["boltzgen"]["spec"]["yaml_keys"])


def _recursive_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _recursive_keys(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            keys |= _recursive_keys(v)
    return keys


def validate_boltzgen_spec_keys(spec: Mapping[str, Any], allowed: Iterable[str] | None = None) -> None:
    """Raise ``UnsupportedFeature`` / ``SpecError`` if any key is outside BoltzGen's allow-list (the installed parser would reject it)."""
    allowed = frozenset(allowed) if allowed is not None else boltzgen_allowed_keys()
    used = _recursive_keys(spec)
    for k in sorted(used):
        if k in BOLTZGEN_UNSUPPORTED_KEYS:
            raise UnsupportedFeature(f"{k!r}: {BOLTZGEN_UNSUPPORTED_KEYS[k]}")
    bad = sorted(used - set(allowed))
    if bad:
        raise SpecError(f"keys not accepted by the installed BoltzGen parser: {bad}")


def check_spec_file_name(path: str | os.PathLike) -> None:
    """BoltzGen reserves ``*_<digits>.yaml`` and ``*_native*`` (found while testing: ``boltzgen check`` passes, ``run`` fails)."""
    name = Path(path).name
    if not name.endswith(".yaml"):
        raise SpecError(f"spec file must end with .yaml: {name}")
    if SPEC_NAME_FORBIDDEN.search(name):
        raise SpecError(f"spec file name {name!r} ends with _<digits>.yaml, which BoltzGen reserves for internal indexing")
    if "_native" in name:
        raise SpecError(f"spec file name {name!r} contains the reserved substring '_native'")


def _length_bounds(binder_length: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(binder_length, int):
        lo = hi = binder_length
    else:
        lo, hi = binder_length
    if not (10 <= lo <= hi <= 250):
        raise SpecError(f"binder length must satisfy 10 <= lo <= hi <= 250 (challenge limits), got {binder_length}")
    return int(lo), int(hi)


def boltzgen_spec(
    *,
    receptor_cif: str | os.PathLike,
    receptor_chain: str,
    binder_length: int | tuple[int, int],
    binder_chain_id: str = "Z",
    binding_residues: str | Sequence[int] | None = None,
    not_binding_residues: str | Sequence[int] | None = None,
    include_residues: str | Sequence[int] | None = None,
    crop_radius: float | None = None,
    crop_anchor_residues: str | Sequence[int] | None = None,
    secondary_structure: Mapping[str, str] | str | None = None,
    residue_constraints: Sequence[Mapping[str, str]] | None = None,
    structure_groups: Sequence[Mapping[str, Any]] | None = None,
    cyclic: bool = False,
    reference_ligand_chains: Sequence[str] = (),
    spec_path: str | os.PathLike | None = None,
    check_structure: bool = True,
    allowed_keys: Iterable[str] | None = None,
) -> dict:
    """Build a BoltzGen 0.3.2 design spec (a dict that ``yaml.safe_dump`` turns into the file) for ONE receptor chain and ONE designed chain.

    Residue numbers are ``label_seq_id`` of ``receptor_chain`` given as ``label_asym_id`` (1-based SEQRES index, NOT author numbering and NOT
    UniProt numbering; map through the per-model residue map).  Hard rules (all raise ``SpecError``):

    * the receptor chain is always listed in ``include`` -- omitting ``include`` keeps *every* chain of the file, including the native
      reference peptide (verified: matrix case c22), which would put known-ligand coordinates into a generation input;
    * ``reference_ligand_chains`` (label ids) must differ from the receptor chain and are never emitted;
    * binding residues must exist, be resolved (have a CA) and not be listed as not-binding;
    * secondary-structure / residue-constraint positions must lie within the MINIMUM binder length (a variable length is sampled per batch and
      positions beyond it make a random fraction of batches fail, matrix cases c04/c05/c07);
    * only keys of the installed parser allow-list are emitted; ``contact``/``pocket``/``modifications`` style features raise ``UnsupportedFeature``.

    No per-residue constraint can force a designed residue to contact a given receptor region (reports/backends.md 3.3): ``binding_residues`` is a
    set-level target hint only; terminal placement must be enforced by a post-generation geometric filter.
    """
    lo, hi = _length_bounds(binder_length)
    if not receptor_chain or not isinstance(receptor_chain, str):
        raise SpecError("receptor_chain (label_asym_id) is required")
    if receptor_chain in set(reference_ligand_chains):
        raise SpecError("receptor_chain is listed among reference_ligand_chains")
    if binder_chain_id == receptor_chain:
        raise SpecError("binder chain id equals the receptor chain id")
    if not re.fullmatch(r"[A-Za-z0-9]{1,4}", binder_chain_id):
        raise SpecError(f"unsupported binder chain id {binder_chain_id!r}")

    chain_len: int | None = None
    pc: PolymerChain | None = None
    if check_structure:
        pc = read_polymer_chain(receptor_cif, receptor_chain)
        chain_len = len(pc)
    bind = parse_residue_ranges(binding_residues, chain_len)
    notbind = parse_residue_ranges(not_binding_residues, chain_len)
    if set(bind) & set(notbind):
        raise SpecError(f"residues both binding and not_binding: {sorted(set(bind) & set(notbind))[:8]}")
    inc = parse_residue_ranges(include_residues, chain_len)
    anchors = parse_residue_ranges(crop_anchor_residues, chain_len) if crop_anchor_residues is not None else bind
    if pc is not None:
        unresolved = [r for r in bind if not pc.resolved[r - 1]]
        if unresolved:
            raise SpecError(f"binding residues without coordinates in {receptor_cif}: {unresolved[:10]}")
        if inc:
            not_in = [r for r in bind if r not in set(inc)]
            if not_in:
                raise SpecError(f"binding residues outside include_residues: {not_in[:10]}")
    if crop_radius is not None:
        if not (5.0 <= float(crop_radius) <= 60.0):
            raise SpecError("crop_radius must be within 5..60 Angstrom")
        if not anchors:
            raise SpecError("crop_radius needs crop_anchor_residues or binding_residues")

    protein: dict[str, Any] = {"id": binder_chain_id, "sequence": str(lo) if lo == hi else f"{lo}..{hi}"}
    if secondary_structure is not None:
        if isinstance(secondary_structure, str):
            if not re.fullmatch(r"[LHSUlhsu]+", secondary_structure):
                raise SpecError("secondary_structure string may only contain L/H/S/U")
            if len(secondary_structure) > lo:
                raise SpecError(f"secondary_structure string ({len(secondary_structure)}) longer than the minimum binder length {lo}")
        else:
            for k, v in secondary_structure.items():
                if k not in ("loop", "helix", "sheet"):
                    raise SpecError(f"secondary_structure key {k!r} (allowed: loop, helix, sheet)")
                if max(parse_residue_ranges(v)) > lo:
                    raise SpecError(f"secondary_structure {k}={v} exceeds the minimum binder length {lo}")
        protein["secondary_structure"] = dict(secondary_structure) if not isinstance(secondary_structure, str) else secondary_structure
    if residue_constraints:
        rcs = []
        for rc in residue_constraints:
            extra = set(rc) - {"position", "allowed", "disallowed"}
            if extra or "position" not in rc or (("allowed" in rc) == ("disallowed" in rc)):
                raise SpecError(f"residue_constraints entries need 'position' and exactly one of allowed/disallowed: {dict(rc)}")
            if max(parse_residue_ranges(str(rc["position"]))) > lo:
                raise SpecError(f"residue constraint position {rc['position']} exceeds the minimum binder length {lo}")
            letters = str(rc.get("allowed", rc.get("disallowed")))
            if not letters or set(letters.upper()) - set(CANONICAL20):
                raise SpecError(f"residue constraint letters must be canonical amino acids: {letters!r}")
            rcs.append({k: (str(v) if k != "position" else v) for k, v in rc.items()})
        protein["residue_constraints"] = rcs
    if cyclic:
        protein["cyclic"] = True

    file_entity: dict[str, Any] = {"path": str(receptor_cif)}
    chain_inc: dict[str, Any] = {"id": receptor_chain}
    if inc:
        chain_inc["res_index"] = compress_ranges(inc)
    file_entity["include"] = [{"chain": chain_inc}]
    if crop_radius is not None:
        file_entity["include_proximity"] = [{"chain": {"id": receptor_chain, "res_index": compress_ranges(anchors), "radius": float(crop_radius)}}]
    bt: list[dict[str, Any]] = []
    if bind or notbind:
        entry: dict[str, Any] = {"id": receptor_chain}
        if bind:
            entry["binding"] = compress_ranges(bind)
        if notbind:
            entry["not_binding"] = compress_ranges(notbind)
        bt.append({"chain": entry})
    if bt:
        file_entity["binding_types"] = bt
    if structure_groups:
        file_entity["structure_groups"] = [dict(g) for g in structure_groups]

    spec = {"entities": [{"protein": protein}, {"file": file_entity}]}
    validate_boltzgen_spec_keys(spec, allowed_keys)
    if spec_path is not None:
        sp = Path(spec_path)
        check_spec_file_name(sp)
        spec["entities"][1]["file"]["path"] = os.path.relpath(Path(receptor_cif).resolve(), sp.resolve().parent)
    return spec


def write_boltzgen_spec(spec: Mapping[str, Any], path: str | os.PathLike, header: str | None = None) -> Path:
    """Write the YAML (atomically). The ``file.path`` must already be relative to ``path`` (see ``boltzgen_spec(spec_path=...)``)."""
    import yaml

    check_spec_file_name(path)
    text = yaml.safe_dump(dict(spec), sort_keys=False)
    if header:
        text = "".join(f"# {ln}\n" for ln in header.splitlines()) + text
    common.atomic_write_text(path, text)
    return Path(path)


def spec_target_chains(spec: Mapping[str, Any]) -> list[str]:
    """Label chain ids a spec includes from files (used by tests / guards: the reference ligand chain must never appear)."""
    out: list[str] = []
    for ent in spec.get("entities", []):
        f = ent.get("file")
        if not f:
            continue
        inc = f.get("include", "all")
        if inc == "all":
            out.append("*")
        else:
            out.extend(str(i["chain"]["id"]) for i in inc)
    return out


def assert_spec_has_no_reference_ligand(spec: Mapping[str, Any], reference_ligand_chains: Sequence[str]) -> None:
    chains = spec_target_chains(spec)
    if "*" in chains:
        raise SpecError("spec includes ALL chains of a file (no 'include'): the native reference ligand would enter the generation input")
    hit = sorted(set(chains) & set(reference_ligand_chains))
    if hit:
        raise SpecError(f"reference ligand chain(s) {hit} are included in the generation input")


def boltzgen_run_flags(cfg: Mapping[str, Any] | None = None) -> frozenset[str]:
    cfg = cfg or load_backends()
    return frozenset(cfg["backends"]["boltzgen"]["cli"]["run_flags"])


def boltzgen_config_override_ok(step: str, dotted: str, cfg: Mapping[str, Any] | None = None) -> bool:
    """True if ``dotted`` (e.g. ``num_processes`` for analysis, ``sampling_steps`` for design) exists in the installed default config of ``step`` or is a
    documented extra key (constructor kwargs of the data module that the YAML does not list, e.g. ``data.skip_specific_ids``)."""
    cfg = cfg or load_backends()
    c = cfg["backends"]["boltzgen"]["cli"]
    if step not in BOLTZGEN_STEPS:
        return False
    return dotted in set(c["config_keys"].get(step, [])) or dotted in set(c.get("config_extra_keys", []))


def boltzgen_skip_override(design_file_names: Iterable[str]) -> list[str]:
    """CLI args that make the inverse-folding step skip the given backbone files (full file names such as ``spec_12.cif``), e.g. those rejected
    by the early geometric filter.  Rejected files stay in ``intermediate_designs`` (indices stay unique, ``--reuse`` keeps working)."""
    names = [str(n) for n in design_file_names]
    for n in names:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.cif", n):
            raise SpecError(f"design file name {n!r} must be a plain *.cif file name (match is by substring of the file name)")
    if not names:
        return []
    return ["--config", "inverse_folding", "data.skip_specific_ids=[" + ",".join(names) + "]"]


def boltzgen_command(
    spec_paths: Sequence[str | os.PathLike],
    output: str | os.PathLike,
    *,
    protocol: str = "protein-anything",
    num_designs: int | None = None,
    diffusion_batch_size: int | None = None,
    budget: int | None = None,
    alpha: float | None = None,
    steps: Sequence[str] | None = None,
    reuse: bool = False,
    inverse_fold_num_sequences: int | None = None,
    inverse_fold_avoid: str | None = None,
    skip_inverse_folding: bool = False,
    config_overrides: Mapping[str, Sequence[str]] | None = None,
    extra_args: Sequence[str] = (),
    cache: str | os.PathLike | None = None,
    num_workers: int = 1,
    seed: int | None = None,
    deterministic: bool = False,
    python: str | None = None,
    boltzgen_bin: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """argv for ``boltzgen run`` (optionally through ``scripts/boltzgen_seeded.py``); every flag is checked against the pinned ``--help`` list."""
    cfg = cfg or load_backends()
    bg = cfg["backends"]["boltzgen"]
    flags_ok = boltzgen_run_flags(cfg)
    if protocol not in BOLTZGEN_PROTOCOLS:
        raise SpecError(f"unknown protocol {protocol!r}")
    for sp in spec_paths:
        check_spec_file_name(sp)
    argv: list[str] = ["run", *map(str, spec_paths), "--output", str(output), "--protocol", protocol]

    def add(flag: str, val: Any | None = None) -> None:
        if flag not in flags_ok:
            raise SpecError(f"flag {flag} is not in the installed `boltzgen run --help` ({bg['version']})")
        argv.append(flag)
        if val is not None:
            argv.append(str(val))

    if num_designs is not None:
        add("--num_designs", int(num_designs))
    if diffusion_batch_size is not None:
        add("--diffusion_batch_size", int(diffusion_batch_size))
    if budget is not None:
        add("--budget", int(budget))
    if alpha is not None:
        if not (0.0 <= float(alpha) <= 1.0):
            raise SpecError("alpha must be within 0..1")
        add("--alpha", float(alpha))
    if steps:
        bad = [s for s in steps if s not in BOLTZGEN_STEPS]
        if bad:
            raise SpecError(f"unknown steps {bad}; choices: {BOLTZGEN_STEPS}")
        add("--steps")
        argv.extend(steps)
    if reuse:
        add("--reuse")
    if inverse_fold_num_sequences is not None:
        add("--inverse_fold_num_sequences", int(inverse_fold_num_sequences))
    if inverse_fold_avoid is not None:
        if set(inverse_fold_avoid) - set(CANONICAL20):
            raise SpecError("inverse_fold_avoid must be one-letter canonical amino-acid codes")
        # an EMPTY value is passed as a real empty argument (argv is a list, never re-parsed by a shell): BoltzGen then avoids nothing. The earlier literal "''" reached BoltzGen as the
        # two characters ' and ' and crashed its residue lookup (KeyError) -- fixed 2026-10-16 by the composition-arm verifier (tests/test_backends_inverse_fold_avoid_empty.py)
        add("--inverse_fold_avoid", inverse_fold_avoid)
    if skip_inverse_folding:
        add("--skip_inverse_folding")
    add("--devices", 1)
    add("--num_workers", int(num_workers))
    if cache is not None:
        add("--cache", cache)
    for step, items in (config_overrides or {}).items():
        for it in items:
            if "=" not in it:
                raise SpecError(f"config override {it!r} must be key=value")
            if not boltzgen_config_override_ok(step, it.split("=", 1)[0], cfg):
                raise SpecError(f"config override {step} {it!r}: key not found in the installed default config of that step")
        add("--config")
        argv.append(step)
        argv.extend(items)
    for a in extra_args:
        if a.startswith("--") and a not in flags_ok:
            raise SpecError(f"flag {a} is not in the installed `boltzgen run --help`")
        argv.append(a)
    if seed is None:
        return [boltzgen_bin or bg["bin"], *argv]
    seeded = [python or bg["python"], str(paths.SCRIPTS / "boltzgen_seeded.py"), "--seed", str(int(seed))]
    if deterministic:
        seeded.append("--deterministic")
    return [*seeded, *argv]


def run_boltzgen_check(spec_path: str | os.PathLike, out_dir: str | os.PathLike, *, cfg: Mapping[str, Any] | None = None, timeout: int = 600) -> dict:
    """Run ``boltzgen check`` (CPU only, ~1 min, <1 GB RAM) and return its parsed output; raises on a non-zero exit."""
    cfg = cfg or load_backends()
    bg = cfg["backends"]["boltzgen"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [bg["bin"], "check", str(spec_path), "--output", str(out), "--cache", bg["cache"]]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=str(out))
    if r.returncode != 0:
        raise SpecError(f"boltzgen check failed (exit {r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    m = re.search(r"Total designed residues: (\d+)", r.stdout)
    u = re.search(r"There are (\d+) unresolved residues and (\d+) unresolved atoms", r.stdout)
    return {
        "exit_code": r.returncode,
        "designed_residues": int(m.group(1)) if m else None,
        "unresolved_residues": int(u.group(1)) if u else None,
        "unresolved_atoms": int(u.group(2)) if u else None,
        "stdout_tail": r.stdout[-600:],
        "check_cif": str(out / (Path(spec_path).stem + ".cif")),
    }


def list_boltzgen_designs(design_dir: str | os.PathLike) -> list[dict]:
    """Backbones written by the design step (``<spec stem>_<index>.cif`` + ``.npz``). Companion ``*_native.cif`` / ``*_metadata.npz`` are skipped."""
    d = Path(design_dir)
    rows = []
    for cif in sorted(d.glob("*.cif")):
        if cif.name.endswith("_native.cif"):
            continue
        m = re.fullmatch(r"(?P<stem>.+)_(?P<idx>\d+)\.cif", cif.name)
        npz = cif.with_suffix(".npz")
        rows.append({
            "id": cif.stem, "file_name": cif.name, "cif": str(cif), "npz": str(npz) if npz.exists() else None,
            "spec_stem": m.group("stem") if m else None, "design_index": int(m.group("idx")) if m else None,
        })
    return rows


# --------------------------------------------------------------------------------------------------- BoltzGen metrics parsing
BOLTZGEN_CORE_METRICS = (
    # (BoltzGen column, ledger-style name, unit/definition) -- names verified against all_designs_metrics.csv of the tiny real run (reports/backends.md 3.6)
    ("design_to_target_iptm", "pred_bg_design_to_target_iptm", "ipTM between the designed chain(s) and the target chains, 0-1 (Boltz-2 head inside BoltzGen refolding)"),
    ("min_design_to_target_pae", "pred_bg_min_design_to_target_pae", "minimum PAE over design/target token pairs, Angstrom"),
    ("design_ptm", "pred_bg_design_ptm", "pTM of the designed chain, 0-1"),
    ("design_to_target_ipsae", "pred_bg_design_to_target_ipsae", "ipSAE design->target (cutoff 15 A), 0-1"),
    ("target_to_design_ipsae", "pred_bg_target_to_design_ipsae", "ipSAE target->design (cutoff 15 A), 0-1"),
    ("design_ipsae_min", "pred_bg_design_ipsae_min", "min of the two ipSAE directions, 0-1"),
    ("filter_rmsd", "pred_bg_filter_rmsd", "design vs refolded complex RMSD used by the BoltzGen filter, Angstrom"),
    ("filter_rmsd_design", "pred_bg_filter_rmsd_design", "RMSD of the designed chain after refolding, Angstrom"),
    ("designfolding-filter_rmsd", "pred_bg_designfolding_filter_rmsd", "RMSD of the designed chain refolded alone (protein-anything only), Angstrom"),
    ("complex_plddt", "pred_bg_complex_plddt", "pLDDT of the refolded complex, 0-1"),
    ("iptm", "pred_bg_iptm", "ipTM of the refolded complex, 0-1"),
    ("ptm", "pred_bg_ptm", "pTM of the refolded complex, 0-1"),
    ("plip_hbonds_refolded", "pred_bg_plip_hbonds_refolded", "PLIP hydrogen bonds in the refolded complex, count"),
    ("plip_saltbridge_refolded", "pred_bg_plip_saltbridge_refolded", "PLIP salt bridges in the refolded complex, count"),
    ("delta_sasa_refolded", "pred_bg_delta_sasa_refolded", "buried SASA of the design on binding in the refolded complex, A^2"),
    ("quality_score", "pred_bg_quality_score", "BoltzGen rank-derived quality score, 0-1 (relative to the batch; not a probability)"),
    ("final_rank", "pred_bg_final_rank", "BoltzGen final rank within the batch (relative; not comparable across batches)"),
    ("pass_filters", "pred_bg_pass_filters", "BoltzGen default filter result (its thresholds are BoltzGen conventions, not ours)"),
)


def _none_if_nan(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, str) and v.strip() == "":
        return None
    return v


def _coerce(v: str) -> Any:
    s = v.strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    try:
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        return _none_if_nan(float(s))
    except ValueError:
        return s


def parse_boltzgen_metrics(csv_path: str | os.PathLike) -> list[dict]:
    """Rows of ``all_designs_metrics.csv`` / ``aggregate_metrics_*.csv`` as dicts. Empty/NaN cells become ``None`` (never 0). Each row gets
    ``core`` (ledger-style names for BOLTZGEN_CORE_METRICS; absent columns -> None) and ``missing_core`` (names that were absent)."""
    import csv

    rows: list[dict] = []
    with open(csv_path, newline="") as fh:
        for raw in csv.DictReader(fh):
            row = {k: _coerce(v) if isinstance(v, str) else v for k, v in raw.items() if k is not None}
            core, missing = {}, []
            for col, name, _ in BOLTZGEN_CORE_METRICS:
                if col in row:
                    core[name] = row[col]
                else:
                    core[name] = None
                    missing.append(name)
            row["core"] = core
            row["missing_core"] = missing
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------- Boltz-2
def boltz2_predict_flags(cfg: Mapping[str, Any] | None = None) -> frozenset[str]:
    cfg = cfg or load_backends()
    return frozenset(cfg["backends"]["boltz2"]["cli"]["predict_flags"])


def _check_seq(seq: str, what: str) -> str:
    s = str(seq).strip().upper()
    if not s:
        raise SpecError(f"{what}: empty sequence")
    bad = sorted(set(s) - set(CANONICAL20))
    if bad:
        raise SpecError(f"{what}: non-canonical characters {bad} (modified residues are only added through explicit terminal options)")
    return s


@dataclass(frozen=True)
class TemplateSpec:
    cif: str
    chain_id: str            # query chain id in the YAML
    template_id: str         # chain name inside the template CIF (label_asym_id for Boltz-2's parser)
    force: bool = True
    threshold: float = 2.0   # Angstrom; used only when force is True


def boltz2_input(
    *,
    receptor_sequence: str,
    binder_sequence: str,
    receptor_id: str = "A",
    binder_id: str = "B",
    template: TemplateSpec | None = None,
    binder_cterm: str = "free",
    binder_nterm: str = "free",
    cap_mode: str = "polymer",
    cap_ligand_id: str = "C",
    constraints: Sequence[Mapping[str, Any]] = (),
    allow_pose_constraints: bool = False,
    msa: str = "empty",
    allowed_keys: Mapping[str, Iterable[str]] | None = None,
) -> tuple[dict, list[dict]]:
    """Build a Boltz-2 input (``version: 1``) for receptor + binder and the token layout used by ``parse_boltz2_prediction``.

    * both chains use ``msa: empty`` (offline, single sequence; Boltz-2 warns that accuracy is lower) -- a path to an MSA is refused (no MSA
      server, no binder MSA);
    * ``template`` (optional): the receptor chain only, ``template_id`` is ALWAYS written explicitly (Boltz-2 otherwise matches chains by
      sequence and can permute identical chains, TNF audit E54/E55); ``force`` needs a threshold; the binder never gets a template;
    * ``binder_cterm='amide'`` adds NH2 (CCD) -- ``cap_mode='polymer'``: as residue N+1 of the binder chain via ``modifications`` (one token, no
      explicit bond constraint; measured on a test peptide: C-N 1.37-1.45 A in 9/9 models = a real amide cap), ``cap_mode='ligand'``: as a separate
      ligand chain with a covalent bond constraint C(last) -> N (measured: the bond is NOT enforced, C-N 0.88-2.48 A; avoid); ``binder_nterm='acetyl'``
      adds ACE as residue 0 of the binder (measured C-N 1.32-1.35 A). These are *representations*; see reports/backends.md section 4.4;
    * ``pocket`` / ``contact`` constraints are pose-assisting: refused unless ``allow_pose_constraints=True`` (then the result must be labelled
      template_mode='design_initial_guess'-like / assisted by the caller);
    * unknown keys are refused (Boltz-2 itself silently ignores them).
    Returns ``(yaml_dict, layout)``; layout = [{'chain_id','role','n_tokens','type'}] in the order Boltz-2 will index chains.
    """
    allowed = {k: set(v) for k, v in (allowed_keys or BOLTZ2_ALLOWED_KEYS).items()}
    rec = _check_seq(receptor_sequence, "receptor")
    bnd = _check_seq(binder_sequence, "binder")
    if receptor_id == binder_id or cap_ligand_id in (receptor_id, binder_id):
        raise SpecError("chain ids must be distinct")
    if msa != "empty":
        raise SpecError("only msa='empty' is supported (offline single-sequence evaluation); MSA files / servers are not used")
    if binder_cterm not in ("free", "amide") or binder_nterm not in ("free", "acetyl") or cap_mode not in ("polymer", "ligand"):
        raise SpecError("binder_cterm in {free, amide}; binder_nterm in {free, acetyl}; cap_mode in {polymer, ligand}")
    if cap_mode == "ligand" and binder_nterm == "acetyl":
        raise SpecError("acetyl cap is only implemented as a polymer residue")

    bseq, mods = bnd, []
    n_extra_tokens = 0
    if binder_nterm == "acetyl":
        bseq = "X" + bseq
        mods.append({"position": 1, "ccd": "ACE"})
        n_extra_tokens += 1
    if binder_cterm == "amide" and cap_mode == "polymer":
        bseq = bseq + "X"
        mods.append({"position": len(bseq), "ccd": "NH2"})
        n_extra_tokens += 1
    binder_entity: dict[str, Any] = {"id": binder_id, "sequence": bseq, "msa": msa}
    if mods:
        binder_entity["modifications"] = mods
    sequences: list[dict] = [
        {"protein": {"id": receptor_id, "sequence": rec, "msa": msa}},
        {"protein": binder_entity},
    ]
    layout = [
        {"chain_id": receptor_id, "role": "receptor", "type": "protein", "n_tokens": len(rec)},
        {"chain_id": binder_id, "role": "binder", "type": "protein", "n_tokens": len(bnd) + n_extra_tokens},
    ]
    cons: list[dict] = [dict(c) for c in constraints]
    if binder_cterm == "amide" and cap_mode == "ligand":
        sequences.append({"ligand": {"id": cap_ligand_id, "ccd": "NH2"}})
        layout.append({"chain_id": cap_ligand_id, "role": "binder_cap", "type": "ligand", "n_tokens": 1})
        cons.append({"bond": {"atom1": [binder_id, len(bnd), "C"], "atom2": [cap_ligand_id, 1, "N"]}})
    for c in cons:
        kinds = [k for k in c if k in ("pocket", "contact")]
        if kinds and not allow_pose_constraints:
            raise UnsupportedFeature(f"constraint {kinds[0]!r} steers the pose (assisted evaluation); pass allow_pose_constraints=True and label the result accordingly")
        for k, v in c.items():
            if k not in ("bond", "pocket", "contact"):
                raise SpecError(f"unknown constraint kind {k!r}")
            extra = set(v) - allowed[f"constraints.{k}"]
            if extra:
                raise SpecError(f"unknown keys in constraints.{k}: {sorted(extra)}")
    doc: dict[str, Any] = {"version": 1, "sequences": sequences}
    if cons:
        doc["constraints"] = cons
    if template is not None:
        if template.chain_id != receptor_id:
            raise SpecError("the template may only be assigned to the receptor chain (the binder never gets a template)")
        if template.force and not (template.threshold and template.threshold > 0):
            raise SpecError("force=True needs a positive threshold (Boltz-2 raises otherwise)")
        if not template.template_id:
            raise SpecError("template_id (chain name inside the template CIF) must be explicit")
        t = {"cif": template.cif, "chain_id": template.chain_id, "template_id": template.template_id, "force": bool(template.force)}
        if template.force:
            t["threshold"] = float(template.threshold)
        doc["templates"] = [t]
    # key audit against the verified Boltz-2 schema (Boltz-2 ignores unknown keys silently)
    if set(doc) - allowed["top"]:
        raise SpecError(f"unknown top-level keys {sorted(set(doc) - allowed['top'])}")
    for ent in sequences:
        kind = next(iter(ent))
        extra = set(ent[kind]) - allowed[f"sequences.{kind}"]
        if extra:
            raise SpecError(f"unknown keys in sequences.{kind}: {sorted(extra)}")
        for m in ent[kind].get("modifications", []):
            if set(m) - allowed["modifications"]:
                raise SpecError("unknown key in modifications")
    for t in doc.get("templates", []):
        if set(t) - allowed["templates"]:
            raise SpecError(f"unknown keys in templates: {sorted(set(t) - allowed['templates'])}")
    return doc, layout


def safe_record_name(name: str) -> str:
    n = str(name).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}", n):
        raise SpecError(f"record name {name!r}: use [A-Za-z0-9_.-], at most 96 characters (it becomes the YAML file stem)")
    return n


def write_boltz2_input(doc: Mapping[str, Any], path: str | os.PathLike) -> Path:
    import yaml

    common.atomic_write_text(path, yaml.safe_dump(dict(doc), sort_keys=False))
    return Path(path)


def boltz2_command(
    input_path: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    seed: int | None = None,
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    max_parallel_samples: int | None = None,
    accelerator: str = "gpu",
    use_potentials: bool = False,
    no_kernels: bool = True,
    write_full_pae: bool = True,
    write_full_pde: bool = True,
    output_format: str = "mmcif",
    num_workers: int = 1,
    override: bool = False,
    cache: str | os.PathLike | None = None,
    boltz_bin: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """argv for ``boltz predict`` (Boltz-2, offline: no MSA server flags exist in the result)."""
    cfg = cfg or load_backends()
    b = cfg["backends"]["boltz2"]
    flags_ok = boltz2_predict_flags(cfg)
    if accelerator not in ("gpu", "cpu"):
        raise SpecError("accelerator must be gpu or cpu")
    if output_format not in ("pdb", "mmcif"):
        raise SpecError("output_format must be pdb or mmcif")
    argv: list[str] = [boltz_bin or b["bin"], "predict", str(input_path)]

    def add(flag: str, val: Any | None = None) -> None:
        if flag not in flags_ok:
            raise SpecError(f"flag {flag} is not in the installed `boltz predict --help` ({b['version']})")
        argv.append(flag)
        if val is not None:
            argv.append(str(val))

    add("--out_dir", out_dir)
    add("--cache", cache or b["cache"])
    add("--model", "boltz2")
    add("--accelerator", accelerator)
    add("--devices", 1)
    add("--diffusion_samples", int(diffusion_samples))
    add("--recycling_steps", int(recycling_steps))
    add("--sampling_steps", int(sampling_steps))
    if max_parallel_samples is not None:
        add("--max_parallel_samples", int(max_parallel_samples))
    add("--output_format", output_format)
    add("--num_workers", int(num_workers))
    if seed is not None:
        add("--seed", int(seed))
    if write_full_pae:
        add("--write_full_pae")
    if write_full_pde:
        add("--write_full_pde")
    if use_potentials:
        add("--use_potentials")
    if no_kernels:
        add("--no_kernels")
    if override:
        add("--override")
    return argv


# ------------------------------------------------------------------------------------------------- confidence / geometry maths
def ipsae_from_pae(pae: np.ndarray, src: np.ndarray, tgt: np.ndarray, cutoff: float = 15.0) -> float | None:
    """ipSAE as implemented in BoltzGen 0.3.2 (``model/layers/confidence_utils.py::compute_ipsae_score``), numpy port.

    ``pae[i, j]`` = expected position error (A) of token j when aligned on token i (AF2 convention, as used by BoltzGen for src->tgt).
    For every src token with at least one tgt token below ``cutoff``: n0 = number of such tgt tokens, d0 = max(1.24*(max(n0,19)-15)^(1/3) - 1.8, 1),
    score_i = mean_j 1/(1+(pae_ij/d0)^2); ipSAE = max_i score_i.  Returns None when no src/tgt token exists or no pair is below the cutoff
    (not computable != 0)."""
    pae = np.asarray(pae, dtype=float)
    src = np.asarray(src, dtype=bool)
    tgt = np.asarray(tgt, dtype=bool)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or src.shape[0] != pae.shape[0] or tgt.shape[0] != pae.shape[0]:
        raise ValueError("pae must be square and masks must match its size")
    if not src.any() or not tgt.any():
        return None
    sub = pae[np.ix_(src, tgt)]
    valid = sub < cutoff
    n0 = valid.sum(axis=1)
    if not (n0 > 0).any():
        return None
    d0 = np.maximum(1.24 * np.cbrt(np.maximum(n0, 19) - 15) - 1.8, 1.0)
    term = 1.0 / (1.0 + (sub / d0[:, None]) ** 2)
    per_res = np.where(n0 > 0, (term * valid).sum(axis=1) / np.maximum(n0, 1), np.nan)
    return float(np.nanmax(per_res))


def block_stats(pae: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> dict[str, float | None]:
    """mean / median / min of pae[rows][:, cols] (Angstrom); None when a block is empty."""
    rows = np.asarray(rows, dtype=bool)
    cols = np.asarray(cols, dtype=bool)
    if not rows.any() or not cols.any():
        return {"mean": None, "median": None, "min": None, "n_pairs": 0}
    sub = np.asarray(pae, dtype=float)[np.ix_(rows, cols)]
    return {"mean": float(sub.mean()), "median": float(np.median(sub)), "min": float(sub.min()), "n_pairs": int(sub.size)}


def contact_pae(pae: np.ndarray, rep_xyz: np.ndarray, src: np.ndarray, tgt: np.ndarray, cutoff: float = 8.0) -> dict[str, float | int | None]:
    """Mean PAE restricted to residue pairs whose representative atoms (CB, CA for Gly) are within ``cutoff`` A; both directions."""
    src = np.asarray(src, dtype=bool)
    tgt = np.asarray(tgt, dtype=bool)
    xyz = np.asarray(rep_xyz, dtype=float)
    if not src.any() or not tgt.any():
        return {"mean_src_to_tgt": None, "mean_tgt_to_src": None, "n_pairs": 0}
    si, ti = np.where(src)[0], np.where(tgt)[0]
    d = np.linalg.norm(xyz[si][:, None, :] - xyz[ti][None, :, :], axis=-1)
    ii, jj = np.where(d < cutoff)
    if len(ii) == 0:
        return {"mean_src_to_tgt": None, "mean_tgt_to_src": None, "n_pairs": 0}
    p = np.asarray(pae, dtype=float)
    return {
        "mean_src_to_tgt": float(p[si[ii], ti[jj]].mean()),
        "mean_tgt_to_src": float(p[ti[jj], si[ii]].mean()),
        "n_pairs": int(len(ii)),
    }


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Superpose p onto q (rows are corresponding points); returns (rmsd, R, t) with p @ R + t ~ q."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < 3:
        raise ValueError("need two (n>=3, 3) arrays of equal shape")
    pc, qc = p.mean(0), q.mean(0)
    H = (p - pc).T @ (q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    t = qc - pc @ R
    diff = p @ R + t - q
    return float(np.sqrt((diff ** 2).sum(1).mean())), R, t


def _read_confidence_json(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


BOLTZ2_CONFIDENCE_FIELDS = (
    "confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm", "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde",
)
BOLTZ2_METRIC_DEFINITIONS = {
    "confidence_score": "Boltz-2 ranking score = 0.8*ipTM + 0.2*pTM (as written by the installed writer; unitless 0-1)",
    "ptm": "predicted TM-score of the whole complex, 0-1",
    "iptm": "interface predicted TM-score over all chain pairs, 0-1",
    "protein_iptm": "ipTM restricted to protein-protein chain pairs, 0-1",
    "ligand_iptm": "ipTM restricted to protein-ligand pairs, 0-1; reported null when the input contains no ligand chain (Boltz-2 writes 0.0 there)",
    "complex_plddt": "mean pLDDT over all tokens, 0-1",
    "complex_iplddt": "mean pLDDT over interface tokens, 0-1",
    "complex_pde": "mean predicted distance error, Angstrom",
    "complex_ipde": "mean predicted distance error over interface pairs, Angstrom",
    "per_chain_plddt_mean": "mean of the per-token pLDDT array (plddt_*.npz) per chain, 0-1",
    "interface_pae": "expected PAE (A) of pae[i,j]; i = aligned token, j = scored token (AF2/BoltzGen convention; direction not verified numerically here)",
    "ipsae": "BoltzGen-compatible ipSAE (cutoff 15 A), see ipsae_from_pae",
}


def parse_boltz2_prediction(
    pred_dir: str | os.PathLike,
    record_id: str,
    layout: Sequence[Mapping[str, Any]],
    *,
    model_cif_contacts: bool = True,
    ipsae_cutoff: float = 15.0,
    contact_cutoff: float = 8.0,
) -> dict:
    """Parse ``<out>/boltz_results_<id>/predictions/<id>/`` into one record.

    ``layout`` lists the chains in the order Boltz-2 indexes them (receptor first, binder second, optional cap ligand) with their token counts.
    Missing files/fields become ``None`` and are listed in ``missing``; a model whose PAE size does not match the layout is flagged
    ``layout_ok=False`` and gets no interface metrics (never guessed)."""
    d = Path(pred_dir)
    models: list[dict] = []
    ids = {r["role"]: r["chain_id"] for r in layout}
    n_tok = [int(r["n_tokens"]) for r in layout]
    bounds = np.cumsum([0] + n_tok)
    role_mask: dict[str, np.ndarray] = {}
    total = int(bounds[-1])
    for i, r in enumerate(layout):
        m = np.zeros(total, dtype=bool)
        m[bounds[i]:bounds[i + 1]] = True
        role_mask[r["role"]] = m
    has_ligand = any(r["type"] == "ligand" for r in layout)
    conf_files = sorted(d.glob(f"confidence_{record_id}_model_*.json"), key=lambda p: int(re.search(r"_model_(\d+)\.json$", p.name).group(1)))
    for cf in conf_files:
        k = int(re.search(r"_model_(\d+)\.json$", cf.name).group(1))
        missing: list[str] = []
        conf = _read_confidence_json(cf)
        rec: dict[str, Any] = {"rank": k, "files": {"confidence_json": str(cf)}}
        for f in BOLTZ2_CONFIDENCE_FIELDS:
            v = conf.get(f)
            if v is None:
                missing.append(f)
            rec[f] = _none_if_nan(v) if v is not None else None
        if not has_ligand:
            rec["ligand_iptm"] = None                    # Boltz-2 writes 0.0 for 'no ligand'; that is not a measurement
        rec["chains_ptm"] = conf.get("chains_ptm")
        rec["pair_chains_iptm"] = conf.get("pair_chains_iptm")
        if rec["chains_ptm"] is None:
            missing.append("chains_ptm")
        if rec["pair_chains_iptm"] is None:
            missing.append("pair_chains_iptm")
        cif = d / f"{record_id}_model_{k}.cif"
        pdb = d / f"{record_id}_model_{k}.pdb"
        struct = cif if cif.exists() else (pdb if pdb.exists() else None)
        rec["files"]["structure"] = str(struct) if struct else None
        if struct is None:
            missing.append("structure")
        plddt = None
        pf = d / f"plddt_{record_id}_model_{k}.npz"
        if pf.exists():
            plddt = np.load(pf)["plddt"].astype(float).reshape(-1)
            rec["files"]["plddt_npz"] = str(pf)
        else:
            missing.append("plddt_npz")
        pae = None
        paf = d / f"pae_{record_id}_model_{k}.npz"
        if paf.exists():
            pae = np.load(paf)["pae"].astype(float)
            rec["files"]["pae_npz"] = str(paf)
        else:
            missing.append("pae_npz")
        pdef = d / f"pde_{record_id}_model_{k}.npz"
        rec["files"]["pde_npz"] = str(pdef) if pdef.exists() else None
        if not pdef.exists():
            missing.append("pde_npz")
        layout_ok = (plddt is None or plddt.shape[0] == total) and (pae is None or pae.shape == (total, total))
        rec["layout_ok"] = bool(layout_ok)
        per_chain: dict[str, float | None] = {r["chain_id"]: None for r in layout}
        if plddt is not None and layout_ok:
            for i, r in enumerate(layout):
                seg = plddt[bounds[i]:bounds[i + 1]]
                per_chain[r["chain_id"]] = float(seg.mean()) if seg.size else None
        rec["per_chain_plddt_mean"] = per_chain
        iface: dict[str, Any] = {k2: None for k2 in ("binder_to_receptor", "receptor_to_binder", "ipsae_binder_to_receptor", "ipsae_receptor_to_binder", "ipsae_min", "contact_pae")}
        if pae is not None and layout_ok and "receptor" in role_mask and "binder" in role_mask:
            R, B = role_mask["receptor"], role_mask["binder"]
            iface["binder_to_receptor"] = block_stats(pae, B, R)        # rows: aligned = binder tokens, cols: scored = receptor tokens
            iface["receptor_to_binder"] = block_stats(pae, R, B)
            a = ipsae_from_pae(pae, B, R, ipsae_cutoff)
            b = ipsae_from_pae(pae, R, B, ipsae_cutoff)
            iface["ipsae_binder_to_receptor"], iface["ipsae_receptor_to_binder"] = a, b
            iface["ipsae_min"] = None if (a is None or b is None) else min(a, b)
            if model_cif_contacts and struct is not None and struct.suffix == ".cif":
                try:
                    rep = _representative_xyz(struct, [r["chain_id"] for r in layout if r["type"] == "protein"], [r["n_tokens"] for r in layout if r["type"] == "protein"])
                    if rep is not None and rep.shape[0] <= total:
                        iface["contact_pae"] = contact_pae(pae[: rep.shape[0], : rep.shape[0]], rep, R[: rep.shape[0]], B[: rep.shape[0]], contact_cutoff)
                except Exception as e:  # noqa: BLE001 -- recorded as missing, never fabricated
                    iface["contact_pae_error"] = f"{type(e).__name__}: {e}"
        else:
            missing.append("interface_metrics")
        rec["interface"] = iface
        rec["missing"] = sorted(set(missing))
        models.append(rec)
    out = {
        "predictor": "boltz2",
        "record_id": record_id,
        "prediction_dir": str(d),
        "layout": [dict(r) for r in layout],
        "n_models": len(models),
        "models": models,
        "definitions": BOLTZ2_METRIC_DEFINITIONS,
        "ipsae_cutoff_A": ipsae_cutoff,
        "contact_cutoff_A": contact_cutoff,
        "status": "ok" if models else "no_models_found",
        "note": "computational prediction; not experimental evidence",
    }
    if not models:
        out["missing"] = [f"no confidence_{record_id}_model_*.json in {d}"]
    return out


def _representative_xyz(cif: Path, chain_ids: Sequence[str], n_tokens: Sequence[int]) -> np.ndarray | None:
    """CB (CA for Gly) coordinates of the protein chains, concatenated in layout order; None if the residue counts do not match."""
    import gemmi

    st = gemmi.read_structure(str(cif))
    model = st[0]
    out = []
    for cid, n in zip(chain_ids, n_tokens):
        ch = model.find_chain(cid)
        if ch is None:
            return None
        pts = []
        for r in ch:
            a = r.find_atom("CB", "*") or r.find_atom("CA", "*")
            if a is None:
                a = r[0]
            pts.append((a.pos.x, a.pos.y, a.pos.z))
        if len(pts) != n:
            return None
        out.extend(pts)
    return np.asarray(out, dtype=float)


def template_rmsd(pred_cif: str | os.PathLike, pred_chain: str, template: PolymerChain, *, label_offset: int = 0) -> dict:
    """CA RMSD (A) of the predicted receptor chain to the template chain after optimal superposition, over residues resolved in the template.

    Prediction residue i (1-based position in the Boltz-2 query sequence) corresponds to template label_seq_id = i + ``label_offset``
    (offset = START-1 when the query sequence was cut from the template SEQRES at label range START-END)."""
    import gemmi

    st = gemmi.read_structure(str(pred_cif))
    ch = st[0].find_chain(pred_chain)
    if ch is None:
        return {"rmsd_A": None, "n_residues": 0, "reason": f"chain {pred_chain} not in {pred_cif}"}
    P, Q = [], []
    for i, r in enumerate(ch, start=1):
        a = r.find_atom("CA", "*")
        t = i + label_offset
        if a is None or not (1 <= t <= len(template)) or not template.resolved[t - 1]:
            continue
        P.append((a.pos.x, a.pos.y, a.pos.z))
        Q.append(template.ca[t - 1])
    if len(P) < 3:
        return {"rmsd_A": None, "n_residues": len(P), "reason": "fewer than 3 matched residues"}
    rmsd, _, _ = kabsch_rmsd(np.asarray(P), np.asarray(Q))
    return {"rmsd_A": rmsd, "n_residues": len(P)}


# ------------------------------------------------------------------------------------------------------------- AF2 outputs
AF2_NPZ_REQUIRED = ("plddt", "pae", "ptm", "iptm", "chain_id", "resnum")


def parse_af2_raw(npz_path: str | os.PathLike, *, ipsae_cutoff: float = 15.0) -> dict:
    """Metrics record for one AF2-multimer prediction written by scripts/af2_predict.py (stage 'predict'); missing arrays -> None + listed.

    plddt is 0-1 per residue, pae is the DIRECTIONAL expected PAE (A) matrix, chain_id labels 'A' (receptor) / 'B' (binder)."""
    z = np.load(npz_path, allow_pickle=False)
    missing = [k for k in AF2_NPZ_REQUIRED if k not in z.files]
    rec: dict[str, Any] = {"predictor": "af2_multimer_v3", "npz": str(npz_path), "missing": missing}
    if missing:
        rec["status"] = "incomplete"
        return rec
    chain = np.asarray(z["chain_id"]).astype(str)
    plddt = np.asarray(z["plddt"], dtype=float)
    pae = np.asarray(z["pae"], dtype=float)
    R, B = chain == "A", chain == "B"
    rec.update({
        "ptm": float(z["ptm"]), "iptm": float(z["iptm"]),
        "plddt_mean_receptor": float(plddt[R].mean()) if R.any() else None,
        "plddt_mean_binder": float(plddt[B].mean()) if B.any() else None,
        "interface_pae_binder_to_receptor": block_stats(pae, B, R),
        "interface_pae_receptor_to_binder": block_stats(pae, R, B),
        "ipsae_binder_to_receptor": ipsae_from_pae(pae, B, R, ipsae_cutoff),
        "ipsae_receptor_to_binder": ipsae_from_pae(pae, R, B, ipsae_cutoff),
        "n_residues": int(len(chain)),
        "status": "ok",
    })
    a, b = rec["ipsae_binder_to_receptor"], rec["ipsae_receptor_to_binder"]
    rec["ipsae_min"] = None if (a is None or b is None) else min(a, b)
    for k in ("seconds", "seconds_steady", "peak_bytes_in_use", "bytes_limit", "recycles", "seed", "model", "template_mode", "binder_sequence", "binder_name", "dropout",
              "receptor_ca_rmsd_to_template", "padded_residues"):
        if k in z.files:
            v = z[k]
            v = v.item() if getattr(v, "shape", ()) == () else v.tolist()
            rec[k] = _none_if_nan(v)
    return rec
