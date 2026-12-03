"""Reproducible geometry / mechanism measurements of a designed chain against a prepared GLP1R receptor model.

Everything here is a *geometry measurement or screening convention*; nothing is experimental evidence and nothing is a single
"agonist score". Definitions, defaults and sensitivity grids live in `configs/geometry.yaml` and `reports/geometry_definitions.md`.

Frames and numbering
  * Receptor residues are identified by UniProt P43220-1 position only. A structure's own numbering is linked to UniProt through the
    reference model's `residue_map.tsv` or by sequence alignment, never by an assumed offset or chain letter; the numbering hypothesis
    that was used (and how well it matched) is returned with every result.
  * All region/depth/membrane measurements are made in the reference model's frame after a Kabsch superposition of the receptor TMD-core
    C-alpha atoms (`tmd_core_alignment_residues` of `regions.json`, matched by UniProt position, missing residues skipped).
    Contacts and clashes are computed between the designed chain and the *query's own* receptor atoms (alignment-invariant).
  * Atoms with zero occupancy, non-finite coordinates, hydrogens, and every non-backbone atom of an UNK residue are placeholders
    (`is_real_atom` False) and never contribute to contacts, clashes, regions or membrane classes.

Synthetic coordinates used in tests verify software only.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from . import membrane as M
from . import paths
from . import structures as S
from .common import json_hash, load_yaml, read_json
from .regions import _AROM, _NEG, _POS

CONFIG_PATH = paths.CONFIGS / "geometry.yaml"
STRUCT_ROOT = paths.PROCESSED / "structures"
STRATUM_KEYS = ("receptor_state", "receptor_construct", "terminal_scenario", "template_mode")
GROUPS = ("ecd", "tmd", "ecl")
SEGMENTS = ("tip", "linker", "anchor")
CONTACT_CLASSES = ("dual", "ecd_only", "tmd_only", "none", "ambiguous")
GLYCAN_RESNAMES = frozenset({"NAG", "NDG", "BMA", "MAN", "FUC", "GAL", "SIA", "BGC", "GLC", "A2G", "FUL", "XYP"})
_MISSING = object()


class GeometryError(ValueError):
    """A structure/spec cannot be measured (recorded as a failure, never as a zero)."""


class NumberingError(GeometryError):
    """No residue-numbering hypothesis maps the receptor chain to UniProt with sufficient sequence identity."""


class StratumMixError(ValueError):
    """Raised when replicate aggregation is asked to pool different receptor states/constructs/terminal scenarios/template modes."""


# ----------------------------------------------------------------------------------------------------------------- parameters


class Params:
    """Nested parameter dictionary (configs/geometry.yaml) with dotted access and non-mutating overrides."""

    def __init__(self, d: Mapping[str, Any]):
        self.d = dict(d)

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        cur: Any = self.d
        for k in dotted.split("."):
            if not isinstance(cur, Mapping) or k not in cur:
                if default is _MISSING:
                    raise KeyError(f"geometry parameter {dotted!r} not found")
                return default
            cur = cur[k]
        return cur

    __getitem__ = get

    def override(self, **kv: Any) -> "Params":
        """`p.override(**{"contacts.cutoff_A": 5.0})` returns a modified copy."""
        d = copy.deepcopy(self.d)
        for dotted, v in kv.items():
            cur = d
            parts = dotted.split(".")
            for k in parts[:-1]:
                cur = cur.setdefault(k, {})
            cur[parts[-1]] = v
        return Params(d)

    def to_dict(self) -> dict:
        return copy.deepcopy(self.d)

    def digest(self) -> str:
        return json_hash(self.d)[:16]


@functools.lru_cache(maxsize=4)
def _load_params_cached(path: str, mtime: float) -> dict:
    return load_yaml(path)


def load_params(path: str | Path | None = None, **overrides: Any) -> Params:
    p = Path(path or CONFIG_PATH)
    prm = Params(_load_params_cached(str(p), p.stat().st_mtime))
    return prm.override(**overrides) if overrides else prm


def _vdw_table(P: Params) -> dict[str, float]:
    return {str(k).upper(): float(v) for k, v in P["sterics.vdw_radii_A"].items()}


def vdw_radii(elements: np.ndarray, P: Params) -> np.ndarray:
    tab = _vdw_table(P)
    dflt = tab.get("DEFAULT", 1.8)
    if len(elements) == 0:
        return np.zeros(0)
    u, inv = np.unique(np.asarray(elements).astype(str), return_inverse=True)
    return np.array([tab.get(str(e).upper(), dflt) for e in u], dtype=float)[inv]


# ----------------------------------------------------------------------------------------------------------------- chain containers


@dataclass
class ChainData:
    """Heavy atoms of one polymer chain in file order, with per-atom `real` (is_real_atom) flags."""

    name: str
    xyz: np.ndarray                 # (N,3)
    element: np.ndarray             # (N,) upper-case element symbols
    atom_name: np.ndarray           # (N,)
    res_idx: np.ndarray             # (N,) 0-based residue index within the polymer chain
    resname_atom: np.ndarray        # (N,) 3-letter residue name of each atom
    occ: np.ndarray                 # (N,)
    real: np.ndarray                # (N,) bool: is_real_atom
    resnames: list[str]
    aa: str                         # one-letter sequence ('X' = no standard parent)
    auth_seq: np.ndarray            # (R,) int
    icode: list[str]
    label_seq: np.ndarray           # (R,) int, -1 = absent

    @property
    def n_res(self) -> int:
        return len(self.resnames)

    @property
    def n_atoms(self) -> int:
        return len(self.xyz)

    def transformed(self, R: np.ndarray, t: np.ndarray) -> "ChainData":
        return dataclasses.replace(self, xyz=self.xyz @ np.asarray(R).T + np.asarray(t))

    def subset_residues(self, keep: Sequence[int]) -> "ChainData":
        keep = np.asarray(sorted(set(int(k) for k in keep)), dtype=int)
        remap = {int(o): n for n, o in enumerate(keep)}
        m = np.isin(self.res_idx, keep)
        return ChainData(self.name, self.xyz[m], self.element[m], self.atom_name[m],
                         np.array([remap[int(i)] for i in self.res_idx[m]], dtype=int), self.resname_atom[m], self.occ[m], self.real[m],
                         [self.resnames[i] for i in keep], "".join(self.aa[i] for i in keep), self.auth_seq[keep],
                         [self.icode[i] for i in keep], self.label_seq[keep])

    def ca_xyz(self, require_real: bool = True) -> np.ndarray:
        """(R,3) C-alpha coordinates, NaN where the residue has no (real) C-alpha."""
        out = np.full((self.n_res, 3), np.nan)
        m = self.atom_name == "CA"
        if require_real:
            m &= self.real
        out[self.res_idx[m]] = self.xyz[m]
        return out


@dataclass
class Complex:
    """A receptor chain plus a designed chain (plus bookkeeping). Coordinates are in the file's own frame until aligned."""

    receptor: ChainData
    designed: ChainData
    receptor_uniprot: np.ndarray            # (R_rec,) UniProt position per receptor residue, -1 = not mapped
    numbering: dict                          # mode, identity, coverage, n_mismatch, n_unmapped, tried
    atom_mode: str                           # 'all_atom' | 'backbone_only'
    source: str = ""
    design_range: tuple[int, int] | None = None   # 0-based [start, end) residues of `designed` that are the designed sequence (rest = tag/extension)
    frame: str = "file"                      # 'file' | 'reference' (already superposed on the reference TMD core)

    def designed_used(self, P: Params) -> np.ndarray:
        """Per designed atom: real AND allowed by the atom mode (backbone_only keeps N, CA, C, O, OXT only)."""
        m = self.designed.real.copy()
        if self.atom_mode == "backbone_only":
            m &= np.isin(self.designed.atom_name, list(P["atoms.backbone_atoms"]))
        return m

    def transformed(self, R: np.ndarray, t: np.ndarray, frame: str = "reference") -> "Complex":
        return dataclasses.replace(self, receptor=self.receptor.transformed(R, t), designed=self.designed.transformed(R, t), frame=frame)

    def design_part(self) -> tuple[ChainData, ChainData | None]:
        """(designed-sequence chain, extension/tag chain or None) according to `design_range`."""
        if self.design_range is None or (self.design_range[0] == 0 and self.design_range[1] >= self.designed.n_res):
            return self.designed, None
        a, b = self.design_range
        inside = list(range(a, min(b, self.designed.n_res)))
        outside = [i for i in range(self.designed.n_res) if i < a or i >= b]
        return self.designed.subset_residues(inside), (self.designed.subset_residues(outside) if outside else None)


def _is_finite_row(x: np.ndarray) -> bool:
    return bool(np.isfinite(x).all())


def chain_arrays(chain: gemmi.Chain, P: Params) -> ChainData:
    """Flatten the polymer residues of a gemmi chain (hydrogens dropped). Placeholder atoms are kept but flagged not real."""
    unk = {str(x).upper() for x in P["atoms.unk_residue_names"]}
    bb = set(P["atoms.backbone_atoms"])
    xyz, el, nm, ri, rn, occ, real = [], [], [], [], [], [], []
    resnames, aa, auth, ic, lab = [], [], [], [], []
    poly = chain.get_polymer()
    for i, res in enumerate(poly):
        resnames.append(res.name)
        aa.append(S.one_letter(res.name))
        auth.append(int(res.seqid.num))
        ic.append(res.seqid.icode.strip())
        lab.append(int(res.label_seq) if res.label_seq is not None else -1)
        is_unk = res.name.upper() in unk
        for a in res:
            e = a.element.name.upper()
            if e in ("H", "D"):
                continue
            p = a.pos
            row = (p.x, p.y, p.z)
            ok = math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z) and a.occ > 0.0
            if is_unk and a.name not in bb:
                ok = False  # side-chain atoms of an unknown residue are placeholders by definition
            xyz.append(row)
            el.append(e)
            nm.append(a.name)
            ri.append(i)
            rn.append(res.name)
            occ.append(a.occ)
            real.append(ok)
    arr = np.array(xyz, dtype=float).reshape(-1, 3)
    return ChainData(chain.name, arr, np.array(el, dtype="U2"), np.array(nm, dtype="U4"), np.array(ri, dtype=int), np.array(rn, dtype="U3"),
                     np.array(occ, dtype=float), np.array(real, dtype=bool), resnames, "".join(aa), np.array(auth, dtype=int), ic,
                     np.array(lab, dtype=int))


def _detect_backbone_only(ch: ChainData, P: Params) -> bool:
    """auto rule: >=50% UNK residues, or fewer than `backbone_only_sidechain_fraction_min` of the side-chain-bearing residues
    (anything but GLY/ALA/UNK) have a real atom beyond N, CA, C, O, OXT, CB."""
    if ch.n_res == 0:
        return True
    unk = {str(x).upper() for x in P["atoms.unk_residue_names"]}
    n_unk = sum(1 for r in ch.resnames if r.upper() in unk)
    if n_unk / ch.n_res >= 0.5:
        return True
    beyond = ~np.isin(ch.atom_name, ["N", "CA", "C", "O", "OXT", "CB"]) & ch.real
    has = np.zeros(ch.n_res, bool)
    has[ch.res_idx[beyond]] = True
    bearing = np.array([r.upper() not in ({"GLY", "ALA"} | unk) for r in ch.resnames])
    if not bearing.any():
        return False
    return float(has[bearing].mean()) < float(P["atoms.backbone_only_sidechain_fraction_min"])


# ----------------------------------------------------------------------------------------------------------------- chain selection


@dataclass(frozen=True)
class ChainSpec:
    """How to pick a chain: by name (auth chain id, explicit), by sequence identity, as 'the only other polymer chain', or (receptor
    only) by best identity to the UniProt receptor sequence. Letters are never assumed."""

    name: str | None = None
    sequence: str | None = None
    min_identity: float = 0.9
    mode: str = "name"              # name | sequence | rest | uniprot

    @staticmethod
    def parse(x: Any) -> "ChainSpec":
        if isinstance(x, ChainSpec):
            return x
        if isinstance(x, Mapping):
            d = dict(x)
            if "mode" not in d:
                d["mode"] = "sequence" if d.get("sequence") else "name"
            return ChainSpec(**d)
        if x is None or x == "rest":
            return ChainSpec(mode="rest")
        if x == "auto":
            return ChainSpec(mode="uniprot")
        if isinstance(x, str) and x.startswith("seq:"):
            return ChainSpec(sequence=x[4:], mode="sequence")
        return ChainSpec(name=str(x), mode="name")


@functools.lru_cache(maxsize=1)
def uniprot_sequence() -> str:
    u = read_json(STRUCT_ROOT / "uniprot_P43220.json")
    return u["sequences"]["canonical_full_length"]["sequence"]


def _aligner(local: bool):
    from Bio import Align

    a = Align.PairwiseAligner()
    a.mode = "local" if local else "global"
    a.match_score, a.mismatch_score = 2.0, -1.0
    a.open_gap_score, a.extend_gap_score = -4.0, -0.5
    return a


def _n_matches(query: str, target: str) -> int:
    if len(query) == len(target):
        return sum(a == b for a, b in zip(query, target))
    aln = _aligner(local=True).align(query, target)[0]
    return sum(query[qs + k] == target[ts + k] for (qs, qe), (ts, te) in zip(*aln.aligned) for k in range(qe - qs))


def seq_identity(query: str, target: str, symmetric: bool = False) -> float:
    """Identical aligned residues / len(query) (or / max(len) when symmetric). Equal lengths: Hamming; otherwise a local alignment."""
    if not query or not target:
        return 0.0
    return _n_matches(query, target) / (max(len(query), len(target)) if symmetric else len(query))


def select_chains(st: gemmi.Structure, receptor: Any, designed: Any, P: Params) -> tuple[gemmi.Chain, gemmi.Chain]:
    model = st[0]
    chains = [c for c in model if len(c.get_polymer()) > 0]
    if len(chains) < 2:
        raise GeometryError(f"expected >= 2 polymer chains, found {len(chains)}: {[c.name for c in chains]}")
    seqs = {c.name: S.seq_from_names(r.name for r in c.get_polymer()) for c in chains}
    rs, ds = ChainSpec.parse(receptor), ChainSpec.parse(designed)

    def pick(spec: ChainSpec, pool: list[gemmi.Chain], role: str) -> gemmi.Chain:
        if spec.mode == "name":
            hit = [c for c in pool if c.name == spec.name]
            if len(hit) != 1:
                raise GeometryError(f"{role} chain {spec.name!r} not found among polymer chains {[c.name for c in pool]}")
            return hit[0]
        if spec.mode == "sequence":
            sc = [(seq_identity(spec.sequence, seqs[c.name], symmetric=True), c) for c in pool]
            sc.sort(key=lambda t: -t[0])
            if not sc or sc[0][0] < spec.min_identity:
                raise GeometryError(f"no chain matches the {role} sequence at identity >= {spec.min_identity}")
            if len(sc) > 1 and sc[1][0] >= sc[0][0] - 1e-9 and sc[1][0] >= spec.min_identity:
                raise GeometryError(f"ambiguous {role} sequence match: chains {sc[0][1].name} and {sc[1][1].name} are equally good")
            return sc[0][1]
        if spec.mode == "uniprot":
            up = uniprot_sequence()
            sc = sorted(((seq_identity(seqs[c.name], up) if len(seqs[c.name]) > 60 else 0.0, c) for c in pool), key=lambda t: -t[0])
            if sc[0][0] < spec.min_identity:
                raise GeometryError(f"no chain looks like GLP1R (best identity to UniProt {sc[0][0]:.2f})")
            return sc[0][1]
        if spec.mode == "rest":
            if len(pool) != 1:
                raise GeometryError(f"{role}: 'rest' needs exactly one remaining polymer chain, found {[c.name for c in pool]}")
            return pool[0]
        raise GeometryError(f"unknown chain spec mode {spec.mode!r}")

    if rs.mode == "rest" and ds.mode != "rest":
        d = pick(ds, chains, "designed")
        r = pick(rs, [c for c in chains if c.name != d.name], "receptor")
    else:
        r = pick(rs, chains, "receptor")
        d = pick(ds, [c for c in chains if c.name != r.name], "designed")
    if r.name == d.name:
        raise GeometryError("receptor and designed chain resolved to the same chain")
    return r, d


# ----------------------------------------------------------------------------------------------------------------- numbering


def _identity_of_mapping(aa: str, uni: np.ndarray, up_seq: str) -> tuple[float, float, int]:
    ok = uni > 0
    n_map = int(ok.sum())
    if n_map == 0:
        return 0.0, 0.0, 0
    match = sum(aa[i] == up_seq[uni[i] - 1] for i in np.flatnonzero(ok) if 0 < uni[i] <= len(up_seq))
    return match / n_map, n_map / max(1, len(aa)), n_map - match


def map_receptor_numbering(ch: ChainData, ref: "ReferenceModel | None", P: Params, mode: str = "auto") -> tuple[np.ndarray, dict]:
    """UniProt position per receptor residue (-1 = unmapped) via an explicit, sequence-verified hypothesis.

    Hypotheses (tried in this order for mode='auto'; the first with identity >= numbering_min_identity and coverage >=
    numbering_min_coverage wins; an explicit mode is verified the same way): reference_label, reference_auth, boltz2_index, uniprot, sequence."""
    up = uniprot_sequence()
    min_id, min_cov = float(P["alignment.numbering_min_identity"]), float(P["alignment.numbering_min_coverage"])
    n = ch.n_res

    def reference_map(kind: str) -> np.ndarray:
        if ref is None:
            raise GeometryError(f"numbering mode {kind!r} needs the reference model's residue map")
        out = np.full(n, -1, dtype=int)
        for i in range(n):
            if kind == "reference_label":
                row = ref.rmap.by_label(int(ch.label_seq[i])) if ch.label_seq[i] >= 0 else None
            elif kind == "reference_auth":
                row = ref.rmap.by_auth(ch.name, int(ch.auth_seq[i]), ch.icode[i])
            else:  # boltz2_index
                row = ref.rmap.by_boltz2(int(ch.auth_seq[i])) if not ch.icode[i] else None
            if row and row.get("uniprot_pos"):
                out[i] = int(row["uniprot_pos"])
        return out

    def hyp(kind: str) -> np.ndarray:
        if kind in ("reference_label", "reference_auth", "boltz2_index"):
            return reference_map(kind)
        if kind == "uniprot":
            out = np.array([int(a) if (not ic and 0 < int(a) <= len(up)) else -1 for a, ic in zip(ch.auth_seq, ch.icode)], dtype=int)
            return out
        if kind == "sequence":
            out = np.full(n, -1, dtype=int)
            aln = _aligner(local=True).align(ch.aa, up)[0]
            for (qs, qe), (ts, te) in zip(*aln.aligned):
                out[qs:qe] = np.arange(ts + 1, te + 1)
            return out
        raise GeometryError(f"unknown numbering mode {kind!r}")

    order = ["reference_label", "reference_auth", "boltz2_index", "uniprot", "sequence"] if mode == "auto" else [mode]
    tried = []
    for kind in order:
        if kind in ("reference_label", "reference_auth", "boltz2_index") and ref is None:
            tried.append({"mode": kind, "skipped": "no reference model supplied"})
            continue
        uni = hyp(kind)
        ident, cov, nmm = _identity_of_mapping(ch.aa, uni, up)
        tried.append({"mode": kind, "identity": round(ident, 4), "coverage": round(cov, 4)})
        if ident >= min_id and cov >= min_cov:
            info = {"mode": kind, "identity": round(ident, 4), "coverage": round(cov, 4), "n_mismatch": nmm,
                    "n_unmapped": int((uni < 0).sum()), "tried": tried}
            return uni, info
    raise NumberingError(f"no numbering hypothesis reaches identity >= {min_id} and coverage >= {min_cov}: {tried}")


def load_complex(path: str | Path | gemmi.Structure, receptor_chain_spec: Any = "auto", designed_chain_spec: Any = "rest", *,
                 reference: "ReferenceModel | str | None" = None, receptor_numbering: str = "auto", backbone_only: bool | str | None = None,
                 params: Params | None = None, design_first_residue: int | None = None, design_last_residue: int | None = None) -> Complex:
    """Read a predicted/designed complex and identify its chains by explicit spec (never by assumed letters).

    receptor_chain_spec / designed_chain_spec: chain name, {'sequence': ..., 'min_identity': ...}, 'seq:<SEQ>', 'auto' (receptor: best match to
    UniProt), 'rest' (the single remaining polymer chain). backbone_only: None/'auto' = detect, True/False = force. design_first/last_residue:
    1-based inclusive range of the designed chain that is the designed sequence (residues outside = tags/extensions, measured separately)."""
    P = params or load_params()
    ref = get_reference(reference) if isinstance(reference, str) else reference
    if isinstance(path, gemmi.Structure):
        st, src = path, "<gemmi.Structure>"
    else:
        src = str(path)
        try:
            st = gemmi.read_structure(src, merge_chain_parts=True)
        except (RuntimeError, ValueError, OSError) as e:
            raise GeometryError(f"cannot read structure {src}: {type(e).__name__}: {str(e)[:200]}") from e
    st.setup_entities()
    st.remove_alternative_conformations()
    if len(st) == 0:
        raise GeometryError(f"{src}: no models")
    rch, dch = select_chains(st, receptor_chain_spec, designed_chain_spec, P)
    rec, des = chain_arrays(rch, P), chain_arrays(dch, P)
    if rec.n_res == 0 or des.n_res == 0:
        raise GeometryError(f"{src}: empty receptor or designed chain")
    uni, info = map_receptor_numbering(rec, ref, P, receptor_numbering)
    if backbone_only in (None, "auto"):
        bb = _detect_backbone_only(des, P) if str(P["atoms.backbone_only"]).lower() == "auto" else bool(P["atoms.backbone_only"])
    else:
        bb = bool(backbone_only)
    a = (design_first_residue - 1) if design_first_residue else 0
    b = design_last_residue if design_last_residue else des.n_res
    if not (0 <= a < b <= des.n_res):
        raise GeometryError(f"bad design residue range {design_first_residue}-{design_last_residue} for a chain of {des.n_res}")
    return Complex(rec, des, uni, info, "backbone_only" if bb else "all_atom", src, (a, b) if (a, b) != (0, des.n_res) else None)


# ----------------------------------------------------------------------------------------------------------------- reference model


def domain_group(domain: str | None) -> str:
    """ECD -> 'ecd'; TM1-7 -> 'tmd'; ECL1-3 -> 'ecl'; everything else (ICL, H8, C-tail, signal, unknown) -> 'other'."""
    if not domain:
        return "other"
    if domain in ("ECD", "signal_peptide"):
        return "ecd"
    if domain.startswith("TM"):
        return "tmd"
    if domain.startswith("ECL"):
        return "ecl"
    return "other"


class ReferenceModel:
    """A prepared receptor model (data/processed/structures/<model_id>) with everything the measurements need, in the model's own frame:
    receptor atoms mapped to UniProt positions, the reference ligand (when the model has one), region/contact sets with evidence tags,
    TMD-core alignment positions, domains, membrane frames, glycan context. Built once per process (see `get_reference`)."""

    def __init__(self, model_id: str, root: Path | None = None, params: Params | None = None):
        P = params or load_params()
        self.model_id = model_id
        self.root = Path(root or STRUCT_ROOT)
        self.dir = self.root / model_id
        need = ["receptor_only.cif", "residue_map.tsv", "regions.json", "membrane.json"]
        missing = [f for f in need if not (self.dir / f).exists()]
        if missing:
            raise GeometryError(f"prepared model {model_id} is incomplete (missing {missing}); run `glp1r prepare`")
        self.regions = read_json(self.dir / "regions.json")
        self.membrane_json = read_json(self.dir / "membrane.json")
        self.state = self.regions.get("state")
        self.rmap = S.ResidueMap.from_file(self.dir / "residue_map.tsv")
        reg_path = self.root / "registry.json"
        self.registry_entry = (read_json(reg_path).get("models", {}).get(model_id) if reg_path.exists() else None) or {}
        # receptor
        st = S.load_structure(self.dir / "receptor_only.cif")
        st.setup_entities()
        chains = [c for c in st[0] if len(c.get_polymer()) > 0]
        if len(chains) != 1:
            raise GeometryError(f"{model_id}: receptor_only.cif must hold exactly one polymer chain, found {[c.name for c in chains]}")
        self.receptor = chain_arrays(chains[0], P)
        self.receptor_chain_name = chains[0].name
        uni = np.full(self.receptor.n_res, -1, dtype=int)
        for i in range(self.receptor.n_res):
            row = self.rmap.by_label(int(self.receptor.label_seq[i])) if self.receptor.label_seq[i] >= 0 else None
            if row is None:
                row = self.rmap.by_auth(self.receptor_chain_name, int(self.receptor.auth_seq[i]), self.receptor.icode[i])
            if row and row.get("uniprot_pos"):
                uni[i] = int(row["uniprot_pos"])
        self.receptor_uniprot = uni
        self.atom_uniprot = np.where(self.receptor.res_idx >= 0, uni[self.receptor.res_idx], -1)
        self._ca = self.receptor.ca_xyz()
        self.ca_by_pos = {int(uni[i]): self._ca[i] for i in range(self.receptor.n_res) if uni[i] > 0 and np.isfinite(self._ca[i]).all()}
        # domains
        self.domain_ranges = {k: [tuple(r) for r in v.get("uniprot_ranges", [])] for k, v in self.regions.get("domains", {}).items()}
        self._domain_of: dict[int, str] = {}
        for d, rngs in self.domain_ranges.items():
            for a, b in rngs:
                for p in range(int(a), int(b) + 1):
                    self._domain_of.setdefault(p, d)
        # region / contact sets
        self.tmd_core_positions = [int(x) for x in self.regions.get("tmd_core_alignment_residues", {}).get("uniprot_positions", [])]
        self.contact_sets = self.regions.get("contact_sets", {}) or {}
        self.pocket = {int(r["uniprot_pos"]): r for r in (self.regions.get("pocket_residues", {}) or {}).get("residues", [])}
        self.forbidden = self.regions.get("forbidden_surfaces", {}) or {}
        # reference ligand (None for models without a peptide ligand)
        self.ligand: ChainData | None = None
        self.segmentation: dict | None = None
        rl = self.regions.get("reference_ligand")
        ref_complex = self.dir / "reference_only" / "reference_complex.cif"
        if rl and ref_complex.exists():
            st2 = S.load_structure(ref_complex)
            st2.setup_entities()
            ch = [c for c in st2[0] if c.name == rl["auth_asym_id"] and len(c.get_polymer()) > 0]
            if len(ch) == 1:
                self.ligand = chain_arrays(ch[0], P)
                self.segmentation = rl.get("segmentation")
        # frames
        self.frames: dict[str, M.MembraneFrame] = {self.membrane_json["primary_source"]: M.MembraneFrame.from_json(self.membrane_json["primary"])}
        for k, v in (self.membrane_json.get("alternatives") or {}).items():
            self.frames[k] = M.MembraneFrame.from_json(v)
        self.primary_frame_name = self.membrane_json["primary_source"]
        # glycans resolved in full_context.cif (everything that is not the receptor polymer)
        self.glycan_xyz, self.glycan_element, self.glycan_label = self._load_glycans()
        self._trees: dict[str, Any] = {}
        self._clf: dict[str | None, M.MembraneClassifier] = {}
        self._region_cache: dict[tuple, np.ndarray] = {}
        self._depth_origin: dict[tuple, float] = {}

    # ------------------------------------------------------------------ small helpers
    def _load_glycans(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        f = self.dir / "full_context.cif"
        if not f.exists():
            return np.zeros((0, 3)), np.zeros(0, dtype="U2"), []
        st = S.load_structure(f)
        st.setup_entities()
        xyz, el, lab = [], [], []
        for ch in st[0]:
            for res in ch:
                branched = res.entity_type == gemmi.EntityType.Branched
                if not (branched or res.name.upper() in GLYCAN_RESNAMES):
                    continue
                for a in res:
                    if a.element.name.upper() in ("H", "D") or a.occ <= 0 or not math.isfinite(a.pos.x):
                        continue
                    xyz.append((a.pos.x, a.pos.y, a.pos.z))
                    el.append(a.element.name.upper())
                    lab.append(f"{ch.name}:{res.name}{res.seqid.num}")
        return np.array(xyz, float).reshape(-1, 3), np.array(el, dtype="U2"), lab

    def domain_of(self, pos: int) -> str | None:
        return self._domain_of.get(int(pos))

    def group_of(self, pos: int) -> str:
        return domain_group(self.domain_of(pos))

    def groups_of(self, positions: np.ndarray) -> np.ndarray:
        return np.array([self.group_of(int(p)) if p > 0 else "other" for p in positions], dtype="U5")

    def contact_set(self, name: str) -> list[dict]:
        """Receptor residues of a regions.json contact set: [{pos, aa, domain, evidence, evidence_all}] ([] when the model has none)."""
        cs = self.contact_sets.get(name)
        if not isinstance(cs, Mapping):
            return []
        return [{"pos": int(r["uniprot_pos"]), "aa": r.get("aa"), "domain": r.get("domain"), "evidence": r.get("evidence"),
                 "evidence_all": r.get("evidence_all", []), "min_dist_A": r.get("min_dist_A")} for r in cs.get("receptor_residues", [])]

    def transferred_from(self, name: str) -> str | None:
        """Source model id when this model's contact set `name` was transferred by UniProt position (no native peptide here), else None."""
        cs = self.contact_sets.get(name)
        return cs.get("transferred_from") if isinstance(cs, Mapping) else None

    def literature_only_positions(self, set_name: str = "activation_core") -> list[int]:
        """Pocket residues carrying a literature contact statement (e.g. E364: Deganutti 2022 text) that are NOT structural contacts of
        any native-ligand contact set in this model. They are tracked separately and never counted in structural contact fractions."""
        in_sets = {r["pos"] for n in ("activation_core", "activation_extended", "anchor_core", "linker") for r in self.contact_set(n)}
        return sorted(p for p, r in self.pocket.items() if r.get("literature_statements") and p not in in_sets)

    def engineered_positions(self) -> list[int]:
        subs = (self.registry_entry.get("receptor") or {}).get("substitutions_vs_canonical") or []
        return sorted(int(s["uniprot_pos"]) for s in subs if str(s.get("class", "")).startswith("documented_engineered"))

    def glycosylation_positions(self) -> list[int]:
        return sorted(int(g["uniprot_pos"]) for g in self.regions.get("glycosylation", []) or [])

    def hypothetical_glycan_envelopes(self) -> list[dict]:
        out = []
        for g in self.regions.get("glycosylation", []) or []:
            env = g.get("hypothetical_envelope")
            if env and not g.get("glycan_resolved") and env.get("centre") is not None:
                out.append({"site": int(g["uniprot_pos"]), "centre": np.array(env["centre"], float), "radius_A": float(env["radius_A"])})
        return out

    # ------------------------------------------------------------------ trees and classifier
    def receptor_tree(self) -> cKDTree:
        if "all" not in self._trees:
            self._trees["all"] = cKDTree(self.receptor.xyz[self.receptor.real])
        return self._trees["all"]

    def element_trees(self) -> dict[str, cKDTree]:
        if "elem" not in self._trees:
            out = {}
            xyz, el, real = self.receptor.xyz, self.receptor.element, self.receptor.real
            for e in np.unique(el[real]):
                out[str(e)] = cKDTree(xyz[real & (el == e)])
            self._trees["elem"] = out
        return self._trees["elem"]

    def classifier(self, frame_source: str | None = None) -> M.MembraneClassifier:
        key = None if frame_source in (None, self.primary_frame_name) else frame_source
        if key not in self._clf:
            from . import prepare as PR  # lazy: heavy import, only needed for the membrane classifier

            self._clf[key] = PR.load_model_classifier(self.model_id, out_root=self.root, frame_source=key)
        return self._clf[key]

    def frame(self, frame_source: str | None = None) -> M.MembraneFrame:
        return self.frames[frame_source or self.primary_frame_name]

    # ------------------------------------------------------------------ reference ligand pieces
    def ligand_segment_label_ids(self, which: str = "activation_core") -> list[int]:
        if self.segmentation is None:
            return []
        return [int(x) for x in self.segmentation.get(which, [])]

    def ligand_atoms(self, label_ids: Sequence[int] | None = None) -> np.ndarray:
        """Real heavy atoms (xyz) of the reference ligand residues with these label_seq_ids (None = all)."""
        if self.ligand is None:
            return np.zeros((0, 3))
        m = self.ligand.real.copy()
        if label_ids is not None:
            keep = [i for i in range(self.ligand.n_res) if int(self.ligand.label_seq[i]) in set(int(x) for x in label_ids)]
            m &= np.isin(self.ligand.res_idx, keep)
        return self.ligand.xyz[m]

    def native_complex(self) -> Complex:
        """The experimental complex as a Complex in the reference frame (receptor + native ligand): the native-pose reference/fixture source."""
        if self.ligand is None:
            raise GeometryError(f"{self.model_id} has no reference peptide ligand")
        info = {"mode": "reference_label", "identity": 1.0, "coverage": 1.0, "n_mismatch": 0, "n_unmapped": int((self.receptor_uniprot < 0).sum()),
                "tried": []}
        return Complex(self.receptor, self.ligand, self.receptor_uniprot, info, "all_atom", f"native:{self.model_id}", None, "reference")

    # ------------------------------------------------------------------ cavity region
    def receptor_margin(self, pts: np.ndarray, P: Params) -> np.ndarray:
        """min over receptor heavy atoms of (distance - vdW radius - receptor_probe_A): >= 0 means outside the receptor vdW exclusion."""
        pts = np.atleast_2d(pts)
        tab = _vdw_table(P)
        probe = float(P["region.receptor_probe_A"])
        best = np.full(len(pts), np.inf)
        for e, tree in self.element_trees().items():
            d, _ = tree.query(pts, k=1)
            best = np.minimum(best, d - tab.get(e.upper(), tab.get("DEFAULT", 1.8)) - probe)
        return best

    def region_ligand_atoms(self, k: int | None, P: Params) -> np.ndarray:
        """Reference-ligand heavy atoms that define the region: the activation segment (all of it, or its first k residues)."""
        ids = self.ligand_segment_label_ids(P["region.activation_set"])
        if not ids:
            return np.zeros((0, 3))
        if k is not None:
            ids = sorted(ids)[:k]
        return self.ligand_atoms(ids)

    def in_region(self, pts: np.ndarray, P: Params, *, k: int | None = None, radius: float | None = None, dilation: float = 0.0) -> np.ndarray:
        """Membership of points in the activation CAVITY region: within `region_radius_A` (+dilation) of a reference activation-segment heavy
        atom AND outside the receptor vdW exclusion (margin >= -dilation). The region is a cavity definition, not a pose to copy."""
        lig = self.region_ligand_atoms(k, P)
        if len(lig) == 0:
            raise GeometryError(f"{self.model_id}: no reference activation-segment atoms (model has no peptide ligand / segmentation)")
        pts = np.atleast_2d(pts)
        R = float(radius if radius is not None else P["region.region_radius_A"])
        d, _ = cKDTree(lig).query(pts, k=1)
        return (d <= R + dilation) & (self.receptor_margin(pts, P) >= -dilation)

    def region_lattice(self, P: Params, *, k: int | None = None, radius: float | None = None) -> np.ndarray:
        """Lattice points (spacing region.grid_spacing_A) of the cavity region."""
        R = float(radius if radius is not None else P["region.region_radius_A"])
        sp = float(P["region.grid_spacing_A"])
        key = (self.model_id, k, R, sp, float(P["region.receptor_probe_A"]), P["region.activation_set"])
        if key not in self._region_cache:
            lig = self.region_ligand_atoms(k, P)
            if len(lig) == 0:
                raise GeometryError(f"{self.model_id}: no reference activation-segment atoms")
            lo, hi = lig.min(0) - R, lig.max(0) + R
            ax = [np.arange(lo[i], hi[i] + sp, sp) for i in range(3)]
            g = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
            self._region_cache[key] = g[self.in_region(g, P, k=k, radius=R)]
        return self._region_cache[key]

    # ------------------------------------------------------------------ depth
    def depth_origin_w(self, P: Params, frame_source: str | None = None) -> float:
        kind = P["depth.reference"]
        fr = self.frame(frame_source)
        key = (kind, frame_source, float(P["depth.tm_ca_top_percentile"]))
        if key not in self._depth_origin:
            if kind == "slab_top":
                if fr.half_thickness is None:
                    raise GeometryError("membrane frame has no half-thickness")
                self._depth_origin[key] = float(fr.half_thickness)
            elif kind == "tm_ca_top":
                tm = [p for p in self.ca_by_pos if self.group_of(p) == "tmd"]
                w = fr.w(np.array([self.ca_by_pos[p] for p in tm]))
                self._depth_origin[key] = float(np.percentile(w, float(P["depth.tm_ca_top_percentile"])))
            else:
                raise GeometryError(f"unknown depth.reference {kind!r}")
        return self._depth_origin[key]

    def depth(self, pts: np.ndarray, P: Params, frame_source: str | None = None) -> np.ndarray:
        """Depth (A) along the membrane normal below the extracellular reference plane: positive = deeper (into the bundle), negative = above."""
        return self.depth_origin_w(P, frame_source) - self.frame(frame_source).w(np.atleast_2d(pts))


@functools.lru_cache(maxsize=8)
def _get_reference_cached(model_id: str, root: str) -> ReferenceModel:
    return ReferenceModel(model_id, Path(root))


def get_reference(model: "str | ReferenceModel", root: str | Path | None = None) -> ReferenceModel:
    """Cached reference model by id (or pass an already built ReferenceModel through)."""
    if isinstance(model, ReferenceModel):
        return model
    return _get_reference_cached(str(model), str(root or STRUCT_ROOT))


# ----------------------------------------------------------------------------------------------------------------- alignment


@dataclass
class Alignment:
    """Rigid superposition of the query receptor TMD core onto the reference model: reference_xyz ~= xyz @ R.T + t."""

    R: np.ndarray
    t: np.ndarray
    rmsd_A: float | None
    n_aligned: int
    n_core_expected: int
    ok: bool
    reason: str | None = None
    missing_positions: list[int] = field(default_factory=list)
    reference_model_id: str | None = None

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(xyz, float) @ self.R.T + self.t

    @staticmethod
    def identity(reference_model_id: str | None = None) -> "Alignment":
        return Alignment(np.eye(3), np.zeros(3), None, 0, 0, True, "identity (structure already in the reference frame)", [], reference_model_id)


def align_to_reference(cx: Complex, reference: "str | ReferenceModel", params: Params | None = None) -> Alignment:
    """Kabsch superposition of the receptor TMD-core C-alpha atoms (regions.json `tmd_core_alignment_residues`, matched by UniProt position;
    positions missing in the query are skipped and listed). `ok` is False when fewer than `alignment.min_core_residues` positions are shared."""
    P = params or load_params()
    ref = get_reference(reference)
    ca = cx.receptor.ca_xyz()
    qpos = {int(cx.receptor_uniprot[i]): ca[i] for i in range(cx.receptor.n_res) if cx.receptor_uniprot[i] > 0 and np.isfinite(ca[i]).all()}
    core = ref.tmd_core_positions
    shared = [p for p in core if p in qpos and p in ref.ca_by_pos]
    missing = [p for p in core if p not in qpos or p not in ref.ca_by_pos]
    if len(shared) < max(3, int(P["alignment.min_core_residues"])):
        return Alignment(np.eye(3), np.zeros(3), None, len(shared), len(core), False,
                         f"only {len(shared)} TMD-core C-alpha positions shared (< {P['alignment.min_core_residues']})", missing, ref.model_id)
    Pq = np.array([qpos[p] for p in shared])
    Qr = np.array([ref.ca_by_pos[p] for p in shared])
    R, t, rmsd = S.kabsch(Pq, Qr)
    return Alignment(R, t, float(rmsd), len(shared), len(core), True, None, missing, ref.model_id)


# ----------------------------------------------------------------------------------------------------------------- column registry
# Every flat record key is declared here (name, dtype, unit, definition) so the TSV columns, geometry_columns.json and the report agree.
# Missing / not computable = None (empty in TSV): never 0.

_COLS: list[tuple[str, str, str, str]] = []


def _col(name: str, dtype: str, unit: str, text: str) -> None:
    _COLS.append((name, dtype, unit, text))


_col("geom_reference_model_id", "str", "", "prepared receptor model whose frame, regions and membrane frame were used")
_col("geom_receptor_state", "str", "", "state label (active/inactive/unknown) of the reference model; never pooled across states")
_col("geom_atom_mode", "str", "", "'all_atom' or 'backbone_only' (N, CA, C, O, OXT of the designed chain only); explicit in every record")
_col("geom_n_design_residues", "int", "", "residues of the designed sequence that were measured (design range)")
_col("geom_n_tag_residues", "int", "", "residues of the modelled chain outside the design range (tags/extensions), measured separately")
_col("geom_n_designed_atoms_used", "int", "", "designed real heavy atoms that entered contacts/sterics/membrane (placeholders excluded)")
_col("geom_n_designed_placeholder_atoms", "int", "", "designed heavy atoms flagged not real (occupancy 0, non-finite, UNK side chain)")
_col("geom_numbering_mode", "str", "", "residue-numbering hypothesis used to map receptor residues to UniProt positions")
_col("geom_numbering_identity", "float", "", "identity of mapped receptor residues to UniProt (verification of the numbering hypothesis)")
_col("geom_n_receptor_unmapped", "int", "", "receptor residues without a UniProt position (tags/fusions); excluded from position-based measures")
_col("geom_align_ok", "bool", "", "TMD-core superposition onto the reference frame succeeded (>= alignment.min_core_residues shared C-alpha)")
_col("geom_align_rmsd_A", "float", "A", "C-alpha RMSD of the TMD-core superposition")
_col("geom_align_n_core", "int", "", "number of TMD-core C-alpha positions used")
_col("geom_align_rmsd_ok", "bool", "", "alignment RMSD <= alignment.max_core_rmsd_A (flag only)")
_col("geom_cutoff_A", "float", "A", "heavy-atom contact cutoff used (screening convention)")
_col("geom_tip_length", "int", "", "residues in the activation tip (first k residues of the measured chain)")
# occupancy of the activation region
_col("geom_tip_contact_n", "int", "", "activation-set receptor residues contacted by tip heavy atoms at the cutoff")
_col("geom_tip_contact_denominator", "int", "", "activation-set receptor residues present (resolved + mapped) in the query structure")
_col("geom_tip_contact_fraction", "float", "", "tip_contact_n / denominator (structural contacts of the native activation set; literature-only residues excluded)")
_col("geom_tip_contact_fraction_measured_function", "float", "", "same, restricted to residues tagged evidence=measured_function")
_col("geom_tip_contact_fraction_observed_contact", "float", "", "same, restricted to residues tagged evidence=observed_contact")
_col("geom_tip_literature_only_contacted_n", "int", "", "literature-text contact residues that are not structural contacts of the native ligand (e.g. E364), contacted by the tip")
_col("geom_tip_literature_only_denominator", "int", "", "literature-only residues present in the query structure")
_col("geom_tip_mindist_median_A", "float", "A", "median over present activation-set residues of the minimal tip-heavy-atom distance")
_col("geom_tip_mindist_p90_A", "float", "A", "90th percentile of the same distribution")
_col("geom_tip_mindist_min_A", "float", "A", "minimum of the same distribution")
_col("geom_tip_containment", "float", "", "fraction of tip real heavy atoms inside the activation cavity region dilated by delta (reference frame)")
_col("geom_tip_containment_kmatched", "float", "", "same, against the region built from the first k reference-ligand residues only")
_col("geom_region_fill", "float", "", "fraction of activation-region lattice points within fill_radius of a tip heavy atom (reference frame)")
_col("geom_region_fill_kmatched", "float", "", "same, against the lattice of the first k reference-ligand residues only")
_col("geom_tip_depth_res1_A", "float", "A", "depth of the C-alpha of residue 1 below the extracellular reference plane (positive = into the bundle)")
_col("geom_tip_depth_res1to3_A", "float", "A", "mean C-alpha depth of residues 1-3")
_col("geom_tip_depth_centroid_A", "float", "A", "depth of the centroid of the tip C-alpha atoms")
# topology / orientation
_col("geom_contact_class", "str", "", "dual | ecd_only | tmd_only | none | ambiguous (definition in configs/geometry.yaml topology.*)")
_col("geom_n_ecd_residues_contacted", "int", "", "receptor ECD residues contacted by the whole measured chain at the cutoff")
_col("geom_n_tmd_residues_contacted", "int", "", "receptor TM1-TM7 residues contacted")
_col("geom_n_ecl_residues_contacted", "int", "", "receptor ECL1-3 residues contacted")
_col("geom_n_other_residues_contacted", "int", "", "receptor ICL/H8/C-tail/unclassified residues contacted")
_col("geom_ecd_mean_design_index", "float", "", "mean 1-based index of designed residues that contact the ECD")
_col("geom_tmd_mean_design_index", "float", "", "mean 1-based index of designed residues that contact TM1-TM7")
_col("geom_order_consistent", "bool", "", "mean design index of TMD contacts < that of ECD contacts (N-terminal part in the TMD, C-terminal part at the ECD)")
_col("geom_orientation_angle_deg", "float", "deg", "angle between the designed tip->anchor C-alpha-centroid vector and the native ligand's, reference frame")
_col("geom_reverse_by_vector", "bool", "", "orientation angle > topology.reverse_angle_deg")
_col("geom_reverse_by_order", "bool", "", "contact order reversed (mean TMD-contact index > mean ECD-contact index)")
_col("geom_reverse_orientation", "bool", "", "reverse_by_vector OR reverse_by_order (both reported separately; never silently dropped)")
_col("geom_n_forbidden_exterior_residue_contacts", "int", "", "contacts with receptor residues lining membrane-facing exterior points (regions.json forbidden_surfaces)")
_col("geom_n_forbidden_cytoplasmic_residue_contacts", "int", "", "contacts with receptor residues lining cytoplasmic-side points")
# sterics
_col("geom_overlap_max_A", "float", "A", "largest designed-receptor heavy-atom vdW overlap (r_a + r_b - d) in the query structure")
_col("geom_n_severe_overlaps", "int", "", "designed-receptor heavy-atom pairs with overlap > severe_overlap_A")
_col("geom_n_moderate_overlaps", "int", "", "pairs with overlap > moderate_overlap_A (includes the severe ones)")
_col("geom_n_severe_overlap_residue_pairs", "int", "", "distinct (designed residue, receptor residue) pairs with a severe overlap")
_col("geom_n_severe_overlaps_ecd", "int", "", "severe overlaps with ECD residues")
_col("geom_n_severe_overlaps_tmd", "int", "", "severe overlaps with TM1-TM7 residues")
_col("geom_n_severe_overlaps_ecl", "int", "", "severe overlaps with extracellular-loop residues (ECL conflicts)")
for _t in ("0p8", "1p0", "1p2"):
    _col(f"geom_n_severe_overlaps_at_{_t}", "int", "", f"severe overlap count at overlap threshold {_t.replace('p', '.')} A (sensitivity grid)")
_col("geom_glycan_n_severe_overlaps", "int", "", "severe overlaps with RESOLVED glycans of the reference model (null if the model has none)")
_col("geom_glycan_envelope_conflict_sites_n", "int", "", "hypothetical (unmodelled) N-glycan steric envelopes containing a designed atom (hypothesis, not observation)")
_col("geom_intra_n_severe", "int", "", "intra-chain heavy-atom pairs (|i-j| >= separation) with overlap > severe_overlap_A")
_col("geom_intra_n_moderate", "int", "", "intra-chain pairs with overlap > moderate_overlap_A")
_col("geom_n_ca_outliers", "int", "", "consecutive C-alpha distances outside trans/cis tolerance (excluding breaks)")
_col("geom_n_chain_breaks", "int", "", "consecutive C-alpha distances > chain_break_A (chain discontinuities)")
_col("geom_n_cis_peptides", "int", "", "peptide bonds with |omega| < cis_omega_deg")
_col("geom_n_cis_nonpro", "int", "", "cis peptide bonds not preceding a proline")
_col("geom_n_rama_outliers", "int", "", "residues failing the LOOSE phi/psi test (documented in reports/geometry_definitions.md)")
_col("geom_rama_outlier_fraction", "float", "", "rama outliers / residues with defined phi,psi")
_col("geom_strain_proxy_rmsz", "float", "", "RMS z-score of backbone bond lengths/angles vs Engh & Huber ideal values (a proxy, not an energy)")
# membrane
_col("geom_mem_n_atoms", "int", "", "designed real heavy atoms classified (reference frame)")
_col("geom_mem_atoms_cavity_n", "int", "", "atoms in the aqueous orthosteric cavity (allowed)")
_col("geom_mem_atoms_extracellular_n", "int", "", "atoms in the extracellular space (allowed)")
_col("geom_mem_atoms_exterior_n", "int", "", "atoms classified membrane_facing_exterior (flag)")
_col("geom_mem_atoms_exterior_fraction", "float", "", "exterior atoms / classified atoms")
_col("geom_mem_atoms_cytoplasmic_n", "int", "", "atoms classified cytoplasmic (flag)")
_col("geom_mem_atoms_inside_reference_receptor_n", "int", "", "atoms within inside_receptor_dist of the REFERENCE receptor (informational; the query's own receptor is used for clashes)")
_col("geom_mem_residues_exterior_n", "int", "", "designed residues with >= 1 atom in membrane_facing_exterior")
_col("geom_mem_residues_cytoplasmic_n", "int", "", "designed residues with >= 1 atom classified cytoplasmic")
_col("geom_mem_frame_source", "str", "", "membrane frame used by the classifier (OPM / PDBTM / ESTIMATE_TM_helices)")
# assay construct
_col("geom_assay_construct_end_contacts_n", "int", "", "contacted receptor residues within terminus_window_residues of the construct ends (UniProt 24 / 432)")
_col("geom_assay_engineered_position_contacts_n", "int", "", "contacted receptor residues that carry an engineered substitution in the reference structure")
_col("geom_assay_glycosite_contacts_n", "int", "", "contacted receptor residues within an N-glycosylation sequon (site..site+2)")
_col("geom_tag_receptor_contacts_n", "int", "", "residue pairs between tag/extension residues (outside the design range) and the receptor at the cutoff")
# chemistry (per segment)
for _s in SEGMENTS:
    for _g in GROUPS:
        _col(f"geom_fp_{_s}_{_g}_n", "int", "", f"receptor {_g.upper()} residues contacted by the {_s} segment at the cutoff")
    for _k in ("salt_bridge", "hbond_capable", "hydrophobic_cc", "aromatic"):
        _col(f"geom_chem_{_s}_{_k}_n", "int", "", f"(designed residue, receptor residue) pairs of the {_s} segment with a {_k} atom pair (null in backbone_only mode)")
for _g in GROUPS:
    _col(f"geom_tanimoto_native_{_g}", "float", "", f"Tanimoto similarity of the {_g.upper()} contact set (whole chain) to the native ligand's (descriptive only, not an objective)")
_col("geom_tanimoto_native_tip", "float", "", "Tanimoto of the tip's receptor contact set to the first-k native residues' contact set (descriptive only)")
# descriptive criteria
_col("geom_crit_dual", "bool", "", "contact_class == dual")
_col("geom_crit_forward", "bool", "", "not reverse_orientation")
_col("geom_crit_no_exterior", "bool", "", "exterior atoms <= criteria.max_exterior_atoms")
_col("geom_crit_no_severe_overlap", "bool", "", "severe overlaps <= criteria.max_severe_overlaps")
_col("geom_crit_tip_occupancy", "bool", "", "tip contact fraction/containment above the pre-registered thresholds (null until thresholds are fixed by the control benchmark)")
_col("geom_failures", "str", "", "';'-joined reasons why some measurements are null (empty = none)")

COLUMN_DEFS = {n: {"dtype": d, "unit": u, "definition": t} for n, d, u, t in _COLS}
COLUMN_ORDER = [n for n, *_ in _COLS]


def empty_record() -> dict:
    return {k: None for k in COLUMN_ORDER}


def _py(v: Any) -> Any:
    """numpy -> plain python (json/TSV friendly); NaN -> None."""
    if v is None:
        return None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    return v


def _f(v: float | None, nd: int = 4) -> float | None:
    v = _py(v)
    return None if v is None else round(float(v), nd)


# ----------------------------------------------------------------------------------------------------------------- low-level geometry


def atom_pairs(a_xyz: np.ndarray, b_xyz: np.ndarray, max_d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All atom pairs (i in a, j in b, distance) closer than max_d (vectorised cKDTree). Pure function of coordinates."""
    if len(a_xyz) == 0 or len(b_xyz) == 0:
        z = np.zeros(0, dtype=int)
        return z, z.copy(), np.zeros(0)
    coo = cKDTree(a_xyz).sparse_distance_matrix(cKDTree(b_xyz), max_d, output_type="ndarray")
    return coo["i"].astype(int), coo["j"].astype(int), np.asarray(coo["v"], float)


def residue_min(res_a: np.ndarray, res_b: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Minimal distance per (res_a, res_b); returns (res_a, res_b, dmin, index of the realising pair in the input arrays)."""
    if len(d) == 0:
        z = np.zeros(0, dtype=int)
        return z, z.copy(), np.zeros(0), z.copy()
    key = res_a.astype(np.int64) * 1_000_000 + res_b.astype(np.int64)
    order = np.lexsort((d, key))
    ks = key[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    sel = order[first]
    return res_a[sel], res_b[sel], d[sel], sel


def segment_bounds(n: int, P: Params, tip_length: int | None = None) -> dict[str, tuple[int, int]]:
    """0-based half-open index ranges of the tip, linker and anchor segments of an n-residue chain (index based, descriptive).
    tip = first k residues; linker = next max(linker_min_residues, round(linker_fraction * n)); anchor = the rest."""
    k = min(int(tip_length if tip_length is not None else P["segments.tip_length"]), n)
    n_link = max(int(P["segments.linker_min_residues"]), int(round(float(P["segments.linker_fraction"]) * n)))
    a = min(n, k + n_link)
    if a >= n and n - k >= 2:      # keep at least one anchor residue when the chain is long enough to have one
        a = n - 1
    return {"tip": (0, k), "linker": (k, a), "anchor": (a, n)}


def _centroid(xyz: np.ndarray) -> np.ndarray | None:
    ok = np.isfinite(xyz).all(axis=1) if len(xyz) else np.zeros(0, bool)
    return xyz[ok].mean(axis=0) if ok.any() else None


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        raise GeometryError("zero-length vector")
    return float(np.degrees(np.arccos(np.clip(float(a @ b) / (na * nb), -1.0, 1.0))))


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Vectorised dihedral angle (degrees, IUPAC sign) for arrays of points (n,3); NaN where an input is NaN."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    x = (v * w).sum(1)
    y = (np.cross(b1n, v) * w).sum(1)
    return np.degrees(np.arctan2(y, x))


def _angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    a, b = p0 - p1, p2 - p1
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def backbone_arrays(ch: ChainData) -> dict[str, np.ndarray]:
    """N, CA, C, O coordinates per residue, NaN where the atom is absent or a placeholder."""
    out = {}
    for nm in ("N", "CA", "C", "O"):
        a = np.full((ch.n_res, 3), np.nan)
        m = (ch.atom_name == nm) & ch.real
        a[ch.res_idx[m]] = ch.xyz[m]
        out[nm] = a
    return out


def backbone_geometry(ch: ChainData, P: Params) -> dict[str, Any]:
    """Backbone checks of a chain: C-alpha spacing, breaks, cis peptides, LOOSE Ramachandran test, bond/angle strain proxy. Uses real atoms only."""
    n = ch.n_res
    bb = backbone_arrays(ch)
    N, CA, C, O = bb["N"], bb["CA"], bb["C"], bb["O"]
    out: dict[str, Any] = {}
    tol, brk = float(P["backbone.ca_ca_outlier_tol_A"]), float(P["backbone.chain_break_A"])
    t0, c0 = float(P["backbone.ca_ca_trans_A"]), float(P["backbone.ca_ca_cis_A"])
    if n >= 2:
        d = np.linalg.norm(CA[1:] - CA[:-1], axis=1)
        ok = np.isfinite(d)
        breaks = ok & (d > brk)
        outl = ok & ~breaks & (np.abs(d - t0) > tol) & (np.abs(d - c0) > tol)
        out["n_chain_breaks"] = int(breaks.sum())
        out["n_ca_outliers"] = int(outl.sum())
        out["ca_ca_n_defined"] = int(ok.sum())
    else:
        out["n_chain_breaks"] = out["n_ca_outliers"] = None
        out["ca_ca_n_defined"] = 0
    # omega (peptide planarity / cis)
    if n >= 2:
        om = _dihedral(CA[:-1], C[:-1], N[1:], CA[1:])
        okw = np.isfinite(om)
        cis = okw & (np.abs(om) < float(P["backbone.cis_omega_deg"]))
        nxt_pro = np.array([r.upper() == "PRO" for r in ch.resnames[1:]])
        out["n_cis_peptides"] = int(cis.sum())
        out["n_cis_nonpro"] = int((cis & ~nxt_pro).sum())
    else:
        out["n_cis_peptides"] = out["n_cis_nonpro"] = None
    # phi / psi (loose Ramachandran)
    if n >= 3:
        phi = np.full(n, np.nan)
        psi = np.full(n, np.nan)
        phi[1:] = _dihedral(C[:-1], N[1:], CA[1:], C[1:])
        psi[:-1] = _dihedral(N[:-1], CA[:-1], C[:-1], N[1:])
        defined = np.isfinite(phi) & np.isfinite(psi)
        gly = np.array([r.upper() == "GLY" for r in ch.resnames])
        pro = np.array([r.upper() == "PRO" for r in ch.resnames])
        alphaL = (phi >= 30) & (phi <= 100) & (psi >= -40) & (psi <= 90)
        bad = defined & ~gly & ~pro & (phi > 0) & ~alphaL
        bad |= defined & pro & ((phi > -30) | (phi < -110))
        out["n_rama_defined"] = int(defined.sum())
        out["n_rama_outliers"] = int(bad.sum()) if P["backbone.rama_loose"] else None
        out["rama_outlier_fraction"] = (float(bad.sum() / defined.sum()) if defined.any() and P["backbone.rama_loose"] else None)
        out["phi"], out["psi"] = phi, psi
    else:
        out["n_rama_outliers"] = out["rama_outlier_fraction"] = None
        out["n_rama_defined"] = 0
    # strain proxy: RMS z of covalent bond lengths and angles
    zs = []
    ib, isd = P["backbone.ideal_bond_A"], P["backbone.ideal_bond_sd_A"]
    ia, isa = P["backbone.ideal_angle_deg"], P["backbone.ideal_angle_sd_deg"]

    def bz(a, b, key):
        d = np.linalg.norm(a - b, axis=1)
        zs.append(((d - float(ib[key])) / float(isd[key]))[np.isfinite(d)])

    def az(a, b, c, key):
        ang = _angle(a, b, c)
        zs.append(((ang - float(ia[key])) / float(isa[key]))[np.isfinite(ang)])

    bz(N, CA, "N-CA"), bz(CA, C, "CA-C"), bz(C, O, "C-O")
    az(N, CA, C, "N-CA-C"), az(CA, C, O, "CA-C-O")
    if n >= 2:
        bz(C[:-1], N[1:], "C-N")
        az(CA[:-1], C[:-1], N[1:], "CA-C-N")
        az(C[:-1], N[1:], CA[1:], "C-N-CA")
    z = np.concatenate(zs) if zs else np.zeros(0)
    out["strain_proxy_rmsz"] = float(np.sqrt(np.mean(z ** 2))) if len(z) else None
    out["strain_n_terms"] = int(len(z))
    return out


# ----------------------------------------------------------------------------------------------------------------- chemistry labels (vectorised copy of regions.contact_chemistry)


def chemistry_pair_labels(res_a: Sequence[str], atom_a: Sequence[str], elem_a: Sequence[str], res_b: Sequence[str], atom_b: Sequence[str],
                          elem_b: Sequence[str], d: np.ndarray, P: Params) -> dict[str, np.ndarray]:
    """Boolean arrays per label for aligned atom-pair arrays; same rules as `regions.contact_chemistry` (hbond-capable N/O pair, charged
    side-chain N/O pair = salt bridge, C-C = hydrophobic, ring-atom pair = aromatic). Termini charges are NOT counted (parity with the native table)."""
    n = len(d)
    if n == 0:
        return {k: np.zeros(0, bool) for k in ("hbond_capable", "salt_bridge", "hydrophobic_cc", "aromatic")}
    ea, eb = np.asarray(elem_a), np.asarray(elem_b)
    no_a, no_b = np.isin(ea, ["N", "O"]), np.isin(eb, ["N", "O"])
    c_a, c_b = ea == "C", eb == "C"
    pos_a = np.array([a in _POS.get(r, ()) for r, a in zip(res_a, atom_a)])
    pos_b = np.array([a in _POS.get(r, ()) for r, a in zip(res_b, atom_b)])
    neg_a = np.array([a in _NEG.get(r, ()) for r, a in zip(res_a, atom_a)])
    neg_b = np.array([a in _NEG.get(r, ()) for r, a in zip(res_b, atom_b)])
    ar_a = np.array([a in _AROM.get(r, ()) for r, a in zip(res_a, atom_a)])
    ar_b = np.array([a in _AROM.get(r, ()) for r, a in zip(res_b, atom_b)])
    return {
        "hbond_capable": no_a & no_b & (d <= float(P["contacts.hbond_max_A"])),
        "salt_bridge": ((pos_a & neg_b) | (neg_a & pos_b)) & (d <= float(P["contacts.salt_bridge_max_A"])),
        "hydrophobic_cc": c_a & c_b & (d <= float(P["contacts.hydrophobic_cc_max_A"])),
        "aromatic": ar_a & ar_b & (d <= float(P["contacts.aromatic_ring_max_A"])),
    }


def native_contact_table(ref: ReferenceModel, P: Params) -> dict[str, np.ndarray]:
    """Residue-level minimal distances of the REFERENCE ligand to the reference receptor (label ids of the ligand, UniProt positions of
    the receptor), up to contacts.store_max_dist_A. Used for the native fingerprint and the Tanimoto descriptor."""
    key = ("native_contacts", float(P["contacts.store_max_dist_A"]))
    if key in ref._trees:
        return ref._trees[key]
    if ref.ligand is None:
        raise GeometryError(f"{ref.model_id}: no reference ligand")
    la = np.flatnonzero(ref.ligand.real)
    ra = np.flatnonzero(ref.receptor.real & (ref.atom_uniprot > 0))
    i, j, d = atom_pairs(ref.ligand.xyz[la], ref.receptor.xyz[ra], float(P["contacts.store_max_dist_A"]))
    lres = ref.ligand.label_seq[ref.ligand.res_idx[la[i]]]
    rpos = ref.atom_uniprot[ra[j]]
    a, b, dm, _ = residue_min(lres, rpos, d)
    out = {"lig_label": a, "rpos": b, "dmin": dm}
    ref._trees[key] = out
    return out


def native_orientation_vector(ref: ReferenceModel, P: Params, tip_length: int | None = None) -> np.ndarray:
    """Native tip->anchor C-alpha-centroid vector (reference frame) with the same segment rule as the query."""
    if ref.ligand is None:
        raise GeometryError(f"{ref.model_id}: no reference ligand")
    ca = ref.ligand.ca_xyz()
    sb = segment_bounds(len(ca), P, tip_length)
    tc, ac = _centroid(ca[slice(*sb["tip"])]), _centroid(ca[slice(*sb["anchor"])])
    if tc is None or ac is None:
        raise GeometryError("native ligand lacks C-alpha atoms for the orientation vector")
    return ac - tc


# ----------------------------------------------------------------------------------------------------------------- the measurement


@dataclass
class GeometryResult:
    """One structure's measurements. `record` = flat geom_ columns (None = not computable), `detail` = nested evidence for the mechanism
    record, `designed_ca_ref` = designed C-alpha coordinates in the reference frame (NaN where absent; used for replicate pose RMSD)."""

    record: dict
    detail: dict
    designed_ca_ref: np.ndarray | None
    failures: list[str]
    stratum: dict = field(default_factory=dict)
    tip_length: int = 8

    @property
    def ok(self) -> bool:
        return self.record.get("geom_contact_class") is not None


def _used_mask(ch: ChainData, atom_mode: str, P: Params) -> np.ndarray:
    m = ch.real.copy()
    if atom_mode == "backbone_only":
        m &= np.isin(ch.atom_name, list(P["atoms.backbone_atoms"]))
    return m


def _uniq_count(x: np.ndarray) -> int:
    return int(len(np.unique(x))) if len(x) else 0


def _tanimoto(a: set, b: set) -> float | None:
    u = a | b
    return None if not u else len(a & b) / len(u)


def _classify_contacts(n_ecd: int, n_tmd: int, n_ecl: int, P: Params) -> str:
    me, mt = int(P["topology.min_ecd_residues"]), int(P["topology.min_tmd_residues"])
    if n_ecd >= me and n_tmd >= mt:
        return "dual"
    if n_ecd >= me and n_tmd == 0:
        return "ecd_only"
    if n_tmd >= mt and n_ecd == 0:
        return "tmd_only"
    if n_ecd == 0 and n_tmd == 0 and n_ecl == 0:
        return "none"
    return "ambiguous"


def measure_structure(cx: Complex, reference: "str | ReferenceModel", params: Params | None = None, *, align: bool = True,
                      membrane: bool = True, chemistry: bool = True, backbone: bool = True, frame_source: str | None = None,
                      want_detail: bool = True) -> GeometryResult:
    """All geometry/mechanism measurements of one complex against one reference model (definitions: configs/geometry.yaml,
    reports/geometry_definitions.md). Contacts and clashes use the query's own receptor atoms; region, depth, orientation and membrane
    measurements use the designed chain after TMD-core superposition onto the reference frame. Never raises for unmeasurable quantities:
    they are None and listed in geom_failures."""
    P = params or load_params()
    ref = get_reference(reference)
    rec, det, fail = empty_record(), {}, []
    design, extra = cx.design_part()
    n = design.n_res
    used = _used_mask(design, cx.atom_mode, P)
    aln = Alignment.identity(ref.model_id) if (cx.frame == "reference" or not align) else align_to_reference(cx, ref, P)
    c = float(P["contacts.cutoff_A"])
    k = min(int(P["segments.tip_length"]), n)
    sb = segment_bounds(n, P)
    rec.update({
        "geom_reference_model_id": ref.model_id, "geom_receptor_state": ref.state, "geom_atom_mode": cx.atom_mode,
        "geom_n_design_residues": n, "geom_n_tag_residues": (extra.n_res if extra is not None else 0),
        "geom_n_designed_atoms_used": int(used.sum()), "geom_n_designed_placeholder_atoms": int((~design.real).sum()),
        "geom_numbering_mode": cx.numbering.get("mode"), "geom_numbering_identity": _f(cx.numbering.get("identity")),
        "geom_n_receptor_unmapped": cx.numbering.get("n_unmapped"), "geom_align_ok": bool(aln.ok),
        "geom_align_rmsd_A": _f(aln.rmsd_A), "geom_align_n_core": (aln.n_aligned if aln.rmsd_A is not None or not aln.ok else None),
        "geom_cutoff_A": c, "geom_tip_length": k,
    })
    if aln.rmsd_A is not None:
        rec["geom_align_rmsd_ok"] = bool(aln.rmsd_A <= float(P["alignment.max_core_rmsd_A"]))
    if not aln.ok:
        fail.append(f"alignment_failed:{aln.reason}")
    if used.sum() == 0:
        fail.append("no_real_designed_atoms")
        rec["geom_failures"] = ";".join(fail)
        return GeometryResult(rec, {"failures": fail}, None, fail, tip_length=k)

    rxyz, rreal = cx.receptor.xyz, cx.receptor.real
    r_uni_atom = cx.receptor_uniprot[cx.receptor.res_idx]
    present_pos = np.unique(r_uni_atom[rreal & (r_uni_atom > 0)])
    da, ra = np.flatnonzero(used), np.flatnonzero(rreal)
    ii, jj, dd = atom_pairs(design.xyz[da], rxyz[ra], float(P["contacts.store_max_dist_A"]))
    pi, pj, pd = da[ii], ra[jj], dd
    dres, rpos_atom = design.res_idx[pi], r_uni_atom[pj]
    mapped = rpos_atom > 0
    a_res, b_pos, dmin, sel = residue_min(dres[mapped], rpos_atom[mapped], pd[mapped])
    pi_m, pj_m = pi[mapped][sel], pj[mapped][sel]
    uniq_pos = np.unique(b_pos) if len(b_pos) else np.zeros(0, int)
    gmap = {int(p): ref.group_of(int(p)) for p in uniq_pos}
    b_grp = np.array([gmap[int(p)] for p in b_pos], dtype="U5") if len(b_pos) else np.zeros(0, "U5")
    cm = dmin <= c
    seg_of_res = np.full(n, "", dtype="U6")
    for sname, (a, b) in sb.items():
        seg_of_res[a:b] = sname
    a_seg = seg_of_res[a_res] if len(a_res) else np.zeros(0, "U6")

    # ---- contact fingerprints / topology
    contacted = {g: np.unique(b_pos[cm & (b_grp == g)]) for g in (*GROUPS, "other")}
    for s in SEGMENTS:
        for g in GROUPS:
            rec[f"geom_fp_{s}_{g}_n"] = _uniq_count(b_pos[cm & (b_grp == g) & (a_seg == s)]) if (sb[s][1] > sb[s][0]) else None
    n_ecd, n_tmd, n_ecl = (len(contacted[g]) for g in GROUPS)
    rec.update({"geom_n_ecd_residues_contacted": n_ecd, "geom_n_tmd_residues_contacted": n_tmd, "geom_n_ecl_residues_contacted": n_ecl,
                "geom_n_other_residues_contacted": len(contacted["other"])})
    cls = _classify_contacts(n_ecd, n_tmd, n_ecl, P)
    rec["geom_contact_class"] = cls
    ecd_idx = np.unique(a_res[cm & (b_grp == "ecd")])
    tmd_idx = np.unique(a_res[cm & (b_grp == "tmd")])
    if len(ecd_idx):
        rec["geom_ecd_mean_design_index"] = _f(ecd_idx.mean() + 1, 3)
    if len(tmd_idx):
        rec["geom_tmd_mean_design_index"] = _f(tmd_idx.mean() + 1, 3)
    reverse_order = None
    if len(ecd_idx) and len(tmd_idx):
        rec["geom_order_consistent"] = bool(tmd_idx.mean() < ecd_idx.mean())
        reverse_order = not rec["geom_order_consistent"]
        rec["geom_reverse_by_order"] = reverse_order
    contacted_all = np.unique(b_pos[cm]) if len(b_pos) else np.zeros(0, int)
    for key, name in (("membrane_facing_exterior_tm_residues", "geom_n_forbidden_exterior_residue_contacts"),
                      ("cytoplasmic_side_residues", "geom_n_forbidden_cytoplasmic_residue_contacts")):
        fs = {int(r["uniprot_pos"]) for r in (ref.forbidden.get(key) or {}).get("residues", [])}
        if fs:
            rec[name] = int(np.isin(contacted_all, list(fs)).sum())
    # assay-construct sensitivity
    lo, hi = (int(x) for x in P["assay_construct.construct_ends_uniprot"])
    w = int(P["assay_construct.terminus_window_residues"])
    rec["geom_assay_construct_end_contacts_n"] = int(((contacted_all <= lo + w) | (contacted_all >= hi - w)).sum())
    eng = ref.engineered_positions()
    rec["geom_assay_engineered_position_contacts_n"] = int(np.isin(contacted_all, eng).sum()) if eng else (0 if ref.registry_entry else None)
    sites = ref.glycosylation_positions()
    in_sequon = np.zeros(len(contacted_all), bool)
    for s0 in sites:
        in_sequon |= (contacted_all >= s0) & (contacted_all <= s0 + 2)
    rec["geom_assay_glycosite_contacts_n"] = int(in_sequon.sum()) if sites else None
    if extra is not None:
        ea = np.flatnonzero(extra.real)
        e_i, e_j, e_d = atom_pairs(extra.xyz[ea], rxyz[ra], c)
        ok_m = r_uni_atom[ra[e_j]] > 0
        rec["geom_tag_receptor_contacts_n"] = _uniq_count(extra.res_idx[ea[e_i[ok_m]]].astype(np.int64) * 1_000_000 + r_uni_atom[ra[e_j[ok_m]]])
    else:
        rec["geom_tag_receptor_contacts_n"] = 0

    # ---- contact chemistry (needs real side-chain atoms)
    if chemistry:
        if cx.atom_mode == "backbone_only":
            fail.append("chemistry_not_computed:backbone_only")
        else:
            cap = max(float(P[f"contacts.{x}"]) for x in ("hbond_max_A", "salt_bridge_max_A", "hydrophobic_cc_max_A", "aromatic_ring_max_A"))
            m = mapped & (pd <= cap)
            lab = chemistry_pair_labels(design.resname_atom[pi[m]], design.atom_name[pi[m]], design.element[pi[m]], cx.receptor.resname_atom[pj[m]],
                                        cx.receptor.atom_name[pj[m]], cx.receptor.element[pj[m]], pd[m], P)
            key_pair = dres[m].astype(np.int64) * 1_000_000 + rpos_atom[m]
            seg_pair = seg_of_res[dres[m]]
            for s in SEGMENTS:
                if sb[s][1] <= sb[s][0]:
                    continue
                for lname, out_name in (("salt_bridge", "salt_bridge"), ("hbond_capable", "hbond_capable"), ("hydrophobic_cc", "hydrophobic_cc"),
                                        ("aromatic", "aromatic")):
                    rec[f"geom_chem_{s}_{out_name}_n"] = _uniq_count(key_pair[lab[lname] & (seg_pair == s)])

    # ---- tip occupancy of the native activation set (structural contacts; literature-only residues tracked separately)
    act = ref.contact_set(P["region.activation_set"])
    if ref.transferred_from(P["region.activation_set"]):
        det["activation_set_transferred_from"] = ref.transferred_from(P["region.activation_set"])
    lit_only = [p for p in ref.literature_only_positions(P["region.activation_set"])]
    tip_atoms = np.flatnonzero(used & (design.res_idx < k))
    if len(tip_atoms) == 0:
        fail.append("no_tip_atoms")
    elif not act:
        fail.append(f"no_contact_set:{P['region.activation_set']}")
    else:
        tip_tree = cKDTree(design.xyz[tip_atoms])

        present_set = set(present_pos.tolist())

        def mind_for(positions: Sequence[int]) -> dict[int, float]:
            pos = np.array([p for p in positions if p in present_set], dtype=int)
            if len(pos) == 0:
                return {}
            m = rreal & np.isin(r_uni_atom, pos)
            d, _ = tip_tree.query(rxyz[m])
            u, inv = np.unique(r_uni_atom[m], return_inverse=True)
            best = np.full(len(u), np.inf)
            np.minimum.at(best, inv, d)
            return {int(p): float(v) for p, v in zip(u, best)}

        md = mind_for([r["pos"] for r in act])
        rows = [(r, md[r["pos"]]) for r in act if r["pos"] in md]
        if rows:
            vals = np.array([v for _, v in rows])
            hit = vals <= c
            rec["geom_tip_contact_n"], rec["geom_tip_contact_denominator"] = int(hit.sum()), len(rows)
            rec["geom_tip_contact_fraction"] = _f(hit.mean())
            for ev, name in (("measured_function", "geom_tip_contact_fraction_measured_function"),
                             ("observed_contact", "geom_tip_contact_fraction_observed_contact")):
                sel_ev = np.array([r["evidence"] == ev for r, _ in rows])
                if sel_ev.any():
                    rec[name] = _f(hit[sel_ev].mean())
            rec["geom_tip_mindist_median_A"] = _f(np.median(vals), 3)
            rec["geom_tip_mindist_p90_A"] = _f(np.percentile(vals, 90), 3)
            rec["geom_tip_mindist_min_A"] = _f(vals.min(), 3)
            det["activation_tip_contacts"] = [{"uniprot_pos": r["pos"], "aa": r["aa"], "domain": r["domain"], "evidence": r["evidence"],
                                               "tip_min_dist_A": round(v, 3), "contacted": bool(v <= c)} for r, v in rows]
        det["activation_set_n_total"] = len(act)
        det["activation_set_n_missing_in_query"] = len(act) - len(rows)
        lo_md = mind_for(lit_only)
        if lit_only:
            rec["geom_tip_literature_only_denominator"] = len(lo_md)
            rec["geom_tip_literature_only_contacted_n"] = int(sum(v <= c for v in lo_md.values())) if lo_md else None
            det["literature_only_tip_contacts"] = [{"uniprot_pos": p, "tip_min_dist_A": round(v, 3), "contacted": bool(v <= c),
                                                    "note": "literature-text contact (not a native structural contact)"} for p, v in lo_md.items()]

    # ---- region / depth / orientation / membrane in the reference frame
    dxyz = aln.apply(design.xyz) if aln.ok else None
    ca_ref = aln.apply(design.ca_xyz()) if aln.ok else None
    if aln.ok and len(tip_atoms):
        try:
            tip_ref = dxyz[tip_atoms]
            delta = float(P["region.containment_dilation_A"])
            rec["geom_tip_containment"] = _f(ref.in_region(tip_ref, P, dilation=delta).mean())
            rec["geom_tip_containment_kmatched"] = _f(ref.in_region(tip_ref, P, k=k, dilation=delta).mean())
            tt = cKDTree(tip_ref)
            fr = float(P["region.fill_radius_A"])
            rec["geom_region_fill"] = _f((tt.query(ref.region_lattice(P))[0] <= fr).mean())
            rec["geom_region_fill_kmatched"] = _f((tt.query(ref.region_lattice(P, k=k))[0] <= fr).mean())
        except GeometryError as e:
            fail.append(f"region_unavailable:{e}")
    if aln.ok:
        finite = np.isfinite(ca_ref).all(axis=1)
        if finite[:1].all() and n >= 1:
            rec["geom_tip_depth_res1_A"] = _f(ref.depth(ca_ref[:1], P, frame_source)[0])
        if finite[:min(3, n)].any():
            rec["geom_tip_depth_res1to3_A"] = _f(np.mean(ref.depth(ca_ref[:min(3, n)][finite[:min(3, n)]], P, frame_source)))
        tc = _centroid(ca_ref[:k])
        if tc is not None:
            rec["geom_tip_depth_centroid_A"] = _f(ref.depth(tc[None], P, frame_source)[0])
            det["depth_by_frame_res1to3_A"] = {
                name: _f(np.mean(ref.depth(ca_ref[:min(3, n)][finite[:min(3, n)]], P, name))) for name in ref.frames
            } if finite[:min(3, n)].any() else {}
        # orientation (native vector with the same segment rule)
        ac = _centroid(ca_ref[slice(*sb["anchor"])]) if sb["anchor"][1] > sb["anchor"][0] else None
        if (tc is None or ac is None) and ref.ligand is not None:
            fail.append("orientation_unavailable:tip or anchor segment has no C-alpha atoms in the query")
        if tc is not None and ac is not None and ref.ligand is not None:
            try:
                ang = angle_between(ac - tc, native_orientation_vector(ref, P))
                rec["geom_orientation_angle_deg"] = _f(ang, 2)
                rec["geom_reverse_by_vector"] = bool(ang > float(P["topology.reverse_angle_deg"]))
            except GeometryError as e:
                fail.append(f"orientation_unavailable:{e}")
        flags = [rec[x] for x in ("geom_reverse_by_vector", "geom_reverse_by_order") if rec[x] is not None]
        if flags:
            rec["geom_reverse_orientation"] = bool(any(flags))
    elif reverse_order is not None:
        rec["geom_reverse_orientation"] = bool(reverse_order)
    # membrane classification
    if membrane and aln.ok:
        try:
            clf = ref.classifier(frame_source)
            labs = clf.classify(dxyz[used])
            names = np.array([x if x is not None else "" for x in labs], dtype="U32")
            cnt = {cname: int((names == cname).sum()) for cname in M.CLASSES}
            tot = int((names != "").sum())
            rec.update({"geom_mem_n_atoms": tot, "geom_mem_atoms_cavity_n": cnt["aqueous_orthosteric_cavity"],
                        "geom_mem_atoms_extracellular_n": cnt["extracellular"], "geom_mem_atoms_exterior_n": cnt["membrane_facing_exterior"],
                        "geom_mem_atoms_exterior_fraction": _f(cnt["membrane_facing_exterior"] / tot) if tot else None,
                        "geom_mem_atoms_cytoplasmic_n": cnt["cytoplasmic"], "geom_mem_atoms_inside_reference_receptor_n": cnt["inside_receptor"],
                        "geom_mem_frame_source": clf.frame.source})
            res_u = design.res_idx[used]
            rec["geom_mem_residues_exterior_n"] = _uniq_count(res_u[names == "membrane_facing_exterior"])
            rec["geom_mem_residues_cytoplasmic_n"] = _uniq_count(res_u[names == "cytoplasmic"])
            det["membrane_class_counts_by_segment"] = {
                s: {cname: int(((names == cname) & (seg_of_res[res_u] == s)).sum()) for cname in M.CLASSES} for s in SEGMENTS}
            det["terminal_residue_membrane_classes"] = {
                "n_terminal_residue": {cname: int(((names == cname) & (res_u == 0)).sum()) for cname in M.CLASSES},
                "c_terminal_residue": {cname: int(((names == cname) & (res_u == n - 1)).sum()) for cname in M.CLASSES}}
            if P["membrane.frame_sensitivity"]:
                det["membrane_exterior_atoms_by_frame"] = {}
                for fname in ref.frames:
                    lab2 = ref.classifier(fname).classify(dxyz[used])
                    det["membrane_exterior_atoms_by_frame"][fname] = int(sum(1 for x in lab2 if x == "membrane_facing_exterior"))
            det["membrane_exterior_design_indices"] = [int(i) + 1 for i in np.unique(res_u[names == "membrane_facing_exterior"])]
        except Exception as e:  # classifier failure is recorded, never silently zero-filled
            fail.append(f"membrane_classifier_failed:{type(e).__name__}:{e}")

    # ---- sterics: designed vs the query's own receptor
    near = pd <= 4.0
    rad = vdw_radii(design.element[pi[near]], P) + vdw_radii(cx.receptor.element[pj[near]], P)
    ov = rad - pd[near]
    sg = (design.atom_name[pi[near]] == "SG") & (cx.receptor.atom_name[pj[near]] == "SG") & (pd[near] <= float(P["sterics.disulfide_sg_max_A"]))
    ov = np.where(sg, -np.inf, ov)
    sev, mod = float(P["sterics.severe_overlap_A"]), float(P["sterics.moderate_overlap_A"])
    finite_ov = ov[np.isfinite(ov)]
    rec["geom_overlap_max_A"] = _f(finite_ov.max()) if len(finite_ov) else None   # None: no atom pair within 4 A (overlap undefined, not 0)
    rec["geom_n_severe_overlaps"], rec["geom_n_moderate_overlaps"] = int((ov > sev).sum()), int((ov > mod).sum())
    key_ov = dres[near].astype(np.int64) * 1_000_000 + np.where(rpos_atom[near] > 0, rpos_atom[near], 900_000 + pj[near] % 99_999)
    rec["geom_n_severe_overlap_residue_pairs"] = _uniq_count(key_ov[ov > sev])
    ggrp = np.array([ref.group_of(int(p)) if p > 0 else "other" for p in rpos_atom[near]], dtype="U5") if len(ov) else np.zeros(0, "U5")
    for g in GROUPS:
        rec[f"geom_n_severe_overlaps_{g}"] = int(((ov > sev) & (ggrp == g)).sum())
    for tag, thr in (("0p8", 0.8), ("1p0", 1.0), ("1p2", 1.2)):
        rec[f"geom_n_severe_overlaps_at_{tag}"] = int((ov > thr).sum())
    if aln.ok:
        if len(ref.glycan_xyz):
            gi, gj, gd = atom_pairs(dxyz[da], ref.glycan_xyz, 4.0)
            gov = vdw_radii(design.element[da[gi]], P) + vdw_radii(ref.glycan_element[gj], P) - gd
            rec["geom_glycan_n_severe_overlaps"] = int((gov > sev).sum())
        env = ref.hypothetical_glycan_envelopes()
        if env:
            pts = dxyz[da]
            conflict = [e["site"] for e in env if (np.linalg.norm(pts - e["centre"], axis=1) <= e["radius_A"]).any()]
            rec["geom_glycan_envelope_conflict_sites_n"] = len(conflict)
            det["glycan_envelope_conflict_sites"] = conflict
    # intra-chain
    if len(da) > 1:
        pr = cKDTree(design.xyz[da]).query_pairs(r=4.0, output_type="ndarray")
        if len(pr):
            ga, gb = da[pr[:, 0]], da[pr[:, 1]]
            sep = np.abs(design.res_idx[ga] - design.res_idx[gb])
            keep = sep >= int(P["sterics.intra_min_residue_separation"])
            ga, gb = ga[keep], gb[keep]
            dist = np.linalg.norm(design.xyz[ga] - design.xyz[gb], axis=1)
            o = vdw_radii(design.element[ga], P) + vdw_radii(design.element[gb], P) - dist
            ss = (design.atom_name[ga] == "SG") & (design.atom_name[gb] == "SG") & (dist <= float(P["sterics.disulfide_sg_max_A"]))
            o = np.where(ss, -np.inf, o)
            rec["geom_intra_n_severe"], rec["geom_intra_n_moderate"] = int((o > sev).sum()), int((o > mod).sum())
        else:
            rec["geom_intra_n_severe"] = rec["geom_intra_n_moderate"] = 0
    # backbone
    if backbone:
        bg = backbone_geometry(design, P)
        for key, name in (("n_ca_outliers", "geom_n_ca_outliers"), ("n_chain_breaks", "geom_n_chain_breaks"), ("n_cis_peptides", "geom_n_cis_peptides"),
                          ("n_cis_nonpro", "geom_n_cis_nonpro"), ("n_rama_outliers", "geom_n_rama_outliers"),
                          ("rama_outlier_fraction", "geom_rama_outlier_fraction"), ("strain_proxy_rmsz", "geom_strain_proxy_rmsz")):
            rec[name] = _py(bg.get(key))
        if rec["geom_strain_proxy_rmsz"] is not None:
            rec["geom_strain_proxy_rmsz"] = _f(rec["geom_strain_proxy_rmsz"])
        if rec["geom_rama_outlier_fraction"] is not None:
            rec["geom_rama_outlier_fraction"] = _f(rec["geom_rama_outlier_fraction"])

    # ---- Tanimoto to the native fingerprint (descriptive)
    if ref.ligand is not None:
        nt = native_contact_table(ref, P)
        nat_mask = nt["dmin"] <= c
        nat_grp = np.array([ref.group_of(int(p)) for p in nt["rpos"]], dtype="U5")
        for g in GROUPS:
            rec[f"geom_tanimoto_native_{g}"] = _f(_tanimoto(set(contacted[g].tolist()), set(nt["rpos"][nat_mask & (nat_grp == g)].tolist())))
        tip_q = set(b_pos[cm & (a_seg == "tip")].tolist())
        tip_n = set(nt["rpos"][nat_mask & (nt["lig_label"] <= k)].tolist())
        rec["geom_tanimoto_native_tip"] = _f(_tanimoto(tip_q, tip_n))

    # ---- descriptive criteria
    cr = P["criteria"]
    rec["geom_crit_dual"] = bool(cls == str(cr["require_contact_class"]))
    if rec["geom_reverse_orientation"] is not None:
        rec["geom_crit_forward"] = not rec["geom_reverse_orientation"]
    if rec["geom_mem_atoms_exterior_n"] is not None:
        rec["geom_crit_no_exterior"] = bool(rec["geom_mem_atoms_exterior_n"] <= int(cr["max_exterior_atoms"]))
    rec["geom_crit_no_severe_overlap"] = bool(rec["geom_n_severe_overlaps"] <= int(cr["max_severe_overlaps"]))
    tests = []
    if cr["min_tip_contact_fraction"] is not None:
        tests.append(None if rec["geom_tip_contact_fraction"] is None else rec["geom_tip_contact_fraction"] >= float(cr["min_tip_contact_fraction"]))
    if cr["min_tip_containment"] is not None:
        tests.append(None if rec["geom_tip_containment"] is None else rec["geom_tip_containment"] >= float(cr["min_tip_containment"]))
    if tests and all(t is not None for t in tests):
        rec["geom_crit_tip_occupancy"] = bool(all(tests))
    rec["geom_failures"] = ";".join(fail)

    if want_detail:
        det["segments_1based"] = {s: [a + 1, b] for s, (a, b) in sb.items()}
        det["alignment"] = {"ok": aln.ok, "rmsd_A": _f(aln.rmsd_A), "n_aligned": aln.n_aligned, "n_core_expected": aln.n_core_expected,
                            "missing_positions": aln.missing_positions, "reason": aln.reason}
        det["numbering"] = cx.numbering
        up = uniprot_sequence()
        sets = {s: {r["pos"]: r for r in ref.contact_set(s)} for s in ("activation_core", "activation_extended", "anchor_core", "linker")}
        pairs = []
        for t in np.flatnonzero(cm):
            pos = int(b_pos[t])
            memb = [s for s, d in sets.items() if pos in d]
            ev = next((sets[s][pos]["evidence"] for s in ("activation_core", "anchor_core", "activation_extended", "linker") if pos in sets[s]), None)
            pairs.append({"design_index": int(a_res[t]) + 1, "design_aa": design.aa[int(a_res[t])], "segment": str(a_seg[t]),
                          "receptor_uniprot_pos": pos, "receptor_aa": up[pos - 1] if 0 < pos <= len(up) else None, "domain": ref.domain_of(pos),
                          "group": str(b_grp[t]), "min_dist_A": round(float(dmin[t]), 3), "native_contact_sets": memb, "evidence": ev,
                          "design_atom": str(design.atom_name[pi_m[t]]), "receptor_atom": str(cx.receptor.atom_name[pj_m[t]])})
        det["contacts"] = pairs
        det["contacted_positions_by_group"] = {g: [int(x) for x in contacted[g]] for g in contacted}
        det["designed_sequence"] = design.aa
        det["tag_sequence"] = extra.aa if extra is not None else ""
        det["atom_mode"] = cx.atom_mode
        det["cutoff_A"] = c
    return GeometryResult(rec, det, ca_ref, fail, tip_length=k)


def sensitivity_grid(cx: Complex, reference: "str | ReferenceModel", params: Params | None = None, *, align: bool = True) -> dict[str, dict]:
    """Re-measure one structure over the preregistered sensitivity grids (cutoff, tip length, overlap, dilation, region radius, contact counts).
    Returns {'<param>=<value>': {metric: value}} for the metrics that depend on that parameter. Nothing here selects a preferred setting."""
    P = params or load_params()
    ref = get_reference(reference)
    grids = [("contacts.cutoff_A", P["contacts.cutoff_sensitivity_A"]), ("segments.tip_length", P["segments.tip_length_sensitivity"]),
             ("sterics.severe_overlap_A", P["sterics.severe_overlap_sensitivity_A"]),
             ("region.containment_dilation_A", P["region.containment_dilation_sensitivity_A"]),
             ("region.region_radius_A", P["region.region_radius_sensitivity_A"])]
    keys = ["geom_contact_class", "geom_tip_contact_fraction", "geom_tip_containment", "geom_region_fill", "geom_n_severe_overlaps",
            "geom_reverse_orientation", "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted"]
    out: dict[str, dict] = {}
    for dotted, vals in grids:
        for v in vals:
            r = measure_structure(cx, ref, P.override(**{dotted: v}), align=align, membrane=False, chemistry=False, backbone=False, want_detail=False)
            out[f"{dotted}={v}"] = {k: r.record[k] for k in keys}
    for v in P["topology.min_residue_count_sensitivity"]:
        r = measure_structure(cx, ref, P.override(**{"topology.min_ecd_residues": v, "topology.min_tmd_residues": v}), align=align, membrane=False,
                              chemistry=False, backbone=False, want_detail=False)
        out[f"topology.min_residue_count={v}"] = {"geom_contact_class": r.record["geom_contact_class"]}
    return out


# ----------------------------------------------------------------------------------------------------------------- constructed analysis fixtures
# Fixtures are CONSTRUCTED ANALYSIS FIXTURES built from the native reference pose of a prepared model by rigid operations or residue subsets
# only (no refitting, no invented coordinates), following the recipes of data/processed/controls/fixtures.json (definitions only; this module
# builds the coordinates). They are not experimentally measured nonbinders and never enter any submission export.

FIXTURE_LABEL = "constructed analysis fixtures, not experimentally measured nonbinders"
FIXTURE_FAMILIES = ("native", "displaced", "reversed", "ecd_only", "membrane_exterior", "random_rigid_decoys")


def default_fixture_records() -> list[dict]:
    """The fixture list exactly as the task file defines it (used only when data/processed/controls/fixtures.json is absent):
    6X18 native; displaced normal 2/5/10/20/40 A and lateral 5/10/20 A; reversed rot180 axis_1/axis_2 and index_ca; ECD-only trunc and hinge 60/90;
    membrane exterior TM4/5 and TM1/2 x nup/ndown; 100 seeded random rigid decoys."""
    recs = [{"fixture_id": "FIX-NATIVE-6X18", "family": "native", "source_model_id": "6X18_active", "parameters": {}}]
    for d in (2, 5, 10, 20, 40):
        recs.append({"fixture_id": f"FIX-DISPLACED-NORMAL-{d:02d}A", "family": "displaced", "source_model_id": "6X18_active",
                     "parameters": {"direction": "normal", "distance_A": d}})
    for d in (5, 10, 20):
        recs.append({"fixture_id": f"FIX-DISPLACED-LATERAL-{d:02d}A", "family": "displaced", "source_model_id": "6X18_active",
                     "parameters": {"direction": "lateral", "distance_A": d}})
    for ax in ("axis_1", "axis_2"):
        recs.append({"fixture_id": f"FIX-REVERSED-ROT180-{ax.upper().replace('_', '')}", "family": "reversed", "source_model_id": "6X18_active",
                     "parameters": {"variant": "rot180", "axis": ax}})
    recs.append({"fixture_id": "FIX-REVERSED-INDEX-CA", "family": "reversed", "source_model_id": "6X18_active", "parameters": {"variant": "index_ca"},
                 "all_atom_valid": False})
    recs.append({"fixture_id": "FIX-ECDONLY-TRUNC-ANCHOR", "family": "ecd_only", "source_model_id": "6X18_active", "parameters": {"variant": "trunc"}})
    for th in (60, 90):
        recs.append({"fixture_id": f"FIX-ECDONLY-HINGE-{th}", "family": "ecd_only", "source_model_id": "6X18_active",
                     "parameters": {"variant": "hinge", "theta_deg": th}})
    for hs, doms in (("TM4TM5", ["TM4", "TM5"]), ("TM1TM2", ["TM1", "TM2"])):
        for o in ("nup", "ndown"):
            recs.append({"fixture_id": f"FIX-MEMEXT-{hs}-{o.upper()}", "family": "membrane_exterior", "source_model_id": "6X18_active",
                         "parameters": {"helix_set": hs, "domains": doms, "orientation": o, "start_offset_A": 12.0, "step_A": 0.5, "max_offset_A": 40.0}})
    recs.append({"fixture_id": "FIX-RANDOM-RIGID-DECOYS", "family": "random_rigid_decoys", "source_model_id": "6X18_active",
                 "parameters": {"count": 100, "seed": 20261013, "id_pattern": "FIX-RANDOM-RIGID-{i:04d}"}})
    return recs


def load_fixture_records(path: str | Path | None = None) -> tuple[list[dict], str]:
    """(fixture records, origin) from fixtures.json when it exists, else the built-in task-file definition."""
    p = Path(path or (paths.PROCESSED / "controls" / "fixtures.json"))
    if p.exists():
        d = read_json(p)
        return list(d["fixtures"]), str(p)
    return default_fixture_records(), "built-in (fixtures.json absent)"


@dataclass
class FixtureBuild:
    fixture_id: str
    family: str
    complex: Complex | None
    valid: bool
    validity: dict
    record: dict


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rodrigues(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    a = _unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(theta_rad) * K + (1 - math.cos(theta_rad)) * (K @ K)


def _rot_about(xyz: np.ndarray, R: np.ndarray, point: np.ndarray) -> np.ndarray:
    return (np.asarray(xyz) - point) @ R.T + point


def _align_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking unit vector a to unit vector b."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        ortho = _unit(np.cross(a, np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])))
        return _rodrigues(ortho, math.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + (K @ K) * ((1 - c) / (s * s))


def _severe_pairs(lig_xyz: np.ndarray, lig_el: np.ndarray, ref: ReferenceModel, P: Params) -> tuple[int, float | None]:
    """(number of ligand-receptor heavy-atom pairs with vdW overlap > severe_overlap_A, minimal heavy-atom distance)."""
    rm = ref.receptor.real
    i, j, d = atom_pairs(lig_xyz, ref.receptor.xyz[rm], 4.0)
    if len(d) == 0:
        return 0, None
    ov = vdw_radii(lig_el[i], P) + vdw_radii(ref.receptor.element[rm][j], P) - d
    return int((ov > float(P["sterics.severe_overlap_A"])).sum()), float(d.min())


def _fixture_frame(ref: ReferenceModel) -> dict:
    lig = ref.ligand
    ca = lig.ca_xyz()
    ids = {k: set(ref.ligand_segment_label_ids(k)) for k in ("activation_core", "anchor_core")}
    sel = {k: [i for i in range(lig.n_res) if int(lig.label_seq[i]) in v] for k, v in ids.items()}
    T, A = _centroid(ca[sel["activation_core"]]), _centroid(ca[sel["anchor_core"]])
    fr = ref.frame()
    B = np.mean([ref.ca_by_pos[p] for p in ref.tmd_core_positions if p in ref.ca_by_pos], axis=0)
    return {"ca": ca, "T": T, "A": A, "v": A - T, "n": fr.normal, "center": fr.center, "B": B, "frame": fr}


def _radial(p: np.ndarray, B: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = p - B
    return _unit(d - (d @ n) * n)


def _decoy_stream(ref: ReferenceModel, fr: Mapping[str, Any], lig: ChainData, seed: int, P: Params):
    """Infinite stream of accepted random rigid placements (xyz, cumulative number of draws). RNG order per draw: 4 normals (rotation), one
    uniform(20, 60) (distance from B), 3 normals (direction). Rejected: severe clash, or centroid < 15 A from the native C-alpha centroid."""
    rng = np.random.default_rng(seed)
    ca = fr["ca"]
    c0 = ca[np.isfinite(ca).all(axis=1)].mean(axis=0)
    B = fr["B"]
    tries = 0
    while True:
        tries += 1
        if tries > 200000:
            raise GeometryError("random decoy search did not converge")
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        a_, b_, c_, d_ = q
        R = np.array([[a_*a_ + b_*b_ - c_*c_ - d_*d_, 2*(b_*c_ - a_*d_), 2*(b_*d_ + a_*c_)],
                      [2*(b_*c_ + a_*d_), a_*a_ - b_*b_ + c_*c_ - d_*d_, 2*(c_*d_ - a_*b_)],
                      [2*(b_*d_ - a_*c_), 2*(c_*d_ + a_*b_), a_*a_ - b_*b_ - c_*c_ + d_*d_]])
        D = rng.uniform(20.0, 60.0)
        dirv = rng.normal(size=3)
        dirv /= np.linalg.norm(dirv)
        newc = B + D * dirv
        if np.linalg.norm(newc - c0) < 15.0:
            continue
        cand = _rot_about(lig.xyz, R, c0) + (newc - c0)
        ns, _ = _severe_pairs(cand[lig.real], lig.element[lig.real], ref, P)
        if ns > 0:
            continue
        yield cand, tries


def build_fixture(fixture: "Mapping[str, Any] | str", params: Params | None = None, *, records: Sequence[Mapping[str, Any]] | None = None,
                  draw_index: int | None = None) -> FixtureBuild:
    """Build the coordinates of one constructed analysis fixture (a record of fixtures.json, or its fixture_id) from the native pose of its
    source model, exactly as the family recipe defines (rigid transforms / residue subsets only):

      displaced        translate ALL ligand atoms by d*u; u = +n (normal) or radial-outward-from-B of the ligand C-alpha centroid (lateral).
      reversed         rot180: rotate 180 deg about axis_1 = unit(n x v) (unit(e_x x v) if |n x v_hat| < 0.2) or axis_2 = unit(v x axis_1) through
                       M = (A+T)/2; index_ca: native C-alpha trace with residue order reversed (C-alpha only, not an all-atom pose).
      ecd_only         trunc: only the anchor_core residues at native coordinates; hinge: rotate the whole ligand by theta about the axis through A with
                       direction unit(v x n), sign chosen so that w(T) increases.
      membrane_exterior place the rotated native ligand on the TM exterior patch of the helix set (recipe steps 1-3; severe-clash convention =
                       no heavy-atom pair above `sterics.severe_overlap_A`); invalid (valid=False) if the search exceeds max_offset_A.
      random_rigid_decoys  RNG order per draw: q = N(0,1)^4 -> unit quaternion (Haar rotation about the ligand C-alpha centroid), D = U(20,60) A,
                       direction = N(0,1)^3 unit; centroid -> B + D*direction; redraw if clash or centroid < 15 A from the native centroid.
                       Use `draw_index` (1-based) to obtain the k-th accepted decoy; `build_random_decoys` yields all of them.
    The validity report (n residues/atoms, RMSD to native of shared atoms, minimal ligand-receptor distance, number of severe pairs, centroid w) is
    returned for every fixture; fixtures that clash are kept and flagged, never repaired."""
    P = params or load_params()
    recs = list(records) if records is not None else load_fixture_records()[0]
    if isinstance(fixture, str):
        hit = [r for r in recs if r["fixture_id"] == fixture]
        if not hit:
            raise GeometryError(f"unknown fixture id {fixture!r}")
        fx = hit[0]
    else:
        fx = dict(fixture)
    ref = get_reference(fx.get("source_model_id", "6X18_active"))
    nat = ref.native_complex()
    lig = nat.designed
    fr = _fixture_frame(ref)
    prm = dict(fx.get("parameters") or {})
    fam = fx["family"]
    n, B, T, A, v = fr["n"], fr["B"], fr["T"], fr["A"], fr["v"]
    new_xyz = lig.xyz.copy()
    chain = lig
    atom_mode = "all_atom"
    notes: list[str] = []
    valid = True
    if fam == "native":
        pass
    elif fam == "displaced":
        d = float(prm["distance_A"])
        if prm.get("direction") == "normal":
            u = n
        elif prm.get("direction") == "lateral":
            u = _radial(_centroid(fr["ca"]), B, n)
        else:
            raise GeometryError(f"displaced fixture needs direction normal|lateral, got {prm.get('direction')!r}")
        new_xyz = lig.xyz + d * u
    elif fam == "reversed":
        M0 = (A + T) / 2.0
        if prm.get("variant") == "rot180":
            ax1 = np.cross(n, v)
            ax1 = _unit(ax1) if np.linalg.norm(np.cross(n, _unit(v))) >= 0.2 else _unit(np.cross(np.array([1.0, 0.0, 0.0]), v))
            axis = ax1 if prm.get("axis") == "axis_1" else _unit(np.cross(v, ax1))
            new_xyz = _rot_about(lig.xyz, _rodrigues(axis, math.pi), M0)
        elif prm.get("variant") == "index_ca":
            ca = fr["ca"]
            ok = np.isfinite(ca).all(axis=1)
            keep = np.flatnonzero(ok)
            rev = ca[keep][::-1]
            sub = lig.subset_residues(keep)
            msk = (sub.atom_name == "CA") & sub.real
            chain = ChainData(sub.name, rev.copy(), sub.element[msk], sub.atom_name[msk], np.arange(len(keep)), sub.resname_atom[msk], sub.occ[msk],
                              sub.real[msk], sub.resnames, sub.aa, sub.auth_seq, sub.icode, sub.label_seq)
            new_xyz = chain.xyz
            atom_mode = "backbone_only"
            notes.append("C-alpha trace only (all_atom_valid=false): use for topology/order metrics, not for sterics or chemistry")
        else:
            raise GeometryError(f"unknown reversed variant {prm.get('variant')!r}")
    elif fam == "ecd_only":
        if prm.get("variant") == "trunc":
            ids = set(ref.ligand_segment_label_ids("anchor_core"))
            keep = [i for i in range(lig.n_res) if int(lig.label_seq[i]) in ids]
            if not keep:
                raise GeometryError("reference ligand has no anchor_core segment")
            chain = lig.subset_residues(keep)
            new_xyz = chain.xyz
        elif prm.get("variant") == "hinge":
            h = _unit(np.cross(v, n))
            th = math.radians(float(prm["theta_deg"]))
            wT = [fr["frame"].w(_rot_about(T[None], _rodrigues(h, s * th), A))[0] for s in (+1, -1)]
            s = +1 if wT[0] >= wT[1] else -1
            new_xyz = _rot_about(lig.xyz, _rodrigues(h, s * th), A)
        else:
            raise GeometryError(f"unknown ecd_only variant {prm.get('variant')!r}")
    elif fam == "membrane_exterior":
        doms = set(prm["domains"])
        patch = [int(r["uniprot_pos"]) for r in (ref.forbidden.get("membrane_facing_exterior_tm_residues") or {}).get("residues", []) if r.get("domain") in doms]
        pts = [ref.ca_by_pos[p] for p in patch if p in ref.ca_by_pos]
        if not pts:
            raise GeometryError(f"no exterior patch residues for domains {sorted(doms)}")
        p0 = np.mean(pts, axis=0)
        r_hat = _radial(p0, B, n)
        ca = fr["ca"]
        okca = np.isfinite(ca).all(axis=1)
        cac = ca[okca]
        c0 = cac.mean(axis=0)
        ax = np.linalg.svd(cac - c0)[2][0]
        if float((cac[-1] - cac[0]) @ ax) < 0:
            ax = -ax                                   # first->last residue direction is +ax
        target = n if prm["orientation"] == "nup" else -n
        Rr = _align_vectors(ax, target)
        rot_xyz = _rot_about(lig.xyz, Rr, c0)
        cen_rot = (rot_xyz[(lig.atom_name == "CA") & lig.real]).mean(axis=0)
        s, step = float(prm["start_offset_A"]), float(prm["step_A"])
        done = False
        while s <= float(prm["max_offset_A"]) + 1e-9:
            target_c = p0 + s * r_hat
            target_c = target_c + n * (float(fr["frame"].w(p0[None])[0]) - float(fr["frame"].w(target_c[None])[0]))   # w(centroid) = w(p)
            cand = rot_xyz + (target_c - cen_rot)
            ns, _ = _severe_pairs(cand[lig.real], lig.element[lig.real], ref, P)
            if ns == 0:
                new_xyz, done = cand, True
                break
            s += step
        if not done:
            valid = False
            notes.append(f"no clash-free placement up to {prm['max_offset_A']} A")
            new_xyz = rot_xyz + (p0 + float(prm["max_offset_A"]) * r_hat - cen_rot)
        prm["final_offset_A"] = round(s, 3)
    elif fam == "random_rigid_decoys":
        k_want = int(draw_index or 1)
        if k_want > int(prm["count"]):
            raise GeometryError("draw_index beyond the fixture count")
        for acc, (cand, tries) in enumerate(_decoy_stream(ref, fr, lig, int(prm["seed"]), P), start=1):
            if acc == k_want:
                new_xyz, prm["draw_index"], prm["n_draws_until_accepted"] = cand, acc, tries
                break
    else:
        raise GeometryError(f"unknown fixture family {fam!r}")
    chain2 = dataclasses.replace(chain, xyz=new_xyz)
    fid = fx["fixture_id"] if fam != "random_rigid_decoys" else str(prm.get("id_pattern", "FIX-RANDOM-RIGID-{i:04d}")).format(i=prm.get("draw_index", 1))
    cx = dataclasses.replace(nat, designed=chain2, atom_mode=atom_mode, source=f"fixture:{fid}", frame="reference")
    real = chain2.real
    nsev, dmin = _severe_pairs(chain2.xyz[real], chain2.element[real], ref, P) if atom_mode == "all_atom" else (None, None)
    shared = None
    if fam in ("native", "displaced", "reversed", "ecd_only", "membrane_exterior", "random_rigid_decoys") and chain2.n_atoms == lig.n_atoms:
        shared = float(np.sqrt(np.mean(np.sum((chain2.xyz - lig.xyz) ** 2, axis=1))))
    elif fam == "ecd_only":
        ids = set(ref.ligand_segment_label_ids("anchor_core"))
        m = np.isin(lig.label_seq[lig.res_idx], list(ids))
        shared = float(np.sqrt(np.mean(np.sum((chain2.xyz - lig.xyz[m]) ** 2, axis=1)))) if m.sum() == chain2.n_atoms else None
    validity = {"n_residues": chain2.n_res, "n_heavy_atoms": int(real.sum()), "rmsd_to_native_shared_atoms_A": _f(shared, 3),
                "min_ligand_receptor_distance_A": _f(dmin, 3), "n_severe_overlap_pairs": nsev,
                "centroid_w_A": _f(float(fr["frame"].w(chain2.xyz[real].mean(axis=0)[None])[0]), 3),
                "coordinate_hash": json_hash(np.round(chain2.xyz, 3).tolist())[:16], "notes": notes, "label": FIXTURE_LABEL}
    return FixtureBuild(fid, fam, cx, valid, validity, {**fx, "parameters": prm})


def build_random_decoys(fixture: Mapping[str, Any], params: Params | None = None) -> list[FixtureBuild]:
    """All accepted random rigid decoys of a random_rigid_decoys fixture record (one RNG stream; ids FIX-RANDOM-RIGID-0001...)."""
    P = params or load_params()
    prm = dict(fixture["parameters"])
    ref = get_reference(fixture.get("source_model_id", "6X18_active"))
    nat = ref.native_complex()
    lig = nat.designed
    fr = _fixture_frame(ref)
    out = []
    for i, (cand, tries) in enumerate(_decoy_stream(ref, fr, lig, int(prm["seed"]), P), start=1):
        if i > int(prm["count"]):
            break
        fid = str(prm.get("id_pattern", "FIX-RANDOM-RIGID-{i:04d}")).format(i=i)
        ch = dataclasses.replace(lig, xyz=cand)
        real = ch.real
        nsev, dmin = _severe_pairs(ch.xyz[real], ch.element[real], ref, P)
        validity = {"n_residues": ch.n_res, "n_heavy_atoms": int(real.sum()), "rmsd_to_native_shared_atoms_A": None,
                    "min_ligand_receptor_distance_A": _f(dmin, 3), "n_severe_overlap_pairs": nsev,
                    "centroid_w_A": _f(float(fr["frame"].w(ch.xyz[real].mean(axis=0)[None])[0]), 3),
                    "coordinate_hash": json_hash(np.round(ch.xyz, 3).tolist())[:16], "notes": [], "label": FIXTURE_LABEL}
        out.append(FixtureBuild(fid, "random_rigid_decoys", dataclasses.replace(nat, designed=ch, source=f"fixture:{fid}", frame="reference"), True, validity,
                                {**dict(fixture), "fixture_id": fid, "parameters": {**prm, "draw_index": i, "n_draws_until_accepted": tries}}))
    return out


# ----------------------------------------------------------------------------------------------------------------- early geometric filter (backbone level)

EARLY_REASONS = ("alignment_failed", "tip_not_deep", "tip_not_in_activation_region", "no_ecd_anchor", "reverse_orientation",
                 "exterior_penetration", "cytoplasmic_penetration", "severe_backbone_overlap", "chain_break")


@dataclass
class EarlyFilterResult:
    """status: pass | fail | incomplete (a criterion could not be evaluated: never a pass) | error (unreadable structure: never a geometry fail).
    `criteria[reason]` is True when the design FAILS that criterion, False when it passes, None when not evaluable."""

    status: str
    reasons: list[str]
    criteria: dict[str, bool | None]
    values: dict[str, Any]
    thresholds: dict[str, Any]
    record: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def early_filter_thresholds(ref: ReferenceModel, P: Params, atom_mode: str, tip_length: int) -> dict:
    """Native-relative thresholds: the native pose is measured with the SAME atom mode and tip length (a measurement-matched baseline)."""
    key = ("early_native", atom_mode, tip_length, P.digest())
    if key not in ref._trees:
        nat = dataclasses.replace(ref.native_complex(), atom_mode=atom_mode)
        r = measure_structure(nat, ref, P.override(**{"segments.tip_length": tip_length}), align=False, membrane=False, chemistry=False,
                              backbone=False, want_detail=False).record
        ef = P["early_filter"]
        nd = r["geom_tip_depth_res1to3_A"]
        nf, nc = r["geom_tip_contact_fraction"], r["geom_tip_containment"]
        ref._trees[key] = {
            "native_tip_depth_res1to3_A": nd, "native_tip_contact_fraction": nf, "native_tip_containment": nc,
            "min_tip_depth_A": None if nd is None else nd + float(ef["min_tip_depth_delta_A"]),
            "min_tip_contact_fraction": None if nf is None else nf * float(ef["min_tip_contact_fraction_rel"]),
            "min_tip_containment": None if nc is None else nc * float(ef["min_tip_containment_rel"]),
            "min_ecd_residues": int(ef["min_ecd_residues"]), "max_exterior_atoms": int(ef["max_exterior_atoms"]),
            "max_cytoplasmic_atoms": int(ef["max_cytoplasmic_atoms"]), "max_severe_overlaps": int(ef["max_severe_overlaps"]),
            "max_chain_breaks": int(ef["max_chain_breaks"]), "require_forward_orientation": bool(ef["require_forward_orientation"]),
            "atom_mode": atom_mode, "tip_length": tip_length,
            "note": "screening conventions relative to the native pose measured in the same atom mode; pending control benchmark",
        }
    return ref._trees[key]


def early_filter(design_structure: "str | Path | Complex", params: Params | None = None, *, receptor_chain: Any = "auto",
                 designed_chain: Any = "rest", reference_model_id: str = "6X18_active", receptor_numbering: str = "auto",
                 backbone_only: bool | str | None = True, overrides: Mapping[str, Any] | None = None) -> EarlyFilterResult:
    """Cheap backbone-level geometric filter for design-step outputs (backbone-only by default: only N, CA, C, O of the designed chain count).

    Criteria (each reported; reasons = the failed ones): alignment_failed, tip_not_deep (residues 1-3 mean C-alpha depth), tip_not_in_activation_region
    (tip contact fraction OR containment below the native-relative thresholds), no_ecd_anchor, reverse_orientation, exterior_penetration,
    cytoplasmic_penetration, severe_backbone_overlap, chain_break. Thresholds are screening conventions relative to the native pose measured in the
    same atom mode (configs/geometry.yaml early_filter.*) and are pending the control benchmark. `overrides` = {'early_filter.min_ecd_residues': 1}."""
    P = (params or load_params())
    if overrides:
        P = P.override(**dict(overrides))
    ref = get_reference(reference_model_id)
    try:
        cx = design_structure if isinstance(design_structure, Complex) else load_complex(
            design_structure, receptor_chain, designed_chain, reference=ref, receptor_numbering=receptor_numbering, backbone_only=backbone_only, params=P)
    except GeometryError as e:
        return EarlyFilterResult("error", [f"unreadable:{type(e).__name__}"], {r: None for r in EARLY_REASONS}, {}, {}, error=str(e))
    k = int(P["early_filter.tip_length"])
    Pk = P.override(**{"segments.tip_length": k})
    r = measure_structure(cx, ref, Pk, membrane=True, chemistry=False, backbone=True, want_detail=False)
    rec = r.record
    th = early_filter_thresholds(ref, P, cx.atom_mode, k)

    def lt(v, lim):
        return None if (v is None or lim is None) else bool(v < lim)

    def gt(v, lim):
        return None if v is None else bool(v > lim)

    crit: dict[str, bool | None] = {x: None for x in EARLY_REASONS}
    crit["alignment_failed"] = not rec["geom_align_ok"]
    if rec["geom_align_ok"]:
        crit["tip_not_deep"] = lt(rec["geom_tip_depth_res1to3_A"], th["min_tip_depth_A"])
        a, b = lt(rec["geom_tip_contact_fraction"], th["min_tip_contact_fraction"]), lt(rec["geom_tip_containment"], th["min_tip_containment"])
        crit["tip_not_in_activation_region"] = None if (a is None or b is None) else bool(a or b)
        crit["reverse_orientation"] = (None if rec["geom_reverse_orientation"] is None else bool(th["require_forward_orientation"] and
                                                                                                  rec["geom_reverse_orientation"]))
        crit["exterior_penetration"] = gt(rec["geom_mem_atoms_exterior_n"], th["max_exterior_atoms"])
        crit["cytoplasmic_penetration"] = gt(rec["geom_mem_atoms_cytoplasmic_n"], th["max_cytoplasmic_atoms"])
    ecd = rec["geom_n_ecd_residues_contacted"]
    crit["no_ecd_anchor"] = None if ecd is None else bool(ecd < th["min_ecd_residues"])
    crit["severe_backbone_overlap"] = gt(rec["geom_n_severe_overlaps"], th["max_severe_overlaps"])
    crit["chain_break"] = gt(rec["geom_n_chain_breaks"], th["max_chain_breaks"])
    failed = [x for x in EARLY_REASONS if crit[x] is True]
    status = "fail" if failed else ("incomplete" if any(v is None for v in crit.values()) else "pass")
    vals = {k_: rec[k_] for k_ in ("geom_contact_class", "geom_tip_depth_res1_A", "geom_tip_depth_res1to3_A", "geom_tip_contact_fraction",
                                   "geom_tip_containment", "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted",
                                   "geom_orientation_angle_deg", "geom_reverse_orientation", "geom_mem_atoms_exterior_n",
                                   "geom_mem_atoms_cytoplasmic_n", "geom_n_severe_overlaps", "geom_n_chain_breaks", "geom_align_rmsd_A",
                                   "geom_atom_mode")}
    return EarlyFilterResult(status, failed, crit, vals, th, rec)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize_early_filter(results: Sequence[EarlyFilterResult]) -> dict:
    """Acceptance accounting for the pipeline log: status counts, per-reason failure rates among evaluable designs, sole-reason counts and the
    Wilson 95% interval of the pass rate. Execution errors (unreadable files) are counted apart and excluded from the geometry denominators."""
    n = len(results)
    st = {s: sum(r.status == s for r in results) for s in ("pass", "fail", "incomplete", "error")}
    den = n - st["error"]
    per = {}
    for reason in EARLY_REASONS:
        ev = [r for r in results if r.status != "error" and r.criteria.get(reason) is not None]
        nf = sum(r.criteria[reason] is True for r in ev)
        sole = sum(r.status == "fail" and r.reasons == [reason] for r in results)
        per[reason] = {"n_evaluable": len(ev), "n_fail": nf, "fail_rate": (nf / len(ev) if ev else None), "n_sole_reason": sole}
    return {"n": n, "status": st, "geometry_denominator": den, "pass_rate": (st["pass"] / den if den else None),
            "pass_rate_wilson95": wilson_interval(st["pass"], den), "per_reason": per,
            "note": "screening conventions (native-relative, pending control benchmark); not evidence of binding or activation; correlated designs from one "
                    "lineage must be counted once per lineage by the caller"}


# ----------------------------------------------------------------------------------------------------------------- replicate aggregation

_AGG_CONT = ("geom_tip_contact_fraction", "geom_tip_containment", "geom_region_fill", "geom_tip_depth_res1_A", "geom_tip_depth_res1to3_A",
             "geom_tip_depth_centroid_A", "geom_n_ecd_residues_contacted", "geom_n_tmd_residues_contacted", "geom_n_severe_overlaps",
             "geom_overlap_max_A", "geom_mem_atoms_exterior_n", "geom_orientation_angle_deg", "geom_tanimoto_native_tmd", "geom_tanimoto_native_ecd")
_AGG_CRIT = ("geom_crit_dual", "geom_crit_forward", "geom_crit_no_exterior", "geom_crit_no_severe_overlap", "geom_crit_tip_occupancy")


def _stratum_tuple(r: GeometryResult, keys: Sequence[str]) -> tuple:
    miss = [k for k in keys if k not in r.stratum or r.stratum[k] in (None, "")]
    if miss:
        raise StratumMixError(f"result lacks stratum fields {miss}; receptor_state, receptor_construct, terminal_scenario and template_mode must all be labelled")
    return tuple(r.stratum[k] for k in keys)


def _pairwise_rmsd(arrs: list[np.ndarray]) -> dict:
    vals = []
    for a, b in ((arrs[i], arrs[j]) for i in range(len(arrs)) for j in range(i + 1, len(arrs))):
        if a is None or b is None or a.shape != b.shape:
            continue
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if ok.sum() >= 3:
            vals.append(float(np.sqrt(np.mean(np.sum((a[ok] - b[ok]) ** 2, axis=1)))))
    return {"n_pairs": len(vals), "mean_A": (float(np.mean(vals)) if vals else None), "max_A": (float(np.max(vals)) if vals else None)}


def aggregate_replicates(results: Sequence[GeometryResult], strata_keys: Sequence[str] = STRATUM_KEYS) -> dict:
    """Robustness of one candidate across seeds WITHIN one stratum (receptor_state, receptor_construct, terminal_scenario, template_mode).
    Raises StratumMixError if the results do not share exactly one stratum: strata are never pooled. Reports pass rates of the descriptive
    criteria, median/min/max of continuous measures and the pairwise pose RMSD (designed C-alpha, tip C-alpha) after TMD-core alignment."""
    if not results:
        raise ValueError("no results to aggregate")
    tuples = {_stratum_tuple(r, strata_keys) for r in results}
    if len(tuples) != 1:
        raise StratumMixError(f"refusing to pool {len(tuples)} different strata ({sorted(map(str, tuples))}); aggregate within one stratum only")
    stratum = dict(zip(strata_keys, tuples.pop()))
    recs = [r.record for r in results]
    out: dict[str, Any] = {"stratum": stratum, "n_replicates": len(results), "seeds": [r.stratum.get("seed") for r in results]}
    out["contact_class_counts"] = {c: sum(x["geom_contact_class"] == c for x in recs) for c in CONTACT_CLASSES}
    crit = {}
    for c in _AGG_CRIT:
        ev = [x[c] for x in recs if x[c] is not None]
        crit[c] = {"n_evaluable": len(ev), "n_true": int(sum(ev)), "pass_rate": (sum(ev) / len(ev) if ev else None)}
    out["criteria"] = crit
    cont = {}
    for m in _AGG_CONT:
        v = np.array([x[m] for x in recs if x[m] is not None], float)
        cont[m] = {"n": int(len(v)), "median": (float(np.median(v)) if len(v) else None), "min": (float(v.min()) if len(v) else None),
                   "max": (float(v.max()) if len(v) else None)}
    out["continuous"] = cont
    ks = {r.tip_length for r in results}
    out["pose_rmsd"] = {"designed_ca": _pairwise_rmsd([r.designed_ca_ref for r in results]),
                        "tip_ca": _pairwise_rmsd([None if r.designed_ca_ref is None else r.designed_ca_ref[:r.tip_length] for r in results])
                        if len(ks) == 1 else {"n_pairs": 0, "mean_A": None, "max_A": None, "note": "different tip lengths"}}
    out["note"] = "geometry robustness over seeds within ONE stratum; assisted (design_initial_guess) and independent (receptor_template_only) strata are separate"
    return out


def aggregate_by_stratum(results: Sequence[GeometryResult], strata_keys: Sequence[str] = STRATUM_KEYS) -> list[dict]:
    """Group results by their full stratum and aggregate each group separately (the only supported way to handle mixed input)."""
    groups: dict[tuple, list[GeometryResult]] = {}
    for r in results:
        groups.setdefault(_stratum_tuple(r, strata_keys), []).append(r)
    return [aggregate_replicates(g, strata_keys) for g in groups.values()]


# ----------------------------------------------------------------------------------------------------------------- mechanism record


def _risks(rec: Mapping[str, Any], det: Mapping[str, Any]) -> list[str]:
    r = []
    if rec.get("geom_atom_mode") == "backbone_only":
        r.append("backbone_only structure: side-chain contacts, chemistry and side-chain clashes were not evaluated")
    if rec.get("geom_align_ok") is False:
        r.append("receptor TMD-core superposition failed: region, depth, orientation and membrane measurements are null")
    elif rec.get("geom_align_rmsd_ok") is False:
        r.append(f"receptor TMD-core RMSD {rec.get('geom_align_rmsd_A')} A exceeds the flag threshold: frame-dependent measures are less reliable")
    cls = rec.get("geom_contact_class")
    if cls and cls != "dual":
        r.append(f"contact class is '{cls}' (not dual)")
    if rec.get("geom_reverse_orientation"):
        r.append("orientation reversed relative to the native ligand (by vector and/or contact order)")
    if (rec.get("geom_mem_atoms_exterior_n") or 0) > 0:
        r.append(f"{rec['geom_mem_atoms_exterior_n']} atoms in membrane-facing exterior")
    if (rec.get("geom_mem_atoms_cytoplasmic_n") or 0) > 0:
        r.append(f"{rec['geom_mem_atoms_cytoplasmic_n']} atoms classified cytoplasmic")
    if (rec.get("geom_n_severe_overlaps") or 0) > 0:
        r.append(f"{rec['geom_n_severe_overlaps']} severe designed-receptor heavy-atom overlaps")
    if (rec.get("geom_intra_n_severe") or 0) > 0 or (rec.get("geom_n_chain_breaks") or 0) > 0:
        r.append("intra-chain severe overlap or chain break present")
    if (rec.get("geom_glycan_envelope_conflict_sites_n") or 0) > 0:
        r.append("designed atoms inside a hypothetical (unmodelled) N-glycan envelope: sensitivity to glycosylation")
    if (rec.get("geom_assay_construct_end_contacts_n") or 0) > 0:
        r.append("contacts receptor residues near the construct ends (FLAG/His-tag/linker side is unknown for the real assay construct)")
    if (rec.get("geom_assay_engineered_position_contacts_n") or 0) > 0:
        r.append("contacts positions carrying engineered substitutions in the reference structure")
    if (rec.get("geom_tag_receptor_contacts_n") or 0) > 0:
        r.append("tag/extension residues contact the receptor: pose may rely on an artificial tail")
    if (rec.get("geom_tip_literature_only_denominator") or 0) > 0 and not rec.get("geom_tip_literature_only_contacted_n"):
        r.append("literature-text pocket residue(s) (e.g. E364) not contacted by the tip (they are not structural contacts of the native ligand either)")
    if rec.get("geom_tip_depth_res1to3_A") is not None and rec["geom_tip_depth_res1to3_A"] <= 0:
        r.append("N-terminal residues do not enter below the extracellular reference plane")
    if rec.get("geom_n_receptor_unmapped"):
        r.append(f"{rec['geom_n_receptor_unmapped']} receptor residues have no UniProt mapping and are excluded from position-based measures")
    if det.get("activation_set_transferred_from"):
        r.append(f"activation-set fractions refer to residues transferred from {det['activation_set_transferred_from']} by UniProt position "
                 "(no native peptide in this reference model; not observed contacts here)")
    if rec.get("geom_failures"):
        r.append("unmeasured items: " + rec["geom_failures"])
    r.append("geometry is a screening measurement of a predicted pose; it is not evidence of binding or activation")
    return r


def mechanism_record(cand_id: str, entries: Sequence[tuple[Mapping[str, Any], GeometryResult]]) -> dict:
    """Per-candidate mechanism record: for each evaluated structure (each in its own stratum; never merged) the ECD anchor residues and receptor
    contacts, the activation segment residues and contacts, terminal requirements and unresolved risks. There is deliberately no single score."""
    evals = []
    for meta, res in entries:
        rec, det = res.record, res.detail
        pairs = det.get("contacts", [])
        anchor = [p for p in pairs if p["group"] == "ecd"]
        tmd = [p for p in pairs if p["group"] in ("tmd", "ecl")]
        term = det.get("terminal_residue_membrane_classes", {})
        evals.append({
            "prediction_id": meta.get("prediction_id"), "stratum": {k: meta.get(k) for k in (*STRATUM_KEYS, "seed")},
            "reference_model_id": rec.get("geom_reference_model_id"), "atom_mode": rec.get("geom_atom_mode"),
            "contact_class": rec.get("geom_contact_class"),
            "ecd_anchor": {"designed_residues_1based": sorted({p["design_index"] for p in anchor}),
                           "receptor_contacts": [{k: p[k] for k in ("design_index", "design_aa", "receptor_uniprot_pos", "receptor_aa", "domain", "min_dist_A", "evidence")}
                                                 for p in anchor]},
            "activation_segment": {"tip_residues_1based": [1, rec.get("geom_tip_length")],
                                   "receptor_contacts_tmd_ecl": [{k: p[k] for k in ("design_index", "design_aa", "receptor_uniprot_pos", "receptor_aa", "domain", "min_dist_A", "evidence")}
                                                                 for p in tmd],
                                   "tip_contact_fraction_of_native_activation_set": rec.get("geom_tip_contact_fraction"),
                                   "native_activation_residues_contacted_by_evidence": {"measured_function": rec.get("geom_tip_contact_fraction_measured_function"),
                                                                                       "observed_contact": rec.get("geom_tip_contact_fraction_observed_contact")},
                                   "literature_only_residues": det.get("literature_only_tip_contacts", []),
                                   "containment": rec.get("geom_tip_containment"), "region_fill": rec.get("geom_region_fill"),
                                   "depth_A": {"res1": rec.get("geom_tip_depth_res1_A"), "res1to3": rec.get("geom_tip_depth_res1to3_A"),
                                               "centroid": rec.get("geom_tip_depth_centroid_A")}},
            "orientation": {"angle_to_native_deg": rec.get("geom_orientation_angle_deg"), "reverse_by_vector": rec.get("geom_reverse_by_vector"),
                            "reverse_by_order": rec.get("geom_reverse_by_order"), "order_consistent": rec.get("geom_order_consistent")},
            "terminal_requirements": {
                "n_terminal_residue_atoms_by_membrane_class": term.get("n_terminal_residue"),
                "c_terminal_residue_atoms_by_membrane_class": term.get("c_terminal_residue"),
                "note": "an N-terminal residue placed in the aqueous cavity implies the pose requires the N-terminus to remain unextended/unblocked; "
                        "mature, met_extended and tag scenarios are separate strata and must be evaluated separately"},
            "membrane": {"exterior_atoms": rec.get("geom_mem_atoms_exterior_n"), "cytoplasmic_atoms": rec.get("geom_mem_atoms_cytoplasmic_n"),
                         "cavity_atoms": rec.get("geom_mem_atoms_cavity_n")},
            "sterics": {"severe_overlaps": rec.get("geom_n_severe_overlaps"), "moderate_overlaps": rec.get("geom_n_moderate_overlaps"),
                        "intra_severe": rec.get("geom_intra_n_severe"), "chain_breaks": rec.get("geom_n_chain_breaks")},
            "assay_construct_sensitivity": {"construct_end_contacts": rec.get("geom_assay_construct_end_contacts_n"),
                                            "engineered_position_contacts": rec.get("geom_assay_engineered_position_contacts_n"),
                                            "glycosite_contacts": rec.get("geom_assay_glycosite_contacts_n"),
                                            "tag_receptor_contacts": rec.get("geom_tag_receptor_contacts_n")},
            "unresolved_risks": _risks(rec, det),
        })
    return {"schema": "mechanism_record/v1", "cand_id": cand_id,
            "statement": "Computational geometry/mechanism hypothesis record for a predicted pose. Not experimental evidence; no agonist score is computed; "
                         "strata (receptor state, receptor construct, terminal scenario, template mode) are listed separately and never merged.",
            "evaluations": evals}


# ----------------------------------------------------------------------------------------------------------------- writing complexes (fixtures -> files for predictors / CLI tests)


def write_complex(cx: Complex, path: str | Path, receptor_chain: str = "A", designed_chain: str = "B", *, fmt: str = "cif") -> Path:
    """Write receptor + designed chain of a Complex (all heavy atoms, placeholders keep their stored occupancy) as mmCIF/PDB with explicit chain
    ids. Used to hand constructed fixtures to the same CLI path as designs; coordinates are exactly the Complex's own (current frame)."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(1, 1, 1, 90, 90, 90)
    model = gemmi.Model("1")
    for ch, name in ((cx.receptor, receptor_chain), (cx.designed, designed_chain)):
        gch = gemmi.Chain(name)
        for ri in range(ch.n_res):
            res = gemmi.Residue()
            res.name = ch.resnames[ri]
            res.seqid = gemmi.SeqId(int(ch.auth_seq[ri]), ch.icode[ri] or " ")
            res.entity_type = gemmi.EntityType.Polymer
            for ai in np.flatnonzero(ch.res_idx == ri):
                a = gemmi.Atom()
                a.name = str(ch.atom_name[ai])
                a.element = gemmi.Element(str(ch.element[ai]))
                a.pos = gemmi.Position(*[float(x) for x in ch.xyz[ai]])
                a.occ = float(ch.occ[ai])
                a.b_iso = 20.0
                res.add_atom(a)
            gch.add_residue(res)
        model.add_chain(gch)
    st.add_model(model)
    st.setup_entities()
    st.assign_label_seq_id()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "pdb":
        st.write_pdb(str(p))
    else:
        st.make_mmcif_document().write_file(str(p))
    return p
