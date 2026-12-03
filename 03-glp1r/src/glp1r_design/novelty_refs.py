"""Reference data for the novelty screen: verified known GLP1R ligands, Proteinbase union snapshot, known-agonist
structures and the small MMseqs2 databases built from them.

Design rules:
  * No sequence is typed into this file. `refs fetch` downloads primary records (UniProt, RCSB PDB, FDA-NCATS GSRS,
    Proteinbase export) into data/processed/novelty/sources/ with `<file>.meta.json` {source_url, retrieved_utc,
    sha256, http_status, note}; `refs build` re-derives every table deterministically (offline) from those files.
  * Independent sources must agree (UniProt vs PDB entity vs GSRS); disagreements are written to the build report
    and flagged, never silently resolved.
  * Known molecules are reference data only (novelty subjects / controls). They never enter generation inputs.
  * Modified residues (Aib, lipidated Lys, C-terminal amide ...) are stored as a canonical-letter APPROXIMATION plus
    an explicit modification list; Aib -> A / Aib -> G variants are generated for searching.
"""
from __future__ import annotations

import csv
import dataclasses
import gzip
import itertools
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from . import paths
from .common import (CANONICAL_AA, atomic_write_json, atomic_write_text, load_yaml, read_json, sha256_bytes,
                     sha256_file, utc_now_iso)

NOV_DIR = paths.PROCESSED / "novelty"
SOURCES_DIR = NOV_DIR / "sources"
REGISTRY_PATH = NOV_DIR / "known_ligand_registry.yaml"
KNOWN_FASTA = NOV_DIR / "known_glp1r_ligands.fasta"
KNOWN_META_TSV = NOV_DIR / "known_glp1r_ligands.meta.tsv"
KNOWN_EXPANDED_FASTA = NOV_DIR / "known_glp1r_ligands.expanded.fasta"   # + Aib->A/G variants (search subject)
KNOWN_JSON = NOV_DIR / "known_glp1r_ligands.json"
BUILD_REPORT = NOV_DIR / "known_glp1r_ligands.build_report.json"
PB_UNION_FASTA = NOV_DIR / "proteinbase_union.fasta"
PB_UNION_META = NOV_DIR / "proteinbase_union.meta.json"
STRUCT_REF_DIR = NOV_DIR / "known_agonist_structures"
MMDB_DIR = NOV_DIR / "mmdb"

USER_AGENT = "glp1r-design-novelty/0.1 (public reference-data fetch)"   # no user identity in requests
CANON_ORDER = "ACDEFGHIKLMNPQRSTVWY"

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}
# CCD component -> (canonical parent letter used by RCSB `pdbx_seq_one_letter_code_can`-style approximation, label).
# Only chemistry that is explicitly known from the CCD name is mapped; anything else becomes 'X' (never guessed).
CCD_PARENT = {
    "AIB": ("A", "2-aminoisobutyric acid (Aib)"),
    "2ML": ("L", "2-methyl-leucine"),
    "HCS": ("C", "homocysteine"),
    "MSE": ("M", "selenomethionine"),
}


# ================================================================================================== HTTP + sources
class FetchError(RuntimeError):
    pass


def http_get(url: str, *, accept: str | None = None, data: bytes | None = None, content_type: str | None = None,
             timeout: int = 120, retries: int = 3) -> tuple[int, dict[str, str], bytes]:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    if content_type:
        headers["Content-Type"] = content_type
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as e:                      # 4xx are definitive
            if 400 <= e.code < 500 and e.code != 429:
                raise FetchError(f"HTTP {e.code} for {url}") from e
            last = e
        except Exception as e:                                   # network hiccup: retry
            last = e
        time.sleep(2 * (attempt + 1))
    raise FetchError(f"failed after {retries} attempts: {url}: {last!r}")


def save_source(relpath: str, data: bytes, *, url: str, status: int, headers: dict[str, str] | None = None,
                note: str = "", sources_dir: Path = SOURCES_DIR) -> Path:
    """Write a raw source file and its `.meta.json` provenance record."""
    p = sources_dir / relpath
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    meta = {"source_url": url, "retrieved_utc": utc_now_iso(), "sha256": sha256_bytes(data), "http_status": status,
            "bytes": len(data), "note": note}
    if headers:
        keep = {k: v for k, v in headers.items() if k in ("etag", "last-modified", "content-type", "content-length")}
        if keep:
            meta["response_headers"] = keep
    atomic_write_json(str(p) + ".meta.json", meta)
    return p


def source_meta(path: Path) -> dict[str, Any]:
    m = Path(str(path) + ".meta.json")
    if not m.exists():
        raise FetchError(f"missing provenance record for {path}")
    rec = read_json(m)
    if sha256_file(path) != rec.get("sha256"):
        raise FetchError(f"source file changed after retrieval (sha256 mismatch): {path}")
    return rec


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    reg = load_yaml(path)
    ids = [e["id"] for k in ("natural_peptides", "derived_fragments", "gsrs_drugs") for e in reg.get(k, [])]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate registry ids: {dup}")
    return reg


# ================================================================================================== fetch step
def fetch_uniprot(acc: str, *, refresh: bool = False) -> Path:
    rel = f"uniprot/{acc}.json"
    p = SOURCES_DIR / rel
    if p.exists() and not refresh:
        return p
    url = f"https://rest.uniprot.org/uniprotkb/{acc}.json"
    st, hd, body = http_get(url, accept="application/json")
    json.loads(body)  # must parse
    return save_source(rel, body, url=url, status=st, headers=hd, note="UniProtKB entry (JSON)")


def fetch_gsrs(name: str, unii: str, *, refresh: bool = False) -> Path:
    """Find the GSRS protein record by exact root name + approvalID (UNII), save the full record."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    rel = f"gsrs/{safe}.json"
    p = SOURCES_DIR / rel
    if p.exists() and not refresh:
        return p
    q = urllib.parse.quote(f'root_names_name:"{name}"')
    url = f"https://gsrs.ncats.nih.gov/api/v1/substances/search?q={q}&top=20"
    st, hd, body = http_get(url, accept="application/json")
    hits = [c for c in json.loads(body).get("content", [])
            if c.get("substanceClass") == "protein" and c.get("approvalID") == unii]
    if len(hits) != 1:
        raise FetchError(f"GSRS: expected exactly one protein record with UNII {unii} for '{name}', found {len(hits)}")
    uuid = hits[0]["uuid"]
    url2 = f"https://gsrs.ncats.nih.gov/api/v1/substances({uuid})?view=full"
    st2, hd2, body2 = http_get(url2, accept="application/json")
    rec = json.loads(body2)
    if rec.get("approvalID") != unii:
        raise FetchError(f"GSRS record {uuid} approvalID {rec.get('approvalID')} != expected {unii}")
    return save_source(rel, body2, url=url2, status=st2, headers=hd2,
                       note=f"FDA-NCATS GSRS full record; found by root name '{name}' (search: {url})")


RCSB_ENTRY_QUERY = """
query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id
 struct{title}
 rcsb_accession_info{initial_release_date}
 exptl{method}
 polymer_entities{ rcsb_id
  entity_poly{ pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can rcsb_entity_polymer_type type rcsb_sample_sequence_length }
  rcsb_polymer_entity{ pdbx_description }
  rcsb_polymer_entity_container_identifiers{ auth_asym_ids asym_ids reference_sequence_identifiers{ database_name database_accession } }
  rcsb_entity_source_organism{ scientific_name }
 }
}}"""


def fetch_rcsb_glp1r_entries(accession: str, *, refresh: bool = False) -> tuple[Path, Path]:
    """RCSB search (all experimental entries containing the UniProt accession) + entity GraphQL for all of them."""
    p_search = SOURCES_DIR / f"rcsb/search_{accession}.json"
    p_entities = SOURCES_DIR / f"rcsb/entities_{accession}.json"
    if p_search.exists() and p_entities.exists() and not refresh:
        return p_search, p_entities
    query = {"query": {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
        "operator": "exact_match", "value": accession}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 1000}, "results_content_type": ["experimental"],
                            "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"}]}}
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    st, hd, body = http_get(url, data=json.dumps(query).encode(), content_type="application/json")
    res = json.loads(body)
    ids = [r["identifier"] for r in res["result_set"]]
    if len(ids) != res["total_count"]:
        raise FetchError(f"RCSB search paging incomplete: {len(ids)} of {res['total_count']}")
    save_source(f"rcsb/search_{accession}.json", body, url=url, status=st, headers=hd,
                note=f"RCSB search API: experimental entries with UniProt {accession}; POST body={json.dumps(query)}")
    gq = json.dumps({"query": RCSB_ENTRY_QUERY, "variables": {"ids": ids}}).encode()
    gurl = "https://data.rcsb.org/graphql"
    st2, hd2, body2 = http_get(gurl, data=gq, content_type="application/json")
    d = json.loads(body2)
    if "errors" in d or len(d["data"]["entries"]) != len(ids):
        raise FetchError(f"RCSB GraphQL problem: {str(d.get('errors'))[:300]}; entries={len(d['data']['entries'])}/{len(ids)}")
    save_source(f"rcsb/entities_{accession}.json", body2, url=gurl, status=st2, headers=hd2,
                note="RCSB data API GraphQL: polymer entities of the entries in search_<acc>.json")
    return p_search, p_entities


def fetch_rcsb_cif(entry: str, *, dest_dir: Path, refresh: bool = False) -> Path:
    """Download an entry mmCIF (kept only temporarily by `build_known_agonist_structures`)."""
    p = dest_dir / f"{entry}.cif"
    if p.exists() and not refresh:
        return p
    url = f"https://files.rcsb.org/download/{entry}.cif"
    st, hd, body = http_get(url, timeout=180)
    return save_source(f"{entry}.cif", body, url=url, status=st, headers=hd, note="RCSB mmCIF (untouched download)",
                       sources_dir=dest_dir)


PROTEINBASE_URL = "https://storage.proteinbase.com/proteinbase_latest.csv"


def fetch_proteinbase(*, refresh: bool = False) -> Path:
    """Official Proteinbase CSV export (https://proteinbase.com/download; ODC-BY). Overwrites only with --refresh."""
    p = SOURCES_DIR / "proteinbase_latest.csv"
    if not refresh:
        for cand in (SOURCES_DIR / "proteinbase_latest.csv.gz", p):
            if cand.exists():
                return cand
    st, hd, body = http_get(PROTEINBASE_URL, timeout=600)
    if not body.startswith(b"\xef\xbb\xbf\"id\"") and not body.startswith(b"\"id\""):
        raise FetchError("Proteinbase export has an unexpected header")
    return save_source("proteinbase_latest.csv", body, url=PROTEINBASE_URL, status=st, headers=hd,
                       note="Official Proteinbase CSV export (https://proteinbase.com/download), ODC-By licence. "
                            "HF mirror: huggingface.co/datasets/adaptyvbio/proteinbase")


def compress_source(path: Path) -> Path:
    """gzip a raw source in place (keeps provenance: the original sha256 stays in the meta as `uncompressed_sha256`)."""
    meta = read_json(str(path) + ".meta.json")
    if sha256_file(path) != meta["sha256"]:
        raise FetchError(f"refusing to compress {path}: sha256 differs from its provenance record")
    gz = Path(str(path) + ".gz")
    with open(path, "rb") as fi, gzip.GzipFile(filename="", mode="wb", fileobj=open(gz, "wb"), mtime=0, compresslevel=9) as fo:
        shutil.copyfileobj(fi, fo)
    meta2 = dict(meta, uncompressed_sha256=meta["sha256"], uncompressed_bytes=meta.get("bytes"), sha256=sha256_file(gz),
                 bytes=gz.stat().st_size, note=meta.get("note", "") + " [stored gzip-compressed; sha256 above is of the .gz file]")
    atomic_write_json(str(gz) + ".meta.json", meta2)
    path.unlink()
    Path(str(path) + ".meta.json").unlink()
    return gz


def fetch_all(*, refresh: bool = False, log=print) -> dict[str, Any]:
    reg = load_registry()
    done: dict[str, Any] = {"uniprot": [], "gsrs": [], "rcsb": [], "proteinbase": None, "errors": []}
    for acc in sorted({e["accession"] for e in reg["natural_peptides"]}):
        try:
            done["uniprot"].append(str(fetch_uniprot(acc, refresh=refresh).name))
        except Exception as e:                              # report, never mask
            done["errors"].append(f"uniprot {acc}: {e}")
        time.sleep(0.2)
    for e in reg["gsrs_drugs"]:
        try:
            done["gsrs"].append(str(fetch_gsrs(e["gsrs_name"], e["unii"], refresh=refresh).name))
        except Exception as ex:
            done["errors"].append(f"gsrs {e['id']}: {ex}")
        time.sleep(0.2)
    try:
        done["rcsb"] = [str(p.name) for p in fetch_rcsb_glp1r_entries(reg["rcsb_sweep"]["uniprot_accession"], refresh=refresh)]
    except Exception as ex:
        done["errors"].append(f"rcsb: {ex}")
    try:
        done["proteinbase"] = str(fetch_proteinbase(refresh=refresh).name)
    except Exception as ex:
        done["errors"].append(f"proteinbase: {ex}")
    for line in done["errors"]:
        log(f"FETCH ERROR: {line}")
    return done


# ================================================================================================== sequence helpers
_TOKEN = re.compile(r"\(([A-Za-z0-9]{1,5})\)|([A-Z])")


def parse_modified_sequence(seq: str) -> list[tuple[str, str | None]]:
    """RCSB `pdbx_seq_one_letter_code` -> [(letter_or_CCD, ccd_or_None)]. '(AIB)' becomes ('AIB','AIB')."""
    out: list[tuple[str, str | None]] = []
    pos = 0
    seq = seq.replace("\n", "").strip()
    while pos < len(seq):
        m = _TOKEN.match(seq, pos)
        if not m:
            raise ValueError(f"cannot parse modified sequence at {pos}: {seq[pos:pos + 10]!r}")
        if m.group(1):
            out.append((m.group(1), m.group(1)))
        else:
            out.append((m.group(2), None))
        pos = m.end()
    return out


@dataclasses.dataclass
class Modification:
    position: int                  # 1-based within the stored sequence (C-terminal amide: position of last residue)
    kind: str                      # aib | c_term_amide | lipidation | pegylation | n_term_modification | other_ncaa | ...
    detail: str
    source: str

    def as_str(self) -> str:
        return f"{self.kind}@{self.position}:{self.detail}"


def residues_from_modified(modseq: str) -> tuple[str, list[Modification], list[int]]:
    """-> (canonical approximation with X for unmapped, modifications, 1-based Aib positions).

    A trailing '(NH2)' pseudo-residue is a C-terminal amide cap, not a residue (it is dropped from the sequence)."""
    toks = parse_modified_sequence(modseq)
    mods: list[Modification] = []
    aib: list[int] = []
    letters: list[str] = []
    for tok, ccd in toks:
        if ccd == "NH2":
            if letters:
                mods.append(Modification(len(letters), "c_term_amide", "C-terminal amide (NH2 cap)", "rcsb_entity"))
            continue
        if ccd is None:
            letters.append(tok)
            continue
        parent, label = CCD_PARENT.get(ccd, ("X", f"non-standard CCD {ccd}"))
        letters.append(parent)
        pos = len(letters)
        if ccd == "AIB":
            aib.append(pos)
            mods.append(Modification(pos, "aib", "Aib (2-aminoisobutyric acid) -> A in canonical approximation", "rcsb_entity"))
        else:
            mods.append(Modification(pos, "other_ncaa", f"{label} [{ccd}] -> {parent} in canonical approximation", "rcsb_entity"))
    return "".join(letters), mods, aib


def aib_variants(seq: str, aib_positions: Sequence[int], limit: int = 16) -> dict[str, str]:
    """Aib -> A / G substitution variants (all combinations, capped). Key = suffix like 'AG' (one letter per Aib)."""
    if not aib_positions:
        return {}
    out: dict[str, str] = {}
    for combo in itertools.product("AG", repeat=len(aib_positions)):
        key = "".join(combo)
        s = list(seq)
        for p, c in zip(aib_positions, combo):
            s[p - 1] = c
        out[key] = "".join(s)
        if len(out) >= limit:
            break
    return out


# ================================================================================================== known-ligand records
@dataclasses.dataclass
class KnownLigand:
    id: str
    name: str
    sequence: str                              # primary canonical-letter approximation (Aib -> A as in RCSB `_can`)
    category: str
    glp1r_role: str = "unassigned"             # agonist | antagonist | partial_agonist | binder | natural_family | unassigned
    role_evidence: str = ""
    is_glp1r_ligand: bool = True               # False for class-B relatives (VIP, PTH, ...): reference only
    source: str = ""
    accession: str = ""
    residue_range: str = ""
    modifications: list[Modification] = dataclasses.field(default_factory=list)
    c_terminus: str = "free"                   # free | amide | unknown
    n_terminus: str = "free"                   # free | modified | unknown
    canonical_approximation: bool = False
    approximation_note: str = ""
    aib_positions: list[int] = dataclasses.field(default_factory=list)
    variants: dict[str, str] = dataclasses.field(default_factory=dict)
    cross_checks: list[str] = dataclasses.field(default_factory=list)
    aliases: list[str] = dataclasses.field(default_factory=list)
    retrieval_utc: str = ""
    source_sha256: str = ""
    source_url: str = ""
    release_date: str = ""
    notes: str = ""

    @property
    def length(self) -> int:
        return len(self.sequence)

    def all_sequences(self) -> dict[str, str]:
        """{variant_label: sequence} including the primary one under label ''."""
        d = {"": self.sequence}
        d.update({k: v for k, v in self.variants.items() if v != self.sequence})
        return d


def _uniprot_peptide(rec: dict[str, Any], entry: dict[str, Any], meta: dict[str, Any]) -> KnownLigand:
    seq_full = rec["sequence"]["value"]
    s, e = int(entry["start"]), int(entry["end"])
    sub = seq_full[s - 1:e]
    feat_ok = False
    amide = False
    for f in rec.get("features", []):
        loc = f["location"]
        fs, fe = loc["start"]["value"], loc["end"]["value"]
        if f["type"] in ("Peptide", "Chain") and (fs, fe) == (s, e) and (f.get("description") or "") == entry["feature"]:
            feat_ok = True
        if f["type"] == "Modified residue" and fs == fe == e and "amide" in (f.get("description") or "").lower():
            amide = True
    if not feat_ok:
        raise ValueError(f"{entry['id']}: UniProt {entry['accession']} has no feature '{entry['feature']}' spanning {s}-{e}")
    bad = set(sub) - CANONICAL_AA
    if bad:
        raise ValueError(f"{entry['id']}: non-canonical letters {bad}")
    audit = rec.get("entryAudit", {})
    mods = [Modification(len(sub), "c_term_amide", "C-terminal amide (UniProt 'Modified residue ... amide')", "uniprot")] if amide else []
    return KnownLigand(
        id=entry["id"], name=entry["name"], sequence=sub, category=entry["category"],
        source="UniProtKB", accession=f"{entry['accession']} ({rec['uniProtkbId']}; entry v{audit.get('entryVersion')}, "
                                       f"annotation {audit.get('lastAnnotationUpdateDate')})",
        residue_range=f"{s}-{e}", modifications=mods, c_terminus="amide" if amide else "free",
        retrieval_utc=meta["retrieved_utc"], source_sha256=meta["sha256"], source_url=meta["source_url"],
        notes=f"UniProt feature '{entry['feature']}'")


_GSRS_KIND = [
    (re.compile(r"AMINOISOBUTYRIC|2-METHYLALAN", re.I), "aib"),
    (re.compile(r"AMIDE|NAMIDE", re.I), "c_term_amide"),
    (re.compile(r"IMIDAZOLEACETIC|IMIDAZOLYLACETIC|IMIDAZOACETYL", re.I), "n_term_modification"),
    (re.compile(r"PEG", re.I), "pegylation"),
    (re.compile(r"LYSINE|LYSYL", re.I), "lipidation_or_side_chain_conjugation"),
]


def _gsrs_mod_kind(fragment: str | None) -> str:
    if not fragment:
        return "other"
    for rx, kind in _GSRS_KIND:
        if rx.search(fragment):
            return kind
    return "other"


def _gsrs_drug(rec: dict[str, Any], entry: dict[str, Any], meta: dict[str, Any]) -> KnownLigand:
    if rec.get("approvalID") != entry["unii"]:
        raise ValueError(f"{entry['id']}: GSRS approvalID {rec.get('approvalID')} != {entry['unii']}")
    subs = rec["protein"]["subunits"]
    sub = next(s for s in subs if int(s["subunitIndex"]) == int(entry.get("subunit", 1)))
    full = sub["sequence"]
    region = entry.get("region") or [1, len(full)]
    r0, r1 = int(region[0]), int(region[1])
    raw = full[r0 - 1:r1]
    mods: list[Modification] = []
    aib: list[int] = []
    subj = int(entry.get("subunit", 1))
    # GSRS: lower-case letter = D-amino acid; 'X' = non-standard residue defined only in the systematic name.
    for i, ch in enumerate(raw, start=1):
        if ch.islower():
            mods.append(Modification(i, "d_amino_acid", f"GSRS lower-case residue {ch} (D-amino acid) -> {ch.upper()} in canonical approximation", "gsrs"))
    seq = raw.upper()
    for i, ch in enumerate(seq, start=1):
        if ch == "X":
            mods.append(Modification(i, "other_ncaa", "GSRS 'X' = non-standard residue (see systematic name in notes); kept as X", "gsrs"))
    bad = set(seq) - CANONICAL_AA - {"X"}
    if bad:
        raise ValueError(f"{entry['id']}: unexpected letters {bad} in GSRS sequence")
    for sm in (rec.get("modifications") or {}).get("structuralModifications", []) or []:
        frag = (sm.get("molecularFragment") or {}).get("refPname")
        kind = _gsrs_mod_kind(frag)
        for site in sm.get("sites", []) or []:
            if int(site.get("subunitIndex", 1)) != subj:
                continue
            ridx = int(site["residueIndex"])
            if not (r0 <= ridx <= r1):
                continue
            pos = ridx - r0 + 1
            if kind == "aib":
                aib.append(pos)
            mods.append(Modification(pos, kind, f"GSRS {sm.get('structuralModificationType')}: {frag}", "gsrs"))
    mods.sort(key=lambda m: (m.position, m.kind))
    c_amide = any(m.kind == "c_term_amide" and m.position == len(seq) for m in mods)
    n_mod = any(m.kind == "n_term_modification" and m.position == 1 for m in mods)
    approx = bool(mods)
    long_names = sorted({n.get("name", "") for n in rec.get("names", []) if len(n.get("name", "")) > 80}, key=len)
    note = ("GSRS systematic name: " + long_names[0][:240]) if long_names else ""
    gsrs_letters = seq
    if aib:
        s2 = list(seq)
        for q in aib:
            s2[q - 1] = "A"
        seq = "".join(s2)
    kl = KnownLigand(
        id=entry["id"], name=entry["name"], sequence=seq, category=entry["category"], source="FDA-NCATS GSRS",
        accession=f"UNII {rec['approvalID']} (GSRS uuid {rec['uuid']}; record version {rec.get('version')})",
        residue_range=f"subunit {subj}:{r0}-{r1}", modifications=mods, c_terminus="amide" if c_amide else "free",
        n_terminus="modified" if n_mod else "free", canonical_approximation=approx,
        approximation_note=("GSRS canonical sequence; modifications listed separately" if approx else ""),
        aib_positions=sorted(set(aib)), retrieval_utc=meta["retrieved_utc"], source_sha256=meta["sha256"],
        source_url=meta["source_url"], notes=note)
    if gsrs_letters != seq:
        kl.variants["GSRS"] = gsrs_letters      # exact letters as listed by GSRS (differs only at Aib positions)
    return kl


def _entity_key(modseq: str) -> str:
    return re.sub(r"\s+", "", modseq)


def rcsb_sweep(entities_json: Path, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify every non-receptor polymer entity of the GLP1R-containing entries.

    -> (peptide_ligands, antibody_binders, excluded) as lists of dicts."""
    data = read_json(entities_json)["data"]["entries"]
    excl_rx = [re.compile(p, re.I) for p in cfg["exclude_description_patterns"]]
    excl_acc = set(cfg["exclude_uniprot_accessions"])
    peptides: list[dict[str, Any]] = []
    antibodies: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    # an antibody-like entity (same sequence) that recurs across many GLP1R entries is a G-protein stabiliser (Nb35, scFv16),
    # not a GLP1R-specific binder
    seq_entry_count: dict[str, set[str]] = {}
    for e in data:
        for pe in e["polymer_entities"]:
            if pe["entity_poly"]["rcsb_sample_sequence_length"] >= cfg["antibody_min_len"]:
                seq_entry_count.setdefault(_entity_key(pe["entity_poly"]["pdbx_seq_one_letter_code"]), set()).add(e["rcsb_id"])
    recurrent = {k for k, v in seq_entry_count.items() if len(v) >= cfg.get("recurrent_entity_min_entries", 4)}
    for e in data:
        for pe in e["polymer_entities"]:
            ep = pe["entity_poly"]
            desc = pe["rcsb_polymer_entity"]["pdbx_description"] or ""
            ids = pe["rcsb_polymer_entity_container_identifiers"]
            accs = {r["database_accession"] for r in (ids.get("reference_sequence_identifiers") or [])
                    if r["database_name"] == "UniProt"}
            rec = {"entry": e["rcsb_id"], "entity": pe["rcsb_id"].split("_")[-1], "description": desc,
                   "length": ep["rcsb_sample_sequence_length"], "polymer_type": ep["rcsb_entity_polymer_type"],
                   "auth_asym_ids": ids["auth_asym_ids"], "label_asym_ids": ids["asym_ids"], "uniprot": sorted(accs),
                   "seq_modified": _entity_key(ep["pdbx_seq_one_letter_code"]), "seq_can": ep["pdbx_seq_one_letter_code_can"],
                   "title": e["struct"]["title"], "release_date": e["rcsb_accession_info"]["initial_release_date"][:10]}
            if ep["rcsb_entity_polymer_type"] != "Protein":
                rec["reason"] = f"polymer type {ep['rcsb_entity_polymer_type']}"
                excluded.append(rec)
                continue
            if accs & excl_acc or any(rx.search(desc.strip()) for rx in excl_rx):
                rec["reason"] = "G protein / stabiliser / receptor chimera pattern"
                excluded.append(rec)
                continue
            if rec["length"] <= cfg["peptide_max_len"]:
                peptides.append(rec)
            elif rec["seq_modified"] in recurrent:
                rec["reason"] = "recurrent entity across many GLP1R entries (G-protein stabiliser, not a GLP1R binder)"
                excluded.append(rec)
            elif rec["length"] >= cfg["antibody_min_len"] and re.search(r"fab|antibod|nanobody|variable|\bvh\b|heavy|light", desc, re.I):
                antibodies.append(rec)
            else:
                rec["reason"] = "protein entity outside peptide/antibody length window"
                excluded.append(rec)
    return peptides, antibodies, excluded


_ROLE_PATTERNS = [
    (re.compile(r"\bantagonist\b", re.I), "antagonist"),
    (re.compile(r"\bagonist|\bGs\b|\bGq\b|\bGi\b|G protein|Gs complex|-Gs|bound", re.I), "agonist"),
]


def _pdb_role(titles: Sequence[str]) -> tuple[str, str]:
    """Role label from the structure titles ONLY when the title states it; otherwise 'binder' (no claim)."""
    joined = " | ".join(titles)
    if re.search(r"\bantagonist\b", joined, re.I):
        return "antagonist", "RCSB entry title states antagonist: " + titles[0][:100]
    if re.search(r"(Gs|Gq|Gi)[ -]?(complex|protein)|G protein|-Gs|agonist", joined, re.I):
        return "agonist_complex", "ligand present in an active-state GLP1R-G protein complex (RCSB titles); function not re-assessed here"
    return "binder", "ligand in a GLP1R complex structure; no functional statement in titles"


def build_known_ligands(*, registry_path: Path = REGISTRY_PATH, sources_dir: Path = SOURCES_DIR,
                        out_dir: Path = NOV_DIR) -> dict[str, Any]:
    """Offline, deterministic: sources/*.json -> FASTA + meta TSV + JSON + build report. Returns the report."""
    reg = load_registry(registry_path)
    recs: dict[str, KnownLigand] = {}
    report: dict[str, Any] = {"built_utc": utc_now_iso(), "registry": str(registry_path.name), "problems": [],
                              "cross_checks": [], "excluded_rcsb_entities": [], "rcsb_entries": 0}

    def problem(msg: str) -> None:
        report["problems"].append(msg)

    # --- A. UniProt natural peptides
    for e in reg["natural_peptides"]:
        p = sources_dir / f"uniprot/{e['accession']}.json"
        try:
            meta = source_meta(p)
            recs[e["id"]] = _uniprot_peptide(read_json(p), e, meta)
        except Exception as ex:
            problem(f"{e['id']}: {ex}")
    # --- B. derived fragments
    for e in reg.get("derived_fragments", []):
        par = recs.get(e["parent"])
        if par is None:
            problem(f"{e['id']}: parent {e['parent']} unavailable")
            continue
        s, t = int(e["start"]), int(e["end"])
        seq = par.sequence[s - 1:t]
        mods = [dataclasses.replace(m, position=m.position - s + 1) for m in par.modifications if s <= m.position <= t]
        recs[e["id"]] = KnownLigand(
            id=e["id"], name=e["name"], sequence=seq, category=e["category"], source=f"derived from {par.id}",
            accession=par.accession, residue_range=f"{par.id}:{s}-{t} ({par.residue_range})", modifications=mods,
            c_terminus="amide" if any(m.kind == "c_term_amide" and m.position == len(seq) for m in mods) else (
                "free" if t < len(par.sequence) else par.c_terminus),
            retrieval_utc=par.retrieval_utc, source_sha256=par.source_sha256, source_url=par.source_url,
            notes="defined fragment of the parent record (position arithmetic only)")
    # --- C. GSRS drugs
    for e in reg["gsrs_drugs"]:
        safe = re.sub(r"[^A-Za-z0-9]+", "_", e["gsrs_name"]).strip("_")
        p = sources_dir / f"gsrs/{safe}.json"
        try:
            meta = source_meta(p)
            recs[e["id"]] = _gsrs_drug(read_json(p), e, meta)
        except Exception as ex:
            problem(f"{e['id']}: {ex}")
    # --- D. RCSB sweep
    ent_path = sources_dir / f"rcsb/entities_{reg['rcsb_sweep']['uniprot_accession']}.json"
    peptides: list[dict[str, Any]] = []
    antibodies: list[dict[str, Any]] = []
    ent_meta: dict[str, Any] = {}
    try:
        ent_meta = source_meta(ent_path)
        peptides, antibodies, excluded = rcsb_sweep(ent_path, reg["rcsb_sweep"])
        report["excluded_rcsb_entities"] = [{k: x[k] for k in ("entry", "entity", "description", "length", "reason")} for x in excluded]
        report["rcsb_entries"] = len(read_json(ent_path)["data"]["entries"])
    except Exception as ex:
        problem(f"rcsb sweep: {ex}")

    by_seq: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for x in peptides:
        by_seq.setdefault((x["seq_modified"], x["seq_can"]), []).append(x)

    # cross-checks of registry entries against PDB entities (canonical-sequence agreement, Aib positions masked)
    def pdb_entities(entry: str) -> list[dict[str, Any]]:
        return [x for x in peptides if x["entry"] == entry]

    def masked_equal(a: str, b: str, mask_a: Iterable[int], mask_b: Iterable[int]) -> bool:
        if len(a) != len(b):
            return False
        skip = set(mask_a) | set(mask_b)
        return all(i + 1 in skip or ca == cb for i, (ca, cb) in enumerate(zip(a, b)))

    for e in list(reg.get("derived_fragments", [])) + list(reg["gsrs_drugs"]):
        r = recs.get(e["id"])
        if r is None:
            continue
        for entry in e.get("crosscheck_rcsb", []) or []:
            ents = pdb_entities(entry)
            hit, how, offset = None, "", 0
            for x in ents:
                pseq, pmods, paib = residues_from_modified(x["seq_modified"])
                if masked_equal(pseq, r.sequence, paib, r.aib_positions):
                    hit, how = x, "equal (Aib positions masked)"
                    break
                # PDB entity is a contiguous sub-range of the stored sequence (e.g. only the modelled part of a drug)
                for off in range(0, len(r.sequence) - len(pseq) + 1):
                    if masked_equal(pseq, r.sequence[off:off + len(pseq)], paib, [q - off for q in r.aib_positions]):
                        hit, how, offset = x, f"sub-range {off + 1}-{off + len(pseq)} of stored sequence (Aib positions masked)", off
                        break
                if hit:
                    break
            status = "agree" if hit else "NO_MATCH"
            if hit and not r.aib_positions:
                pseq, pmods, paib = residues_from_modified(hit["seq_modified"])
                if paib:       # GSRS record without structural Aib annotation: adopt the RCSB entity's Aib positions
                    r.aib_positions = sorted(p + offset for p in paib)
                    for p in paib:
                        r.modifications.append(Modification(p + offset, "aib", f"Aib taken from RCSB entity {hit['entry']}_{hit['entity']} (CCD AIB)", "rcsb_entity"))
                    r.canonical_approximation = True
                for m in pmods:
                    if m.kind == "other_ncaa":
                        r.modifications.append(Modification(m.position + offset, m.kind, m.detail + f" (RCSB {hit['entry']}_{hit['entity']})", "rcsb_entity"))
                        r.canonical_approximation = True
            rec = {"id": e["id"], "check": f"rcsb:{entry}", "status": status,
                   "detail": (f"entity {hit['entity']} '{hit['description']}': {how}") if hit else
                   f"no peptide entity of {entry} matches {r.sequence}; entities: " + "; ".join(f"{x['seq_can']}" for x in ents)}
            report["cross_checks"].append(rec)
            r.cross_checks.append(f"rcsb:{entry}={status}")
            if not hit:
                problem(f"{e['id']}: cross-check against RCSB {entry} failed")
        if e.get("crosscheck_gsrs"):
            gname = e["crosscheck_gsrs"]
            g = next((x for x in reg["gsrs_drugs"] if x["gsrs_name"] == gname), None)
            other = recs.get(g["id"]) if g else None
            ok = bool(other) and other.sequence == r.sequence
            report["cross_checks"].append({"id": e["id"], "check": f"gsrs:{gname}", "status": "agree" if ok else "NO_MATCH",
                                           "detail": f"GSRS {gname} sequence {'equals' if ok else 'differs from'} stored fragment"})
            r.cross_checks.append(f"gsrs:{gname}={'agree' if ok else 'NO_MATCH'}")
            if not ok:
                problem(f"{e['id']}: cross-check against GSRS {gname} failed")
    # exenatide must equal exendin-4 (independent sources: GSRS vs UniProt)
    if "KL-EXENATIDE" in recs and "KL-EXENDIN4" in recs:
        ok = recs["KL-EXENATIDE"].sequence == recs["KL-EXENDIN4"].sequence
        report["cross_checks"].append({"id": "KL-EXENATIDE", "check": "uniprot:P26349 (exendin-4 48-86)",
                                       "status": "agree" if ok else "NO_MATCH", "detail": "GSRS exenatide vs UniProt exendin-4"})
        recs["KL-EXENATIDE"].cross_checks.append(f"uniprot:P26349={'agree' if ok else 'NO_MATCH'}")
        if not ok:
            problem("KL-EXENATIDE differs from UniProt exendin-4")
    # GLP-1 analogues vs UniProt GLP-1(7-37): substitutions are informational
    if "KL-GLP1-7-37" in recs:
        ref = recs["KL-GLP1-7-37"].sequence
        for rid in ("KL-SEMAGLUTIDE", "KL-LIRAGLUTIDE", "KL-DULAGLUTIDE-GLP1"):
            if rid in recs and len(recs[rid].sequence) == len(ref):
                diffs = [f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(ref, recs[rid].sequence)) if a != b]
                recs[rid].cross_checks.append("vs GLP-1(7-37) substitutions (positions in 7-37 numbering offset +6): " + ",".join(diffs))

    # PDB-sweep ligands: one record per distinct (modified sequence); curated records absorb identical canonical sequences
    curated_by_can: dict[str, list[str]] = {}
    for r in recs.values():
        for v in r.all_sequences().values():
            curated_by_can.setdefault(v, []).append(r.id)
    for (modseq, can), group in sorted(by_seq.items(), key=lambda kv: (kv[1][0]["release_date"], kv[1][0]["entry"])):
        first = group[0]
        seq, mods, aib = residues_from_modified(first["seq_modified"])
        names = sorted({g["description"] for g in group})
        entries = sorted({g["entry"] for g in group})
        titles = [g["title"] for g in group]
        role, ev = _pdb_role(titles)
        rid = f"KL-PDB-{first['entry']}-E{first['entity']}"
        n_x = seq.count("X")
        canon_chars = set(seq) - CANONICAL_AA - {"X"}
        if canon_chars:
            problem(f"{rid}: unexpected letters {canon_chars}")
            continue
        r = KnownLigand(
            id=rid, name=names[0] + (f" (+{len(names) - 1} other depositor names)" if len(names) > 1 else ""),
            sequence=seq, category="pdb_glp1r_complex_peptide", glp1r_role=role, role_evidence=ev, source="RCSB PDB",
            accession=",".join(f"{g['entry']}_{g['entity']}" for g in group),
            residue_range=f"entity sequence, length {len(seq)}", modifications=mods,
            c_terminus="amide" if any(m.kind == "c_term_amide" for m in mods) else "free",
            canonical_approximation=bool(mods) or n_x > 0,
            approximation_note=("non-standard residues replaced by CCD parent letter or X; see modifications" if (mods or n_x) else ""),
            aib_positions=aib, aliases=[], retrieval_utc=ent_meta.get("retrieved_utc", ""),
            source_sha256=ent_meta.get("sha256", ""), source_url=ent_meta.get("source_url", ""),
            release_date=min(g["release_date"] for g in group),
            notes=f"entries: {', '.join(entries)}; depositor names: {' / '.join(names)}; first title: {titles[0][:120]}")
        r.variants = aib_variants(seq, aib)
        recs[rid] = r
    # antibody-like GLP1R binders (modelled with the receptor in the same entry)
    for x in antibodies:
        rid = f"KL-PDB-{x['entry']}-E{x['entity']}"
        seq, mods, aib = residues_from_modified(x["seq_modified"])
        recs[rid] = KnownLigand(
            id=rid, name=x["description"], sequence=seq, category="antibody_binder", glp1r_role="binder",
            role_evidence="antibody chain co-crystallised with GLP1R (RCSB entry title: " + x["title"][:80] + ")",
            source="RCSB PDB", accession=f"{x['entry']}_{x['entity']}", residue_range=f"entity sequence, length {len(seq)}",
            modifications=mods, retrieval_utc=ent_meta.get("retrieved_utc", ""), source_sha256=ent_meta.get("sha256", ""),
            source_url=ent_meta.get("source_url", ""), release_date=x["release_date"], notes="antibody-like GLP1R binder")

    # --- F. literature-designed GLP1R binders (extracted by `refs literature` from fetched sources; see novelty_lit.py)
    try:
        from . import novelty_lit
        lit = novelty_lit.load_literature_records()
        for lr in lit:
            recs[lr.id] = lr
        report["literature_designed"] = {"n_records": len(lit), "ids": [r.id for r in lit]}
        if novelty_lit.LIT_JSON.exists():
            report["literature_not_retrievable"] = read_json(novelty_lit.LIT_JSON).get("not_retrievable", [])
    except Exception as ex:                                           # a broken literature file must be visible, not silent
        problem(f"literature-designed binders: {ex}")

    # --- roles for curated records
    role_src = report.setdefault("role_sources", {})
    roles = {
        "KL-EXENDIN4-9-39": ("antagonist", "Goke R et al., J Biol Chem 1993;268:19650-19655, PMID 8396143, DOI 10.1016/s0021-9258(19)36565-2: "
                             "truncated exendin-(9-39)-amide is an antagonist at the GLP-1-(7-36)-amide receptor of insulin-secreting beta-cells "
                             "(rat insulinoma cells; Europe PMC record sources/europepmc_8396143.json)"),
        "KL-EXENDIN4": ("agonist", "same reference: exendin-4 is a high-potency agonist at the GLP-1 receptor (rat insulinoma cells)"),
        "KL-EXENATIDE": ("agonist", "GSRS relationship TARGET->AGONIST to GLUCAGON-LIKE PEPTIDE 1 RECEPTOR"),
    }
    gsrs_rel = {}
    for e in reg["gsrs_drugs"]:
        safe = re.sub(r"[^A-Za-z0-9]+", "_", e["gsrs_name"]).strip("_")
        p = sources_dir / f"gsrs/{safe}.json"
        if p.exists():
            rec = read_json(p)
            for rel in rec.get("relationships", []) or []:
                t = rel.get("type", "")
                tgt = (rel.get("relatedSubstance") or {}).get("refPname", "")
                if t.startswith("TARGET->") and "GLUCAGON-LIKE PEPTIDE 1 RECEPTOR" in tgt.upper():
                    gsrs_rel.setdefault(e["id"], []).append(t.replace("TARGET->", "").lower())
    for rid, kinds in gsrs_rel.items():
        if rid in recs:
            role = "partial_agonist" if any("partial" in k for k in kinds) else "agonist"
            recs[rid].glp1r_role = role
            recs[rid].role_evidence = "GSRS relationship TARGET->" + "/".join(sorted(set(kinds))).upper() + " to GLUCAGON-LIKE PEPTIDE 1 RECEPTOR (labelling in the registry, not re-assessed)"
    for rid, (role, ev) in roles.items():
        if rid in recs and recs[rid].glp1r_role in ("unassigned",) or rid == "KL-EXENDIN4-9-39":
            if rid in recs:
                recs[rid].glp1r_role, recs[rid].role_evidence = role, ev
    for r in recs.values():
        if r.category in ("preproglucagon_derived", "glp1_family", "exendin_family", "gip_family") and r.glp1r_role == "unassigned":
            if r.id.startswith("KL-GLP1-7") or r.id == "KL-GLP1-1-37":
                r.glp1r_role, r.role_evidence = "agonist", "endogenous GLP1R agonist (structure 6X18 contains GLP-1(7-36)NH2; see entity cross-checks)"
            else:
                r.glp1r_role, r.role_evidence = "natural_family", "preproglucagon/incretin-family peptide; GLP1R activity not asserted here"
        if r.category in ("vip_pacap_secretin_family", "ghrh_family", "calcitonin_family", "pth_crf_family", "pth_drug", "glp2_drug", "glucagon_drug") \
                and r.glp1r_role == "unassigned":
            r.glp1r_role, r.role_evidence = "natural_family", "class-B peptide hormone relative; reference only, GLP1R ligand status not asserted"
            r.is_glp1r_ligand = False
        if r.category in ("glp1_drug", "glp1_gip_drug", "exendin_drug", "multi_agonist_drug", "glp1_drug_fusion", "exendin_drug_fusion") and r.glp1r_role == "unassigned":
            r.glp1r_role, r.role_evidence = "unassigned", "no GLP1R relationship record found in GSRS; role not asserted"
    # known-ligand variants for curated records with Aib
    for r in recs.values():
        if r.aib_positions:
            extra = {k: v for k, v in r.variants.items() if k not in ("A" * len(r.aib_positions),) and not set(k) <= set("AG")}
            r.variants = {**aib_variants(r.sequence, r.aib_positions), **extra}
    # PDB-sweep records that duplicate a curated canonical sequence become aliases of the curated record
    curated_ids = [i for i, r in recs.items() if not i.startswith("KL-PDB-")]
    seen_alias: dict[str, str] = {}
    for rid in list(recs):
        if not rid.startswith("KL-PDB-"):
            continue
        r = recs[rid]
        matches = [c for c in curated_ids if r.sequence in recs[c].all_sequences().values()]
        if matches and r.category == "pdb_glp1r_complex_peptide":
            r.aliases = matches
            r.notes += f"; canonical sequence identical to curated record(s): {', '.join(matches)}"
            for c in matches:
                recs[c].cross_checks.append(f"pdb:{r.accession.split(',')[0]}=same_canonical_sequence")

    # --- validate + write
    for r in recs.values():
        bad = set(r.sequence) - CANONICAL_AA - {"X"}
        if bad:
            problem(f"{r.id}: letters {bad}")
        for v in r.variants.values():
            if set(v) - CANONICAL_AA - {"X"}:
                problem(f"{r.id}: bad variant {v}")
    ordered = sorted(recs.values(), key=lambda r: (r.category.startswith("pdb"), r.category, r.id))
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_lines, exp_lines = [], []
    for r in ordered:
        hdr = f">{r.id} {r.name} | category={r.category} | role={r.glp1r_role} | canon_approx={'yes' if r.canonical_approximation else 'no'}"
        fasta_lines += [hdr, r.sequence]
        for k, v in r.all_sequences().items():
            exp_lines += [f">{r.id}{('__Aib' + k) if k else ''} {r.name} | variant={'primary' if not k else 'Aib->' + k}", v]
    atomic_write_text(out_dir / KNOWN_FASTA.name, "\n".join(fasta_lines) + "\n")
    atomic_write_text(out_dir / KNOWN_EXPANDED_FASTA.name, "\n".join(exp_lines) + "\n")
    cols = ["id", "name", "category", "glp1r_role", "is_glp1r_ligand", "role_evidence", "source", "accession", "residue_range", "length",
            "modifications", "c_terminus", "n_terminus", "canonical_approximation", "approximation_note", "aib_positions",
            "variants_in_expanded", "cross_checks", "aliases", "retrieval_utc", "source_sha256", "source_url", "release_date", "notes"]
    rows = []
    for r in ordered:
        rows.append({"id": r.id, "name": r.name, "category": r.category, "glp1r_role": r.glp1r_role,
                     "is_glp1r_ligand": str(r.is_glp1r_ligand).lower(), "role_evidence": r.role_evidence, "source": r.source,
                     "accession": r.accession, "residue_range": r.residue_range, "length": r.length,
                     "modifications": "; ".join(m.as_str() for m in r.modifications), "c_terminus": r.c_terminus,
                     "n_terminus": r.n_terminus, "canonical_approximation": str(r.canonical_approximation).lower(),
                     "approximation_note": r.approximation_note, "aib_positions": ",".join(map(str, r.aib_positions)),
                     "variants_in_expanded": len(r.all_sequences()), "cross_checks": "; ".join(r.cross_checks),
                     "aliases": ",".join(r.aliases), "retrieval_utc": r.retrieval_utc, "source_sha256": r.source_sha256,
                     "source_url": r.source_url, "release_date": r.release_date, "notes": r.notes.replace("\t", " ")})
    buf = ["\t".join(cols)] + ["\t".join(str(row[c]).replace("\t", " ").replace("\n", " ") for c in cols) for row in rows]
    atomic_write_text(out_dir / KNOWN_META_TSV.name, "\n".join(buf) + "\n")
    atomic_write_json(out_dir / KNOWN_JSON.name, {"version": 1, "built_utc": report["built_utc"],
                                                 "records": [dataclasses.asdict(r) for r in ordered]})
    report["n_records"] = len(ordered)
    report["n_expanded_sequences"] = sum(len(r.all_sequences()) for r in ordered)
    report["categories"] = {c: sum(1 for r in ordered if r.category == c) for c in sorted({r.category for r in ordered})}
    atomic_write_json(out_dir / BUILD_REPORT.name, report)
    return report


# ================================================================================================== loaders
def load_known_ligands(path: Path = KNOWN_JSON) -> list[KnownLigand]:
    d = read_json(path)
    out = []
    for r in d["records"]:
        r = dict(r)
        r["modifications"] = [Modification(**m) for m in r.get("modifications", [])]
        out.append(KnownLigand(**r))
    return out


def known_sequence_index(ligands: Iterable[KnownLigand]) -> dict[str, list[str]]:
    """canonical sequence (every variant) -> ids that carry it."""
    idx: dict[str, list[str]] = {}
    for r in ligands:
        for v in r.all_sequences().values():
            idx.setdefault(v, [])
            if r.id not in idx[v]:
                idx[v].append(r.id)
    return idx


# ================================================================================================== proteinbase union
def build_proteinbase_union(*, old_snapshot: Path | None = None, new_csv: Path | None = None,
                            out_fasta: Path = PB_UNION_FASTA, out_meta: Path = PB_UNION_META) -> dict[str, Any]:
    """Union (by sequence) of the current official export and an older snapshot, to be conservative about identical
    sequences. Multi-chain entries ('A:B') are split into chains. Keeps every id for each unique sequence."""
    new_csv = new_csv or next((p for p in (SOURCES_DIR / "proteinbase_latest.csv.gz", SOURCES_DIR / "proteinbase_latest.csv") if p.exists()),
                              SOURCES_DIR / "proteinbase_latest.csv")
    csv.field_size_limit(10 ** 9)
    entries: dict[str, dict[str, Any]] = {}
    snaps = {}
    for label, path in (("official_2026-10-12", new_csv), ("older_snapshot", old_snapshot)):
        if path is None or not Path(path).exists():
            continue
        path = Path(path)
        snaps[label] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
        meta_p = Path(str(path) + ".meta.json")
        if meta_p.exists():
            snaps[label]["provenance"] = read_json(meta_p)
        n = 0
        opener = (lambda q: gzip.open(q, "rt", encoding="utf-8-sig", newline="")) if path.suffix == ".gz" else \
                 (lambda q: open(q, encoding="utf-8-sig", newline=""))
        with opener(path) as fh:
            for row in csv.DictReader(fh):
                n += 1
                chains = [c for c in row["sequence"].upper().split(":") if c]
                for k, s in enumerate(chains):
                    if set(s) - CANONICAL_AA or len(s) < 8:
                        continue
                    d = entries.setdefault(s, {"ids": [], "snapshots": set(), "names": [], "methods": set()})
                    pid = row["id"] + (f"_c{k + 1}" if len(chains) > 1 else "")
                    if pid not in d["ids"]:
                        d["ids"].append(pid)
                    d["snapshots"].add(label)
                    if row.get("name") and len(d["names"]) < 2:
                        d["names"].append(row["name"][:60])
                    if row.get("designMethod"):
                        d["methods"].add(row["designMethod"][:40])
        snaps[label]["rows"] = n
    lines = []
    for i, (s, d) in enumerate(sorted(entries.items(), key=lambda kv: kv[1]["ids"][0])):
        snap = "both" if len(d["snapshots"]) > 1 else next(iter(d["snapshots"]))
        lines += [f">PB:{d['ids'][0]} n_ids={len(d['ids'])} snap={snap} method={'/'.join(sorted(d['methods']))[:40] or '-'}", s]
    atomic_write_text(out_fasta, "\n".join(lines) + "\n")
    meta = {"built_utc": utc_now_iso(), "n_unique_sequences": len(entries), "inputs": snaps,
            "note": ("union by sequence of the official 2026-10-12 export and an older (2026-10-01) snapshot of unrecorded acquisition; "
                     "the current export has fewer rows than the older snapshot, reason unknown, so the union is used (conservative). "
                     "Proteinbase is licensed ODC-By: 'This work used Proteinbase by Adaptyv Bio under ODC-BY license'."),
            "fasta_sha256": sha256_file(out_fasta)}
    atomic_write_json(out_meta, meta)
    return meta


# ================================================================================================== MMseqs2 DBs
def build_mmseqs_dbs(mmseqs: str, *, out_dir: Path = MMDB_DIR) -> dict[str, Any]:
    """Create tiny MMseqs2 DBs (known ligands expanded, proteinbase union). Safe on a login node (kilobytes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, fasta in (("known_ligands", KNOWN_EXPANDED_FASTA), ("proteinbase_union", PB_UNION_FASTA)):
        if not fasta.exists():
            res[name] = {"status": "missing_fasta", "fasta": str(fasta)}
            continue
        db = out_dir / name
        for f in out_dir.glob(name + "*"):
            f.unlink()
        cp = subprocess.run([mmseqs, "createdb", str(fasta), str(db), "--dbtype", "1", "-v", "1"], capture_output=True, text=True)
        res[name] = {"status": "ok" if cp.returncode == 0 else "failed", "returncode": cp.returncode, "fasta_sha256": sha256_file(fasta),
                     "stderr_tail": cp.stderr[-300:]}
    atomic_write_json(out_dir / "build.json", {"built_utc": utc_now_iso(), "mmseqs": mmseqs, "dbs": res})
    return res


# ================================================================================================== known-agonist structures
def _clean_peptide_chain(st, label_asym: str, new_chain: str = "A"):
    """Return a gemmi.Structure holding ONE chain: the polymer residues of subchain `label_asym` (first model, first
    alternate location). Non-standard residues are renamed to their canonical parent (CCD_PARENT) or UNK so that
    downstream tools read them as ordinary ATOM records; an 'NH2' cap is dropped. Residues are renumbered 1..n."""
    import gemmi
    sub = st[0].get_subchain(label_asym)
    if len(sub) == 0:
        raise ValueError(f"subchain {label_asym} not found")
    new = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain(new_chain)
    k = 0
    for res in sub:
        if res.name == "NH2":
            continue
        name = res.name
        if name not in THREE_TO_ONE:
            parent = CCD_PARENT.get(name, (None, None))[0]
            name = ONE_TO_THREE[parent] if parent else "UNK"
        k += 1
        r = gemmi.Residue()
        r.name = name
        r.seqid = gemmi.SeqId(k, " ")
        r.het_flag = "A"
        seen: set[str] = set()
        for a in res:
            if a.altloc not in ("\0", "A", " ") or a.name in seen:
                continue
            seen.add(a.name)
            a2 = gemmi.Atom()
            a2.name, a2.element, a2.pos, a2.occ, a2.b_iso = a.name, a.element, a.pos, a.occ, a.b_iso
            r.add_atom(a2)
        if len(r) > 0:
            chain.add_residue(r)
    model.add_chain(chain)
    new.add_model(model)
    return new


def build_known_agonist_structures(*, cache_dir: Path | None = None, log=print) -> dict[str, Any]:
    """Peptide chains (by ENTITY, via label_asym_id) of GLP1R complexes -> single-chain PDB files for US-align/Foldseek.

    One file per (entry, ligand entity, first chain). Downloads each mmCIF once into a temporary directory under tmp/ (the
    original download's sha256 is recorded in index.tsv), then removes it."""
    import gemmi
    reg = load_registry()
    peptides, antibodies, _ = rcsb_sweep(SOURCES_DIR / f"rcsb/entities_{reg['rcsb_sweep']['uniprot_accession']}.json", reg["rcsb_sweep"])
    known = {r.id: r for r in load_known_ligands()}
    seq_to_ids = known_sequence_index(known.values())
    cache = Path(cache_dir) if cache_dir else paths.TMP / "novelty_cif_cache"
    cache.mkdir(parents=True, exist_ok=True)
    STRUCT_REF_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    entries = sorted({x["entry"] for x in peptides})
    for entry in entries:
        try:
            cif = fetch_rcsb_cif(entry, dest_dir=cache)
        except Exception as ex:
            log(f"download failed {entry}: {ex}")
            rows.append({"file": "", "entry": entry, "status": f"download_failed: {ex}"})
            continue
        meta = read_json(str(cif) + ".meta.json")
        st = gemmi.read_structure(str(cif))
        st.setup_entities()
        ent_by_id = {e.name: e for e in st.entities}
        for x in [p for p in peptides if p["entry"] == entry]:
            ent = ent_by_id.get(x["entity"])
            if ent is None or not ent.subchains:
                rows.append({"file": "", "entry": entry, "entity": x["entity"], "status": "entity_not_in_structure"})
                continue
            label_asym = ent.subchains[0]
            try:
                new = _clean_peptide_chain(st, label_asym)
            except Exception as ex:
                rows.append({"file": "", "entry": entry, "entity": x["entity"], "status": f"extract_failed: {ex}"})
                continue
            seq_mod = "".join(THREE_TO_ONE.get(r.name, "X") for r in new[0]["A"])
            fname = f"{entry}_E{x['entity']}_{label_asym}.pdb"
            new.write_pdb(str(STRUCT_REF_DIR / fname))
            can, _, _ = residues_from_modified(x["seq_modified"])
            ids = seq_to_ids.get(can, []) or [k for k, r in known.items() if x["entry"] in r.accession and f"_{x['entity']}" in r.accession]
            rows.append({"file": fname, "entry": entry, "entity": x["entity"], "label_asym_id": label_asym,
                         "auth_asym_id": x["auth_asym_ids"][0], "known_ligand_ids": ",".join(ids), "description": x["description"],
                         "entity_length": x["length"], "modeled_residues": len(new[0]["A"]), "modeled_sequence": seq_mod,
                         "source_cif_sha256": meta["sha256"], "source_url": meta["source_url"], "retrieved_utc": meta["retrieved_utc"],
                         "status": "ok"})
        for f in (cif, Path(str(cif) + ".meta.json")):
            try:
                f.unlink()
            except OSError:
                pass
    cols = ["file", "entry", "entity", "label_asym_id", "auth_asym_id", "known_ligand_ids", "description", "entity_length",
            "modeled_residues", "modeled_sequence", "source_cif_sha256", "source_url", "retrieved_utc", "status"]
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]
    atomic_write_text(STRUCT_REF_DIR / "index.tsv", "\n".join(lines) + "\n")
    shutil.rmtree(cache, ignore_errors=True)
    n_ok = sum(1 for r in rows if r.get("status") == "ok")
    return {"n_ok": n_ok, "n_rows": len(rows), "failed": [r for r in rows if r.get("status") != "ok"]}


def load_structure_index() -> list[dict[str, str]]:
    p = STRUCT_REF_DIR / "index.tsv"
    if not p.exists():
        return []
    with open(p, newline="") as fh:
        return [r for r in csv.DictReader(fh, delimiter="\t") if r.get("status") == "ok"]
