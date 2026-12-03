"""`glp1r fetch uniprot` and `glp1r fetch structures`: fetch-and-audit of public structural/sequence evidence.

Rules:
  * every fetched file is saved untouched next to a `<file>.meta.json`
    {source_url, final_url, retrieved_utc, sha256, http_status, content_type, size_bytes, note, ...};
  * a failed or missing source is *recorded as failed* in `references/structures/fetch_log.jsonl` and never replaced
    by a guess; no empty "successful" file is ever written;
  * nothing identifying the user is sent (generic User-Agent only);
  * the three sequence classes stay strictly separate: canonical full-length (463 aa), the challenge target segment
    (24-432, 409 aa) and engineered structure/expression sequences (those live in the registry, never here).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from . import paths
from .common import (
    append_jsonl,
    atomic_write_bytes,
    atomic_write_json,
    get_logger,
    load_yaml,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_now_iso,
)

log = get_logger("glp1r.fetch_structures")

CONFIG_PATH = paths.CONFIGS / "structures.yaml"
UNIPROT_DIR = paths.REFERENCES / "uniprot"
STRUCT_META_DIR = paths.STRUCT_REF / "rcsb_metadata"
PDBE_DIR = paths.STRUCT_REF / "pdbe"
MEMBRANE_DIR = paths.STRUCT_REF / "membrane"
GPCRDB_DIR = paths.STRUCT_REF / "gpcrdb"
LITERATURE_DIR = paths.STRUCT_REF / "literature"
FETCH_LOG = paths.STRUCT_REF / "fetch_log.jsonl"
PROCESSED_STRUCT = paths.PROCESSED / "structures"
UNIPROT_PROCESSED = PROCESSED_STRUCT / "uniprot_P43220.json"
REQUIREMENTS_JSON = paths.REFERENCES / "challenge_03_requirements_2026-10-12.json"
CHALLENGE_FASTA = paths.REFERENCES / "human_GLP1R_challenge_reference_24-432.fasta"

CHALLENGE_START, CHALLENGE_END = 24, 432  # inclusive UniProt positions (challenge page, archived 2026-10-12)

_KEEP_HEADERS = ("content-type", "last-modified", "etag", "x-uniprot-release", "x-uniprot-release-date",
                 "x-api-deprecated", "content-length", "date")


def load_config() -> dict:
    return load_yaml(CONFIG_PATH)


# ------------------------------------------------------------------------------------------------ sequence helpers
# (pure functions, no network: unit-tested against the archived challenge reference)

def read_fasta_sequence(path: str | Path) -> tuple[str, str]:
    """Return (header, unwrapped sequence) of a single-record FASTA. Whitespace inside the sequence is removed."""
    header, parts = "", []
    n_rec = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            n_rec += 1
            header = line[1:].strip()
        elif line.strip():
            parts.append(line.strip())
    if n_rec != 1:
        raise ValueError(f"{path}: expected exactly one FASTA record, found {n_rec}")
    return header, "".join(parts)


def challenge_segment(full_sequence: str, start: int = CHALLENGE_START, end: int = CHALLENGE_END) -> str:
    """Inclusive 1-based slice [start, end] of the canonical sequence (24-432 -> 409 residues)."""
    if not (1 <= start <= end <= len(full_sequence)):
        raise ValueError(f"segment {start}-{end} outside canonical sequence of length {len(full_sequence)}")
    return full_sequence[start - 1:end]


def segment_sha256(segment: str) -> str:
    """sha256 of the UNWRAPPED residue string encoded as UTF-8, no header, no trailing newline.

    Verified 2026-10-12 to reproduce `reference_sequence_sha256` in references/challenge_03_requirements_2026-10-12.json
    (the alternatives header+seq, seq+newline, wrapped FASTA text, whole file all give different digests)."""
    return sha256_text(segment)


def verify_uniprot_against_challenge(uniprot_sequence: str, requirements: dict | None = None,
                                     fasta_path: str | Path | None = None) -> dict:
    """Check canonical length, the inclusive 24-432 segment, the archived FASTA and the archived sha256."""
    req = requirements if requirements is not None else read_json(REQUIREMENTS_JSON)
    fasta_header, fasta_seq = read_fasta_sequence(fasta_path or CHALLENGE_FASTA)
    seg = challenge_segment(uniprot_sequence, req.get("reference_uniprot_start", CHALLENGE_START),
                            req.get("reference_uniprot_end", CHALLENGE_END))
    res = {
        "canonical_length": len(uniprot_sequence),
        "segment_start": req.get("reference_uniprot_start", CHALLENGE_START),
        "segment_end": req.get("reference_uniprot_end", CHALLENGE_END),
        "segment_length": len(seg),
        "segment_length_expected": req.get("reference_length"),
        "segment_length_ok": len(seg) == req.get("reference_length"),
        "segment_sha256": segment_sha256(seg),
        "segment_sha256_expected": req.get("reference_sequence_sha256"),
        "segment_sha256_ok": segment_sha256(seg) == req.get("reference_sequence_sha256"),
        "segment_equals_archived_fasta": seg == fasta_seq,
        "archived_fasta_header": fasta_header,
        "archived_fasta_length": len(fasta_seq),
        "sha256_method": "sha256(UTF-8 bytes of the unwrapped 409-residue string; no header, no newline)",
    }
    res["all_ok"] = bool(res["segment_length_ok"] and res["segment_sha256_ok"] and res["segment_equals_archived_fasta"])
    return res


# ------------------------------------------------------------------------------------------------ HTTP with provenance


class Fetcher:
    """requests-based GET with retries, politeness pause, untouched byte saving and a provenance sidecar."""

    def __init__(self, cfg: dict | None = None, force: bool = False):
        import requests  # local import keeps module import light

        self.cfg = cfg or load_config()
        fc = self.cfg["fetch"]
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": fc["user_agent"]})  # generic agent only; no user identity
        self.timeout = fc.get("timeout_s", 120)
        self.retries = fc.get("retries", 3)
        self.pause = fc.get("pause_s", 0.3)
        self.force = force

    def get(self, url: str, dest: Path, *, note: str = "", accept_missing: bool = False) -> dict:
        """Fetch `url` to `dest` (+ `.meta.json`). Returns a status dict; status in {fetched, cached, failed}."""
        dest = Path(dest)
        meta_path = Path(str(dest) + ".meta.json")
        if dest.exists() and meta_path.exists() and not self.force:
            try:
                meta = read_json(meta_path)
                if meta.get("sha256") == sha256_file(dest):
                    return {"status": "cached", "path": str(dest), **{k: meta.get(k) for k in ("sha256", "http_status", "source_url")}}
            except Exception:  # corrupt sidecar: refetch
                pass
        last_err: str | None = None
        resp = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = self.session.get(url, timeout=self.timeout, allow_redirects=True)
                if resp.status_code in (200,):
                    break
                if resp.status_code in (404, 400, 403, 410):  # definitive: do not hammer
                    break
                last_err = f"HTTP {resp.status_code}"
            except Exception as e:  # network error
                last_err = f"{type(e).__name__}: {e}"
                resp = None
            time.sleep(min(2.0 * attempt, 6.0))
        time.sleep(self.pause)
        rec: dict[str, Any] = {"utc": utc_now_iso(), "url": url, "dest": str(dest)}
        if resp is None or resp.status_code != 200:
            code = None if resp is None else resp.status_code
            rec.update({"status": "failed", "http_status": code, "error": last_err or f"HTTP {code}", "note": note,
                        "expected_missing": bool(accept_missing)})
            append_jsonl(FETCH_LOG, rec)
            return rec
        data = resp.content
        if not data:
            rec.update({"status": "failed", "http_status": 200, "error": "empty body", "note": note})
            append_jsonl(FETCH_LOG, rec)
            return rec
        prev = None
        if dest.exists() and meta_path.exists():
            try:
                prev = read_json(meta_path).get("sha256")
            except Exception:
                prev = None
        atomic_write_bytes(dest, data)
        meta = {
            "source_url": url,
            "final_url": resp.url,
            "retrieved_utc": rec["utc"],
            "sha256": sha256_bytes(data),
            "size_bytes": len(data),
            "http_status": resp.status_code,
            "content_type": resp.headers.get("content-type"),
            "response_headers": {k: v for k, v in resp.headers.items() if k.lower() in _KEEP_HEADERS},
            "note": note,
            "saved_untouched": True,
            "fetched_by": "glp1r_design.fetch_structures",
        }
        if prev and prev != meta["sha256"]:
            meta["previous_sha256"] = prev
        atomic_write_json(meta_path, meta)
        rec.update({"status": "fetched", "http_status": 200, "sha256": meta["sha256"], "size_bytes": len(data), "note": note})
        append_jsonl(FETCH_LOG, rec)
        return {"status": "fetched", "path": str(dest), "sha256": meta["sha256"], "http_status": 200, "source_url": url}


# ------------------------------------------------------------------------------------------------ UniProt


def _loc(f: dict) -> tuple[int | None, int | None]:
    loc = f.get("location", {})
    s, e = loc.get("start", {}), loc.get("end", {})
    sv = s.get("value") if isinstance(s.get("value"), int) else None
    ev = e.get("value") if isinstance(e.get("value"), int) else None
    return sv, ev


def parse_uniprot_entry(entry: dict) -> dict:
    """Normalise a UniProt REST JSON entry into region/feature records with UniProt positions (1-based, inclusive)."""
    seq = entry["sequence"]["value"]
    feats: dict[str, list[dict]] = {}
    for f in entry.get("features", []):
        s, e = _loc(f)
        evid = f.get("evidences", []) or []
        rec = {
            "type": f.get("type"),
            "start": s,
            "end": e,
            "description": f.get("description"),
            "feature_id": f.get("featureId"),
            "evidence_codes": sorted({x.get("evidenceCode") for x in evid if x.get("evidenceCode")}),
            "pubmed_ids": sorted({x.get("id") for x in evid if x.get("source") == "PubMed" and x.get("id")}),
        }
        alt = f.get("alternativeSequence")
        if alt:
            rec["original"] = alt.get("originalSequence")
            rec["alternatives"] = alt.get("alternativeSequences")
        # defensive consistency check: UniProt 'original' residue must equal the canonical sequence at that position
        if rec.get("original") and s is not None and e is not None and s == e:
            rec["original_matches_canonical"] = seq[s - 1] == rec["original"]
        feats.setdefault(f.get("type"), []).append(rec)
    comments: dict[str, list[str]] = {}
    for c in entry.get("comments", []):
        vals = [t.get("value") for t in c.get("texts", []) if t.get("value")]
        if vals:
            comments.setdefault(c.get("commentType"), []).extend(vals)
    genes = [g.get("geneName", {}).get("value") for g in entry.get("genes", [])]
    return {
        "accession": entry["primaryAccession"],
        "entry_name": entry.get("uniProtkbId"),
        "gene": genes[0] if genes else None,
        "organism": entry.get("organism", {}).get("scientificName"),
        "taxon_id": entry.get("organism", {}).get("taxonId"),
        "entry_audit": entry.get("entryAudit"),
        "sequence_length": entry["sequence"]["length"],
        "sequence_md5": entry["sequence"].get("md5"),
        "features": feats,
        "comments": comments,
    }


def build_uniprot_processed(json_path: Path, fasta_path: Path, out_path: Path = UNIPROT_PROCESSED) -> dict:
    entry = read_json(json_path)
    parsed = parse_uniprot_entry(entry)
    canonical = entry["sequence"]["value"]
    _hdr, fasta_seq = read_fasta_sequence(fasta_path)
    verification = verify_uniprot_against_challenge(canonical)
    verification["uniprot_json_sequence_equals_uniprot_fasta"] = canonical == fasta_seq
    verification["canonical_length_is_463"] = len(canonical) == 463
    verification["all_ok"] = bool(verification["all_ok"] and verification["uniprot_json_sequence_equals_uniprot_fasta"]
                                  and verification["canonical_length_is_463"])
    segment = challenge_segment(canonical)
    feats = parsed["features"]

    # compact region table used downstream (UniProt positions; evidence = deposited UniProt annotation)
    topology = []
    for t in ("Signal", "Topological domain", "Transmembrane"):
        for f in feats.get(t, []):
            topology.append({"type": t, "start": f["start"], "end": f["end"], "description": f["description"],
                             "pubmed_ids": f["pubmed_ids"]})
    topology.sort(key=lambda r: (r["start"], r["end"]))

    out = {
        "schema": "uniprot_P43220/v1",
        "retrieved_from": {
            "json": {"path": str(json_path), "sha256": sha256_file(json_path)},
            "fasta": {"path": str(fasta_path), "sha256": sha256_file(fasta_path)},
        },
        # THREE SEQUENCE CLASSES, never merged ---------------------------------------------------------------
        "sequences": {
            "canonical_full_length": {"description": "UniProt P43220-1 canonical isoform, signal peptide included",
                                      "sequence": canonical, "length": len(canonical),
                                      "sha256": sha256_text(canonical)},
            "challenge_target_segment": {"description": "challenge-displayed reference 24-432 inclusive; wild type; NOT claimed to be the assay construct",
                                         "start": CHALLENGE_START, "end": CHALLENGE_END, "sequence": segment,
                                         "length": len(segment), "sha256": segment_sha256(segment)},
            "engineered_structure_sequences": {"description": "per-structure engineered construct sequences are recorded per model in registry.json and never merged here",
                                               "see": "data/processed/structures/registry.json"},
        },
        "verification_vs_challenge": verification,
        "entry": {k: parsed[k] for k in ("accession", "entry_name", "gene", "organism", "taxon_id", "entry_audit",
                                         "sequence_length", "sequence_md5")},
        "topology": topology,
        "glycosylation_sites": feats.get("Glycosylation", []),
        "disulfide_bonds": feats.get("Disulfide bond", []),
        "mutagenesis": feats.get("Mutagenesis", []),
        "natural_variants": feats.get("Natural variant", []),
        "sites_and_regions": feats.get("Site", []) + feats.get("Region", []),
        "modified_residues": feats.get("Modified residue", []),
        "sequence_conflicts": feats.get("Sequence conflict", []),
        "chain": feats.get("Chain", []),
        "secondary_structure_from_pdb": {k: feats.get(k, []) for k in ("Helix", "Beta strand", "Turn")},
        "comments": parsed["comments"],
        "note": "Positions are UniProt P43220-1 canonical numbering (463 aa). Evidence codes/PubMed ids are UniProt's, not independently re-verified.",
    }
    atomic_write_json(out_path, out)
    return out


def fetch_uniprot(force: bool = False) -> int:
    cfg = load_config()
    fx = Fetcher(cfg, force=force)
    uc = cfg["fetch"]["uniprot"]
    acc = uc["accession"]
    UNIPROT_DIR.mkdir(parents=True, exist_ok=True)
    rj = fx.get(uc["json_url"], UNIPROT_DIR / f"{acc}.json", note="UniProtKB REST entry JSON (canonical isoform P43220-1), saved untouched")
    rf = fx.get(uc["fasta_url"], UNIPROT_DIR / f"{acc}.fasta", note="UniProtKB REST canonical FASTA, saved untouched")
    if rj["status"] == "failed" or rf["status"] == "failed":
        print(f"UniProt fetch FAILED: json={rj.get('error')} fasta={rf.get('error')}", file=sys.stderr)
        return 2
    out = build_uniprot_processed(UNIPROT_DIR / f"{acc}.json", UNIPROT_DIR / f"{acc}.fasta")
    v = out["verification_vs_challenge"]
    print(f"UniProt {acc}: canonical length {v['canonical_length']}; segment {v['segment_start']}-{v['segment_end']} = {v['segment_length']} aa; "
          f"sha256 ok={v['segment_sha256_ok']}; equals archived FASTA={v['segment_equals_archived_fasta']}; json==fasta={v['uniprot_json_sequence_equals_uniprot_fasta']}")
    if not v["all_ok"]:
        print("VERIFICATION FAILED: see data/processed/structures/uniprot_P43220.json::verification_vs_challenge", file=sys.stderr)
        return 3
    return 0


# ------------------------------------------------------------------------------------------------ structures


def fetch_one_structure(fx: Fetcher, pdb_id: str, with_membrane: bool = True, with_gpcrdb: bool = True) -> dict:
    cfg = fx.cfg["fetch"]
    pid, pl = pdb_id.upper(), pdb_id.lower()
    status: dict[str, Any] = {"pdb_id": pid}
    paths.STRUCT_REF.mkdir(parents=True, exist_ok=True)
    status["cif"] = fx.get(cfg["rcsb"]["cif_url"].format(pdb_id=pid), paths.STRUCT_REF / f"{pid}.cif",
                           note=f"RCSB mmCIF for {pid}, saved untouched (never edited)")
    mdir = STRUCT_META_DIR / pid
    mdir.mkdir(parents=True, exist_ok=True)
    ent = fx.get(cfg["rcsb"]["entry_url"].format(pdb_id=pid), mdir / "entry.json", note="RCSB core/entry JSON")
    status["entry"] = ent
    ids: dict[str, list] = {"polymer": [], "nonpolymer": [], "branched": []}
    if ent["status"] != "failed":
        e = read_json(mdir / "entry.json")
        ci = e.get("rcsb_entry_container_identifiers", {})
        ids["polymer"] = ci.get("polymer_entity_ids") or []
        ids["nonpolymer"] = ci.get("non_polymer_entity_ids") or []
        ids["branched"] = ci.get("branched_entity_ids") or []
    for kind, key in (("polymer", "polymer_entity_url"), ("nonpolymer", "nonpolymer_entity_url"), ("branched", "branched_entity_url")):
        for eid in ids[kind]:
            r = fx.get(cfg["rcsb"][key].format(pdb_id=pid, entity_id=eid), mdir / f"{kind}_entity_{eid}.json",
                       note=f"RCSB core/{kind}_entity JSON")
            status[f"{kind}_entity_{eid}"] = r["status"]
    status["pdbe_sifts"] = fx.get(cfg["pdbe"]["uniprot_mapping_url"].format(pdb_id_lower=pl), PDBE_DIR / f"{pl}_uniprot_mapping.json",
                                  note="PDBe SIFTS PDB->UniProt mapping (segments), cross-check for the residue maps")["status"]
    if with_gpcrdb:
        status["gpcrdb_structure"] = fx.get(cfg["gpcrdb"]["structure_url"].format(pdb_id=pid), GPCRDB_DIR / f"{pid}_structure.json",
                                            note="GPCRdb structure annotation (state, preferred chain, ligands); entries may be absent",
                                            accept_missing=True)["status"]
    if with_membrane:
        status["opm"] = fx.get(cfg["membrane_annotations"]["opm_url"].format(pdb_id_lower=pl), MEMBRANE_DIR / f"{pid}_opm.pdb",
                               note="OPM-oriented coordinates (membrane normal along z, centre at origin, DUM atoms mark the slab); absent for some entries",
                               accept_missing=True)["status"]
        status["pdbtm"] = fx.get(cfg["membrane_annotations"]["pdbtm_url"].format(pdb_id_lower=pl), MEMBRANE_DIR / f"{pid}_pdbtm.json",
                                 note="PDBTM entry JSON (membrane normal, transformation matrix, per-residue TM annotation); absent for some entries",
                                 accept_missing=True)["status"]
    return status


def fetch_literature(fx: Fetcher) -> dict:
    """Europe PMC metadata (by PMID) and open-access full text (by PMCID). Saved untouched; failures recorded."""
    cfg = fx.cfg["fetch"]
    out: dict[str, Any] = {}
    LITERATURE_DIR.mkdir(parents=True, exist_ok=True)
    pmcids = list(cfg.get("literature_pmcids", []))
    for pmid in cfg.get("literature_pmids", []):
        dest = LITERATURE_DIR / f"PMID{pmid}_europepmc.json"
        r = fx.get(cfg["europepmc"]["search_url"].format(pmid=pmid), dest, note="Europe PMC core record for the PMID (title/DOI/PMCID)")
        out[f"PMID{pmid}"] = r["status"]
        if r["status"] != "failed":
            try:
                res = read_json(dest).get("resultList", {}).get("result", [])
                if res and res[0].get("pmcid") and res[0].get("pmcid") not in pmcids:
                    pmcids.append(res[0]["pmcid"])
            except Exception as e:  # keep going; recorded below
                out[f"PMID{pmid}_parse"] = f"{type(e).__name__}: {e}"
    for pmcid in pmcids:
        r = fx.get(cfg["europepmc"]["fulltext_url"].format(pmcid=pmcid), LITERATURE_DIR / f"{pmcid}.xml",
                   note="Europe PMC open-access full text XML (used to verify state labels / mutagenesis statements)", accept_missing=True)
        out[pmcid] = r["status"]
    for item in cfg.get("literature_html", []):  # author manuscripts / preprints not served as XML
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", item["id"])
        r = fx.get(item["url"], LITERATURE_DIR / f"{safe}.html", note=item.get("note", ""), accept_missing=True)
        out[item["id"]] = r["status"]
    return out


def fetch_peptide_panel(fx: Fetcher) -> dict:
    """UniProt precursor FASTAs used only to recognise peptide-ligand entities by alignment (never as design input)."""
    out = {}
    for acc in fx.cfg["fetch"].get("peptide_panel_uniprot", []):
        r = fx.get(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", UNIPROT_DIR / f"{acc}.fasta",
                   note="UniProtKB precursor FASTA for peptide-ligand identification by alignment (reference data only)")
        out[acc] = r["status"]
    return out


def fetch_structures(ids: Iterable[str] | None = None, force: bool = False, literature: bool = True,
                     membrane: bool = True) -> int:
    cfg = load_config()
    fx = Fetcher(cfg, force=force)
    pdb_ids = [i.upper() for i in (ids or cfg["fetch"]["audit_pdb_ids"])]
    n_fail = 0
    summary: dict[str, Any] = {}
    for pid in pdb_ids:
        st = fetch_one_structure(fx, pid, with_membrane=membrane)
        summary[pid] = st
        bad = [k for k, v in st.items() if isinstance(v, dict) and v.get("status") == "failed" and k == "cif"]
        if bad:
            n_fail += 1
        flat = {k: (v.get("status") if isinstance(v, dict) else v) for k, v in st.items() if k != "pdb_id"}
        print(pid, " ".join(f"{k}={v}" for k, v in flat.items() if not k.startswith(("polymer_entity", "nonpolymer_entity", "branched_entity"))))
    if literature:
        lit = fetch_literature(fx)
        print("literature:", " ".join(f"{k}={v}" for k, v in lit.items()))
    UNIPROT_DIR.mkdir(parents=True, exist_ok=True)
    print("peptide panel:", " ".join(f"{k}={v}" for k, v in fetch_peptide_panel(fx).items()))
    # optional/absent sources (OPM/PDBTM/GPCRdb) are recorded in fetch_log.jsonl; only a missing mmCIF is a hard failure here
    GPCRDB_DIR.mkdir(parents=True, exist_ok=True)
    gc = cfg["fetch"]["gpcrdb"]
    fx.get(gc["residues_url"], GPCRDB_DIR / "glp1r_human_residues.json",
           note="GPCRdb residue table for GLP1R (UniProt numbering + class B generic numbers + segments)")
    fx.get(gc["structure_list_url"], GPCRDB_DIR / "glp1r_human_structures.json",
           note="GPCRdb list of all GLP1R structures with state / ligand function annotations (completeness cross-check for the audit)")
    fetch_mutant_literature(fx)
    return 1 if n_fail else 0


def fetch_mutant_literature(fx: Fetcher) -> dict:
    """GPCRdb literature-curated GLP1R mutation records (each carries a PMID) + Europe PMC records of those PMIDs."""
    out: dict[str, Any] = {}
    gc = fx.cfg["fetch"]["gpcrdb"]
    dest = GPCRDB_DIR / "glp1r_human_mutants.json"
    r = fx.get(gc["mutants_url"], dest, note="GPCRdb mutation records for GLP1R curated from primary literature (PMID per record)")
    out["mutants"] = r["status"]
    if r["status"] == "failed":
        return out
    try:
        recs = read_json(dest)
        pmids = sorted({str(x.get("reference")) for x in recs if x.get("reference")})
    except Exception as e:  # recorded, not fatal
        out["parse_error"] = f"{type(e).__name__}: {e}"
        return out
    LITERATURE_DIR.mkdir(parents=True, exist_ok=True)
    for pmid in pmids:
        rr = fx.get(fx.cfg["fetch"]["europepmc"]["search_url"].format(pmid=pmid), LITERATURE_DIR / f"PMID{pmid}_europepmc.json",
                    note="Europe PMC core record for a PMID cited by GPCRdb mutation records")
        out[f"PMID{pmid}"] = rr["status"]
    return out


# ------------------------------------------------------------------------------------------------ CLI registration


def _cmd_uniprot(args: argparse.Namespace) -> int:
    return fetch_uniprot(force=args.force)


def _cmd_structures(args: argparse.Namespace) -> int:
    return fetch_structures(args.ids, force=args.force, literature=not args.no_literature, membrane=not args.no_membrane)


def register_fetch(subparsers) -> None:
    p = subparsers.add_parser("uniprot", help="fetch UniProt P43220 (JSON+FASTA), verify the 24-432 challenge segment")
    p.add_argument("--force", action="store_true", help="refetch even if a verified copy exists")
    p.set_defaults(func=_cmd_uniprot)
    p = subparsers.add_parser("structures", help="fetch GLP1R structures (mmCIF + RCSB/PDBe/OPM/PDBTM/GPCRdb metadata + literature)")
    p.add_argument("--ids", nargs="+", metavar="PDB", help="PDB ids (default: all audit ids in configs/structures.yaml)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-literature", action="store_true")
    p.add_argument("--no-membrane", action="store_true", help="skip OPM/PDBTM annotations")
    p.set_defaults(func=_cmd_structures)


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers()
    register_fetch(sp)
    ns = ap.parse_args()
    raise SystemExit(ns.func(ns) if hasattr(ns, "func") else 1)
