"""Live challenge-rule extraction, comparison and audit (`glp1r audit rules`), plus format-evidence helpers.

What lives here
  * `visible_text`, Next.js "Flight" (RSC) parsing and `extract_faqs` / `faq_markdown`: the Proteinbase challenge page ships its FAQ
    as React props (the page's "Copy Markdown" button builds its text client-side from them), long answers being lazy text chunks
    (`"$52"`) whose ids change between deployments. They are resolved here, so a redeploy does not look like a content change.
  * `extract_requirements(html_or_text)`: rule fields of the challenge page in the key layout of
    `references/challenge_03_requirements_2026-10-12.json` (+ a few additive keys). Fields that cannot be found are `None` and
    produce an `extraction_warnings` entry; nothing is defaulted to a guess.
  * `diff_requirements`, `diff_faqs`, `run_audit`, `cli_audit_rules`: compare a live snapshot with the archived requirements and
    write `references/requirements_live_<label>.json` + `reports/rules_audit.md`.
  * Evidence helpers for the molecular-format records: documented terminal-scenario sequences (`compose_scenario_sequence`),
    quote anchoring (`quote_in_text`) and a length/expression summary of the public Proteinbase table
    (`proteinbase_length_stats`).

Everything is a rule/evidence record about the *organiser's platform*; nothing here is experimental evidence about any design.
Severity levels in the diff (critical/major/info) are screening conventions, not facts.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

from . import paths
from .common import (
    CANONICAL_AA,
    atomic_write_json,
    atomic_write_text,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_now_iso,
)

# ------------------------------------------------------------------------------------------------ locations / constants

CHALLENGE_URL = "https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/glp1r"
ARCHIVED_REQUIREMENTS = paths.REFERENCES / "challenge_03_requirements_2026-10-12.json"
ARCHIVED_HTML = paths.REFERENCES / "challenge_03_glp1r_2026-10-12.html"
ARCHIVED_FASTA = paths.REFERENCES / "human_GLP1R_challenge_reference_24-432.fasta"
LIVE_ROOT = paths.REFERENCES / "live"
SOURCES_CONFIG = paths.CONFIGS / "rules_sources.yaml"
AUDIT_REPORT = paths.REPORTS / "rules_audit.md"
FETCH_REPORT_NAME = "fetch_report.json"
FETCH_REPORT_SCHEMA = "glp1r.rules.fetch_report/1"

# Metadata keys of the archived JSON that describe the *capture*, not the rules. Never diffed, never compared with the parser.
METADATA_FIELDS = frozenset({"source_url", "checked_date", "retrieval_note", "scope_note", "unverified", "snapshot",
                             "extraction_warnings", "extraction_sources"})

# Words whose first appearance (or disappearance) on the challenge page matters for the molecular-format decision.
# A screening convention: a curated early-warning list, not an exhaustive grammar of rule changes.
DEFAULT_WATCH_TERMS: tuple[str, ...] = (
    "Strep", "GFP11", "split-GFP", "methionine", "initiator", "N-terminal tag", "C-terminal tag", "signal peptide",
    "cleav", "amidat", "acetylat", "non-canonical", "noncanonical", "EC50", "potency", "efficacy", "forskolin",
    "reference agonist", "semaglutide", "tirzepatide", "exendin", "liraglutide", "dulaglutide", "HEK293", "CHO",
    "cell line", "luminescence", "biolayer", "surface plasmon", "BLI", "SPR", "immobili", "analyte", "nanodisc",
    "thermostabili", "microbinder", "minibinder", "prompt injection", "biosecurity",
)

_AOE = dt.timezone(dt.timedelta(hours=-12))  # "Anywhere on Earth" = fixed UTC-12 (no DST)

# ------------------------------------------------------------------------------------------------ HTML -> visible text


class _TextExtractor(HTMLParser):
    """One text node per line; scripts/styles/templates skipped; SVG contributes only its `<text>` labels (they are visible diagram
    captions such as "human GLP1R" / "active"). `<title>` is captured separately (Next.js streams it into the body, other pages keep
    it in <head>), so the visible text never depends on where the title element sits."""

    _SKIP = frozenset({"script", "style", "noscript", "template", "head", "math"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._svg_depth = 0
        self._svg_text_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:  # noqa: ARG002
        if tag == "title":
            self._in_title = True
        elif tag in self._SKIP:
            self._skip_depth += 1
        elif tag == "svg":
            self._svg_depth += 1
        elif tag == "text" and self._svg_depth:
            self._svg_text_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == "svg" and self._svg_depth > 0:
            self._svg_depth -= 1
        elif tag == "text" and self._svg_text_depth > 0:
            self._svg_text_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth or (self._svg_depth and not self._svg_text_depth):
            return
        s = " ".join(data.split())
        if s:
            self.lines.append(s)


def _parse_html(html: str) -> _TextExtractor:
    p = _TextExtractor()
    p.feed(html)
    p.close()
    return p


def visible_text(html: str) -> str:
    """Visible text of an HTML document, one text node per line (title excluded; see `page_title`)."""
    return "\n".join(_parse_html(html).lines)


def page_title(html: str) -> str | None:
    t = " ".join(" ".join(_parse_html(html).title_parts).split())
    return t or None


def _flat(text: str) -> str:
    """Single-line form used by the sentence-level regexes: collapses whitespace and removes the gaps that inline links leave
    before punctuation ("ANARCI ." -> "ANARCI.")."""
    t = " ".join(text.split())
    t = re.sub(r"\s+([.,;:!?)\]])", r"\1", t)
    return re.sub(r"([(\[])\s+", r"\1", t)


def normalise_text_for_hash(text: str) -> str:
    """Whitespace-normalised visible text without `<title>`-style lines ('... | Proteinbase'), so that the hash of an HTML page
    and of its archived text rendering agree and deployment churn (script chunk hashes, build ids) cannot change it."""
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln and not re.search(r"\| Proteinbase$", ln))


# ------------------------------------------------------------------------------------------------ Next.js flight (RSC) parsing

_PUSH_RE = re.compile(r"self\.__next_f\.push\(\[(\d+),(.*?)\]\)</script>", re.S)
_ROW_ID_RE = re.compile(rb"([0-9a-fA-F]+):")
_TEXT_HDR_RE = re.compile(rb"T([0-9a-fA-F]+),")
_REF_RE = re.compile(r"^\$([0-9a-fA-F]+)$")


def rsc_payload(html: str) -> str:
    """Concatenated string chunks `self.__next_f.push([1, "..."])` of a Next.js app-router page ('' if the page has none)."""
    out: list[str] = []
    for kind, body in _PUSH_RE.findall(html):
        if kind != "1":
            continue
        try:
            s = json.loads(body)
        except ValueError:
            continue
        if isinstance(s, str):
            out.append(s)
    return "".join(out)


def rsc_rows(payload: str) -> dict[str, tuple[str, str]]:
    """Parse the flight stream into {row id: ('T', text) | ('J', json-ish row)}.

    Text rows are `<hexid>:T<hexlen>,<text>` and the length counts UTF-8 *bytes* (curly quotes and '×' are multi-byte), which is why
    the stream is walked as bytes. Every other row ends at the next newline."""
    b = payload.encode("utf-8")
    pos, n = 0, len(b)
    rows: dict[str, tuple[str, str]] = {}
    while pos < n:
        m = _ROW_ID_RE.match(b, pos)
        if not m:
            nl = b.find(b"\n", pos)
            pos = n if nl < 0 else nl + 1
            continue
        rid, p = m.group(1).decode(), m.end()
        mt = _TEXT_HDR_RE.match(b, p)
        if mt:
            ln, start = int(mt.group(1), 16), mt.end()
            rows[rid] = ("T", b[start:start + ln].decode("utf-8", "replace"))
            pos = start + ln
        else:
            nl = b.find(b"\n", p)
            end = n if nl < 0 else nl
            rows[rid] = ("J", b[p:end].decode("utf-8", "replace"))
            pos = end + 1
    return rows


def _resolve_text_refs(obj: Any, rows: Mapping[str, tuple[str, str]], unresolved: list[str]) -> Any:
    """Replace `"$<hex>"` strings that point at a text row by that text (recursively); leave every other `$` token alone."""
    if isinstance(obj, str):
        m = _REF_RE.match(obj)
        if m:
            row = rows.get(m.group(1))
            if row and row[0] == "T":
                return row[1]
            unresolved.append(obj)
        return obj
    if isinstance(obj, list):
        return [_resolve_text_refs(x, rows, unresolved) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_text_refs(v, rows, unresolved) for k, v in obj.items()}
    return obj


def _json_array_after(payload: str, key: str) -> Any | None:
    i = payload.find(f'"{key}":[')
    if i < 0:
        return None
    try:
        arr, _ = json.JSONDecoder().raw_decode(payload[i + len(key) + 3:])
    except ValueError:
        return None
    return arr


def extract_rsc_props(html: str) -> dict[str, Any]:
    """Structured props embedded in the page: {'faqs': [...], 'targets': [...], 'unresolved_refs': [...]} (None where absent)."""
    payload = rsc_payload(html)
    if not payload:
        return {"faqs": None, "targets": None, "unresolved_refs": []}
    rows = rsc_rows(payload)
    unresolved: list[str] = []
    out: dict[str, Any] = {}
    for key in ("faqs", "targets"):
        arr = _json_array_after(payload, key)
        out[key] = None if arr is None else _resolve_text_refs(arr, rows, unresolved)
    out["unresolved_refs"] = sorted(set(unresolved))
    return out


def extract_faqs(html: str) -> list[dict] | None:
    """FAQ items [{'number', 'question', 'answer'}] with lazy text chunks resolved, or None if the page has no FAQ props."""
    faqs = extract_rsc_props(html)["faqs"]
    if not isinstance(faqs, list) or not faqs:
        return None
    return [{"number": f.get("number"), "question": f.get("question"), "answer": f.get("answer")} for f in faqs]


def rsc_client_references(html: str) -> list[dict]:
    """Client-component references in the flight stream: [{'row', 'module_id', 'chunks', 'export'}] (e.g. export 'CopyFaqButton',
    the component behind the page's "Copy Markdown" button; its `chunks` are the script files that define it)."""
    out: list[dict] = []
    for rid, (kind, body) in rsc_rows(rsc_payload(html)).items():
        if kind != "J" or not body.startswith("I["):
            continue
        try:
            arr = json.loads(body[1:])
        except ValueError:
            continue
        if isinstance(arr, list) and len(arr) >= 3 and isinstance(arr[1], list) and isinstance(arr[2], str):
            out.append({"row": rid, "module_id": arr[0], "chunks": [c for c in arr[1] if isinstance(c, str)], "export": arr[2]})
    return out


FAQ_MD_TITLE = "# Anthropic × Adaptyv Protein Design Competition FAQs"
FAQ_MD_INTRO = ("We recommend providing this FAQs list to your Claudes. We expect to update this document throughout the "
                "competition as more FAQs emerge.")


def faq_markdown(faqs: Sequence[Mapping[str, Any]]) -> str:
    """The text the page's "Copy Markdown" button puts on the clipboard (template read from the page's client chunk
    on 2026-10-12: title, intro, then `## ${question}\\n\\n${answer}` per item, joined by blank lines, with relative
    `](/competitions/` links made absolute)."""
    parts = [FAQ_MD_TITLE, FAQ_MD_INTRO] + [f"## {f['question']}\n\n{f['answer']}" for f in faqs]
    return "\n\n".join(parts).replace("](/competitions/", "](https://proteinbase.com/competitions/")


# ------------------------------------------------------------------------------------------------ dates / time zones


def deadline_conversions(year: int, month: int, day: int, hour: int, minute: int) -> dict[str, str]:
    """Explicit conversions of an AoE (UTC-12) deadline. America/* use the tz database, so daylight saving is applied by date
    (a fixed offset would be wrong for deadlines after the first Sunday of November)."""
    aoe = dt.datetime(year, month, day, hour, minute, tzinfo=_AOE)
    return {
        "deadline_aoe": aoe.isoformat(),
        "deadline_utc": aoe.astimezone(dt.timezone.utc).isoformat(),
        "deadline_america_chicago": aoe.astimezone(ZoneInfo("America/Chicago")).isoformat(),
        "deadline_america_new_york": aoe.astimezone(ZoneInfo("America/New_York")).isoformat(),
    }


_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}
_DEADLINE_RE = re.compile(
    r"(?P<dow>Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),? (?P<month>[A-Z][a-z]+) (?P<day>\d{1,2})"
    r"(?:, (?P<year>\d{4}))?,? (?:at )?(?P<hh>\d{1,2}):(?P<mm>\d{2}) (?:AoE|Anywhere on Earth)")
_WINDOW_RE = re.compile(r"\b(?P<m1>[A-Z][a-z]{2}) (?P<d1>\d{1,2}) [–-] (?:(?P<m2>[A-Z][a-z]{2}) )?(?P<d2>\d{1,2}), (?P<year>\d{4})\b")


def _parse_deadline(flat: str, warnings: list[str]) -> dict[str, Any]:
    empty = {"deadline_label": None, "deadline_aoe": None, "deadline_utc": None, "deadline_america_chicago": None,
             "deadline_america_new_york": None}
    ms = [m for m in _DEADLINE_RE.finditer(flat) if m.group("month") in _MONTHS]
    if not ms:
        warnings.append("deadline: no 'Weekday, Month D, HH:MM AoE' statement found")
        return empty
    keys = {(m.group("month"), m.group("day"), m.group("hh"), m.group("mm")) for m in ms}
    if len(keys) > 1:
        warnings.append(f"deadline: statements disagree: {sorted(keys)}; first one used")
    m = ms[0]
    month, day, hh, mm = _MONTHS[m.group("month")], int(m.group("day")), int(m.group("hh")), int(m.group("mm"))
    year = int(m.group("year")) if m.group("year") else None
    if year is None:  # year is not part of the sentence: take it from the "Oct 12 – 25, 2026" window, which must end on that day
        for w in _WINDOW_RE.finditer(flat):
            if (w.group("m2") or w.group("m1")) == m.group("month")[:3] and int(w.group("d2")) == day:
                year = int(w.group("year"))
                break
    if year is None:
        warnings.append("deadline: year not stated next to the deadline and no matching date window; conversions left null")
        return {**empty, "deadline_label": f"{m.group('dow')}, {m.group('month')} {day}, {hh:02d}:{mm:02d} AoE"}
    try:
        weekday = dt.date(year, month, day).strftime("%A")
    except ValueError:
        warnings.append(f"deadline: invalid calendar date {year}-{month}-{day}")
        return empty
    if weekday != m.group("dow"):
        warnings.append(f"deadline: page says {m.group('dow')} but {year}-{month:02d}-{day:02d} is a {weekday}; conversions left null")
        return {**empty, "deadline_label": f"{m.group('dow')}, {m.group('month')} {day}, {year}, {hh:02d}:{mm:02d} AoE"}
    return {"deadline_label": f"{m.group('dow')}, {m.group('month')} {day}, {year}, {hh:02d}:{mm:02d} AoE",
            **deadline_conversions(year, month, day, hh, mm)}


# ------------------------------------------------------------------------------------------------ requirement extraction


def _first(pattern: str | re.Pattern, text: str, flags: int = 0) -> re.Match | None:
    return re.search(pattern, text, flags)


def _count_term(term: str, flat: str) -> int:
    """Occurrences of a watch term: short upper-case acronyms (BLI, SPR, CHO, EC50) match as whole case-sensitive words, everything
    else as a case-insensitive substring (so 'Strep' also finds 'Streptavidin' but 'BLI' does not find 'published')."""
    if len(term) <= 5 and term.upper() == term:
        return len(re.findall(rf"\b{re.escape(term)}\b", flat))
    return len(re.findall(re.escape(term), flat, flags=re.I))


def _is_html(s: str) -> bool:
    head = s[:3000].lower()
    return "<html" in head or "<!doctype html" in head


def _split_list(s: str) -> list[str]:
    return [x.strip() for x in re.split(r",| and |/|&", s) if x.strip()]


def extract_requirements(html_or_text: str | bytes, *, source_url: str | None = None, checked_date: str | None = None,
                         retrieval_note: str | None = None, watch_terms: Iterable[str] = DEFAULT_WATCH_TERMS) -> dict[str, Any]:
    """Rule fields of a Proteinbase challenge page (HTML or its visible-text rendering).

    Same key layout as `references/challenge_03_requirements_2026-10-12.json` plus additive keys (`deadline_america_new_york`,
    `csv_ordering`, `de_novo_required`, `activation_assay`, content hashes, watch-term counts ...). Pass `bytes` to get the exact
    file hash in `page_sha256`. A field that is not stated is `None` (with an `extraction_warnings` entry), never a default."""
    warnings: list[str] = []
    raw: bytes | None
    if isinstance(html_or_text, (bytes, bytearray)):
        raw = bytes(html_or_text)
        text_in = raw.decode("utf-8", "replace")
    else:
        text_in = html_or_text
        raw = text_in.encode("utf-8") if _is_html(text_in) else None
    is_html = _is_html(text_in)
    text = visible_text(text_in) if is_html else text_in
    title = page_title(text_in) if is_html else None
    flat = _flat(text)
    req: dict[str, Any] = {"source_url": source_url, "checked_date": checked_date, "retrieval_note": retrieval_note,
                           "page_sha256": sha256_bytes(raw) if (raw is not None and is_html) else None}

    # --- identity of the page / target card
    m = _first(r"\bCHALLENGE (\d{1,2}) ", flat) or (_first(r"Challenge (\d{1,2}):", title or "") if title else None)
    req["challenge"] = f"{int(m.group(1)):02d}" if m else None
    if not m:
        warnings.append("challenge number not found")
    m = _first(r"(?P<name>(?:Human|Mouse|Cynomolgus|Rat) [A-Za-z0-9α\-]+) (?P=name) (?P<form>[A-Z][A-Za-z ]+?) UniProt reference "
               r"(?P<acc>[A-Z0-9]+(?:-\d+)?)", flat)
    if m:
        name = m.group("name")
        req["target"] = name[0].lower() + name[1:]
        req["binding_reagent_form"] = m.group("form")
        req["uniprot"] = m.group("acc")
    else:
        req["target"] = req["binding_reagent_form"] = req["uniprot"] = None
        warnings.append("target card (name / form / UniProt accession) not found")
    m = _first(r"Target residues · UniProt (\d+)[–-](\d+) / (\d+) aa", flat)
    if m:
        req["reference_uniprot_start"], req["reference_uniprot_end"], req["reference_length"] = (int(m.group(i)) for i in (1, 2, 3))
    else:
        req["reference_uniprot_start"] = req["reference_uniprot_end"] = req["reference_length"] = None
        warnings.append("target residue range not found")
    m = _first(r"Amino acid sequence Copy sequence ([A-Z]+)", flat)
    seq = m.group(1) if m else None
    req["reference_sequence_length"] = len(seq) if seq else None
    if seq and set(seq) <= CANONICAL_AA:
        req["reference_sequence_sha256"] = sha256_text(seq)  # same convention as the archived JSON: sha256 of the bare residue string
    else:
        req["reference_sequence_sha256"] = None
        warnings.append("displayed reference sequence missing or not canonical-20")
    if seq and req["reference_uniprot_start"] is not None:
        span = req["reference_uniprot_end"] - req["reference_uniprot_start"] + 1
        if not (len(seq) == req["reference_length"] == span):
            warnings.append(f"reference length inconsistent: sequence {len(seq)}, stated {req['reference_length']}, range {span}")

    # --- assay construct, tags, detergent, structure reference
    m = _first(r"Assay construct (?P<cat>[A-Za-z0-9\-]+) · (?P<desc>.+?)(?: ↗)? Recommended epitope", flat)
    req["assay_construct"] = m.group("cat") if m else None
    mt = _first(r"N-terminal (?P<n>[A-Za-z0-9\-]+)(?: tag)?, C-terminal (?P<c>[A-Za-z0-9\-]+)(?: tag)?", m.group("desc")) if m else None
    req["receptor_tags"] = {"n_terminal": mt.group("n"), "c_terminal": mt.group("c")} if mt else None
    if not (m and mt):
        warnings.append("assay construct / receptor tags not found")
    m = _first(r"supplied in (?P<d>[A-Z0-9][A-Z0-9, ]*?(?: and [A-Z0-9]+)?) detergent", flat)
    req["assay_detergents"] = _split_list(m.group("d")) if m else None
    req["undisclosed_thermostabilising_mutations"] = (
        True if _first(r"proprietary thermostabili[sz]ing mutations without listing them", flat) else None)
    req["reference_sequence_is_exact_assay_construct"] = (
        False if _first(r"sequence shown is the wild-type UniProt segment, so the construct may differ from it", flat) else None)
    m = _first(r"Structure reference (?P<pdb>[0-9A-Za-z]{4}) · Chain (?P<chain>[A-Za-z0-9]+)", flat)
    req["structure_reference"] = m.group("pdb") if m else None
    req["structure_receptor_author_chain"] = m.group("chain") if m else None
    if not m:
        warnings.append("structure reference not found")
    m = _first(r"Recommended epitope (.+?) Structure reference", flat)
    req["recommended_epitope"] = m.group(1) if m else None

    # --- objectives and what counts as success
    req["requires_binding"] = True if _first(r"has to bind", flat) else None
    req["requires_experimental_activation"] = True if _first(
        r"must be an agonist, confirmed in a functional assay, to count|has to activate it", flat) else None
    m = _first(r"This challenge consists of (\d+) main objectives", flat)
    req["objective_count"] = int(m.group(1)) if m else None
    objectives = [t for _, t in re.findall(r"^0(\d)\n([^\n]{3,60})$", text, flags=re.M)
                  if not t.endswith(".") and t != "/" and not re.match(r"Submissions (?:open|closed)", t)]
    req["objectives"] = objectives or None
    no_cond = _first(r"adds no species or pH conditions", flat)
    if no_cond:
        req["required_species_cross_reactivity"] = req["required_ph_switch"] = False
    elif objectives:
        low = [o.lower() for o in objectives]
        req["required_species_cross_reactivity"] = any(("cross" in o or "species" in o or "ortholog" in o) for o in low)
        req["required_ph_switch"] = any(("ph" in re.findall(r"[a-z]+", o) or "ph-" in o) for o in low)
    else:
        req["required_species_cross_reactivity"] = req["required_ph_switch"] = None
        warnings.append("species / pH requirements not determinable")
    m = _first(r"Activation is measured in a cell-based reporter assay on the confirmed binders\. (.+?) does not meet the second objective",
               flat)
    if m:
        d = m.group(1)
        req["activation_assay"] = {
            "cell_based": True,
            "reporter": "secreted alkaline phosphatase under a cAMP response element" if (
                _first(r"secreted alkaline phosphatase", d) and _first(r"cAMP response element", d)) else None,
            "readout": "luminescence" if _first(r"luminescence", d) else None,
            "comparators": [c for c in ("untreated cells", "reference agonist") if c in d] or None,
            "reference_agonist_named_on_page": bool(_first(
                r"reference agonist[^.]{0,80}\b(GLP-1|semaglutide|exendin|liraglutide|tirzepatide|dulaglutide)", d, re.I)),
            "text_sha256": sha256_text(d),
        }
    else:
        req["activation_assay"] = None
        warnings.append("activation-assay paragraph not found")

    # --- design rules (card + FAQ; both are read and must agree)
    card = _first(r"\bLength (\d+)[–-](\d+) amino acids", flat)
    faq = _first(r"minimum length is (\d+) amino acids and the maximum length is (\d+) amino acids", flat)
    pick = faq or card
    req["single_chain_protein_length_min"] = int(pick.group(1)) if pick else None
    req["single_chain_protein_length_max"] = int(pick.group(2)) if pick else None
    if card and faq and card.groups() != faq.groups():
        warnings.append(f"length limits differ between card {card.groups()} and FAQ {faq.groups()}")
    if not pick:
        warnings.append("single-chain length limits not found")
    tc = _first(r"Designs per participant Up to (\d+) for Track 1, up to (\d+) for Tracks 2 and 3", flat)
    tf = _first(r"track 1, you should submit at least (\d+) designs and at most (\d+) designs\. If you are part of tracks 2 or 3, "
                r"you should submit at most (\d+) designs", flat)
    req["track_1_submission_min"] = int(tf.group(1)) if tf else None
    req["track_1_submission_max"] = int(tf.group(2)) if tf else (int(tc.group(1)) if tc else None)
    req["track_2_3_submission_max"] = int(tf.group(3)) if tf else (int(tc.group(2)) if tc else None)
    if tc and tf and (int(tc.group(1)), int(tc.group(2))) != (int(tf.group(2)), int(tf.group(3))):
        warnings.append("track limits differ between the card and FAQ 4")
    if not (tc or tf):
        warnings.append("track submission limits not found")
    m = _first(r"following columns:(.*?)(?: We encourage|$)", flat)
    cols = re.findall(r"\b(name|sequence|molecule_class):", m.group(1)) if m else []
    req["csv_columns"] = list(dict.fromkeys(cols)) or None
    m = _first(r"molecule_class: one of ((?:[“\"][a-z_]+[”\"](?:, )?)+)", flat)
    req["molecule_class_values"] = re.findall(r"[“\"]([a-z_]+)[”\"]", m.group(1)) if m else None
    if not req["csv_columns"] or not req["molecule_class_values"]:
        warnings.append("csv columns / molecule_class values not found")
    req["csv_ordering"] = "best_first" if _first(r"ordered by how you would rank your molecules \(top row higher\)", flat) else None
    req["known_binder_redesign_allowed"] = False if _first(r"You may not take an existing binder and modify it", flat) else None
    req["de_novo_required"] = True if _first(r"De novo designs only|must be de novo and zero-shot", flat) else None
    req["designs_must_be_unique"] = True if _first(r"They must also be unique", flat) else None
    req["prompt_injection_disqualification"] = True if _first(
        r"embedded instructions or prompt injection may be deemed grounds for disqualification", flat) else None
    m = _first(r"Protein minibinders: Proteins consisting of between (\d+) and (\d+) amino acids \(inclusive\) "
               r"Large protein binders: Proteins consisting of >(\d+) amino acids "
               r"Protein microbinders: Proteins consisting of <(\d+) amino acids", flat)
    req["size_categories"] = ({"minibinder_min": int(m.group(1)), "minibinder_max": int(m.group(2)),
                               "large_binder_above": int(m.group(3)), "microbinder_below": int(m.group(4))} if m else None)
    m = _first(r"their top (\d+) designs that pass filtering will be screened", flat)
    req["track_1_top_n_screened"] = int(m.group(1)) if m else None
    m = _first(r"we expect to screen ~(\d+) designs", flat)
    req["expected_designs_screened_per_problem"] = int(m.group(1)) if m else None

    # --- timeline
    req.update(_parse_deadline(flat, warnings))
    m = _first(r"CHALLENGE \d+ (Submissions (?:open|closed))", flat)
    req["submissions_status"] = m.group(1) if m else None
    m = _first(r"Timeline ([A-Z][a-z]{2} \d{1,2} [–-] (?:[A-Z][a-z]{2} )?\d{1,2}, \d{4})", flat)
    req["challenge_window_text"] = m.group(1) if m else None

    # --- what the page leaves unstated (page-derived: an item drops out the moment the page starts stating it)
    unverified: list[str] = []
    if not _first(r"Strep|tag(?:s)? (?:is|are|will be) (?:added|appended)|appended to (?:each|every|your)", flat):
        unverified.append("candidate expression tags")
    if not _first(r"methionine|initiator|cleav|signal peptide|N-terminal Met", flat):
        unverified.append("candidate terminal processing")
    if not _first(r"HEK ?293|CHO\b|cell line|stable (?:cell|line)", flat):
        unverified.append("cell-line receptor construct sequence")
    if not _first(r"\b\d+(?:\.\d+)? ?(?:nM|µM|uM|pM|mM)\b", flat):
        unverified.append("assay concentration schedule")
    if not (req["activation_assay"] or {}).get("reference_agonist_named_on_page"):
        unverified.append("reference agonist identity")
    unverified.append("participant track")  # depends on the user's registration, never on the page
    req["unverified"] = unverified

    # --- content fingerprints (immune to deployment churn) and early-warning counts
    # order-insensitive (sorted lines): Next.js streaming may emit hidden fragments in a different order on each request.
    req["visible_text_sha256"] = (sha256_text("\n".join(sorted(normalise_text_for_hash(text).splitlines()))) if is_html else None)
    faqs = extract_faqs(text_in) if is_html else None
    req["faq_count"] = len(faqs) if faqs else None
    req["faq_sha256"] = sha256_text(faq_markdown(faqs)) if faqs else None
    req["watch_terms"] = {t: n for t in watch_terms if (n := _count_term(t, flat))}
    if is_html:
        props = extract_rsc_props(text_in)
        tg = props.get("targets")
        if isinstance(tg, list) and tg and seq and tg[0].get("sequence") != seq:
            warnings.append("target sequence in page props differs from the sequence shown in the DOM")
        if props.get("unresolved_refs"):
            warnings.append(f"unresolved flight references: {props['unresolved_refs']}")
    req["extraction_warnings"] = warnings
    return req


# ------------------------------------------------------------------------------------------------ diffing

# Severity is a screening convention: "critical" = changes whether a candidate is eligible / correctly formatted,
# "major" = changes how the assay or reagent must be modelled, "info" = capture bookkeeping.
CRITICAL_FIELDS = frozenset({
    "reference_uniprot_start", "reference_uniprot_end", "reference_length", "reference_sequence_sha256", "reference_sequence_length",
    "uniprot", "single_chain_protein_length_min", "single_chain_protein_length_max", "track_1_submission_min",
    "track_1_submission_max", "track_2_3_submission_max", "csv_columns", "csv_ordering", "molecule_class_values",
    "known_binder_redesign_allowed", "de_novo_required", "designs_must_be_unique", "requires_binding",
    "requires_experimental_activation", "required_species_cross_reactivity", "required_ph_switch", "deadline_aoe", "deadline_utc",
    "deadline_america_chicago", "deadline_america_new_york", "deadline_label", "size_categories", "track_1_top_n_screened",
    "prompt_injection_disqualification"})
INFO_FIELDS = frozenset({"page_sha256", "expected_designs_screened_per_problem"})
IGNORED_FIELDS = METADATA_FIELDS
_SET_FIELDS = frozenset({"molecule_class_values", "assay_detergents"})  # order carries no meaning there


def severity_for(field: str, kind: str = "changed") -> str:
    if field in INFO_FIELDS:
        return "info"
    if field in CRITICAL_FIELDS:
        return "critical"
    if kind == "added" and field not in CRITICAL_FIELDS:
        return "info"
    return "major"


def _canon(field: str, v: Any) -> Any:
    if field in _SET_FIELDS and isinstance(v, list):
        return sorted(v)
    return v


def diff_requirements(archived: Mapping[str, Any], live: Mapping[str, Any], *, ignore: Iterable[str] = IGNORED_FIELDS) -> list[dict]:
    """Field-level differences [{'field','archived','live','kind','severity'}] (kind: changed | added | removed).

    `added` = only the live extraction has the field; `removed` = the archived record has it and the live page no longer yields it
    (a layout change that must be looked at, hence at least `major`). A `None` on one side and a value on the other is `changed`."""
    skip = set(ignore)
    out: list[dict] = []
    for f in sorted(set(archived) | set(live)):
        if f in skip:
            continue
        in_a, in_l = f in archived, f in live
        if in_a and in_l:
            if _canon(f, archived[f]) == _canon(f, live[f]):
                continue
            kind = "changed"
        else:
            kind = "added" if in_l else "removed"
        sev = severity_for(f, kind)
        if kind == "removed" and sev == "info":
            sev = "major"
        out.append({"field": f, "archived": archived.get(f), "live": live.get(f), "kind": kind, "severity": sev})
    return out


def diff_faqs(archived: Sequence[Mapping] | None, live: Sequence[Mapping] | None) -> list[dict]:
    """Per-item FAQ differences keyed by question text (so renumbering alone is reported as `renumbered`, not as a content change)."""
    if archived is None or live is None:
        return [{"kind": "unavailable", "detail": "FAQ props could not be parsed from "
                 + ("the archived page" if archived is None else "the live page")}]
    a = {f["question"]: f for f in archived}
    b = {f["question"]: f for f in live}
    out: list[dict] = []
    for q, f in a.items():
        if q not in b:
            out.append({"kind": "removed", "number": f.get("number"), "question": q, "archived_answer": f["answer"], "live_answer": None})
        elif f["answer"] != b[q]["answer"]:
            out.append({"kind": "changed", "number": b[q].get("number"), "question": q, "archived_answer": f["answer"],
                        "live_answer": b[q]["answer"],
                        "diff": text_diff_excerpt(f["answer"], b[q]["answer"], max_lines=30)})
        elif f.get("number") != b[q].get("number"):
            out.append({"kind": "renumbered", "question": q, "archived_number": f.get("number"), "live_number": b[q].get("number")})
    for q, f in b.items():
        if q not in a:
            out.append({"kind": "added", "number": f.get("number"), "question": q, "archived_answer": None, "live_answer": f["answer"]})
    return out


def text_diff_excerpt(a: str, b: str, max_lines: int = 40) -> list[str]:
    """Unified diff (changed lines only, no hunks headers) of two texts, truncated to `max_lines`."""
    d = [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
         if not ln.startswith(("---", "+++", "@@"))]
    return d[:max_lines] + ([f"... ({len(d) - max_lines} more changed lines)"] if len(d) > max_lines else [])


# ------------------------------------------------------------------------------------------------ snapshots / audit


def snapshot_report(snapshot_dir: Path) -> dict:
    p = Path(snapshot_dir) / FETCH_REPORT_NAME
    if not p.exists():
        raise FileNotFoundError(f"{p}: no fetch report (run `glp1r fetch rules` first)")
    rep = read_json(p)
    if rep.get("schema") != FETCH_REPORT_SCHEMA:
        raise ValueError(f"{p}: unexpected schema {rep.get('schema')!r}")
    return rep


def list_snapshots(root: Path = LIVE_ROOT) -> list[tuple[str, Path]]:
    """[(started_utc, dir)] of all snapshot directories under `root`, oldest first."""
    out = []
    if Path(root).is_dir():
        for d in sorted(Path(root).iterdir()):
            f = d / FETCH_REPORT_NAME
            if d.is_dir() and f.exists():
                try:
                    out.append((str(read_json(f).get("started_utc", "")), d))
                except Exception:  # unreadable report: not a usable snapshot
                    continue
    return sorted(out)


def newest_snapshot(root: Path = LIVE_ROOT) -> Path | None:
    snaps = list_snapshots(root)
    return snaps[-1][1] if snaps else None


def compare_snapshots(current: Mapping, previous: Mapping | None) -> list[dict]:
    """Sources whose content fingerprint changed since the previous snapshot (new sources and new failures are listed too)."""
    if previous is None:
        return []
    prev = {s["name"]: s for s in previous.get("sources", [])}
    out = []
    for s in current.get("sources", []):
        p = prev.get(s["name"])
        if p is None:
            out.append({"name": s["name"], "change": "new_source", "volatile": bool(s.get("volatile"))})
        elif bool(p.get("ok")) != bool(s.get("ok")):
            out.append({"name": s["name"], "change": "fetch_status_changed", "was_ok": bool(p.get("ok")), "now_ok": bool(s.get("ok")),
                        "volatile": bool(s.get("volatile"))})
        elif s.get("ok") and p.get("content_fingerprint") != s.get("content_fingerprint"):
            out.append({"name": s["name"], "change": "content_changed", "volatile": bool(s.get("volatile")),
                        "previous_content_fingerprint": p.get("content_fingerprint"), "content_fingerprint": s.get("content_fingerprint")})
    return out


def _consistency(archived_json: Mapping, extracted: Mapping) -> list[dict]:
    """Archived-JSON fields that the parser cannot reproduce from the *archived* page (a parser or archive error, not a rule change)."""
    bad = []
    for k, v in archived_json.items():
        if k in METADATA_FIELDS or k == "page_sha256":
            continue
        if _canon(k, v) != _canon(k, extracted.get(k)):
            bad.append({"field": k, "archived_json": v, "parser_on_archived_page": extracted.get(k)})
    return bad


def run_audit(snapshot_dir: Path, *, archived_json: Path = ARCHIVED_REQUIREMENTS, archived_html: Path = ARCHIVED_HTML,
              references_dir: Path = paths.REFERENCES, report_path: Path = AUDIT_REPORT, write: bool = True,
              live_root: Path = LIVE_ROOT, watch_terms: Iterable[str] = DEFAULT_WATCH_TERMS) -> dict:
    """Compare the challenge page of `snapshot_dir` with the archived requirements; optionally write the two outputs."""
    snapshot_dir = Path(snapshot_dir)
    rep = snapshot_report(snapshot_dir)
    primary = next((s for s in rep["sources"] if s.get("primary")), None)
    result: dict[str, Any] = {"generated_utc": utc_now_iso(), "snapshot_dir": str(snapshot_dir), "snapshot_label": snapshot_dir.name,
                              "fetch_started_utc": rep.get("started_utc"), "fetch_report_sha256": sha256_file(snapshot_dir / FETCH_REPORT_NAME)}
    arch = read_json(archived_json)
    arch_bytes = Path(archived_html).read_bytes()
    arch_extracted = extract_requirements(arch_bytes, source_url=arch.get("source_url"), watch_terms=watch_terms)
    result["archived"] = {"json": str(archived_json), "json_sha256": sha256_file(archived_json), "html": str(archived_html),
                          "html_sha256": sha256_bytes(arch_bytes), "recorded_page_sha256": arch.get("page_sha256")}
    result["parser_consistency"] = {"archived_html_hash_matches_json": sha256_bytes(arch_bytes) == arch.get("page_sha256"),
                                    "fields_not_reproduced": _consistency(arch, arch_extracted)}
    live: dict | None = None
    if primary and primary.get("ok"):
        raw = (snapshot_dir / primary["raw_path"]).read_bytes()
        live = extract_requirements(raw, source_url=primary.get("final_url") or primary["url"], checked_date=rep.get("label_date"),
                                    retrieval_note=f"Fetched by glp1r fetch rules at {primary['retrieved_utc']} (plain GET, default client "
                                                   "identity); raw HTML, extracted text and fetch report archived in the snapshot.",
                                    watch_terms=watch_terms)
        live["snapshot"] = {"dir": str(snapshot_dir), "label_date": rep.get("label_date"), "retrieved_utc": primary["retrieved_utc"],
                            "raw_path": primary["raw_path"], "fetch_report_sha256": result["fetch_report_sha256"]}
        baseline = {**{k: v for k, v in arch_extracted.items() if k not in arch}, **arch}  # archived JSON wins; parser fills added keys
        result["requirement_diffs"] = diff_requirements(baseline, live)
        result["faq_diffs"] = diff_faqs(extract_faqs(arch_bytes.decode("utf-8", "replace")), extract_faqs(raw.decode("utf-8", "replace")))
        result["text_diff"] = text_diff_excerpt(normalise_text_for_hash(visible_text(arch_bytes.decode("utf-8", "replace"))),
                                                normalise_text_for_hash(visible_text(raw.decode("utf-8", "replace"))), max_lines=60)
        result["live_extraction_warnings"] = live["extraction_warnings"]
        result["archived_extraction_warnings"] = arch_extracted["extraction_warnings"]
    else:
        result.update({"requirement_diffs": None, "faq_diffs": None, "text_diff": None})
    result["sources"] = rep["sources"]
    result["derived"] = rep.get("derived", [])
    result["failures"] = rep.get("failures", [])
    result["faq_link_coverage"] = rep.get("faq_link_coverage")
    snaps = list_snapshots(live_root)
    cur_i = next((i for i, (_, d) in enumerate(snaps) if d.resolve() == snapshot_dir.resolve()), None)
    previous = read_json(snaps[cur_i - 1][1] / FETCH_REPORT_NAME) if cur_i else None  # the snapshot just before this one, if any
    result["source_changes_vs_previous_snapshot"] = compare_snapshots(rep, previous) if previous else None
    sev = {"critical": 0, "major": 0, "info": 0}
    for d in result["requirement_diffs"] or []:
        sev[d["severity"]] += 1
    faq_changes = [d for d in (result["faq_diffs"] or []) if d["kind"] in ("added", "removed", "changed", "unavailable")]
    sev["major"] += len(faq_changes)
    unexpected = [f for f in result["failures"] if f.get("required") and not f.get("expected")]
    consistent = not result["parser_consistency"]["fields_not_reproduced"]
    if live is None or unexpected:
        status, code = "fetch_incomplete", 4
    elif sev["critical"] or sev["major"] or not consistent:
        status, code = "changes_detected", 3
    else:
        status, code = "no_rule_change", 0
    result["verdict"] = {"status": status, "exit_code": code, "differences": sev, "required_sources_failed": [f["name"] for f in unexpected]}
    if write:
        label = snapshot_dir.name
        if live is not None:
            out = Path(references_dir) / f"requirements_live_{label}.json"
            atomic_write_json(out, live)
            result["requirements_live_path"] = str(out)
            result["requirements_live_sha256"] = sha256_file(out)
        atomic_write_text(report_path, render_audit_markdown(result))
        atomic_write_json(Path(snapshot_dir) / "audit_result.json", {k: v for k, v in result.items() if k != "sources"})
    return result


def latest_requirements(references_dir: Path = paths.REFERENCES) -> tuple[dict, Path, bool]:
    """(requirements, path, is_live): the newest `requirements_live_*.json` by snapshot retrieval time, else the archived JSON.
    Export / validation code should call this and refuse to treat an archived fallback as a fresh check."""
    best: tuple[str, Path] | None = None
    for f in Path(references_dir).glob("requirements_live_*.json"):
        try:
            ts = str(read_json(f).get("snapshot", {}).get("retrieved_utc", ""))
        except Exception:
            continue
        if best is None or (ts, f.name) > (best[0], best[1].name):  # second-resolution times: ties resolved by name (_r02 > base)
            best = (ts, f)
    if best:
        return read_json(best[1]), best[1], True
    return read_json(ARCHIVED_REQUIREMENTS), ARCHIVED_REQUIREMENTS, False


def _cell(v: Any, n: int = 120) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    s = s.replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def render_audit_markdown(r: Mapping[str, Any]) -> str:
    v = r["verdict"]
    L = [f"# Rules audit: live challenge rules vs archived snapshot (generated {r['generated_utc']})", "",
         "Machine-written by `glp1r audit rules` (`glp1r_design.rules.run_audit`). Rule records only: nothing here is experimental evidence "
         "about any design. Severities are screening conventions (critical = eligibility/format, major = assay/reagent modelling, "
         "info = capture bookkeeping).", "",
         f"* Snapshot: `{r['snapshot_dir']}` (fetch started {r['fetch_started_utc']}, report sha256 `{r['fetch_report_sha256']}`)",
         f"* Archived baseline: `{r['archived']['json']}` (sha256 `{r['archived']['json_sha256']}`) and `{r['archived']['html']}` "
         f"(sha256 `{r['archived']['html_sha256']}`)",
         f"* **Verdict: `{v['status']}`** (exit code {v['exit_code']}); differences: critical {v['differences']['critical']}, "
         f"major {v['differences']['major']}, info {v['differences']['info']}", ""]
    pc = r["parser_consistency"]
    L += ["## Parser vs archived JSON (on the archived page)", "",
          f"* archived HTML sha256 equals the hash recorded in the archived JSON: **{pc['archived_html_hash_matches_json']}**",
          f"* archived-JSON fields the parser does not reproduce from the archived page: **{len(pc['fields_not_reproduced'])}**"]
    for b in pc["fields_not_reproduced"]:
        L.append(f"  * `{b['field']}`: archived `{_cell(b['archived_json'])}` vs parser `{_cell(b['parser_on_archived_page'])}`")
    L.append("")
    L += ["## Requirement differences (archived -> live)", ""]
    diffs = r.get("requirement_diffs")
    if diffs is None:
        L += ["**Not computed: the live challenge page could not be fetched.**", ""]
    elif not diffs:
        L += ["No differences in any rule field.", ""]
    else:
        L += ["| field | kind | archived | live | severity |", "|---|---|---|---|---|"]
        for d in diffs:
            L.append(f"| `{d['field']}` | {d['kind']} | {_cell(d['archived'])} | {_cell(d['live'])} | {d['severity']} |")
        L.append("")
    L += ["## FAQ changes", ""]
    fd = r.get("faq_diffs")
    if fd is None:
        L += ["Not computed (live page unavailable).", ""]
    elif not fd:
        L += ["No FAQ item added, removed, renumbered or reworded (20 items compared by question text, lazy text chunks resolved).", ""]
    else:
        for d in fd:
            L.append(f"* **{d['kind']}** FAQ {d.get('number', '?')}: {d.get('question', d.get('detail'))}")
            for ln in d.get("diff", [])[:12]:
                L.append(f"  * `{_cell(ln, 200)}`")
        L.append("")
    td = r.get("text_diff")
    L += ["## Visible-text diff of the challenge page (normalised; empty = identical)", ""]
    L += (["```", *td, "```", ""] if td else ["No change in visible text. Raw HTML differs only by deployment id / script-chunk hashes "
                                              "(`page_sha256` is therefore not a content signal).", ""])
    ch = r.get("source_changes_vs_previous_snapshot")
    L += ["## Other sources changed since the previous snapshot", ""]
    if ch is None:
        L += ["No earlier snapshot to compare with (this is the first one).", ""]
    elif not ch:
        L += ["No source changed.", ""]
    else:
        for c in ch:
            L.append(f"* `{c['name']}`: {c['change']}" + (" (volatile source: counters/dates expected to move)" if c.get("volatile") else ""))
        L.append("")
    L += ["## Warnings from the extractor", ""]
    w = (r.get("live_extraction_warnings") or []) + [f"(archived page) {x}" for x in r.get("archived_extraction_warnings") or []]
    L += ([f"* {x}" for x in w] + [""]) if w else ["None.", ""]
    L += ["## Failures", ""]
    if r["failures"]:
        L += ["| source | URL | HTTP | reason | required | expected |", "|---|---|---|---|---|---|"]
        for f in r["failures"]:
            L.append(f"| `{f['name']}` | {f['url']} | {f.get('http_status')} | {_cell(f.get('reason'), 160)} | {bool(f.get('required'))} | "
                     f"{f.get('expected') or False} |")
        L += ["", "An *expected* failure is a recorded access block (e.g. a bot-challenge page); it is not retried with a different client "
              "identity and is never replaced by a guess.", ""]
    else:
        L += ["None.", ""]
    L += ["## Sources fetched", "", "| name | HTTP | bytes | sha256 (raw bytes) | retrieved (UTC) | URL |", "|---|---|---|---|---|---|"]
    for s in r["sources"]:
        L.append(f"| `{s['name']}` | {s.get('http_status')}{'' if s.get('ok') else ' (FAILED)'} | {s.get('size_bytes')} | "
                 f"`{s.get('sha256')}` | {s.get('retrieved_utc')} | {s['url']} |")
    L.append("")
    if r.get("derived"):
        L += ["## Derived artefacts", "", "| name | sha256 | derived from | method |", "|---|---|---|---|"]
        for d in r["derived"]:
            L.append(f"| `{d['name']}` | `{d.get('sha256')}` | `{d.get('derived_from')}` | {_cell(d.get('method'), 200)} |")
        L.append("")
    cov = r.get("faq_link_coverage")
    if cov:
        L += ["## FAQ links not snapshotted", ""]
        unc = cov.get("not_snapshotted", [])
        L += ([f"* {u['url']}: {u['reason']}" for u in unc] + [""]) if unc else ["None: every link in the FAQ is a snapshotted source or "
                                                                                 "a documented exclusion.", ""]
    if r.get("requirements_live_path"):
        L += ["## Outputs", "", f"* `{r['requirements_live_path']}` (sha256 `{r['requirements_live_sha256']}`)", ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ CLI


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--offline", action="store_true", help="no network: audit the newest local snapshot (or --snapshot-dir)")
    p.add_argument("--snapshot-dir", default=None, help="snapshot directory to audit (offline mode); default newest under --live-root")
    p.add_argument("--live-root", default=str(LIVE_ROOT))
    p.add_argument("--date", default=None, help="snapshot label date for a new fetch (default: today, US Eastern)")
    p.add_argument("--config", default=str(SOURCES_CONFIG))
    p.add_argument("--report", default=str(AUDIT_REPORT), help="markdown report path")
    p.add_argument("--references-dir", default=str(paths.REFERENCES), help="where requirements_live_<label>.json is written")
    p.add_argument("--no-write", action="store_true", help="compute and print the verdict only")


def cli_audit_rules(args: argparse.Namespace) -> int:
    """`glp1r audit rules`: fetch (unless --offline) and compare with the archived requirements.

    The `audit` subparser in audit.py defines no options, so on that route the defaults below apply (online); set
    GLP1R_RULES_OFFLINE=1 for an offline audit of the newest snapshot there. All options work with `python -m glp1r_design.rules`.
    Exit codes: 0 no rule change; 3 differences found; 4 a required source could not be fetched; 1 error."""
    import os

    live_root = Path(getattr(args, "live_root", None) or LIVE_ROOT)
    offline = bool(getattr(args, "offline", False)) or os.environ.get("GLP1R_RULES_OFFLINE") == "1"
    try:
        if offline:
            snap = Path(args.snapshot_dir) if getattr(args, "snapshot_dir", None) else newest_snapshot(live_root)
            if snap is None:
                print(f"glp1r audit rules --offline: no snapshot under {live_root}; run `glp1r fetch rules` first", file=sys.stderr)
                return 1
        else:
            from . import fetch_rules

            rep = fetch_rules.fetch_all(out_root=live_root, label_date=getattr(args, "date", None),
                                        config_path=Path(getattr(args, "config", None) or SOURCES_CONFIG))
            snap = Path(rep["snapshot_dir"])
        res = run_audit(snap, live_root=live_root, report_path=Path(getattr(args, "report", None) or AUDIT_REPORT),
                        references_dir=Path(getattr(args, "references_dir", None) or paths.REFERENCES),
                        write=not getattr(args, "no_write", False))
    except Exception as e:  # report, do not paper over
        print(f"glp1r audit rules: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    v = res["verdict"]
    print(f"rules audit: {v['status']} (critical {v['differences']['critical']}, major {v['differences']['major']}, "
          f"info {v['differences']['info']}); snapshot {snap}; failures {len(res['failures'])}")
    return int(v["exit_code"])


# ------------------------------------------------------------------------------------------------ format-evidence helpers

#: Tail appended by Adaptyv to every standard-platform binder (C-terminus, default). Source: Adaptyv documentation page
#: "Construct & Tag Design" and "Reading Binding Characterization Results" (snapshotted under references/live). Whether Challenge 3
#: uses it is unconfirmed; it is modelled as an alternative, not assumed.
ADAPTYV_C_TERMINAL_TAIL = "GGGSGGGSRDHMVLHEYVNAAGITGGGSGGGSGGSAWSHPQFEKGGGSGGGSGGSAWSHPQFEK"

SCENARIOS: dict[str, dict[str, Any]] = {
    "mature": {"n_add": "", "c_add": "", "status": "reference (idealised free termini); not a documented tested form"},
    "met_extended": {"n_add": "M", "c_add": "", "status": "inferred: platform must supply a start codon (see reports/format_evidence.md)"},
    "tag_adaptyv_cterm": {"n_add": "", "c_add": ADAPTYV_C_TERMINAL_TAIL,
                          "status": "documented for the standard Adaptyv binding platform; unconfirmed for Challenge 3"},
    "tag_adaptyv_cterm_met": {"n_add": "M", "c_add": ADAPTYV_C_TERMINAL_TAIL,
                              "status": "combination of the two uncertain factors (inferred Met + documented standard tail)"},
}


def compose_scenario_sequence(design_sequence: str, scenario: str) -> dict[str, Any]:
    """Full modelled chain for a terminal scenario. The design itself is never altered; only declared additions are applied.

    A design that already starts with Met gets a `design_starts_with_met` warning in the Met scenarios: whether the platform would
    then add a second Met is unknown, so this function neither de-duplicates nor assumes it."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown terminal scenario {scenario!r}; known: {sorted(SCENARIOS)}")
    seq = design_sequence.strip()
    bad = sorted(set(seq) - CANONICAL_AA)
    if not seq or bad:
        raise ValueError(f"design sequence must be non-empty canonical-20; offending: {''.join(bad) or 'empty'}")
    s = SCENARIOS[scenario]
    warns = ["design_starts_with_met"] if (s["n_add"] and seq.startswith("M")) else []
    return {"scenario": scenario, "sequence": s["n_add"] + seq + s["c_add"], "n_term_added": s["n_add"], "c_term_added": s["c_add"],
            "design_length": len(seq), "design_span_1based": (len(s["n_add"]) + 1, len(s["n_add"]) + len(seq)), "warnings": warns,
            "scenario_status": s["status"]}


def normalise_for_quote(s: str) -> str:
    """Quote matching form: NFKC-free but typography-tolerant (curly vs straight quotes/dashes, whitespace, markdown emphasis)."""
    t = (s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
         .replace("\u00a0", " ").replace("*", "").replace("`", ""))
    return " ".join(t.split()).lower()


def quote_in_text(quote: str, text: str) -> bool:
    """True if `quote` occurs verbatim (modulo typography/whitespace) in `text`. Used to keep evidence anchored in saved snapshots."""
    q = normalise_for_quote(quote)
    return bool(q) and q in normalise_for_quote(text)


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion (95% by default); None when n == 0."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


LENGTH_BINS: tuple[tuple[int, int], ...] = ((10, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 80), (81, 100), (101, 150), (151, 400))


def _median(xs: Sequence[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    n = len(s)
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def proteinbase_length_stats(csv_path: str | Path, *, bins: Sequence[tuple[int, int]] = LENGTH_BINS) -> dict[str, Any]:
    """Expression calls, initiator-Met frequency and split-GFP yield by sequence length in the public Proteinbase table.

    Counting rules (data-integrity conventions): only `type == experimental, metric == expressed` evaluations form an expression call;
    a protein without one (or with unparseable evaluations) is excluded from every denominator and counted separately, never as
    "not expressed". A protein is `expressed` if any replicate call is true; discordant replicate calls are counted. Yields are
    `expression-yield` values in ug/ml. Not a random sample of designs and not a statement about GPCR targets or about Challenge 3."""
    import csv

    csv.field_size_limit(1 << 27)
    rows = []
    n_total = n_unparseable = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        for rec in csv.DictReader(fh):
            n_total += 1
            seq = (rec.get("sequence") or "").strip()
            try:
                ev = json.loads(rec.get("evaluations") or "[]")
            except ValueError:
                n_unparseable += 1
                ev = None
            calls = yields = None
            if ev is not None:
                calls = [e.get("value") is True or str(e.get("value")).lower() == "true"
                         for e in ev if e.get("type") == "experimental" and e.get("metric") == "expressed"]
                yields = [float(e["value"]) for e in ev if e.get("metric") == "expression-yield"
                          and isinstance(e.get("value"), (int, float)) and not isinstance(e.get("value"), bool)]
            rows.append((len(seq), seq.startswith("M"), calls, yields))
    out_bins = []
    for lo, hi in bins:
        sel = [r for r in rows if lo <= r[0] <= hi]
        with_call = [r for r in sel if r[2]]
        expr = [r for r in with_call if any(r[2])]
        discordant = [r for r in with_call if any(r[2]) and not all(r[2])]
        ys = [y for r in sel if r[3] for y in [sum(r[3]) / len(r[3])]]
        ci = wilson_interval(len(expr), len(with_call))
        out_bins.append({
            "length_min": lo, "length_max": hi, "n_proteins": len(sel), "n_with_expression_call": len(with_call),
            "n_expressed_any_replicate": len(expr),
            "expressed_fraction": (len(expr) / len(with_call)) if with_call else None,
            "expressed_fraction_wilson95": list(ci) if ci else None, "n_discordant_replicate_calls": len(discordant),
            "n_starting_with_M": sum(1 for r in sel if r[1]), "fraction_starting_with_M": (sum(1 for r in sel if r[1]) / len(sel)) if sel else None,
            "n_with_yield": len(ys), "yield_ug_per_ml_median": _median(ys), "yield_ug_per_ml_min": min(ys) if ys else None,
            "yield_ug_per_ml_max": max(ys) if ys else None})
    short = [r for r in rows if r[0] <= 50 and r[2]]
    by_m = {}
    for flag in (True, False):
        g = [r for r in short if r[1] == flag]
        by_m["starts_with_M" if flag else "not_starting_with_M"] = {
            "n_with_expression_call": len(g), "n_expressed_any_replicate": sum(1 for r in g if any(r[2]))}
    return {"n_rows": n_total, "n_unparseable_evaluations": n_unparseable,
            "n_without_expression_call": sum(1 for r in rows if not r[2]),
            "length_min": min((r[0] for r in rows), default=None), "length_max": max((r[0] for r in rows), default=None),
            "by_length": out_bins, "designs_up_to_50_aa_by_initial_residue": by_m,
            "overall_fraction_starting_with_M": (sum(1 for r in rows if r[1]) / len(rows)) if rows else None,
            "counting_rules": "see proteinbase_length_stats docstring"}


# ------------------------------------------------------------------------------------------------ evidence catalogue -> records

FORMAT_DIR = paths.CONFIGS / "format_decisions"
CATALOG_PATH = FORMAT_DIR / "_evidence_catalog.yaml"
SPECS_PATH = FORMAT_DIR / "_family_specs.yaml"
RECORD_SCHEMA = "glp1r.format_decision/1"
STATUSES = ("documented", "inferred", "unknown")
SCOPES = ("challenge_03", "adaptyv_standard_platform", "reagent", "general_biochemistry", "native_glp1", "organiser_rules", "public_data")
TIERS = ("primary", "secondary", "derived")
TERMINUS_VALUES = ("confirmed", "plausible", "unresolved", "incompatible")
BRANCH_VALUES = ("documented_compatible", "exploratory_format_unresolved", "retire")
REQUIRED_RECORD_FIELDS = ("family", "expected_tested_form", "terminal_chemistry", "tags_fusions", "processing_source",
                          "cleavage_assumptions", "modeled_alternatives", "evidence", "terminus_compatibility", "branch_decision",
                          "rationale", "sensitivity_plan", "what_would_resolve", "reassess_after_each_production_batch")


def _entry_text(snapshot_dir: Path, entry: Mapping, which: str = "text") -> str:
    rel = entry.get("text_path") if which == "text" else entry.get("raw_path")
    if not rel:
        raise ValueError(f"{entry['name']}: no {which} file in the snapshot")
    return (Path(snapshot_dir) / rel).read_text(encoding="utf-8", errors="replace")


def _derived_stat(stats: Mapping, spec: Mapping) -> dict[str, Any]:
    kind = spec["kind"]
    if kind in ("by_length", "yield_by_length"):
        row = next((b for b in stats["by_length"] if b["length_min"] == spec["length_min"] and b["length_max"] == spec["length_max"]), None)
        if row is None:
            raise ValueError(f"no length bin {spec['length_min']}-{spec['length_max']} in the dataset statistics")
        ci = row["expressed_fraction_wilson95"] or [None, None]
        pct = lambda x: None if x is None else 100.0 * x  # noqa: E731
        return {**row, "expressed_pct": pct(row["expressed_fraction"]), "wilson_lo_pct": pct(ci[0]), "wilson_hi_pct": pct(ci[1]),
                "yield_median": row["yield_ug_per_ml_median"]}
    if kind == "initial_residue_le50":
        g = stats["designs_up_to_50_aa_by_initial_residue"]
        nm, m = g["not_starting_with_M"], g["starts_with_M"]
        return {"n_not_M": nm["n_with_expression_call"], "n_not_M_expressed": nm["n_expressed_any_replicate"],
                "not_M_pct": 100.0 * nm["n_expressed_any_replicate"] / nm["n_with_expression_call"],
                "n_M": m["n_with_expression_call"], "n_M_expressed": m["n_expressed_any_replicate"],
                "M_pct": 100.0 * m["n_expressed_any_replicate"] / m["n_with_expression_call"]}
    raise ValueError(f"unknown derived kind {kind!r}")


def resolve_evidence(items: Sequence[Mapping], snapshot_dir: Path) -> list[dict]:
    """Turn catalogue entries into evidence records anchored in a saved snapshot.

    Enforced (each failure raises ValueError naming the item): status / scope / tier vocabularies; documented and inferred items need
    a quote that occurs verbatim (modulo typography) in the saved text of their source, or a derived statistic; unknown items need a
    search whose patterns have ZERO matches in the saved text of the listed sources (so 'not documented' is itself reproducible);
    `challenge_03` scope is reserved for the organiser's own pages (a vendor-documentation statement can never be labelled as a
    documented Challenge 03 fact)."""
    snapshot_dir = Path(snapshot_dir)
    rep = snapshot_report(snapshot_dir)
    ents = {e["name"]: e for e in rep["sources"]}
    stats_cache: dict[str, dict] = {}
    out: list[dict] = []
    errors: list[str] = []
    for it in items:
        iid = it.get("id", "?")
        try:
            if it["status"] not in STATUSES or it["scope"] not in SCOPES or it["source_tier"] not in TIERS:
                raise ValueError("status/scope/source_tier outside the vocabulary")
            e = ents.get(it["source"])
            if e is None or not e["ok"]:
                raise ValueError(f"source {it['source']!r} is not an ok source of the snapshot")
            if it["scope"] == "challenge_03" and not it["source"].startswith("proteinbase_"):
                raise ValueError("scope challenge_03 is reserved for the organiser's own Proteinbase pages")
            rec: dict[str, Any] = {"id": iid, "question": it["question"], "topic": it.get("topic"), "claim": it["claim"] if "claim" in it else None,
                                   "status": it["status"], "scope": it["scope"], "source_tier": it["source_tier"], "source": it["source"],
                                   "url": e["url"], "retrieved_utc": e["retrieved_utc"], "sha256": e["sha256"],
                                   "snapshot": snapshot_dir.name, "quote": None, "note": it.get("note")}
            if e.get("final_url") and e["final_url"] != e["url"]:
                rec["final_url"] = e["final_url"]
            if it.get("derived"):
                d = it["derived"]
                if d["path"] not in stats_cache:
                    stats_cache[d["path"]] = read_json(snapshot_dir / d["path"])
                st = stats_cache[d["path"]]
                val = _derived_stat(st, d)
                rec["claim"] = it["claim_template"].format_map(val)
                rec["value"] = {k: v for k, v in val.items() if not isinstance(v, (list, dict))}
                rec["snapshot_file"] = d["path"]
                rec["url"], rec["retrieved_utc"], rec["sha256"] = st["source"]["url"], st["source"]["retrieved_utc"], st["source"]["sha256"]
            elif it.get("quote"):
                which = it.get("file", "text")
                text = _entry_text(snapshot_dir, e, which)
                if not quote_in_text(it["quote"], text):
                    raise ValueError(f"quote not found in the saved {which} of {it['source']}")
                rec["quote"] = " ".join(it["quote"].split())
                rec["snapshot_file"] = e["text_path"] if which == "text" else e["raw_path"]
            elif it["status"] != "unknown":
                raise ValueError("documented/inferred item needs a quote or a derived statistic")
            if it.get("search"):
                sr = it["search"]
                found: dict[str, dict[str, int]] = {}
                for sname in sr["sources"]:
                    se = ents.get(sname)
                    if se is None or not se["ok"]:
                        raise ValueError(f"search source {sname!r} is not an ok source of the snapshot")
                    txt = _entry_text(snapshot_dir, se)
                    found[sname] = {p: n for p in sr["patterns"] if (n := len(re.findall(p, txt, flags=re.I)))}
                hits = {k: v for k, v in found.items() if v}
                if hits:
                    raise ValueError(f"negative search has matches (the 'not documented' claim is false or the patterns too broad): {hits}")
                rec["search"] = {"patterns": list(sr["patterns"]), "sources": list(sr["sources"]), "total_matches": 0,
                                 "method": "case-insensitive regex search of the saved visible text of each listed source"}
            elif it["status"] == "unknown":
                raise ValueError("unknown item needs a `search` block")
            if rec["claim"] is None:
                raise ValueError("claim missing")
            out.append(rec)
        except (ValueError, KeyError) as ex:
            errors.append(f"{iid}: {ex}")
    if errors:
        raise ValueError("evidence catalogue does not resolve against the snapshot:\n  " + "\n  ".join(errors))
    return out


def validate_record(rec: Mapping[str, Any]) -> list[str]:
    """Structural and policy checks on one format-decision record (empty list = fine)."""
    bad = [f"missing field {f}" for f in REQUIRED_RECORD_FIELDS if f not in rec]
    if bad:
        return bad
    if rec["terminus_compatibility"] not in TERMINUS_VALUES:
        bad.append("terminus_compatibility outside vocabulary")
    if rec["branch_decision"] not in BRANCH_VALUES:
        bad.append("branch_decision outside vocabulary")
    alt = set(rec["modeled_alternatives"])
    if not {"mature", "met_extended"} <= alt:
        bad.append("modeled_alternatives must include mature and met_extended")
    if rec["reassess_after_each_production_batch"] is not True:
        bad.append("reassess_after_each_production_batch must be true")
    for e in rec["evidence"]:
        if e["status"] not in STATUSES:
            bad.append(f"{e.get('id')}: bad evidence status")
        if e["status"] != "unknown" and not (e.get("quote") or e.get("value")):
            bad.append(f"{e.get('id')}: documented/inferred evidence without quote or derived value")
    # policy: never upgrade without organiser-scoped documentation of the tested form
    documented_c3 = [e for e in rec["evidence"] if e["scope"] == "challenge_03" and e["status"] == "documented"
                     and e.get("topic") in ("tested_form_n_terminus", "tested_form_c_terminus", "tested_form")]
    if rec["branch_decision"] == "documented_compatible" and not documented_c3:
        bad.append("documented_compatible requires documented, challenge_03-scoped evidence of the tested form")
    if rec["terminus_compatibility"] == "confirmed" and rec["branch_decision"] == "exploratory_format_unresolved":
        bad.append("an exploratory_format_unresolved branch cannot have terminus_compatibility 'confirmed'")
    if rec["terminus_compatibility"] == "confirmed" and not documented_c3:
        bad.append("'confirmed' means documented tested-format compatibility and needs challenge_03-scoped documented evidence")
    if rec["branch_decision"] == "retire" and rec["terminus_compatibility"] != "incompatible":
        bad.append("retire requires terminus_compatibility == incompatible (a known incompatible form)")
    return bad


def build_family_records(snapshot_dir: Path, *, catalog_path: Path = CATALOG_PATH, specs_path: Path = SPECS_PATH,
                         out_dir: Path = FORMAT_DIR, write: bool = True, created_utc: str | None = None) -> tuple[dict, list[dict]]:
    """Regenerate configs/format_decisions/<family>.json from the hand-written catalogue + family specs and a saved snapshot."""
    from .common import load_yaml

    snapshot_dir = Path(snapshot_dir)
    cat, specs = load_yaml(catalog_path), load_yaml(specs_path)
    resolved = resolve_evidence(cat["items"], snapshot_dir)
    by_id = {r["id"]: r for r in resolved}
    spec_only = ("evidence", "evidence_core", "evidence_extra")  # authoring keys, not record fields
    common = {k: v for k, v in specs["common"].items() if k not in spec_only}
    records: dict[str, dict] = {}
    for fam, fs in specs["families"].items():
        if fs.get("evidence") == "all":
            ids = [r["id"] for r in resolved]
        elif "evidence" in fs:
            ids = list(fs["evidence"])
        else:  # shared core + family-specific additions, each id once, catalogue order
            want = set(specs["common"].get("evidence_core", [])) | set(fs.get("evidence_extra", []))
            ids = [r["id"] for r in resolved if r["id"] in want]
            ids_missing = sorted(want - set(ids))
            if ids_missing:
                raise ValueError(f"{fam}: evidence ids not in the catalogue: {ids_missing}")
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise ValueError(f"{fam}: evidence ids not in the catalogue: {unknown}")
        rec = {"schema": RECORD_SCHEMA, "family": fam, **common, **{k: v for k, v in fs.items() if k not in spec_only},
               "evidence": [by_id[i] for i in ids], "created_utc": created_utc or utc_now_iso(),
               "generated_from": {"snapshot": snapshot_dir.name, "fetch_report_sha256": sha256_file(snapshot_dir / FETCH_REPORT_NAME),
                                  "catalog_sha256": sha256_file(catalog_path), "specs_sha256": sha256_file(specs_path)},
               "scenario_definitions": {k: {"n_terminal_addition": v["n_add"], "c_terminal_addition": v["c_add"], "status": v["status"]}
                                        for k, v in SCENARIOS.items() if k in fs.get("modeled_alternatives", common["modeled_alternatives"])}}
        problems = validate_record(rec)
        if problems:
            raise ValueError(f"{fam}: " + "; ".join(problems))
        records[fam] = rec
    if write:  # all-or-nothing: a refused family leaves no partly updated record set behind
        for fam, rec in records.items():
            atomic_write_json(Path(out_dir) / f"{fam}.json", rec)
    return records, resolved


def evidence_markdown(resolved: Sequence[Mapping]) -> dict[int, str]:
    """Per-question evidence blocks (bullets) for reports/format_evidence.md; questions 1-8, plus 0 = general/native-GLP-1."""
    blocks: dict[int, list[str]] = {}
    for r in resolved:
        sha = (r.get("sha256") or "")[:12]
        L = [f"* **{r['id']}** · `{r['status']}` · scope `{r['scope']}` · {r['source_tier']} source",
             f"  * claim: {r['claim']}",
             f"  * source: {r['url']} (retrieved {r['retrieved_utc']}, sha256 `{sha}…`, snapshot `{r['snapshot']}`)"]
        if r.get("quote"):
            L.append(f"  * exact quote: \"{r['quote']}\"")
        if r.get("search"):
            s = r["search"]
            L.append(f"  * negative search (reproducible, {s['total_matches']} matches): patterns `{'`, `'.join(s['patterns'])}` in "
                     f"{', '.join('`' + x + '`' for x in s['sources'])}")
        if r.get("note"):
            L.append(f"  * note: {r['note']}")
        blocks.setdefault(int(r["question"]), []).append("\n".join(L))
    return {q: "\n".join(v) + "\n" for q, v in blocks.items()}


def update_report_blocks(report_path: Path, blocks: Mapping[int, str]) -> list[int]:
    """Replace the text between `<!-- EVIDENCE:Qn:BEGIN -->` and `<!-- EVIDENCE:Qn:END -->` markers; returns the questions updated."""
    p = Path(report_path)
    text = p.read_text(encoding="utf-8")
    done = []
    for q, body in blocks.items():
        pat = re.compile(rf"(<!-- EVIDENCE:Q{q}:BEGIN -->\n).*?(<!-- EVIDENCE:Q{q}:END -->)", re.S)
        if not pat.search(text):
            raise ValueError(f"{p}: markers for Q{q} not found")
        text = pat.sub(lambda m: m.group(1) + body + m.group(2), text)
        done.append(q)
    atomic_write_text(p, text)
    return done


def build_decisions_cli(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.rules build-decisions",
                                 description="Regenerate the format-decision records from the evidence catalogue and a saved snapshot.")
    ap.add_argument("--snapshot-dir", default=None, help="default: newest snapshot under references/live")
    ap.add_argument("--update-report", default=None, help="markdown file whose EVIDENCE:Qn marker blocks are refreshed")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(list(argv))
    snap = Path(a.snapshot_dir) if a.snapshot_dir else newest_snapshot()
    if snap is None:
        print("no snapshot available; run `glp1r fetch rules` first", file=sys.stderr)
        return 1
    try:
        recs, resolved = build_family_records(snap, write=not a.no_write)
        if a.update_report:
            update_report_blocks(Path(a.update_report), evidence_markdown(resolved))
    except ValueError as e:
        print(f"build-decisions: {e}", file=sys.stderr)
        return 1
    print(f"records: {', '.join(recs)}; evidence items resolved: {len(resolved)}; snapshot {snap.name}")
    return 0


def dataset_stats_cli(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.rules dataset-stats")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--retrieved-utc", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args(list(argv))
    p = Path(a.csv)
    stats = proteinbase_length_stats(p)
    stats["source"] = {"url": a.source_url, "retrieved_utc": a.retrieved_utc, "sha256": sha256_file(p), "size_bytes": p.stat().st_size,
                       "note": a.note, "csv_kept": False}
    atomic_write_json(a.out, stats)
    print(f"wrote {a.out}: {stats['n_rows']} rows")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "dataset-stats":
        return dataset_stats_cli(argv[1:])
    if argv and argv[0] == "build-decisions":
        return build_decisions_cli(argv[1:])
    if argv and argv[0] == "audit":
        argv = argv[1:]
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.rules", description=cli_audit_rules.__doc__)
    add_arguments(ap)
    return cli_audit_rules(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
