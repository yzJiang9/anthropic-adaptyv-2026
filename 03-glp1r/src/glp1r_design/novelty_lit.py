"""Literature-designed GLP1R binders: extension of the known-binder reference set.

Sequences are NEVER typed in from memory. `extract()` parses files that were downloaded from the named public sources
(each with a `.meta.json` provenance record: URL, retrieval time, sha256) and refuses to emit a record unless its
independent cross-checks pass:

* Advanced Science 2025 (PMC12561408, DOI 10.1002/advs.202507044) - Table S1 of the Supporting Information (docx) lists the
  sequences of the three lead designs D13, D41, D44 (+ semaglutide as control); the same strings must also appear in the
  source-data workbook (xlsx, a second file) and the chemically-synthesised form (Aib8, lipidated Lys) must collapse onto
  the biosynthesis sequence. The article states that the other 57 tested sequences (D02-D61) are available only on request.
* bioRxiv 2025.06.06.658268 (EvoBind cyclic peptides, CC BY-NC) - Table 1 (five designs) is cross-checked against Table 2 and
  against the stated lengths.
* bioRxiv 2025.03.26.645438 (preprint of the Advanced Science paper) - contains no sequences (checked).
* bioRxiv 2025.03.23.644666 (Baker-lab GPCR miniproteins) - sequences of the GLP1R antagonists sit in Supplementary Table 14
  (PDF supplement). If that file could not be retrieved the gap is recorded under `not_retrievable`, never filled.

Everything here is reference data for novelty screening only; none of it may seed generation. Experimental numbers quoted in
role evidence are literature-reported values, not re-assessed and not evidence for any design of ours.
"""
from __future__ import annotations

import json
import re
import zipfile
import html
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from . import novelty_refs as R
from .common import CANONICAL_AA, atomic_write_json, atomic_write_text, read_json, sha256_file, utc_now_iso

LIT_DIR = R.SOURCES_DIR / "literature"
LIT_JSON = LIT_DIR / "designed_binders.json"
SUPP_DIR = LIT_DIR / "pmc12561408_supp"
PEPTIDE_RX = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{12,60}$")
ADVSCI_DOI = "10.1002/advs.202507044"
EVOBIND_DOI = "10.1101/2025.06.06.658268"
BAKER_DOI = "10.1101/2025.03.23.644666"
GLP1RA_PREPRINT_DOI = "10.1101/2025.03.26.645438"


class LiteratureError(RuntimeError):
    pass


# ================================================================================================== helpers
def _docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf8")
    out = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        t = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", p, flags=re.S))
        out.append(html.unescape(t).strip())
    return out


def _xlsx_strings(path: Path) -> set[str]:
    with zipfile.ZipFile(path) as z:
        ss = z.read("xl/sharedStrings.xml").decode("utf8")
    return {html.unescape(re.sub(r"<[^>]+>", "", m)).strip() for m in re.findall(r"<si>(.*?)</si>", ss, flags=re.S)}


def chem_to_canonical(chem: str) -> tuple[str, list[int]]:
    """'H-Aib-EGTF...K(AEEA-AEEA-γE-C20Diacid)AFV...-COOH' -> (canonical letters with Aib->A, 1-based positions of K(...) side-chain mods)."""
    s = chem.strip()
    s = re.sub(r"-COOH$", "", s).rstrip("-")
    if s.startswith("H-"):
        s = "H" + s[2:]
    s = s.replace("Aib-", "A").replace("-Aib", "A")
    res: list[str] = []
    mods: list[int] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "(":
            j = s.index(")", i)
            if not res or res[-1] != "K":
                raise LiteratureError(f"side-chain modification on a non-Lys residue in {chem!r}")
            mods.append(len(res))
            i = j + 1
            continue
        if c == "-":
            i += 1
            continue
        res.append(c)
        i += 1
    return "".join(res), mods


def _meta_for(path: Path, *, url: str, note: str, status: int = 200, headers_file: Path | None = None) -> dict[str, Any]:
    """Write/refresh the `<file>.meta.json` provenance record of a downloaded source."""
    retrieved = None
    if headers_file and headers_file.exists():
        m = re.search(r"^date:\s*(.+)$", headers_file.read_text(errors="replace"), flags=re.I | re.M)
        if m:
            from email.utils import parsedate_to_datetime
            retrieved = parsedate_to_datetime(m.group(1).strip()).strftime("%Y-%m-%dT%H:%M:%SZ")
    basis = "HTTP Date header of the download"
    if retrieved is None:
        import datetime as _dt
        retrieved = _dt.datetime.fromtimestamp(path.stat().st_mtime, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        basis = "file modification time (no response headers were kept)"
    meta = {"source_url": url, "retrieved_utc": retrieved, "retrieved_utc_basis": basis, "sha256": sha256_file(path),
            "http_status": status, "bytes": path.stat().st_size, "note": note}
    atomic_write_json(str(path) + ".meta.json", meta)
    return meta


# ================================================================================================== Advanced Science 2025
def _advsci_table1_values(xml_path: Path) -> dict[str, dict[str, str]]:
    """Per-ID reported values from Table 1 of the article (PMC JATS XML). Kept as literature-reported strings."""
    root = ET.fromstring(xml_path.read_bytes())
    out: dict[str, dict[str, str]] = {}
    for tw in root.iter("table-wrap"):
        for tr in tw.iter("tr"):
            cells = [re.sub(r"\s+", " ", "".join(td.itertext())).strip() for td in list(tr)]
            if cells and re.fullmatch(r"D\d\d", cells[0]) and len(cells) >= 9:
                out[cells[0]] = {"sequence_recovery": cells[1], "pulldown": cells[2], "kd_M_spr": cells[4], "cAMP_ec50_nM": cells[6],
                                 "t1_2_h": cells[7], "indication": cells[8]}
            elif cells and re.fullmatch(r"D\d\d", cells[0]):
                out[cells[0]] = {"sequence_recovery": cells[1] if len(cells) > 1 else "", "pulldown": cells[2] if len(cells) > 2 else ""}
    return out


def extract_advsci() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    docx = SUPP_DIR / "ADVS-12-e07044-s002.docx"
    xlsx = SUPP_DIR / "source_data.xlsx"
    xml = LIT_DIR / "pmc12561408.xml"
    for p in (docx, xlsx, xml):
        if not p.exists():
            raise LiteratureError(f"missing source file {p}")
    paras = _docx_paragraphs(docx)
    try:
        start = next(i for i, p in enumerate(paras) if p.startswith("Table S1."))
        end = next(i for i, p in enumerate(paras) if i > start and p.startswith("Figure S3"))
    except StopIteration as ex:
        raise LiteratureError("Table S1 region not found in the SI docx") from ex
    region = paras[start:end]
    strings = _xlsx_strings(xlsx)
    t1 = _advsci_table1_values(xml)
    recs: list[dict[str, Any]] = []
    sema_peptide = ""
    i = 0
    while i < len(region):
        p = region[i]
        if re.fullmatch(r"Semaglutide|D\d\d", p) and i + 1 < len(region) and PEPTIDE_RX.match(region[i + 1]):
            ident, seq = p, region[i + 1]
            chem = next((q for q in region[i + 2:i + 10] if q.startswith("H-Aib-")), None)
            if chem is None:
                raise LiteratureError(f"{ident}: chemically-synthesised form missing in Table S1")
            # a truncated cell may continue in the next paragraph ('COOH'); the canonical collapse does not need it
            canon, lipid = chem_to_canonical(chem)
            if canon != seq:
                raise LiteratureError(f"{ident}: chemical-synthesis form collapses to {canon}, biosynthesis sequence is {seq}")
            in_xlsx = seq in strings
            if not in_xlsx:
                raise LiteratureError(f"{ident}: sequence not found in the independent source-data workbook")
            if ident == "Semaglutide":
                sema_peptide = seq
            else:
                recs.append({"design_id": ident, "sequence": seq, "chem_form": chem, "lipidated_lys_positions": lipid,
                             "aib_positions": [2], "in_source_data_xlsx": in_xlsx, "table1": t1.get(ident, {})})
            i += 2
        else:
            i += 1
    got = sorted(r["design_id"] for r in recs)
    if got != ["D13", "D41", "D44"]:
        raise LiteratureError(f"expected the three lead designs D13/D41/D44 in Table S1, got {got}")
    tested_ids = sorted(t1)
    n_unretrievable = len([x for x in tested_ids if x not in got])
    out: list[dict[str, Any]] = []
    for r in recs:
        t = r["table1"]
        ec = t.get("cAMP_ec50_nM", "")
        out.append({
            "id": f"KL-LIT-ADVSCI25-{r['design_id']}", "name": f"{r['design_id']} (Advanced Science 2025 ProteinMPNN-designed GLP-1RA, semaglutide-template)",
            "sequence": r["sequence"], "category": "literature_designed", "glp1r_role": "agonist", "is_glp1r_ligand": True,
            "role_evidence": (f"literature-reported (not re-assessed): chemically synthesised lipidated form gave cAMP EC50 {ec} nM and rat t1/2 {t.get('t1_2_h', '')} h "
                              f"in Table 1 of Advanced Science 2025 (DOI {ADVSCI_DOI}); designed with ProteinMPNN on PDB 7KI0 with 13 semaglutide-conserved positions fixed, "
                              "so this is a semaglutide-template design, not a de novo design in the campaign's sense"),
            "source": "Advanced Science 2025 SI Table S1 (PMC12561408)", "accession": "PMC12561408", "source_doi": ADVSCI_DOI,
            "residue_range": f"designed peptide, length {len(r['sequence'])}", "n_terminus": "free", "c_terminus": "free",
            "canonical_approximation": True,
            "approximation_note": "primary sequence = biosynthesis (GST-fusion) sequence with Ala at position 2; the chemically synthesised form has Aib2 and a lipidated Lys",
            "modifications": [{"position": 2, "kind": "aib", "detail": "Aib in the chemically synthesised form -> A in canonical approximation", "source": "SI Table S1"}] + [
                {"position": p, "kind": "lipidation", "detail": "Lys side chain acylated with " + re.search(r"K\(([^)]*)\)", r["chem_form"]).group(1) + " (chemically synthesised form only)", "source": "SI Table S1"} for p in r["lipidated_lys_positions"]],
            "aib_positions": r["aib_positions"], "cyclic": False,
            "evidence": {"files": [{"path": str(docx.relative_to(R.NOV_DIR)), "sha256": sha256_file(docx)},
                                   {"path": str(xlsx.relative_to(R.NOV_DIR)), "sha256": sha256_file(xlsx)},
                                   {"path": str(xml.relative_to(R.NOV_DIR)), "sha256": sha256_file(xml)}],
                         "locator": "SI docx Table S1 (peptide, linker, GST-fusion, chemical-synthesis form); Table 1 of the article for the reported values",
                         "cross_checks": ["chemical-synthesis form collapses to the biosynthesis sequence (Aib->A, K(...)->K)",
                                          "sequence also present in the source-data xlsx (independent file)",
                                          ("semaglutide control peptide in Table S1 = " + sema_peptide)]},
            "literature_reported": t,
        })
    unretr = [{"source": f"Advanced Science 2025 (DOI {ADVSCI_DOI}) / bioRxiv {GLP1RA_PREPRINT_DOI}",
               "what": f"sequences of the other {n_unretrievable} tested designs (Table 1 lists D02-D61; only D13, D41, D44 are in the SI)",
               "reason": "Data Availability Statement: 'available from the corresponding author upon reasonable request'; SI Table S1 and the source-data xlsx contain only D13/D41/D44; "
                         "the 10,000-sequence design pool and the 60 selected sequences are not deposited; the bioRxiv preprint text contains no peptide sequences",
               "checked": [str(docx.name), str(xlsx.name), "pmc12561408.xml", "glp1ra_preprint.pdf"]}]
    return out, unretr


# ================================================================================================== EvoBind cyclic peptides
_NOISE = re.compile(r"CC-BY-NC|which was not certified|The copyright holder|bioRxiv preprint|made available under", re.I)


def _evobind_text(pdf: Path, cache: Path) -> str:
    if cache.exists() and cache.stat().st_mtime >= pdf.stat().st_mtime:
        return cache.read_text()
    try:
        from pypdf import PdfReader
    except ImportError as ex:
        raise LiteratureError("pypdf missing and no cached text for the EvoBind PDF") from ex
    txt = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdf)).pages)
    atomic_write_text(cache, txt)
    return txt


def extract_evobind() -> list[dict[str, Any]]:
    pdf = LIT_DIR / "evobind.pdf"
    if not pdf.exists():
        raise LiteratureError(f"missing source file {pdf}")
    txt = _evobind_text(pdf, LIT_DIR / "evobind_text.txt")
    i = txt.find("Table 1. Selection for GCGR")
    j = txt.find("To validate the structural consistency")
    if i < 0 or j < 0 or j < i:
        raise LiteratureError("EvoBind Table 1 region not found")
    lines = [ln.strip() for ln in txt[i:j].splitlines() if ln.strip() and not _NOISE.search(ln)]
    # table body starts after the header line that contains 'GLP1R EC50' (two header lines: 'GCGR', 'EC50 EC50' are variable)
    row_rx = re.compile(r"^(\d)\s+(\d{3,5})\s+(\d{2})\s+(\d,\d)\s+(\d{2})\s+(\d,\d{3})\s*([A-Z]*)\s*(.*)$")
    rows: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ln in lines:
        m = row_rx.match(ln)
        if m:
            cur = {"run": int(m.group(1)), "iteration": int(m.group(2)), "length": int(m.group(3)), "seq": m.group(7), "tail": m.group(8), "done": bool(m.group(8))}
            rows.append(cur)
            continue
        if cur is not None and not cur["done"]:
            m2 = re.match(r"^([A-Z]+)(?:\s+(.*))?$", ln)
            if m2:
                cur["seq"] += m2.group(1)
                if m2.group(2):
                    cur["tail"] = m2.group(2)
                    cur["done"] = True
    if len(rows) != 5:
        raise LiteratureError(f"expected 5 rows in EvoBind Table 1, parsed {len(rows)}")
    # Table 2 cross-check for the three synthesised peptides
    t2i = txt.find("Table 2. Extinction coefficients")
    t2 = re.sub(r"\s+", "", txt[t2i:t2i + 700]) if t2i >= 0 else ""
    out: list[dict[str, Any]] = []
    for r in rows:
        seq = r["seq"]
        if len(seq) != r["length"] or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", seq):
            raise LiteratureError(f"EvoBind row length {r['length']} does not match parsed sequence {seq!r}")
        tail = r["tail"]
        m = re.search(r"(NA|[\d.]+\s*(?:nM|[μµu]M))\s+(NA|[\d.]+\s*(?:nM|[μµu]M))\s*$", tail) or re.search(r"(NA)\s+(NA)\s+(NA)\s*$", tail)
        ec_gcgr = ec_glp1r = None
        if "NA NA NA" not in tail and m:
            ec_gcgr, ec_glp1r = m.group(1), m.group(2)
        cross = []
        if r["length"] in (15, 18, 31):
            if seq not in t2:
                raise LiteratureError(f"synthesised EvoBind peptide {seq} not found in Table 2")
            cross.append("sequence also listed in Table 2 (extinction coefficients) of the preprint")
        cross.append("parsed length equals the table's length column")
        glp1r_active = ec_glp1r not in (None, "NA")
        out.append({
            "id": f"KL-LIT-EVOBIND25-L{r['length']}", "name": f"EvoBind cyclic peptide design, length {r['length']} (GCGR-targeted; bioRxiv 2025.06.06.658268)",
            "sequence": seq, "category": "literature_designed",
            "glp1r_role": "agonist" if glp1r_active else "unassigned", "is_glp1r_ligand": bool(glp1r_active),
            "role_evidence": (f"literature-reported (preprint, not peer reviewed, not re-assessed): synthesised cyclic peptide, cAMP EC50 at GLP1R {ec_glp1r}, at GCGR {ec_gcgr}"
                              if glp1r_active else
                              "designed for GCGR (EvoBind); not synthesised/tested in the preprint, so no GLP1R activity is known; kept as a known designed GPCR-binder sequence (review-only reference)"),
            "source": "bioRxiv 2025.06.06.658268 Table 1 (EvoBind; Li, Wiita, Helleday, Bryant)", "accession": f"doi:{EVOBIND_DOI}", "source_doi": EVOBIND_DOI,
            "residue_range": f"designed cyclic peptide, length {r['length']}", "n_terminus": "cyclised", "c_terminus": "cyclised",
            "canonical_approximation": True,
            "approximation_note": "cyclic peptide stored as its linear canonical sequence; ring-junction-spanning windows are not represented (limitation); "
                                  "exact cyclisation chemistry is not stated in the text (design used a 'cyclic offset', i.e. a head-to-tail ring) - unverified",
            "modifications": [{"position": 1, "kind": "cyclisation", "detail": "cyclic peptide (design with cyclic offset; chemistry unverified)", "source": "preprint text"}],
            "aib_positions": [], "cyclic": True,
            "evidence": {"files": [{"path": str(pdf.relative_to(R.NOV_DIR)), "sha256": sha256_file(pdf)}],
                         "locator": "Table 1 'Selection for GCGR' (row run %d iteration %d length %d)" % (r["run"], r["iteration"], r["length"]),
                         "cross_checks": cross},
            "literature_reported": {"ec50_gcgr": ec_gcgr, "ec50_glp1r": ec_glp1r, "synthesised": r["length"] in (15, 18, 31)},
        })
    return out


# ================================================================================================== Baker lab miniproteins
_RECEPTORS = "MRGPRX1|NK1R|CXCR4|OXTR|GLP1R|GIPR|PTH1R|CGRPR"
BAKER_PDF = LIT_DIR / "baker_supp" / "EMS204209-supplement-Supplementary_information.pdf"


def parse_baker_table14(page_text: str) -> dict[str, tuple[str, str]]:
    """{design: (receptor, sequence)} from the text of Supplementary Table 14 (rows wrap across lines)."""
    rows: dict[str, tuple[str, str]] = {}
    cur: str | None = None
    row_rx = re.compile(rf"^(\S+)\s+({_RECEPTORS})\s*(.*)$")
    for ln in (x.strip() for x in page_text.splitlines()):
        m = row_rx.match(ln)
        if m:
            cur = m.group(1)
            rows[cur] = (m.group(2), re.sub(r"[^A-Z]", "", m.group(3)))
            continue
        if cur is not None and re.fullmatch(r"[A-Z]+", ln):
            rows[cur] = (rows[cur][0], rows[cur][1] + ln)
        elif cur is not None and ln:
            cur = None
    return rows


def extract_baker() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sequences of the GLP1R miniprotein antagonists (dGl1_024, mGl1_008) are in Supplementary Table 14 of bioRxiv 2025.03.23.644666."""
    base = {"source": f"bioRxiv {BAKER_DOI} (Muratspahic et al., Baker lab), versions 1-3"}
    if not BAKER_PDF.exists():
        return [], [{**base, "what": "sequences of the GLP1R ECD miniprotein antagonists dGl1_024 and mGl1_008 (Supplementary Table 14)",
                     "reason": "supplementary PDF not retrieved (Europe PMC .../PPR994573/supplementaryFiles; bioRxiv media URLs returned HTTP 429)", "checked": ["epmc_PPR994573.fulltext.xml"]}]
    try:
        from pypdf import PdfReader
    except ImportError:
        return [], [{**base, "what": "Supplementary Table 14", "reason": "supplement PDF present but pypdf missing", "checked": [BAKER_PDF.name]}]
    rd = PdfReader(str(BAKER_PDF))
    pages = [(i + 1, rd.pages[i].extract_text() or "") for i in range(len(rd.pages))]
    p14 = [(n, t) for n, t in pages if "Supplementary Table 14" in t and "Sequence" in t]
    if not p14:
        return [], [{**base, "what": "Supplementary Table 14", "reason": "supplement retrieved but Supplementary Table 14 not found", "checked": [BAKER_PDF.name]}]
    n0 = p14[0][0]
    rows = parse_baker_table14(pages[n0 - 1][1] + "\n" + (pages[n0][1] if n0 < len(pages) else ""))
    # names in the article text are written with a lower-case L ('dGl1_024', 'mGl1_008'); the table typesets some with capital I
    norm = {k.replace("GI1", "Gl1"): v for k, v in rows.items()}
    article = (LIT_DIR / "epmc_PPR994573.fulltext.xml").read_text(errors="replace")
    ic50 = {"dGl1_024": "61 +/- 20 nM (mean +/- SD, n=2); affinity 27 +/- 6 nM", "mGl1_008": "39 +/- 18 nM (mean +/- SD, n=2); affinity 5.3 +/- 1.8 nM"}
    recs: list[dict[str, Any]] = []
    for design, (rec, seq) in sorted(norm.items()):
        if rec not in ("GLP1R", "GIPR"):
            continue
        if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{40,200}", seq):
            raise LiteratureError(f"Baker Table 14 row {design}: implausible parsed sequence {seq!r}")
        if design not in article.replace("GI1", "Gl1"):
            raise LiteratureError(f"Baker design {design} not named in the article text")
        glp = rec == "GLP1R"
        recs.append({
            "id": f"KL-LIT-BAKER25-{design}", "name": f"{design} {rec} miniprotein binder (Baker lab, bioRxiv {BAKER_DOI}, Supplementary Table 14)",
            "sequence": seq, "category": "literature_designed", "glp1r_role": "antagonist" if glp else "unassigned", "is_glp1r_ligand": glp,
            "role_evidence": (f"literature-reported (preprint, not re-assessed): designed against the soluble GLP1R ECD (RFdiffusion/yeast display); antagonised GLP1R cAMP signalling, IC50 {ic50.get(design, 'see article')}"
                              if glp else "designed against the GIPR ECD; the article reports minimal or no activity at GLP1R/GCGR; kept as a class-B designed binder (review-only reference)"),
            "source": f"bioRxiv {BAKER_DOI} Supplementary Table 14 (page {n0})", "accession": f"doi:{BAKER_DOI}", "source_doi": BAKER_DOI,
            "residue_range": f"designed miniprotein, length {len(seq)}", "n_terminus": "free", "c_terminus": "free", "canonical_approximation": False,
            "approximation_note": "", "modifications": [], "aib_positions": [], "cyclic": False,
            "evidence": {"files": [{"path": str(BAKER_PDF.relative_to(R.NOV_DIR)), "sha256": sha256_file(BAKER_PDF)}],
                         "locator": f"Supplementary Table 14, PDF page {n0}",
                         "cross_checks": ["design name appears in the article full text (Europe PMC)", "parsed sequence is canonical, 40-200 aa"]},
            "literature_reported": {"receptor": rec, "ic50_text": ic50.get(design)}})
    missing = [d for d in ("dGl1_024", "mGl1_008") if not any(r["id"].endswith(d) for r in recs)]
    unr = [{**base, "what": f"sequence of {d}", "reason": "not found in parsed Supplementary Table 14", "checked": [BAKER_PDF.name]} for d in missing]
    unr.append({**base, "what": "sequences of the other GLP1R/GIPR/GCGR binders tested in screens but not 'characterized in more detail' (49 GLP1R yeast-display hits, GCGR/GIPR antagonist sets)",
                "reason": "Supplementary Table 14 lists only the extensively characterised designs; Supplementary Tables 10-11 (antagonism / PTH1R binders) were not parsed; GCGR binder sequences are not in Table 14",
                "checked": [BAKER_PDF.name + " (page %d)" % n0]})
    return recs, unr


# ================================================================================================== orchestration
def extract(log=print) -> dict[str, Any]:
    LIT_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    unretrievable: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    # provenance records for downloaded files (idempotent)
    meta_specs = [
        (LIT_DIR / "pmc12561408.xml", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12561408/fullTextXML", "Advanced Science 2025 full text (JATS XML)", LIT_DIR / "pmc12561408.headers.txt"),
        (SUPP_DIR / "ADVS-12-e07044-s002.docx", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12561408/supplementaryFiles (member ADVS-12-e07044-s002.docx)", "Supporting Information docx (Table S1 sequences)", None),
        (SUPP_DIR / "source_data.xlsx", "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12561408/supplementaryFiles (member ADVS-12-e07044-s001.zip -> 'source data.xlsx')", "source-data workbook", None),
        (LIT_DIR / "evobind.pdf", "https://www.biorxiv.org/content/biorxiv/early/2025/06/08/2025.06.06.658268.full.pdf", "bioRxiv 2025.06.06.658268 v1 full text (CC BY-NC)", LIT_DIR / "evobind.h"),
        (LIT_DIR / "glp1ra_preprint.pdf", "https://www.biorxiv.org/content/biorxiv/early/2025/03/26/2025.03.26.645438.full.pdf", "bioRxiv 2025.03.26.645438 v1 full text (checked: no peptide sequences)", LIT_DIR / "glp1ra_preprint.h"),
        (LIT_DIR / "epmc_PPR994573.fulltext.xml", "https://www.ebi.ac.uk/europepmc/webservices/rest/PPR994573/fullTextXML", "Baker-lab GPCR miniprotein preprint full text (Europe PMC, early version)", None),
        (BAKER_PDF, "https://www.ebi.ac.uk/europepmc/webservices/rest/PPR994573/supplementaryFiles (zip sha256 52aaaff3dfb0e1530ebe39fb28dc7472a26b84b58b7e0e81769b31570f269abf, member EMS204209-supplement-Supplementary_information.pdf)", "Baker-lab preprint Supplementary information (Supplementary Table 14 sequences)", LIT_DIR / "baker_supp" / "zip_download_headers.txt"),
    ]
    for p, url, note, hdr in meta_specs:
        if p.exists():
            sources.append({"path": str(p.relative_to(R.NOV_DIR)), **_meta_for(p, url=url, note=note, headers_file=hdr)})
    for name, fn in (("advsci", extract_advsci), ("evobind", extract_evobind), ("baker", extract_baker)):
        try:
            res = fn()
        except LiteratureError as ex:
            unretrievable.append({"source": name, "what": "extraction", "reason": f"extraction refused: {ex}"})
            log(f"[literature] {name}: refused: {ex}")
            continue
        if isinstance(res, tuple):
            recs, unr = res
            records += recs
            unretrievable += unr
        else:
            records += res
        log(f"[literature] {name}: {len(records)} records so far")
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids):
        raise LiteratureError("duplicate literature ids")
    for r in records:
        if set(r["sequence"]) - CANONICAL_AA:
            raise LiteratureError(f"{r['id']}: non-canonical letters")
    doc = {"version": 1, "extracted_utc": utc_now_iso(), "sources": sources, "records": records, "not_retrievable": unretrievable}
    atomic_write_json(LIT_JSON, doc)
    return doc


def load_literature_records() -> list[R.KnownLigand]:
    """KnownLigand records from the extracted JSON (empty list if `refs literature` was never run)."""
    if not LIT_JSON.exists():
        return []
    doc = read_json(LIT_JSON)
    out: list[R.KnownLigand] = []
    for r in doc["records"]:
        mods = [R.Modification(int(m["position"]), m["kind"], m["detail"], m.get("source", "literature")) for m in r.get("modifications", [])]
        kl = R.KnownLigand(
            id=r["id"], name=r["name"], sequence=r["sequence"], category=r["category"], glp1r_role=r["glp1r_role"], role_evidence=r["role_evidence"],
            is_glp1r_ligand=bool(r["is_glp1r_ligand"]), source=r["source"], accession=r["accession"], residue_range=r["residue_range"], modifications=mods,
            c_terminus=r.get("c_terminus", "unknown"), n_terminus=r.get("n_terminus", "unknown"), canonical_approximation=bool(r["canonical_approximation"]),
            approximation_note=r.get("approximation_note", ""), aib_positions=list(r.get("aib_positions", [])),
            cross_checks=list(r.get("evidence", {}).get("cross_checks", [])), retrieval_utc=doc["extracted_utc"],
            source_sha256=";".join(f["sha256"] for f in r.get("evidence", {}).get("files", []))[:200], source_url=f"https://doi.org/{r.get('source_doi', '')}",
            notes=("cyclic peptide (linear canonical approximation); " if r.get("cyclic") else "") + "literature-reported values are not re-assessed")
        kl.variants = R.aib_variants(kl.sequence, kl.aib_positions) if kl.aib_positions else {}
        out.append(kl)
    return out
