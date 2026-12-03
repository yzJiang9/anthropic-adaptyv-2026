"""`glp1r fetch rules`: dated, hash-stamped snapshot of the live challenge rules and of the sources used for the format decisions.

    glp1r fetch rules [--out-dir references/live] [--date YYYY-MM-DD] [--config configs/rules_sources.yaml] [--only a,b]
                      [--dataset-stats] [--no-js-discovery]

Per source (configs/rules_sources.yaml) the snapshot directory `<out-dir>/<label>/` receives
    <name>.<ext>              the response body, byte for byte
    <name>.<ext>.meta.json    {source_url, final_url, retrieved_utc, sha256, http_status, content_type, size_bytes, note, ...}
    <name>.txt                extracted visible text (HTML, PDF); text-like bodies are their own text
and finally `fetch_report.json` (all sources, derived files, failures). Rules:
  * plain GET, the HTTP library's default client identity, no cookies, no account, no user identity anywhere;
  * a failure (HTTP error, bot-challenge page, soft 404, empty body, size cap, network error) is recorded with its reason in
    fetch_report.json; its body (if any) goes to `_failed/` and is never presented as content; bot challenges are NOT circumvented;
  * nothing is overwritten: a second run for the same label date opens `<label>_r02`, `_r03`, ...;
  * derived files (FAQ markdown rebuilt from the page's React props, structured page props, the client chunk that defines the
    "Copy Markdown" template) are stored next to the raw page with their own meta files naming how they were derived.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import re
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

from . import paths, rules
from .common import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    get_logger,
    load_yaml,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_now_iso,
)

log = get_logger("glp1r.fetch_rules")

KINDS = {"html": ".html", "markdown": ".md", "text": ".txt", "xml": ".xml", "pdf": ".pdf", "pdb": ".pdb", "json": ".json",
         "dataset_csv": ".csv"}
_TEXT_LIKE = {"markdown", "text", "xml", "json"}  # the raw body is already the extracted text
_KEEP_HEADERS = ("content-type", "content-length", "last-modified", "etag", "date", "server", "cf-mitigated", "x-matched-path",
                 "x-vercel-cache", "age", "cache-control")
_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_URL_OK = re.compile(r"^(https://|http://(127\.0\.0\.1|localhost)(:\d+)?/)")


# ------------------------------------------------------------------------------------------------ configuration


def load_sources(config_path: Path = rules.SOURCES_CONFIG) -> dict:
    """Load and validate configs/rules_sources.yaml (unique names, https URLs, known kinds, exactly one primary page)."""
    cfg = load_yaml(config_path)
    srcs = cfg.get("sources") or []
    names, errors = set(), []
    for i, s in enumerate(srcs):
        n = s.get("name", f"#{i}")
        if not _NAME_RE.match(str(n)):
            errors.append(f"source {n!r}: name must match {_NAME_RE.pattern}")
        if n in names:
            errors.append(f"duplicate source name {n!r}")
        names.add(n)
        if not _URL_OK.match(str(s.get("url", ""))):
            errors.append(f"source {n!r}: url must be https (plain http is accepted for loopback test servers only)")
        if s.get("kind") not in KINDS:
            errors.append(f"source {n!r}: kind must be one of {sorted(KINDS)}")
        if not s.get("purpose"):
            errors.append(f"source {n!r}: purpose is required")
        if not s.get("discovered_from"):
            errors.append(f"source {n!r}: discovered_from is required (URLs are discovered, never guessed)")
    if sum(1 for s in srcs if s.get("primary")) != 1:
        errors.append("exactly one source must be primary: true")
    if errors:
        raise ValueError("invalid sources config: " + "; ".join(errors))
    cfg.setdefault("defaults", {})
    cfg.setdefault("excluded_links", [])
    return cfg


def label_for_today() -> str:
    """Default snapshot label: today's calendar date in US Eastern (the project's working time zone); retrieval times are UTC."""
    return dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")


def next_snapshot_dir(root: Path, label: str) -> Path:
    """`root/label` if unused, else the first free `root/label_rNN`; an existing snapshot is never overwritten."""
    root.mkdir(parents=True, exist_ok=True)
    cand = root / label
    k = 1
    while cand.exists() and any(cand.iterdir()):
        k += 1
        if k > 99:
            raise RuntimeError(f"more than 99 snapshots for label {label}")
        cand = root / f"{label}_r{k:02d}"
    cand.mkdir(parents=True, exist_ok=True)
    return cand


# ------------------------------------------------------------------------------------------------ HTTP

_CF_MARKERS = ("attention required! | cloudflare", "<title>just a moment...</title>", "cf-browser-verification", "challenge-platform")
_SOFT_404_MAX_VISIBLE_LINES = 30  # convention: a real content page has far more visible text lines than the site shell + 404 notice


def classify_response(status: int, headers: dict[str, str], body: bytes) -> str | None:
    """Reason a response must not be treated as the requested content, or None if it looks like real content.

    Checked in order: Cloudflare challenge header; Cloudflare challenge/block page body (any status); HTTP error; empty body;
    Next.js 'soft 404' (HTTP 200, the not-found notice is present in the page data and almost no visible content: this is what
    Proteinbase returns for pages that need a login). Pages that merely *contain* the not-found string in their framework data
    (every Next.js page does) are real pages and pass."""
    h = {k.lower(): v for k, v in headers.items()}
    if "challenge" in h.get("cf-mitigated", "").lower():
        return f"HTTP {status}: Cloudflare managed challenge (cf-mitigated: challenge); not bypassed"
    is_html = "html" in h.get("content-type", "").lower()
    if is_html and 0 < len(body) < 120000:
        head = body[:60000].decode("utf-8", "replace").lower()
        if any(m in head for m in _CF_MARKERS):
            return (f"HTTP {status}: Cloudflare block/challenge page ('Attention Required' / 'Just a moment'); automated access is "
                    "refused and was not bypassed")
    if not 200 <= status < 300:
        return f"HTTP {status}"
    if not body:
        return "empty body"
    if is_html and len(body) < 400000:
        html = body.decode("utf-8", "replace")
        if "this page could not be found" in html.lower() and len(rules.visible_text(html).splitlines()) < _SOFT_404_MAX_VISIBLE_LINES:
            return ("soft 404: HTTP 200 but the page carries the site's 'This page could not be found' notice and almost no content "
                    "(login-gated or removed page)")
    return None


def fetch_one(src: dict, defaults: dict, getter: Callable | None = None, sleep: Callable[[float], None] = time.sleep) -> dict:
    """GET one source with retries and a byte cap. Returns {'ok', 'status', 'body', 'reason', ...}; never raises on network errors."""
    import requests

    getter = getter or requests.get
    cap = int(src.get("max_bytes") or defaults.get("max_bytes") or 31457280)
    timeout = (float(defaults.get("timeout_connect_s", 15)), float(defaults.get("timeout_read_s", 90)))
    retries = int(defaults.get("retries", 2))
    res: dict[str, Any] = {"ok": False, "status": None, "body": b"", "reason": None, "final_url": None, "redirect_chain": [],
                           "headers": {}, "attempts": 0, "retrieved_utc": None}
    for attempt in range(1, retries + 2):
        res["attempts"] = attempt
        try:
            resp = getter(src["url"], timeout=timeout, stream=True, allow_redirects=True)
        except requests.RequestException as e:
            res["reason"] = f"{type(e).__name__}: {e}"[:300]
            if attempt <= retries:
                sleep(min(2.0 * attempt, 8.0))
                continue
            return res
        res["retrieved_utc"] = utc_now_iso()
        res["status"] = resp.status_code
        if (resp.status_code == 429 or resp.status_code >= 500) and attempt <= retries:
            resp.close()
            sleep(min(2.0 * attempt, 8.0))
            continue
        chunks, total = [], 0
        try:
            for ch in resp.iter_content(65536):
                total += len(ch)
                if total > cap:
                    break
                chunks.append(ch)
        except requests.RequestException as e:
            res["reason"] = f"{type(e).__name__} while reading body: {e}"[:300]
            resp.close()
            if attempt <= retries:
                sleep(min(2.0 * attempt, 8.0))
                continue
            return res
        finally:
            resp.close()
        res["final_url"] = resp.url
        res["redirect_chain"] = [{"url": r.url, "status": r.status_code} for r in resp.history]
        res["headers"] = {k.lower(): v for k, v in resp.headers.items() if k.lower() in _KEEP_HEADERS}
        if total > cap:
            res["reason"] = f"body exceeds max_bytes={cap}; not saved"
            return res
        body = b"".join(chunks)
        res["body"] = body
        res["reason"] = classify_response(resp.status_code, dict(resp.headers), body)
        res["ok"] = res["reason"] is None
        return res
    return res


# ------------------------------------------------------------------------------------------------ saving


def _pdf_text(data: bytes) -> tuple[str | None, str]:
    try:
        import pypdf
    except ImportError:
        return None, "unavailable: pypdf is not installed in this environment"
    try:
        rd = pypdf.PdfReader(io.BytesIO(data))
        pages = []
        for i, pg in enumerate(rd.pages, 1):
            try:
                t = pg.extract_text() or ""
            except Exception as e:  # one bad page must not lose the rest
                t = f"[page text extraction failed: {type(e).__name__}]"
            pages.append(f"\n===== PAGE {i} =====\n{t}")
        return "".join(pages), f"pypdf {pypdf.__version__}"
    except Exception as e:
        return None, f"failed: {type(e).__name__}: {e}"[:200]


def _extract_text(kind: str, data: bytes) -> tuple[str | None, str | None, str | None]:
    """(text, title, method). Text-like bodies are returned decoded so they can be fingerprinted."""
    if kind == "html":
        html = data.decode("utf-8", "replace")
        return rules.visible_text(html), rules.page_title(html), "glp1r_design.rules.visible_text"
    if kind == "pdf":
        t, m = _pdf_text(data)
        return t, None, m
    if kind in _TEXT_LIKE:
        return data.decode("utf-8", "replace"), None, "raw body is text"
    return None, None, None


def _fingerprint(kind: str, data: bytes, text: str | None) -> str:
    """Change-detection hash: order-insensitive for HTML (streaming order varies), raw bytes otherwise."""
    if kind == "html" and text is not None:
        return sha256_text("\n".join(sorted(rules.normalise_text_for_hash(text).splitlines())))
    return sha256_bytes(data)


def _write_meta(path: Path, meta: dict) -> None:
    atomic_write_json(Path(str(path) + ".meta.json"), meta)


def save_source(snap: Path, src: dict, res: dict) -> dict:
    """Write raw body, extracted text and meta for one fetch result; return its fetch_report entry (paths relative to `snap`)."""
    kind = src["kind"]
    ext = KINDS[kind]
    ok = bool(res["ok"])
    rel = Path(src["name"] + ext) if ok else Path("_failed") / (src["name"] + ext)
    entry: dict[str, Any] = {
        "name": src["name"], "url": src["url"], "purpose": src["purpose"], "kind": kind, "required": bool(src.get("required")),
        "primary": bool(src.get("primary")), "volatile": bool(src.get("volatile")), "evidence_only": bool(src.get("evidence_only")),
        "expect": src.get("expect"), "discovered_from": src.get("discovered_from"), "ok": ok, "http_status": res["status"],
        "final_url": res.get("final_url"), "retrieved_utc": res.get("retrieved_utc"), "content_type": res["headers"].get("content-type"),
        "size_bytes": len(res["body"]) if res["body"] else None, "sha256": sha256_bytes(res["body"]) if res["body"] else None,
        "failure_reason": res["reason"], "attempts": res["attempts"]}
    meta = {"source_url": src["url"], "final_url": res.get("final_url"), "retrieved_utc": res.get("retrieved_utc"),
            "sha256": entry["sha256"], "http_status": res["status"], "content_type": entry["content_type"],
            "size_bytes": entry["size_bytes"], "note": src["purpose"], "name": src["name"], "kind": kind, "fetch_ok": ok,
            "failure_reason": res["reason"], "redirect_chain": res.get("redirect_chain", []), "response_headers": res["headers"],
            "attempts": res["attempts"], "discovered_from": src.get("discovered_from"), "saved_untouched": True,
            "fetched_by": "glp1r_design.fetch_rules"}
    if res["body"]:
        raw_path = snap / rel
        atomic_write_bytes(raw_path, res["body"])
        entry["raw_path"] = str(rel)
        meta["raw_path"] = str(rel)
        if ok:
            text, title, method = _extract_text(kind, res["body"])
            entry["title"] = meta["title"] = title
            entry["text_extraction"] = meta["text_extraction"] = method
            if text is not None and kind not in _TEXT_LIKE:
                tpath = snap / (src["name"] + ".txt")
                atomic_write_text(tpath, text)
                entry["text_path"] = meta["text_path"] = tpath.name
                entry["text_sha256"] = meta["text_sha256"] = sha256_file(tpath)
            elif text is not None:
                entry["text_path"] = meta["text_path"] = str(rel)
                entry["text_sha256"] = meta["text_sha256"] = entry["sha256"]
            entry["content_fingerprint"] = meta["content_fingerprint"] = _fingerprint(kind, res["body"], text)
        _write_meta(raw_path, meta)
    else:  # nothing to store: the meta still records the failure next to where the file would be
        _write_meta(snap / "_failed" / (src["name"] + ext), meta)
        entry["raw_path"] = None
    entry["meta_path"] = str(rel) + ".meta.json"
    return entry


# ------------------------------------------------------------------------------------------------ derived artefacts


def _derived_meta(snap: Path, name: str, path: Path, derived_from: dict, method: str, extra: dict | None = None) -> dict:
    ent = {"name": name, "path": path.name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
           "derived_from": derived_from["path"], "derived_from_sha256": derived_from["sha256"], "method": method,
           "created_utc": utc_now_iso(), **(extra or {})}
    _write_meta(path, {"source_url": derived_from.get("url"), "retrieved_utc": derived_from.get("retrieved_utc"), "sha256": ent["sha256"],
                       "http_status": None, "note": f"DERIVED, not fetched: {method}", **ent})
    return ent


def verify_copy_markdown_template(js: str) -> dict:
    """Does the page's client chunk build the clipboard text exactly the way `rules.faq_markdown` does?"""
    qa = bool(re.search(r"(?<!#)## \$\{e\.question\}(?:\n\n|\\n\\n)\$\{e\.answer\}", js))  # exactly two #: '###' is a different template
    join = bool(re.search(r'\.join\((?:"\\n\\n"|"\n\n")\)', js))
    checks = {"title": rules.FAQ_MD_TITLE in js, "intro": rules.FAQ_MD_INTRO in js, "question_answer_template": qa,
              "blank_line_join": join, "absolute_links": '.replaceAll("](/competitions/","](https://proteinbase.com/competitions/")' in js}
    return {"checks": checks, "verified": all(checks.values())}


def derive_challenge_artifacts(snap: Path, entry: dict, defaults: dict, getter: Callable | None, sleep: Callable[[float], None],
                               js_discovery: bool) -> list[dict]:
    """FAQ markdown / FAQ JSON / page props from the primary page's React props, and the client chunk behind "Copy Markdown"."""
    derived: list[dict] = []
    src = {"path": entry["raw_path"], "sha256": entry["sha256"], "url": entry["url"], "retrieved_utc": entry["retrieved_utc"]}
    html = (snap / entry["raw_path"]).read_text(encoding="utf-8", errors="replace")
    stem = entry["name"]
    props = rules.extract_rsc_props(html)
    faqs = rules.extract_faqs(html)
    if faqs is None:
        derived.append({"name": stem + ".faq", "error": "FAQ props not found in the page (layout changed?)", "ok": False})
        return derived
    template: dict[str, Any] = {"verified": None, "note": "template check skipped (--no-js-discovery)"}
    if js_discovery:
        template = _discover_copy_markdown_chunk(snap, entry, html, defaults, getter, sleep, derived)
    p = snap / f"{stem}.faq.md"
    atomic_write_text(p, rules.faq_markdown(faqs))
    derived.append(_derived_meta(snap, stem + ".faq.md", p, src,
                                 "FAQ rebuilt from the page's React props with the template of the 'Copy Markdown' button "
                                 "(lazy text chunks resolved); clipboard text is built client-side, no server endpoint exists",
                                 {"faq_items": len(faqs), "template_check": template}))
    pj = snap / f"{stem}.faq.json"
    atomic_write_json(pj, faqs)
    derived.append(_derived_meta(snap, stem + ".faq.json", pj, src, "same FAQ items with their numbers (JSON)"))
    pp = snap / f"{stem}.page_props.json"
    atomic_write_json(pp, {"targets": props["targets"], "unresolved_refs": props["unresolved_refs"]})
    derived.append(_derived_meta(snap, stem + ".page_props.json", pp, src,
                                 "structured target props (name, accession, residues, sequence, details, structure) from the page's React props"))
    return derived


def _discover_copy_markdown_chunk(snap: Path, entry: dict, html: str, defaults: dict, getter: Callable | None,
                                  sleep: Callable[[float], None], derived: list[dict]) -> dict:
    refs = [r for r in rules.rsc_client_references(html) if r["export"] == "CopyFaqButton"]
    if not refs:
        return {"verified": None, "note": "no CopyFaqButton client reference in the page; template unverified"}
    ref = refs[0]
    base = entry.get("final_url") or entry["url"]
    for chunk in reversed(ref["chunks"]):  # the defining chunk is the last one listed in practice; scan all, last first
        url = urljoin(base, chunk)
        if urlparse(url).netloc != urlparse(base).netloc:
            continue
        res = fetch_one({"url": url, "max_bytes": 4_000_000}, defaults, getter, sleep)
        if not res["ok"]:
            continue
        js = res["body"].decode("utf-8", "replace")
        if "Copy Markdown" in js and f"{ref['module_id']}," in js:
            p = snap / f"{entry['name']}.copy_markdown_chunk.js"
            atomic_write_bytes(p, res["body"])
            chk = verify_copy_markdown_template(js)
            derived.append(_derived_meta(snap, p.name, p, {"path": entry["raw_path"], "sha256": entry["sha256"], "url": url,
                                                           "retrieved_utc": res["retrieved_utc"]},
                                         "client script chunk that defines the 'Copy Markdown' button (module "
                                         f"{ref['module_id']}); fetched as a script file, saved untouched",
                                         {"chunk_url": url, "template_check": chk, "fetched_utc": res["retrieved_utc"]}))
            return {"verified": chk["verified"], "chunk_url": url, "checks": chk["checks"]}
        sleep(float(defaults.get("delay_s", 0.5)))
    return {"verified": None, "note": "defining chunk not found among the listed chunks; template unverified"}


def _norm_url(u: str) -> str:
    u = u.split("#", 1)[0].rstrip("/")
    return u


def faq_link_coverage(faq_md: str, sources: list[dict], excluded: list[dict]) -> dict:
    """Every link in the FAQ is a snapshotted source (url or alias) or a documented exclusion (`url_exact` / `url_prefix`);
    anything else is reported as not snapshotted."""
    links = sorted(set(re.findall(r"\]\((https?://[^)\s]+)\)", faq_md)))
    known: dict[str, str] = {}
    for s in sources:
        for u in [s["url"], *(s.get("aliases") or [])]:
            known[_norm_url(u)] = s["name"]
    covered, excl, missing = [], [], []
    for u in links:
        nu = _norm_url(u)
        if nu in known:
            covered.append({"url": u, "source": known[nu]})
            continue
        ex = next((e for e in excluded if (e.get("url_exact") and _norm_url(e["url_exact"]) == nu)
                   or (e.get("url_prefix") and u.startswith(e["url_prefix"]))), None)
        if ex:
            excl.append({"url": u, "reason": ex["reason"]})
        else:
            missing.append({"url": u, "reason": "not in rules_sources.yaml and not a documented exclusion"})
    return {"links": links, "snapshotted": covered, "excluded": excl, "not_snapshotted": missing}


# ------------------------------------------------------------------------------------------------ dataset statistics


def dataset_stats(snap: Path, src: dict, defaults: dict, getter: Callable | None) -> dict:
    """Stream the public dataset CSV to a temp file, summarise it (rules.proteinbase_length_stats), keep only the statistics."""
    import requests

    getter = getter or requests.get
    cap = int(src.get("max_bytes") or defaults.get("max_bytes"))
    tmp_dir = paths.TMP / "rules_dataset"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{src['name']}_{int(time.time())}.csv"
    t0 = utc_now_iso()
    try:
        resp = getter(src["url"], timeout=(15, 120), stream=True, allow_redirects=True)
        h = hashlib.sha256()
        n = 0
        with open(tmp, "wb") as fh:
            for ch in resp.iter_content(1 << 20):
                n += len(ch)
                if n > cap:
                    raise RuntimeError(f"dataset exceeds max_bytes={cap}")
                h.update(ch)
                fh.write(ch)
        if resp.status_code != 200 or n == 0:
            return {"name": src["name"], "ok": False, "reason": f"HTTP {resp.status_code}, {n} bytes", "url": src["url"]}
        stats = rules.proteinbase_length_stats(tmp)
        stats["source"] = {"url": src["url"], "retrieved_utc": t0, "sha256": h.hexdigest(), "size_bytes": n,
                           "http_status": resp.status_code, "etag": resp.headers.get("etag"),
                           "last_modified": resp.headers.get("last-modified"), "csv_kept": False,
                           "note": "CSV streamed to a temporary file, summarised, then deleted; re-download and compare sha256 to reproduce"}
        out = snap / "derived" / "proteinbase_dataset_stats.json"
        atomic_write_json(out, stats)
        _write_meta(out, {"source_url": src["url"], "retrieved_utc": t0, "sha256": sha256_file(out), "http_status": resp.status_code,
                          "note": "DERIVED summary statistics (see 'source' for the CSV hash)", "csv_sha256": h.hexdigest()})
        return {"name": src["name"], "ok": True, "path": str(out.relative_to(snap)), "sha256": sha256_file(out),
                "csv_sha256": h.hexdigest(), "csv_size_bytes": n, "retrieved_utc": t0, "rows": stats["n_rows"]}
    except Exception as e:  # recorded as a failure, never a silent skip
        return {"name": src["name"], "ok": False, "reason": f"{type(e).__name__}: {e}"[:300], "url": src["url"]}
    finally:
        tmp.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------ driver


def fetch_all(out_root: Path = rules.LIVE_ROOT, label_date: str | None = None, config_path: Path = rules.SOURCES_CONFIG,
              only: list[str] | None = None, dataset_stats_flag: bool = False, js_discovery: bool | None = None,
              getter: Callable | None = None, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Snapshot every configured source; returns the fetch report (also written as fetch_report.json)."""
    import requests

    cfg = load_sources(Path(config_path))
    defaults = cfg["defaults"]
    label = label_date or label_for_today()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", label):
        raise ValueError(f"--date must be YYYY-MM-DD, got {label!r}")
    snap = next_snapshot_dir(Path(out_root), label)
    started = utc_now_iso()
    srcs = [s for s in cfg["sources"] if (not only or s["name"] in only)]
    if only:
        unknown = sorted(set(only) - {s["name"] for s in cfg["sources"]})
        if unknown:
            raise ValueError(f"unknown source name(s): {unknown}")
    js_on = bool(defaults.get("js_discovery", True)) if js_discovery is None else js_discovery
    entries: list[dict] = []
    ds_result: dict | None = None
    primary_first = sorted(srcs, key=lambda s: (not s.get("primary"), cfg["sources"].index(s)))
    delay = float(defaults.get("delay_s", 0.5))
    for i, s in enumerate(primary_first):
        if s["kind"] == "dataset_csv":
            if dataset_stats_flag or (only and s["name"] in only):
                ds_result = dataset_stats(snap, s, defaults, getter)
                entries.append({"name": s["name"], "url": s["url"], "purpose": s["purpose"], "kind": s["kind"], "required": False,
                                "primary": False, "volatile": True, "evidence_only": True, "ok": bool(ds_result["ok"]),
                                "http_status": 200 if ds_result["ok"] else None, "retrieved_utc": ds_result.get("retrieved_utc"),
                                "sha256": ds_result.get("csv_sha256"), "size_bytes": ds_result.get("csv_size_bytes"),
                                "raw_path": None, "failure_reason": ds_result.get("reason"),
                                "note": "CSV not kept; summary in derived/proteinbase_dataset_stats.json",
                                "content_fingerprint": ds_result.get("csv_sha256") if ds_result["ok"] else None,
                                "discovered_from": s.get("discovered_from")})
            continue
        if s.get("enabled") is False and not (only and s["name"] in only):
            continue
        log.info("fetching %s", s["name"])
        res = fetch_one(s, defaults, getter, sleep)
        entries.append(save_source(snap, s, res))
        if i < len(primary_first) - 1:
            sleep(delay)
    derived: list[dict] = []
    coverage = None
    prim = next((e for e in entries if e.get("primary") and e["ok"]), None)
    if prim:
        derived += derive_challenge_artifacts(snap, prim, defaults, getter, sleep, js_on)
        faq_md = next((d for d in derived if d.get("name", "").endswith(".faq.md")), None)
        if faq_md:
            coverage = faq_link_coverage((snap / faq_md["path"]).read_text(encoding="utf-8"), cfg["sources"], cfg["excluded_links"])
    if ds_result and ds_result.get("ok"):
        derived.append({"name": "proteinbase_dataset_stats.json", "path": ds_result["path"], "sha256": ds_result["sha256"],
                        "derived_from": ds_result.get("csv_sha256"), "method": "rules.proteinbase_length_stats on the public CSV (CSV not kept)"})
    failures = [{"name": e["name"], "url": e["url"], "http_status": e.get("http_status"), "reason": e.get("failure_reason"),
                 "required": bool(e.get("required")), "expected": e.get("expect")} for e in entries if not e["ok"]]
    report = {"schema": rules.FETCH_REPORT_SCHEMA, "label_date": label, "snapshot_dir": str(snap), "started_utc": started,
              "finished_utc": utc_now_iso(), "config": {"path": str(config_path), "sha256": sha256_file(Path(config_path))},
              "client": {"library": f"requests {requests.__version__}", "user_agent": requests.utils.default_user_agent(),
                         "identity_headers_sent": False, "cookies": "none", "accounts": "none"},
              "sources": entries, "derived": derived, "failures": failures, "faq_link_coverage": coverage,
              "counts": {"sources": len(entries), "ok": sum(1 for e in entries if e["ok"]), "failed": len(failures)}}
    atomic_write_json(snap / rules.FETCH_REPORT_NAME, report)
    return report


def cmd_rules(args: argparse.Namespace) -> int:
    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    try:
        rep = fetch_all(out_root=Path(args.out_dir), label_date=args.date, config_path=Path(args.config), only=only,
                        dataset_stats_flag=args.dataset_stats, js_discovery=False if args.no_js_discovery else None)
    except Exception as e:
        print(f"glp1r fetch rules: {type(e).__name__}: {e}")
        return 1
    c = rep["counts"]
    unexpected_required = [f for f in rep["failures"] if f["required"] and not f["expected"]]
    print(f"snapshot {rep['snapshot_dir']}: {c['ok']}/{c['sources']} sources ok, {c['failed']} failed "
          f"({sum(1 for f in rep['failures'] if f['expected'])} expected access blocks)")
    for f in rep["failures"]:
        print(f"  FAILED {f['name']}: {f['reason']}" + (f" [expected: {f['expected']}]" if f["expected"] else ""))
    return 4 if unexpected_required else 0


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-dir", default=str(rules.LIVE_ROOT), help="root of the dated snapshot directories")
    p.add_argument("--date", default=None, help="snapshot label YYYY-MM-DD (default: today, US Eastern); never overwrites")
    p.add_argument("--config", default=str(rules.SOURCES_CONFIG))
    p.add_argument("--only", default=None, help="comma-separated source names (default: all enabled)")
    p.add_argument("--dataset-stats", action="store_true", help="also stream the 46 MB public Proteinbase CSV and keep only statistics")
    p.add_argument("--no-js-discovery", action="store_true", help="do not fetch script chunks to verify the Copy-Markdown template")


def register_fetch(subparsers) -> None:
    p = subparsers.add_parser("rules", help="snapshot the live challenge rules + format-evidence sources (references/live/<date>/)")
    add_arguments(p)
    p.set_defaults(func=cmd_rules)


def main(argv: list[str] | None = None) -> int:
    """Stand-alone entry point (`python -m glp1r_design.fetch_rules ...`), independent of the other CLI modules."""
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.fetch_rules", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    return cmd_rules(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
