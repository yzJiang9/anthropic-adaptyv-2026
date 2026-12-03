#!/usr/bin/env python3
"""Validate a Proteinbase-style submission CSV against the rules recorded in requirements.yaml (challenge page + selection prompt + FAQ).

Usage: $TFR1_PY -I workflow/validate_submission.py final_ranked.csv [--max_rows 20] [--json report.json] [--no_tag_check] [--class_check {fail,warn,off}]
Checks (each reported PASS/FAIL/WARN/INFO, never silently skipped):
  columns name,sequence,molecule_class present; <= max_rows rows; row order is the ranking (cannot be verified here - reported as INFO);
  molecule_class in {protein,nanobody,scfv,fab_kappa,fab_lambda}; sequences upper-case canonical 20 aa only (Fab: two chains separated by ':');
  per-chain length 10..250; no duplicate names/sequences (case-insensitive); names ASCII [A-Za-z0-9_-], <=40 chars, no identifying tokens;
  no capture tag / affinity tag / linker motifs in the submitted sequence. The submitted sequence is ASSUMED tag-free, UNVERIFIED (requirements.yaml D6):
      no saved source says who appends the C-terminal Twin-Strep capture tag (the organizers at construct level, or the participant sequence itself).
      The tag check therefore enforces OUR assumption, not a published organizer rule. A caveat line is always printed. --no_tag_check turns the tag/linker
      FAIL into a WARN (use it only after the organizers have confirmed IN WRITING that the participant sequence must carry the tag; the validator then does
      NOT check that a tag is present). Get that confirmation before upload (review_checklist.md A).
  declared molecule_class agrees with a numbering-tool annotation (--class_check, default fail): the organizers decide nanobody/antibody status from an
      ANARCI-type annotation, not from the declared class (FAQ 1, selection Hard rules; requirements.yaml molecule_class_rule, D13). The annotation here is
      antpack/IMGT numbering through the code that workflow/novelty_estimate.py vendors (tools/binder-prescreen ProteinTyper CDR module): it is OUR
      approximation of the organizers' typer. A declared 'protein' that numbers as a V domain, a declared nanobody/scfv/fab that does not (or has the wrong
      chain layout), or a fab_kappa/fab_lambda whose light chain is annotated as the other type is reported as FAIL (--class_check warn: WARN).
      If the numbering backend cannot be loaded the check is NOT run and a WARN says so.
  no 'X' or other ambiguity codes; no text outside the allowed alphabet.
Exit code 0 only if there is no FAIL.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import sys

ALPHABET = set("ACDEFGHIKLMNPQRSTVWY")
CLASSES = {"protein", "nanobody", "scfv", "fab_kappa", "fab_lambda"}
FORBIDDEN_NAME_TOKENS = ("gerstein", "yale", "yj329", "claude", "anthropic", "adaptyv")   # identifying / sponsor tokens; names are published as submitted
TAG_MOTIFS = {"Strep-tag II (WSHPQFEK)": "WSHPQFEK", "His6 tag": "HHHHHH", "FLAG tag": "DYKDDDDK", "HA tag": "YPYDVPDYA", "Twin-Strep linker GGGSGGGS": "GGGSGGGS", "Myc tag": "EQKLISEEDL"}
TAG_CAVEAT = ("ASSUMED tag-free, unverified (requirements.yaml D6): no saved source says who adds the C-terminal Twin-Strep capture tag or linker. "
              "Obtain WRITTEN confirmation (Proteinbase Slack, upload-form help text or CSV-template notes) before upload. "
              "The tag/linker check below enforces our assumption, not a published organizer rule; --no_tag_check switches the FAIL off.")
CLASS_APPROX = ("antpack/IMGT annotation through workflow/novelty_estimate.py is OUR approximation of the organizers' typer (requirements.yaml D13); "
                "--class_check warn downgrades this to a WARN")


def _default_annotator():
    """Return (annotate, None) or (None, reason).

    annotate(items) -> list of {'id', 'error', 'chains': {'H': {...}, 'L': {...}}} for items {'id', 'seq', 'mol'}; it is Numbering.task('query', ...) of
    workflow/novelty_estimate.py (stdlib-only at import time). The numbering itself runs in-process when antpack + prescreen are importable, otherwise in a
    subprocess under the prescreen venv (envs/prescreen/bin/python), exactly as novelty_estimate.py does."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "novelty_estimate.py")
    if not os.path.exists(path):
        return None, f"{path} not found"
    try:
        spec = importlib.util.spec_from_file_location("tfr1_novelty_estimate_for_validator", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        numbering = mod.Numbering()
    except Exception as exc:  # noqa: BLE001 - any import problem means: not run, say so
        return None, f"cannot import workflow/novelty_estimate.py ({type(exc).__name__}: {exc})"
    if not numbering.available:
        return None, "antibody numbering backend unavailable (antpack/prescreen not importable here and the prescreen venv python does not exist)"
    return (lambda items: numbering.task("query", items)), None


def _annotated_kind(res: dict) -> str:
    """none | single_heavy | single_light | paired | error, from one numbering result."""
    if res.get("error"):
        return "error"
    chains = res.get("chains") or {}
    has_h, has_l = "H" in chains, "L" in chains
    if has_h and has_l:
        return "paired"
    if has_h:
        return "single_heavy"
    if has_l:
        return "single_light"
    return "none"


def _class_consistency(entries: list, mode: str, annotator, add) -> None:
    """entries: list of (tag, declared_class, chains) for rows whose sequence passed the alphabet check. Reports via add(level, what, detail)."""
    if mode == "off":
        add("INFO", "molecule_class/annotation consistency check switched off (--class_check off); NOT RUN")
        return
    if not entries:
        return
    reason = None
    if annotator is None:
        annotator, reason = _default_annotator()
    if annotator is None:
        add("WARN", "molecule_class/annotation consistency check NOT RUN", reason or "no numbering backend")
        return
    items = [{"id": str(i), "seq": "".join(chains), "mol": "auto"} for i, (_, _, chains) in enumerate(entries)]
    try:
        results = annotator(items)
        by_id = {str(r["id"]): r for r in results}
    except Exception as exc:  # noqa: BLE001
        add("WARN", "molecule_class/annotation consistency check NOT RUN", f"numbering backend failed: {type(exc).__name__}: {str(exc)[-300:]}")
        return
    bad = "FAIL" if mode == "fail" else "WARN"
    for i, (tag, cls, _chains) in enumerate(entries):
        res = by_id.get(str(i))
        if res is None:
            add("WARN", f"{tag}: no numbering result returned; class/annotation check not run for this row")
            continue
        kind = _annotated_kind(res)
        if kind == "error":
            add("WARN", f"{tag}: numbering tool error, class/annotation check not run for this row", str(res.get("error"))[:200])
            continue
        chains = res.get("chains") or {}
        light = (chains.get("L") or {}).get("chain_name")       # antpack: 'K' (kappa) or 'L' (lambda)
        ok, why = True, ""
        if cls == "protein":
            ok = kind == "none"
            why = f"declared 'protein' but the numbering tool annotates an antibody-like V domain ({kind}); the organizers would type it as nanobody/antibody (FAQ 1)"
        elif cls == "nanobody":
            ok = kind == "single_heavy"
            why = f"declared 'nanobody' but the numbering annotation is '{kind}' (expected one heavy-type V domain); an unannotated VHH is typed as a generic protein and fails 'nanobodyness' (FAQ 1, 8)"
        elif cls == "scfv":
            ok = kind == "paired"
            why = f"declared 'scfv' but the numbering annotation is '{kind}' (expected VH + VL)"
        elif cls in ("fab_kappa", "fab_lambda"):
            ok = kind == "paired"
            why = f"declared '{cls}' but the numbering annotation is '{kind}' (expected VH + VL)"
            if ok and light in ("K", "L"):
                want = "K" if cls == "fab_kappa" else "L"
                if light != want:
                    ok = False
                    why = f"declared '{cls}' but the light chain is annotated {'kappa' if light == 'K' else 'lambda'}"
        if ok:
            add("PASS", f"{tag}: declared class '{cls}' agrees with the numbering annotation ({kind}" + (f", light chain {light}" if light else "") + ")")
        else:
            add(bad, f"{tag}: {why}", CLASS_APPROX)


def check(rows: list[dict], max_rows: int, tag_check: bool = True, class_check: str = "fail", annotator=None) -> list[tuple[str, str, str]]:
    """tag_check False: tag/linker motifs are WARN instead of FAIL. class_check: 'fail' | 'warn' | 'off'. annotator: callable(items) -> results (tests inject a fake)."""
    out: list[tuple[str, str, str]] = []
    def add(level, what, detail=""):
        out.append((level, what, detail))
    cols = set(rows[0].keys()) if rows else set()
    for c in ("name", "sequence", "molecule_class"):
        add("PASS" if c in cols else "FAIL", f"column '{c}' present")
    if not rows or not {"name", "sequence", "molecule_class"} <= cols:
        return out
    add("PASS" if len(rows) <= max_rows else "FAIL", f"row count {len(rows)} <= {max_rows}")
    add("INFO", "row order is interpreted by the organizers as the ranking (top row = highest); verify manually")
    add("INFO", "capture-tag convention: " + TAG_CAVEAT if tag_check else "capture-tag convention: " + TAG_CAVEAT + " (tag/linker check is SWITCHED OFF: --no_tag_check)")
    names = [r["name"] for r in rows]
    add("PASS" if len(set(names)) == len(names) else "FAIL", "unique names")
    seqs = [r["sequence"].strip().upper() for r in rows]
    add("PASS" if len(set(seqs)) == len(seqs) else "FAIL", "unique sequences (case-insensitive)")
    tag_level = "FAIL" if tag_check else "WARN"
    class_entries = []
    for i, r in enumerate(rows, 1):
        tag = f"row {i} ({r['name']})"
        cls = r["molecule_class"]
        if cls == "single_chain":   # spelling used by the public template CSV; the challenge page says 'protein' (requirements.yaml D8)
            add("WARN", f"{tag}: molecule_class 'single_chain' is the public template's spelling; challenge page FAQ 5 says 'protein' - confirm on the upload form")
            cls = "protein"
        if cls not in CLASSES:
            add("FAIL", f"{tag}: molecule_class '{cls}' not in {sorted(CLASSES)}")
        seq = r["sequence"]
        if seq != seq.strip() or seq != seq.upper():
            add("FAIL", f"{tag}: whitespace or lower-case in sequence")
        chains = seq.strip().upper().split(":")
        chain_layout_ok = True
        if cls in ("fab_kappa", "fab_lambda") and len(chains) != 2:
            add("FAIL", f"{tag}: Fab needs 'VH:VL'")
            chain_layout_ok = False
        if cls == "scfv" and len(chains) == 2:
            add("WARN", f"{tag}: scFv written as VH:VL (the public template's scFv example does this too); the organizers may reformat the linker")
        elif cls not in ("fab_kappa", "fab_lambda") and len(chains) != 1:
            add("FAIL", f"{tag}: ':' chain separator only allowed for Fab (or VH:VL scFv)")
            chain_layout_ok = False
        alphabet_ok = True
        for k, ch in enumerate(chains):
            bad = sorted(set(ch) - ALPHABET)
            if bad:
                add("FAIL", f"{tag}: chain {k+1} has non-canonical residues {''.join(bad)}")
                alphabet_ok = False
            if not (10 <= len(ch) <= 250):
                add("FAIL", f"{tag}: chain {k+1} length {len(ch)} outside 10..250")
            for label, motif in TAG_MOTIFS.items():
                if motif in ch:
                    add(tag_level, f"{tag}: contains {label}; tags/linkers must not be part of the submitted sequence (ASSUMED convention, D6: unverified)")
        if cls in CLASSES and alphabet_ok and chain_layout_ok and seq == seq.strip() and seq == seq.upper():
            class_entries.append((tag, cls, chains))
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", r["name"]):
            add("FAIL", f"{tag}: name must match [A-Za-z0-9_-]{{1,40}}")
        low = r["name"].lower()
        for t in FORBIDDEN_NAME_TOKENS:
            if t in low:
                add("FAIL", f"{tag}: name contains identifying/sponsor token '{t}' (names are published as submitted)")
    _class_consistency(class_entries, class_check, annotator, add)
    if not any(l == "FAIL" for l, _, _ in out):
        add("PASS", "no failing check")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--max_rows", type=int, default=20); ap.add_argument("--json", default=None)
    ap.add_argument("--no_tag_check", action="store_true",
                    help="downgrade the tag/linker-motif FAIL to a WARN (only after WRITTEN organizer confirmation that the participant sequence must carry the tag; requirements.yaml D6)")
    ap.add_argument("--class_check", choices=("fail", "warn", "off"), default="fail",
                    help="declared molecule_class vs numbering-tool annotation (FAQ 1, D13): mismatch = FAIL (default) / WARN / check off")
    a = ap.parse_args()
    with open(a.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    res = check(rows, a.max_rows, tag_check=not a.no_tag_check, class_check=a.class_check)
    for level, what, detail in res:
        print(f"{level:5s} {what} {detail}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump([{"level": l, "check": w, "detail": d} for l, w, d in res], fh, indent=1)
    return 1 if any(l == "FAIL" for l, _, _ in res) else 0


if __name__ == "__main__":
    sys.exit(main())
