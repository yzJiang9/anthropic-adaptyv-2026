"""`glp1r fetch <target>` dispatcher.

Each fetch target lives in its own module (written by a different owner) exposing `register_fetch(subparsers)`:
  glp1r_design.fetch_rules       -> `glp1r fetch rules ...`        (challenge page, FAQ, vendor/assay docs, requirements JSON)
  glp1r_design.fetch_structures  -> `glp1r fetch structures|uniprot ...` (UniProt, PDB mmCIF, RCSB metadata)
Every fetched file must be saved untouched with a `<file>.meta.json` {source_url, retrieved_utc, sha256, http_status, note}.
"""
from __future__ import annotations

import argparse
import importlib

FETCH_MODULES = (
    "glp1r_design.fetch_rules",
    "glp1r_design.fetch_structures",
)


def register(subparsers) -> None:
    p = subparsers.add_parser("fetch", help="fetch and audit external sources (rules, UniProt, structures)")
    sub = p.add_subparsers(dest="fetch_target", metavar="<target>")
    for modname in FETCH_MODULES:
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError as e:
            if e.name != modname:
                raise
            continue
        mod.register_fetch(sub)
    p.set_defaults(func=lambda a, _p=p: _usage(_p))


def _usage(p: argparse.ArgumentParser) -> int:
    p.print_help()
    return 1
