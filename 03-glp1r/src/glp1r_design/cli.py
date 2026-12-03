"""`glp1r` command line. Each pipeline module exposes `register(subparsers)` and is imported lazily, so a
partially built package still works. Commands mirror the campaign stages:
audit, fetch, prepare, controls, generate, predict, evaluate, novelty, rank, export, campaign, ledger, autopilot, review.
"""
from __future__ import annotations

import argparse
import importlib
import sys

# command -> module that implements `register(subparsers)`
COMMAND_MODULES = {
    "audit": "glp1r_design.audit",
    "fetch": "glp1r_design.fetch",
    "prepare": "glp1r_design.prepare",
    "controls": "glp1r_design.controls",
    "generate": "glp1r_design.generate",
    "predict": "glp1r_design.predict",
    "evaluate": "glp1r_design.evaluate",
    "novelty": "glp1r_design.novelty",
    "rank": "glp1r_design.rank",
    "export": "glp1r_design.export",
    "campaign": "glp1r_design.campaign",
    "ledger": "glp1r_design.ledger",
    "autopilot": "glp1r_design.autopilot",
    "review": "glp1r_design.review",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="glp1r", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", metavar="<command>")
    for name, modname in COMMAND_MODULES.items():
        try:
            mod = importlib.import_module(modname)
        except ModuleNotFoundError as e:
            if e.name != modname:  # a real missing dependency inside an existing module: surface it
                raise
            sp = sub.add_parser(name, help="(not implemented yet)")
            sp.set_defaults(func=lambda a, n=name: _not_implemented(n))
            continue
        mod.register(sub)
    return p


def _not_implemented(name: str) -> int:
    print(f"glp1r {name}: module not implemented yet", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
