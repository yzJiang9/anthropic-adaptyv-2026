#!/usr/bin/env python3
"""Atomic helper for campaign/RUN_STATE.json.   usage:
    state.py patch '<json deep-merge patch>' [--note 'text']   merge a patch (dict keys merged recursively; lists replaced)
    state.py append <key> '<json item>'                         append an item to a top-level list
    state.py show
Every patch also appends {utc, note, keys} to `history` so the file doubles as a change log."""
import sys, json, os, tempfile, datetime
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "RUN_STATE.json"


def load():
    return json.loads(P.read_text()) if P.exists() else {"schema_version": 1, "history": []}


def save(d):
    d["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fd, tmp = tempfile.mkstemp(dir=P.parent, prefix=".RUN_STATE.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=1, sort_keys=False, ensure_ascii=False)
    os.replace(tmp, P)


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v


def main():
    cmd = sys.argv[1]
    d = load()
    if cmd == "show":
        print(json.dumps(d, indent=1, ensure_ascii=False)); return
    if cmd == "patch":
        patch = json.loads(sys.argv[2]); note = sys.argv[sys.argv.index("--note") + 1] if "--note" in sys.argv else ""
        merge(d, patch)
        d.setdefault("history", []).append({"utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "note": note, "keys": sorted(patch)})
    elif cmd == "append":
        d.setdefault(sys.argv[2], []).append(json.loads(sys.argv[3]))
    else:
        sys.exit(__doc__)
    save(d)


if __name__ == "__main__":
    main()
