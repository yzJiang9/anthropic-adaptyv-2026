#!/usr/bin/env python3
"""Track 'mouse': append (or reorder) tasks of work/mouse_diag/queue/tasks.tsv.

  queue_add.py boltz-seed  --of mdiag_b1_msa --seeds 2 3        confirmation re-runs of a Boltz-2 factor (same YAML dir, other seed; tags <tag>_s2 ...)
  queue_add.py boltz-new   --tag mdiag_b1b_msa_uniref --factor B1b [--seed 1 --recycling 3 --sampling 200 --samples 1 --inputs work/mouse_diag/inputs/<tag>]
  queue_add.py af2-new     --tag mdiag_a4_msa --factor A4 [--seed 0 --recycling 3] --extra "--msa human=/p;mouse=/q"
  queue_add.py af2-models  --of mdiag_a2_tpl --models 3 4 5        confirmation of an AF2 factor with the other models (tag <tag>_m345)
  queue_add.py front TAG [TAG ...]                                 move tasks to the front of the not-yet-claimed part of the queue
Every added task is appended once (a tag already present is refused).
"""
import argparse
import os
import sys

Q = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha/work/mouse_diag/queue"
COLS = ["kind", "tag", "factor", "seed", "recycling", "sampling", "samples", "inputs", "extra", "hours"]


def load():
    lines = [l.rstrip("\n") for l in open(f"{Q}/tasks.tsv") if l.strip()]
    return lines[0].split("\t"), [l.split("\t") for l in lines[1:]]


def save(hdr, rows):
    tmp = f"{Q}/tasks.tsv.tmp{os.getpid()}"
    open(tmp, "w").write("\n".join(["\t".join(hdr)] + ["\t".join(r) for r in rows]) + "\n")
    os.replace(tmp, f"{Q}/tasks.tsv")


def add(rows, row):
    assert row[1] not in {r[1] for r in rows}, f"tag {row[1]} already queued"
    rows.append([str(x) for x in row])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("boltz-seed"); p.add_argument("--of", required=True); p.add_argument("--seeds", nargs="+", type=int, required=True)
    p = sub.add_parser("boltz-new"); p.add_argument("--tag", required=True); p.add_argument("--factor", required=True); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycling", type=int, default=3); p.add_argument("--sampling", type=int, default=200); p.add_argument("--samples", type=int, default=1); p.add_argument("--inputs", default=""); p.add_argument("--hours", default="0.7")
    p = sub.add_parser("af2-new"); p.add_argument("--tag", required=True); p.add_argument("--factor", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recycling", type=int, default=3); p.add_argument("--extra", default="-"); p.add_argument("--hours", default="0.5")
    p = sub.add_parser("af2-models"); p.add_argument("--of", required=True); p.add_argument("--models", nargs="+", type=int, required=True)
    p = sub.add_parser("front"); p.add_argument("tags", nargs="+")
    a = ap.parse_args()
    hdr, rows = load()
    byt = {r[1]: r for r in rows}
    if a.cmd == "boltz-seed":
        r0 = byt[a.of]
        for s in a.seeds:
            add(rows, ["boltz", f"{a.of}_s{s}", r0[2], s, r0[4], r0[5], r0[6], r0[7], "-", r0[9]])
    elif a.cmd == "boltz-new":
        add(rows, ["boltz", a.tag, a.factor, a.seed, a.recycling, a.sampling, a.samples, a.inputs or f"work/mouse_diag/inputs/{a.tag}", "-", a.hours])
    elif a.cmd == "af2-new":
        add(rows, ["af2", a.tag, a.factor, a.seed, a.recycling, "-", "-", "work/mouse_diag/set.tsv", a.extra, a.hours])
    elif a.cmd == "af2-models":
        r0 = byt[a.of]
        extra = r0[8]
        base = "" if extra == "-" else extra
        assert "--models" not in base, "source task already restricts the models"
        ms = ",".join(f"model_{m}_multimer_v3" for m in a.models)
        add(rows, ["af2", f"{a.of}_m{''.join(map(str, a.models))}", r0[2], r0[3], r0[4], "-", "-", r0[7], (base + " --models " + ms).strip(), r0[9]])
    elif a.cmd == "front":
        done = {t for t in os.listdir(f"{Q}/done")} | {t for t in os.listdir(f"{Q}/failed")}
        claimed = set(os.listdir(f"{Q}/claim"))
        keep_front = [r for r in rows if r[1] in done or r[1] in claimed]
        move = [byt[t] for t in a.tags if t not in done and t not in claimed]
        rest = [r for r in rows if r not in keep_front and r not in move]
        rows = keep_front + move + rest
    save(hdr, rows)
    print("\n".join(f"{r[0]}\t{r[1]}\t{r[3]}\t{r[4]}" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
