#!/usr/bin/env python3
"""Incrementally extend round2/audit/novelty_table.csv to the rows of round2/audit/audit_table.csv that it does
not contain yet (the audit table keeps growing while the waves run).

  python3 scripts/r3_novelty_update.py [--audit round2/audit/audit_table.csv] [--table round2/audit/novelty_table.csv] [--no-esm]

New rows (key backbone,variant) are written to round2/novelty/upd_<stamp>_in.csv, screened with
round2/novelty/run.sh (Slurm, blocks until done), and appended; the status/origin/family columns of all rows are
refreshed from the current audit table; row order follows the audit table. Hit tables are appended to
round2/novelty/novelty_table_all.hits_{seq,struct}.tsv.
"""
import argparse, csv, os, subprocess, sys, time

R = '/gpfs/gibbs/pi/gerstein/yj329/EGFR'
ap = argparse.ArgumentParser()
ap.add_argument('--audit', default=f'{R}/round2/audit/audit_table.csv')
ap.add_argument('--table', default=f'{R}/round2/audit/novelty_table.csv')
ap.add_argument('--no-esm', action='store_true')
a = ap.parse_args()

audit = list(csv.DictReader(open(a.audit)))
key = lambda r: (r['backbone'], r['variant'])
old = list(csv.DictReader(open(a.table))) if os.path.exists(a.table) else []
have = {key(r) for r in old}
new = [r for r in audit if key(r) not in have]
print(f'audit rows {len(audit)}, in novelty table {len(have)}, new {len(new)}', flush=True)
cols = list(csv.DictReader(open(a.table)).fieldnames) if old else []
rows = {key(r): r for r in old}
if new:
    stamp = time.strftime('%Y%m%d_%H%M%S')
    inp, out = f'{R}/round2/novelty/upd_{stamp}_in.csv', f'{R}/round2/novelty/upd_{stamp}_out.csv'
    with open(inp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(new[0].keys()))
        w.writeheader()
        w.writerows(new)
    cmd = [f'{R}/round2/novelty/run.sh', inp, out] + (['--no-esm'] if a.no_esm else [])
    subprocess.check_call(cmd)
    rd = csv.DictReader(open(out))
    for c in rd.fieldnames:
        if c not in cols:
            cols.append(c)
    for r in rd:
        rows[key(r)] = r
    for ext in ('hits_seq', 'hits_struct'):
        lines = open(out[:-4] + f'.{ext}.tsv').read().splitlines()[1:]
        with open(f'{R}/round2/novelty/novelty_table_all.{ext}.tsv', 'a') as f:
            f.write('\n'.join(lines) + '\n')
by_audit = {key(r): r for r in audit}
final = []
for r in audit:
    k = key(r)
    if k in rows:
        o = rows[k]
        for c in ('status', 'origin', 'family'):  # refresh from the current audit table
            if c in r and c in o:
                o[c] = r[c]
        final.append(o)
tmp = a.table + '.tmp'
with open(tmp, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols, restval='')
    w.writeheader()
    w.writerows(final)
os.replace(tmp, a.table)
print(f'wrote {a.table}: {len(final)} rows')
