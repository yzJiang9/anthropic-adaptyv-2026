#!/usr/bin/env python3
"""log_slurm_jobs.py -- record Slurm jobs of the novelty pipeline in a TSV (upsert by job id).

  log_slurm_jobs.py --tsv novelty/slurm_jobs.tsv --purpose "novelty seq search" --outdir <dir> JOBID [JOBID ...]

For every job id (arrays: the base id; every array task is recorded as <id>_<k>) the accounting record from
`sacct` (times in UTC via TZ=UTC) is written: partition, account, allocated CPUs, requested memory, time limit,
submit/start/end, elapsed, state, exit code, MaxRSS of the batch step.  Calling it again for the same ids
refreshes the rows (so elapsed time and state are filled in after the jobs finished).  Rows of other ids are kept.
Never prints credentials; only calls sacct (read-only).
"""
import argparse, csv, os, subprocess, sys, time

COLS = ['job_id', 'job_name', 'purpose', 'partition', 'account', 'alloc_cpus', 'req_mem', 'time_limit',
        'submit_utc', 'start_utc', 'end_utc', 'elapsed', 'elapsed_s', 'state', 'exit_code', 'max_rss_gb',
        'node', 'outdir', 'logged_utc']
FMT = 'JobID,JobName,Partition,Account,AllocCPUS,ReqMem,Timelimit,Submit,Start,End,Elapsed,ElapsedRaw,State,ExitCode,MaxRSS,NodeList'


def sacct(job_ids):
    env = dict(os.environ, TZ='UTC')
    out = subprocess.run(['sacct', '-j', ','.join(job_ids), '--parsable2', '--noheader', '--format=' + FMT],
                         capture_output=True, text=True, env=env)
    if out.returncode != 0:
        sys.stderr.write(f'sacct failed: {out.stderr.strip()}\n')
        return []
    return [dict(zip(FMT.split(','), l.split('|'))) for l in out.stdout.splitlines() if l.strip()]


def rss_gb(s):
    s = (s or '').strip()
    if not s:
        return ''
    mult = {'K': 1 / 1024 ** 2, 'M': 1 / 1024, 'G': 1.0, 'T': 1024.0}
    try:
        return f'{float(s[:-1]) * mult[s[-1]]:.2f}' if s[-1] in mult else f'{float(s) / 1024 ** 3:.2f}'
    except ValueError:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True)
    ap.add_argument('--purpose', default='')
    ap.add_argument('--outdir', default='')
    ap.add_argument('--retries', type=int, default=6, help='re-query sacct while the end time is not yet known')
    ap.add_argument('jobs', nargs='+')
    a = ap.parse_args()
    recs = []
    for k in range(a.retries):
        recs = sacct(a.jobs)
        main_rows = [r for r in recs if '.' not in r['JobID']]
        done = main_rows and all(r['End'] not in ('Unknown', 'None', '') or r['State'].startswith('PENDING') for r in main_rows)
        if done or k == a.retries - 1:
            break
        time.sleep(10)
    batch_rss = {r['JobID'].split('.')[0]: rss_gb(r['MaxRSS']) for r in recs if r['JobID'].endswith('.batch')}
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    new = {}
    for r in recs:
        if '.' in r['JobID']:
            continue
        jid = r['JobID']
        new[jid] = dict(job_id=jid, job_name=r['JobName'], purpose=a.purpose, partition=r['Partition'], account=r['Account'],
                        alloc_cpus=r['AllocCPUS'], req_mem=r['ReqMem'], time_limit=r['Timelimit'], submit_utc=r['Submit'],
                        start_utc=r['Start'], end_utc=r['End'], elapsed=r['Elapsed'], elapsed_s=r['ElapsedRaw'],
                        state=r['State'], exit_code=r['ExitCode'], max_rss_gb=batch_rss.get(jid, ''), node=r['NodeList'],
                        outdir=a.outdir, logged_utc=now)
    old = []
    if os.path.exists(a.tsv):
        with open(a.tsv, newline='') as f:
            old = list(csv.DictReader(f, delimiter='\t'))
    kept = []
    for r in old:
        if r['job_id'] in new:   # refresh: keep the earlier purpose/outdir if the new call gave none
            for k in ('purpose', 'outdir'):
                if not new[r['job_id']][k]:
                    new[r['job_id']][k] = r.get(k, '')
        else:
            kept.append(r)
    rows = kept + list(new.values())
    tmp = a.tsv + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter='\t', extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.tsv)
    print(f'{a.tsv}: {len(new)} job record(s) written/refreshed ({len(rows)} rows total)')
    missing = [j for j in a.jobs if not any(k == j or k.startswith(j + '_') for k in new)]
    if missing:
        print(f'WARNING: no sacct record (yet) for: {missing}', file=sys.stderr)


if __name__ == '__main__':
    main()
