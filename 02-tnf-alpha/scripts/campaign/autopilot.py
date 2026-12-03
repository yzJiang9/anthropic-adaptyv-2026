#!/usr/bin/env python
"""Keep the campaign moving while no interactive session is attached (Slurm CPU job on the `day` partition; bounded; never cancels anything).

v2 (2026-10-08) after the independent review: 20 of 24 autopilot AF2 tags had been submitted TWICE (stale queue snapshot + a substring that could never match the new job
names). Fixes: (1) job name == TAG, so "is this tag active?" is an exact name lookup; (2) the active-name set is refreshed from squeue before every submission step and updated
immediately after each sbatch; (3) tag -> job_id/time is recorded in logs/autopilot_state.json; (4) a tag is resumed only when no job of that name exists, results are
incomplete and the last submission is older than the cool-down; (5) prediction counts are committed only after refresh_predictions succeeded; (6) the job script itself holds a
per-TAG lock (jobs/af2mm_check.sbatch) and writes atomically.

Every cycle (default 25 min): gen_cycle.sh (collect/tier/queue Boltz for BoltzGen waves) -> refresh changed prediction tables -> AF2 for designs with Boltz-2 support and no AF2
-> resume incomplete AF2 queue files -> pH scoring of new human-supported predictions (diagnostic only) -> BoltzGen top-up when the GPU queue is short -> ledger sync.
usage: sbatch -A gerstein -p day -t 23:00:00 -c 2 --mem=8G -J autopilot --wrap='cd $TNF && source environment/env.sh && $TNF_PY scripts/campaign/autopilot.py --hours 22'
Stop: touch logs/autopilot.stop
"""
import argparse, datetime, glob, json, os, re, subprocess, sys, time
import pandas as pd
PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PY = f"{PROJ}/environment/venv_analysis/bin/python"
STATE = f"{PROJ}/logs/autopilot_state.json"
LOG = f"{PROJ}/logs/autopilot.log"
GEN_SPECS = ["mouse_E3_center_BA_frag14_ssA", "mouse_E2_lower_BA_two_ssA", "mouse_E3_center_BA_two_ssA"]
MAX_REP = int(os.environ.get("AUTOPILOT_MAX_REP", "14"))
GEN_MULT = int(os.environ.get("AUTOPILOT_GEN_MULT", "1"))      # replicates launched per spec per cycle (2026-10-08: 3 GPUs were busy while 13 sat idle)
GEN_CAP = int(os.environ.get("AUTOPILOT_GEN_CAP", "6"))        # no top-up while this many generation jobs are active
RESUME_COOLDOWN = 3 * 3600


def log(m):
    with open(LOG, "a") as fh: fh.write(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {m}\n")


def sh(cmd, timeout=3300):
    try:
        r = subprocess.run(cmd, shell=True, cwd=PROJ, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, (r.stdout + r.stderr)[-600:]
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def queue_snapshot():
    """fresh squeue view (names of ALL my jobs in any state incl. held, plus GPU-job counters of this campaign)"""
    out = subprocess.run("squeue -u $USER -h -o '%T|%j|%r|%b'", shell=True, capture_output=True, text=True).stdout.strip().splitlines()
    c = dict(run=0, pend=0, held=0, gen=0, af2=0, names=set())
    for l in out:
        try: st, name, why, gres = l.split("|")
        except ValueError: continue
        c["names"].add(name)
        if "interactive" in name or "autopilot" in name or "gpu" not in gres: continue        # only GPU jobs of the campaign count
        if st == "RUNNING": c["run"] += 1
        elif st == "PENDING" and why == "JobHeldUser": c["held"] += 1
        elif st == "PENDING": c["pend"] += 1
        if name.startswith("g_") and (st == "RUNNING" or why != "JobHeldUser"): c["gen"] += 1
        if name.startswith("af2") and why != "JobHeldUser": c["af2"] += 1
    return c


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(st):
    tmp = STATE + f".tmp{os.getpid()}"; json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, STATE)


def predictions_tables():
    return [f for f in glob.glob(f"{PROJ}/tables/*_predictions.tsv") if not any(k in f for k in ("cal1", "cal2", "seed"))]


def af2_done():
    d = set()
    for f in glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv"):
        if "agg" in f: continue
        try: d |= set(pd.read_csv(f, sep="\t").design_id)
        except Exception: pass
    return d


def af2_queued():
    q = set()
    for f in glob.glob(f"{PROJ}/tables/af2q*_part_*.tsv") + glob.glob(f"{PROJ}/tables/af2_queue_*.tsv"):
        try: q |= set(pd.read_csv(f, sep="\t").design_id)
        except Exception: pass
    return q


def submit_af2(tag, qfile, species, st, c, why):
    """exact-name guard: refuses when a job named <tag> already exists in the queue (any state) and records tag -> job id"""
    if tag in c["names"]:
        log(f"af2: {tag} already queued/running, skip ({why})"); return False
    env = f"ALL,DESIGNS={qfile},TAG={tag}" + (",SPECIES=human" if species == ("human",) else "")
    r = subprocess.run(["sbatch", "--parsable", "-J", tag, "-t", "02:30:00", f"--export={env}", f"{PROJ}/jobs/af2mm_check.sbatch"], capture_output=True, text=True, cwd=PROJ)
    if r.returncode != 0:
        log(f"af2: sbatch failed for {tag}: {r.stderr.strip()[:150]}"); return False
    jid = r.stdout.strip().split(";")[0]
    c["names"].add(tag)                                                         # visible to every later step of THIS cycle
    st.setdefault("af2_jobs", {})[tag] = dict(job_id=jid, utc=time.time(), why=why, file=os.path.basename(qfile))
    open(f"{PROJ}/logs/campaign_jobs.tsv", "a").write(f"{jid}\t{tag}\tautopilot AF2-multimer ({why})\t{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n")
    return True


def step_af2_new(stamp, st, c):
    if c["af2"] > 25: log("af2: >25 AF2 jobs active, skip new chunks"); return
    fr = []
    for f in predictions_tables():
        try: fr.append(pd.read_csv(f, sep="\t"))
        except Exception: pass
    p = pd.concat(fr).drop_duplicates("prediction")
    ok = p[(p.ipsae_binder_to_target >= 0.30) & (p.interface_pae_median <= 10) & p.design_id.str.startswith("tnf_")]
    todo = sorted(set(ok.design_id) - af2_done() - af2_queued())
    reg = pd.read_csv(f"{PROJ}/tables/designs_registry.tsv", sep="\t").set_index("design_id")
    q = pd.DataFrame({"design_id": todo}); q["sequence"] = q.design_id.map(reg.sequence); q["epitope_id"] = q.design_id.map(reg.epitope_id)
    q = q[q.sequence.notna()][["design_id", "sequence", "epitope_id"]]
    n = 0
    for i in range(0, min(len(q), 25 * 12), 25):
        fn = f"{PROJ}/tables/af2qa_part_{stamp}_{i // 25:02d}.tsv"; q.iloc[i:i + 25].to_csv(fn, sep="\t", index=False)
        if submit_af2(f"af2_qa_{stamp}_{i // 25:02d}", fn, ("human", "mouse"), st, c, f"new, {len(q.iloc[i:i + 25])} designs"): n += 1
    log(f"af2: {len(todo)} designs need AF2 -> submitted {n} chunks")


def step_af2_resume(st, c):
    have = set()
    for f in glob.glob(f"{PROJ}/tables/af2mm_af2_*.tsv"):
        if "agg" in f: continue
        try:
            d = pd.read_csv(f, sep="\t"); have |= set(zip(d.design_id, d.species))
        except Exception: pass
    jobs = st.setdefault("af2_jobs", {}); n = 0
    for qf in sorted(glob.glob(f"{PROJ}/tables/af2q*_part_*.tsv")):
        b = os.path.basename(qf); m = re.match(r"af2q(\w)_part_(.+)\.tsv", b)
        if not m: continue
        kind, idx = m.groups(); tag = f"af2_qa_{idx}" if kind == "a" else f"af2_q{kind}_{idx}"
        sp = ("human",) if kind == "5" else ("human", "mouse")
        if tag in c["names"]: continue                                              # exact name: a job for this tag exists (pending/running/held)
        if time.time() - jobs.get(tag, {}).get("utc", 0) < RESUME_COOLDOWN: continue
        q = pd.read_csv(qf, sep="\t")
        miss = [d for d in q.design_id if any((d, s) not in have for s in sp)]
        if miss and c["af2"] + n < 40 and submit_af2(tag, qf, sp, st, c, f"resume, {len(miss)}/{len(q)} designs missing"): n += 1
    log(f"af2-resume: resubmitted {n} queue files")


def step_refresh(st):
    tags = [os.path.basename(d) for d in sorted(glob.glob(f"{PROJ}/validation/*")) if os.path.isdir(d)]
    tags = [t for t in tags if t not in ("af2mm", "bc2_diag", "cal1", "cal2") and not t.startswith("zseed")]
    seen = st.setdefault("pred_counts", {}); todo = {}
    for t in tags:
        f = f"{PROJ}/validation/{t}/pred_timing.tsv"
        n = sum(1 for _ in open(f)) if os.path.exists(f) else 0
        if n != seen.get(t): todo[t] = n
    if todo:
        rc, out = sh(f"{PY} scripts/campaign/refresh_predictions.py " + " ".join(f"--tag {t}" for t in todo), timeout=3000)
        if rc == 0: seen.update(todo)                                               # committed only after success; a failed refresh is retried next cycle
        log(f"refresh {list(todo)} rc={rc}")


def launched_replicates(names=()):
    """highest generation replicate number already used by ANY route: finished/running run directories, every tag ever recorded in logs/campaign_jobs.tsv, and the names of jobs
    in the queue (pending jobs have no directory yet, which let two successive cycles resubmit the same TAGs - independent audit 2026-10-08, finding H7)"""
    reps = [int(m.group(1)) for d in glob.glob(f"{PROJ}/designs_raw/wave2_*_r*") for m in [re.search(r"_r(\d+)$", d)] if m]
    try:
        for ln in open(f"{PROJ}/logs/campaign_jobs.tsv"):
            f = ln.rstrip("\n").split("\t")
            if len(f) > 1:
                m = re.match(r"wave2_.*_r(\d+)$", f[1])
                if m: reps.append(int(m.group(1)))
    except OSError:
        pass
    reps += [int(m.group(1)) for n in names for m in [re.match(r"g_.*_r(\d+)$", n)] if m]
    return max(reps + [1])


def step_gen_topup(c):
    if c["gen"] >= GEN_CAP or c["pend"] + c["run"] >= 45: log(f"gen: {c['gen']} generation jobs / {c['pend'] + c['run']} GPU jobs, no top-up"); return
    k_max = min(GEN_MULT, (GEN_CAP - c["gen"]) // max(1, len(GEN_SPECS)))             # never exceed GEN_CAP active generation jobs
    if k_max < 1: log(f"gen: {c['gen']} generation jobs, room for fewer than one replicate of every spec (cap {GEN_CAP})"); return
    nxt = launched_replicates(c.get("names", ())) + 1
    if nxt > MAX_REP: log("gen: replicate cap reached"); return
    n = 0
    for k in range(k_max):
        if nxt + k > MAX_REP: break
        for sp in GEN_SPECS:
            r = subprocess.run(f"{PROJ}/scripts/campaign/launch_gen.sh wave2 {nxt + k} {sp}", shell=True, capture_output=True, text=True, cwd=PROJ, executable="/bin/bash")
            n += r.stdout.count("\n")
    log(f"gen: top-up replicate(s) {nxt}..{nxt + k_max - 1} for {len(GEN_SPECS)} specs ({n} jobs submitted)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hours", type=float, default=22); ap.add_argument("--every", type=int, default=1500); ap.add_argument("--once", action="store_true")
    ap.add_argument("--steps", default="gen_cycle,refresh,af2_new,af2_resume,ph,gen_topup,ledger")
    a = ap.parse_args(); steps = a.steps.split(",")
    t_end = time.time() + a.hours * 3600
    log(f"autopilot v2 start (hours={a.hours}, every={a.every}s, steps={steps})")
    while time.time() < t_end and not os.path.exists(f"{PROJ}/logs/autopilot.stop"):
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%m%d%H%M")
        st = load_state(); c = queue_snapshot()
        log(f"cycle {stamp}: running={c['run']} pending={c['pend']} held={c['held']} gen={c['gen']} af2={c['af2']}")
        table = dict(gen_cycle=lambda: sh("scripts/campaign/gen_cycle.sh", 3300), refresh=lambda: step_refresh(st),
                     af2_new=lambda: step_af2_new(stamp, st, c), af2_resume=lambda: step_af2_resume(st, c),
                     ph=lambda: sh(f"{PY} scripts/campaign/ph_score.py --name auto{stamp} --submit", 600), gen_topup=lambda: step_gen_topup(c),
                     ledger=lambda: sh(f"{PY} scripts/campaign/sync_ledger.py", 600))
        for name in steps:
            if name in ("af2_new", "af2_resume", "gen_topup"): c.update({k: v for k, v in queue_snapshot().items() if k != "names"} | {"names": c["names"] | queue_snapshot()["names"]})   # refresh counters/names before each submission step
            try:
                r = table[name]()
                if isinstance(r, tuple): log(f"{name}: rc={r[0]} {r[1][-200:].strip()!r}")
            except Exception as e:
                log(f"{name}: EXCEPTION {e!r}")
            save_state(st)
        if a.once: break
        time.sleep(a.every)
    log("autopilot end")


if __name__ == "__main__":
    main()
