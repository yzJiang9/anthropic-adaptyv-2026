"""Candidate list for researcher review (draft): the preregistered cross-model-support rule of reports/cross_model_support.md applied to a frozen
snapshot of the live ledger, with the STRICT pair boundary recorded on 2026-10-18.

Everything here is a statement about PREDICTED poses of designs on an active-state receptor model (computational support for a binding pose and for a static activation-mechanism
hypothesis). Nothing estimates affinity, potency or efficacy.

Only change against the registered rule (reports/cross_model_support.md, P7): a pair is incompatible if the union identity is >= 0.40 (exactly 0.400 is NOT compatible; tolerance 1e-9)
OR an MMseqs2 local alignment (registered `-s 8` list united with the exhaustive list) has identity >= 0.40 and coverage >= 0.5 on either side. This boundary is a user-directed
convention, not tuned on candidates. Classes, weights (2/1/0 + AF2 k), the size-first lexicographic order and the divergent exclusion are unchanged.

Subcommands (all CPU-only, no sbatch; `all` runs them in order):
  snapshot  copy ledger/rank_autopilot/ranking.parquet, ledger/candidates.parquet, ledger/predictions.parquet (+ ranking_report.json, 5 configs) to
            reports/snapshots/ledger_<tag>_<HHMM>/ with SHA256SUMS.txt and MANIFEST.txt (skipped when --snapshot-dir is given)
  sandbox   build the sandbox roots tmp/cl_<tag>/{strict_conservative,strict_reference,registered_reference}/ and run scripts/cross_model_support.py `all` in each
            (pair boundary strict / strict / registered; union identity evaluated conservatively / by the reference function / by the reference function; local view = union)
  build     assemble reports/candidate_list_<tag>.{md,csv}, reports/candidate_list_<tag>_evidence.tsv and the sensitivity tables from the snapshot and the sandbox outputs
  check     scripts/check_requirements.py on the primary list with the strict boundary -> reports/requirements_check_candidate_list_<tag>.md
  drift     read-only comparison of the live ledger with the snapshot, appended to the report as section 10 (replaces an earlier block)
  all       snapshot (unless --snapshot-dir), sandbox, build, check, drift

Re-run when new candidates (wave-P novelty, prod_ifa_LR) have reached the ledger:
  cd /gpfs/gibbs/pi/gerstein/yj329/GLP1R && PYTHONNOUSERSITE=1 nice envs/analysis/bin/python scripts/candidate_list.py all --tag <YYYYMMDD>
(takes a new snapshot; use --snapshot-dir to rebuild from an existing one; never edits the frozen deliverables of earlier dates).

Pure functions (tests/test_candidate_list.py): pair_incompatible, strict_compat, cooptimal_identity_range, lexicographic_pick, order_selected, variant_definitions.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R")
SCRIPTS = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("GLP1R_CL_ROOT", SCRIPTS.parent))
sys.path.insert(0, str(SCRIPTS))
import cross_model_support as X  # noqa: E402  (ROOT of that module = GLP1R_ROOT or the project; only pure functions are used from here)
from pair_identity_reference import pair_identity  # noqa: E402

TOL = 1e-9
IDENT = 0.40
SNAP_FILES = ("ranking.parquet", "candidates.parquet", "predictions.parquet", "ranking_report.json")
SNAP_CONFIGS = ("geometry.yaml", "predictor_criteria.yaml", "ranking.yaml", "campaign.yaml", "novelty.yaml")


# ------------------------------------------------------------------------------------------------------------------------------ pair rule (pure)

def pair_incompatible(u: float, local_hit: bool, strict: bool) -> bool:
    """Pair rule: incompatible iff the union identity fails (strict: u >= 0.40, registered: u > 0.40; tolerance 1e-9) or an MMseqs2 local pair (identity >= 0.40, coverage >= 0.5)."""
    return bool(local_hit) or X.pair_incompatible_by_identity(u, strict)


def strict_compat(M: np.ndarray, ids: Sequence[str], local: set[frozenset], strict: bool = True) -> np.ndarray:
    return X.compat_matrix(list(ids), M, local, strict)


def cooptimal_identity_range(a: str, b: str, gap: float = 0.5) -> tuple[float, float]:
    """(min, max) of the global-alignment identity (matches / max(len)) over ALL co-optimal alignments with the scoring of scripts/pair_identity_reference.py
    (match 1, mismatch 0, linear gap 0.5). The reference reports whichever co-optimal alignment Biopython returns (docs/evidence_upgrade_verify.md, Q3), so this is the
    conservative audit of the global part of the union identity. Exact DP over (score; min matches; max matches) among the optimal predecessors."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1))
    MX = np.zeros((n + 1, m + 1), dtype=int)
    MN = np.zeros((n + 1, m + 1), dtype=int)
    S[1:, 0] = -gap * np.arange(1, n + 1)
    S[0, 1:] = -gap * np.arange(1, m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            hit = 1 if a[i - 1] == b[j - 1] else 0
            opts = ((S[i - 1, j - 1] + hit, MX[i - 1, j - 1] + hit, MN[i - 1, j - 1] + hit), (S[i - 1, j] - gap, MX[i - 1, j], MN[i - 1, j]), (S[i, j - 1] - gap, MX[i, j - 1], MN[i, j - 1]))
            best = max(o[0] for o in opts)
            tied = [o for o in opts if abs(o[0] - best) < 1e-9]
            S[i, j] = best
            MX[i, j] = max(o[1] for o in tied)
            MN[i, j] = min(o[2] for o in tied)
    L = max(n, m)
    return MN[n, m] / L, MX[n, m] / L


def order_dependence(M_rank: np.ndarray, M_rev: np.ndarray, strict: bool = True) -> dict[str, int]:
    """Counts of the argument-order dependence of the reference union identity over the pairs i < j of two symmetric matrices: M_rank[i, j] = f(seq_i, seq_j) (the better-ranked
    sequence first, as the 2026-10-16 pipeline evaluated it) and M_rev[i, j] = f(seq_j, seq_i). Verifier fix 2026-10-18: the builder counted only the pairs whose rank-order value is
    BELOW the larger of the two orders and described that as 'pairs that differ between (a, b) and (b, a)'; the pairs that differ are all pairs with M_rank != M_rev."""
    n = M_rank.shape[0]
    iu = np.triu_indices(n, 1)
    a, b = M_rank[iu], M_rev[iu]
    ra = (a >= IDENT - TOL) if strict else (a > IDENT + TOL)
    rb = (b >= IDENT - TOL) if strict else (b > IDENT + TOL)
    return {"pairs": int(len(a)), "differ": int((np.abs(a - b) > 1e-12).sum()), "rank_order_lower": int((a < b - 1e-12).sum()), "rank_order_higher": int((a > b + 1e-12).sum()),
            "verdict_flips": int((ra != rb).sum()), "rank_order_passes_swapped_fails": int((~ra & rb).sum()), "rank_order_fails_swapped_passes": int((ra & ~rb).sum())}


def union_identity_max_cooptimal(a: str, b: str) -> float:
    """Conservative union identity: max(highest co-optimal global identity, ungapped best-offset identity); order-independent (fast exact DP of cross_model_support.pair_value)."""
    return X.pair_value(a, b, "conservative")


# ------------------------------------------------------------------------------------------------------------------------------ selection (pure)

def lexicographic_pick(df: pd.DataFrame, M: np.ndarray, local: set[frozenset], strict: bool, wcol: str, cap: int = X.CAP_SELECTED) -> tuple[list[str], dict[str, Any]]:
    """The preregistered selection: exact lexicographic maximum of (size, sum of wcol, rank tie-break t, t^2) over pairwise compatible sets, size <= cap.
    df rows are the eligible candidates sorted by rank_position; M their union-identity matrix. Returns (cand_ids, info)."""
    if len(df) == 0:
        return [], {"stage_optima": [0, 0, 0, 0], "unique": True}
    df = df.reset_index(drop=True)
    n = len(df)
    compat = X.compat_matrix(df.cand_id.tolist(), M, local, strict)
    t = (n - np.arange(n)).astype(float)
    sel, info = X.lexicographic_selection(compat, [np.ones(n), np.round(df[wcol].to_numpy(dtype=float)), t, t ** 2], cap)
    info["clique_number"] = X.clique_number(compat)
    return [df.cand_id[i] for i in sel], info


def order_selected(df: pd.DataFrame, ids: Sequence[str], wcol: str = "total_support") -> list[str]:
    """Registered ordering: descending total support, then ascending campaign rank position."""
    d = df[df.cand_id.isin(ids)].sort_values([wcol, "rank_position"], ascending=[False, True])
    return d.cand_id.tolist()


def variant_definitions(cand: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str]]:
    """Eligible set and support column of each sensitivity variant (all use the same pair rule; the boundary is a second axis chosen by the caller).
    primary = registered classes; pose-only = AF2 criterion 6 dropped; no AF2 filter = all depth-complete candidates; Boltz-2 robust only = primary eligibility restricted to Boltz-2 robust."""
    nd = cand.af2_class.isin(["supported", "partial"]) & cand.b2_class_rederived.isin(list(X.B2_WEIGHT))
    return {
        "primary (registered classes)": (cand[nd], "total_support"),
        "pose-only AF2 (criterion 6 dropped)": (cand[cand.af2_class_pose_only.isin(["supported", "partial"]) & cand.b2_class_rederived.isin(list(X.B2_WEIGHT))], "total_support_pose_only"),
        "no AF2 filter (all depth-complete)": (cand[cand.af2_class != "incomplete"], "total_support"),
        "Boltz-2 robust only (AF2 supported or partial)": (cand[nd & (cand.b2_class_rederived == "robust")], "total_support"),
    }


# ------------------------------------------------------------------------------------------------------------------------------ io helpers

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def run(cmd: list[str], env: Mapping[str, str] | None = None, log: Path | None = None) -> int:
    e = dict(os.environ)
    e.update(env or {})
    e["PYTHONNOUSERSITE"] = "1"
    out = open(log, "w") if log else None
    try:
        cp = subprocess.run(["nice", "-n", "10", *cmd], env=e, stdout=out or subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    finally:
        if out:
            out.close()
    return cp.returncode


def take_snapshot(tag: str) -> Path:
    """Copy the ledger tables (see module doc) with sha256; the copy is verified against the source mtimes/sizes (no table replaced during the copy)."""
    hhmm = time.strftime("%H%M")
    sd = ROOT / "reports" / "snapshots" / f"ledger_{tag}_{hhmm}"
    (sd / "configs").mkdir(parents=True, exist_ok=True)
    srcs = {"ranking.parquet": ROOT / "ledger/rank_autopilot/ranking.parquet", "candidates.parquet": ROOT / "ledger/candidates.parquet",
            "predictions.parquet": ROOT / "ledger/predictions.parquet", "ranking_report.json": ROOT / "ledger/rank_autopilot/ranking_report.json"}
    sig = lambda: {k: (int(v.stat().st_mtime_ns), v.stat().st_size) for k, v in srcs.items()}  # noqa: E731
    before = sig()
    for k, v in srcs.items():
        shutil.copy2(v, sd / k)
    for c in SNAP_CONFIGS:
        shutil.copy2(ROOT / "configs" / c, sd / "configs" / c)
    after = sig()
    if before != after:
        raise SystemExit("a ledger table was replaced during the snapshot copy; run the snapshot again")
    lines = [f"{sha256_file(sd / f)}  {f}" for f in SNAP_FILES] + [f"{sha256_file(sd / 'configs' / c)}  configs/{c}" for c in SNAP_CONFIGS]
    (sd / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    man = [f"# Snapshot of the live ledger tables, taken {iso} (local) = {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
           "# Purpose: every number of reports/candidate_list_* built from this directory comes from these files only."] + \
          [f"#   {k}  source mtime {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(before[k][0] / 1e9))}  bytes {before[k][1]}" for k in before] + \
          ["# sources unchanged during the copy (mtime and size equal before and after)", "# sha256 of the copies (sha256sum -c SHA256SUMS.txt):"] + lines
    (sd / "MANIFEST.txt").write_text("\n".join(man) + "\n")
    return sd


def verify_snapshot(sd: Path) -> None:
    bad = subprocess.run(["sha256sum", "-c", "SHA256SUMS.txt"], cwd=sd, capture_output=True, text=True)
    if bad.returncode:
        raise SystemExit(f"snapshot {sd} fails sha256sum -c:\n{bad.stdout}{bad.stderr}")


def make_sandbox(sb: Path, sd: Path) -> None:
    """Sandbox root of the documented re-run (docs/evidence_upgrade_verify.md, section 8): own reports/ (copy of the preregistration report), tmp/cms/ with the lock and the old draft,
    configs/ copied from the SNAPSHOT (not the live configs), symlink to runs/ (control tables). Nothing outside the sandbox is written by scripts/cross_model_support.py."""
    for d in ("reports", "tmp/cms/snapshot", "tmp/ev_backup", "configs"):
        (sb / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT / "reports/cross_model_support.md", sb / "reports/cross_model_support.md")
    shutil.copy2(PROJECT / "tmp/cms/prereg_lock.txt", sb / "tmp/cms/prereg_lock.txt")
    shutil.copy2(PROJECT / "tmp/cms/snapshot/draft_submission_15.csv", sb / "tmp/cms/snapshot/draft_submission_15.csv")
    for c in ("geometry.yaml", "predictor_criteria.yaml"):
        shutil.copy2(sd / "configs" / c, sb / "configs" / c)
    link = sb / "runs"
    if not link.exists():
        link.symlink_to(PROJECT / "runs")


# (sandbox name, pair boundary, union-identity evaluation). strict_conservative = HEADLINE; strict_reference = the literal strict rule (reference measure, argument-order dependent);
# registered_reference = the rule as registered on 2026-10-16 (exactly 0.400 compatible), re-run on the snapshot.
SANDBOXES = (("strict_conservative", "strict", "conservative"), ("strict_reference", "strict", "reference"), ("registered_reference", "registered", "reference"))


def latest_snapshot(root: Path, tag: str) -> Path | None:
    """Newest existing snapshot directory reports/snapshots/ledger_<tag>_<HHMM> (the HHMM suffix sorts chronologically within a day), or None."""
    cands = sorted(p for p in (root / "reports" / "snapshots").glob(f"ledger_{tag}_*") if p.is_dir() and (p / "SHA256SUMS.txt").exists())
    return cands[-1] if cands else None


def resolve_snapshot(a: argparse.Namespace) -> Path:
    """Snapshot directory of a run. `snapshot`, `sandbox` and `all` take a NEW snapshot unless --snapshot-dir is given. `build`, `check` and `drift` work on an EXISTING snapshot: --snapshot-dir,
    else the newest one of the tag; they never take a new one (verifier fix 2026-10-18: a bare `drift` used to copy the live tables first and then compare the live ledger with that fresh copy,
    which always read 'no table changed', and a bare `build` silently rebuilt the report from a different ledger state than the sandbox runs)."""
    if a.snapshot_dir:
        return Path(a.snapshot_dir)
    if a.command in ("build", "check", "drift"):
        sd = latest_snapshot(ROOT, a.tag)
        if sd is None:
            raise SystemExit(f"no snapshot reports/snapshots/ledger_{a.tag}_* exists; run `snapshot` (or `all`) first or pass --snapshot-dir")
        return sd
    return take_snapshot(a.tag)


def cmd_snapshot(a: argparse.Namespace) -> Path:
    sd = resolve_snapshot(a)
    verify_snapshot(sd)
    print(f"snapshot {sd}")
    return sd


def cmd_sandbox(a: argparse.Namespace, sd: Path) -> None:
    py = str(PROJECT / "envs/analysis/bin/python")
    for name, boundary, measure in SANDBOXES:
        sb = ROOT / "tmp" / f"cl_{a.tag}" / name
        make_sandbox(sb, sd)
        log = sb / "run.log"
        rc = run([py, str(SCRIPTS / "cross_model_support.py"), "all", "--ledger-dir", str(sd), "--pair-boundary", boundary, "--pair-measure", measure, "--local-mode", "union", "--threads", str(a.threads)],
                 {"GLP1R_ROOT": str(sb)}, log)
        print(f"sandbox {name}: cross_model_support.py all exit {rc} (log {log})")
        if rc:
            raise SystemExit(f"cross_model_support.py failed in {sb}; see {log}")


DRIFT_BEGIN, DRIFT_END = "<!-- DRIFT-BEGIN -->", "<!-- DRIFT-END -->"


def prepare_live_ledger_dir(tmp: Path, names: Mapping[str, Path]) -> Path:
    """Ledger directory for the drift pool: a copy of the live ranking and SYMLINKS to the LIVE candidate and prediction tables. Verifier fix 2026-10-18: the symlinks pointed to the
    snapshot's tables, so a novelty or evidence merge (which changes candidates.parquet / predictions.parquet, e.g. the arrival of the wave-P novelty results the report waits for) could
    never show up in the drift pool."""
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy2(names["ranking.parquet"], tmp / "ranking.parquet")
    for k in ("candidates.parquet", "predictions.parquet"):
        if (tmp / k).is_symlink() or (tmp / k).exists():
            (tmp / k).unlink()
        (tmp / k).symlink_to(Path(names[k]).resolve())
    return tmp


def drift_block(a: argparse.Namespace, sd: Path) -> str:
    """Read-only comparison of the live ledger with the snapshot: sha256 of the three tables and, if ranking.parquet or candidates.parquet changed, the pool (same filters) built from the LIVE
    tables, with the fate of the members of the headline list. Does not change any number of the report."""
    names = {"ranking.parquet": ROOT / "ledger/rank_autopilot/ranking.parquet", "candidates.parquet": ROOT / "ledger/candidates.parquet", "predictions.parquet": ROOT / "ledger/predictions.parquet"}
    sums = {ln.split()[1]: ln.split()[0] for ln in (sd / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()}
    live = {k: sha256_file(v) for k, v in names.items()}
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = [DRIFT_BEGIN, "## 10. Drift of the live ledger since the snapshot (checked " + when + " local time; read-only, no number above was changed)", ""]
    changed = [k for k in names if live[k] != sums[k]]
    lines.append("Live tables against the snapshot: " + ", ".join(f"{k} {'UNCHANGED' if k not in changed else 'CHANGED (mtime ' + time.strftime('%H:%M:%S', time.localtime(names[k].stat().st_mtime)) + ')'}" for k in names) + ".")
    if "ranking.parquet" in changed or "candidates.parquet" in changed:        # the pool depends on both: rank status / evidence depth (ranking) and novelty status / run stage (candidates)
        tmp = prepare_live_ledger_dir(ROOT / "tmp" / f"cl_{a.tag}" / "drift_ledger", names)
        pool_live, _p, _c = X.load_pool(tmp)
        pool_snap, _p2, _c2 = X.load_pool(sd)
        gone, new = sorted(set(pool_snap.cand_id) - set(pool_live.cand_id)), sorted(set(pool_live.cand_id) - set(pool_snap.cand_id))
        ev = pd.read_csv(ROOT / "reports" / f"candidate_list_{a.tag}_evidence.tsv", sep="\t")
        head = ev[ev["list"] == "selected"].cand_id.tolist()
        lp = pool_live.set_index("cand_id")
        rk_s = pd.read_parquet(sd / "ranking.parquet", columns=["cand_id", "rank_position"])
        rk_l = pd.read_parquet(tmp / "ranking.parquet", columns=["cand_id", "rank_position"])
        mrg = rk_s.merge(rk_l, on="cand_id", suffixes=("_s", "_l"))
        n_rank_changed = int((mrg.rank_position_s != mrg.rank_position_l).sum())
        n_head_changed = int((mrg[mrg.cand_id.isin(head)].rank_position_s != mrg[mrg.cand_id.isin(head)].rank_position_l).sum())
        lines.append(f"Pool (same filters) built from the LIVE ranking, candidate and prediction tables (a novelty or evidence merge changes the pool through the candidate and prediction tables): {len(pool_live)} candidates against {len(pool_snap)} in the snapshot; "
                     f"{len(new)} entered ({', '.join(x[4:] for x in new[:6]) or 'none'}), {len(gone)} left ({', '.join(x[4:] for x in gone[:6]) or 'none'}). "
                     f"Headline-list members still in the live pool: {sum(h in lp.index for h in head)} of {len(head)}. Campaign rank positions that differ between the two rankings: {n_rank_changed} of {len(mrg)} candidates ({n_head_changed} of the headline members). "
                     + ("Candidate and prediction tables are unchanged, so classes, support counts and pair values do not depend on the refreshed ranking; only campaign rank positions and pool membership could, and the figures above show whether they did. "
                        if not any(k != "ranking.parquet" for k in changed) else
                        "The candidate and/or prediction tables CHANGED after the snapshot (" + ", ".join(k for k in changed if k != "ranking.parquet") + "): the pool figures above use the live tables, but every class, support count and pair value of this report comes from the snapshot, "
                        "and rows added since then are not in it. ")
                     + "A re-run of the command in section 8 takes a new snapshot.")
    elif changed:
        lines.append("Candidate or prediction tables changed after the snapshot (" + ", ".join(changed) + "): the report does not contain those rows; take a new snapshot with the command in section 8.")
    else:
        lines.append("No table changed: the report describes the live ledger.")
    lines.append(DRIFT_END)
    return "\n".join(lines) + "\n"


def cmd_drift(a: argparse.Namespace, sd: Path) -> None:
    md = ROOT / "reports" / f"candidate_list_{a.tag}.md"
    text = md.read_text()
    if DRIFT_BEGIN in text:
        text = text[:text.index(DRIFT_BEGIN)].rstrip("\n") + "\n"
    md.write_text(text.rstrip("\n") + "\n\n" + drift_block(a, sd))
    print(f"drift block written to {md}")


# ------------------------------------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["snapshot", "sandbox", "build", "check", "drift", "all"])
    ap.add_argument("--tag", default="20261018")
    ap.add_argument("--snapshot-dir", default=None, help="existing snapshot directory (default: take a new snapshot)")
    ap.add_argument("--threads", type=int, default=2, help="MMseqs2 threads (the interactive host has 2 CPUs)")
    a = ap.parse_args()
    steps = {"snapshot": ["snapshot"], "sandbox": ["snapshot", "sandbox"], "build": ["snapshot", "build"], "check": ["snapshot", "check"], "drift": ["snapshot", "drift"], "all": ["snapshot", "sandbox", "build", "check", "drift"]}[a.command]
    sd = None
    for st in steps:
        if st == "snapshot":
            sd = cmd_snapshot(a)
        elif st == "sandbox":
            cmd_sandbox(a, sd)
        elif st == "build":
            from candidate_list_build import cmd_build  # noqa: E402  (report assembly lives in its own module)
            cmd_build(a, sd)
        elif st == "check":
            from candidate_list_build import cmd_check  # noqa: E402
            cmd_check(a, sd)
        elif st == "drift":
            cmd_drift(a, sd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
