"""Autopilot priority on REAL data (read-only; docs/evidence_depth_selection_spec.md section 6): what the finalist priority / novelty shortlist look like (a) today (old ranker table, old code), (b) with the NEW ranking and the UNPATCHED autopilot,
(c) with the NEW ranking and the PROPOSED two-line change (private patched copy, never installed). Counts only."""
import importlib.util, json, sys
from pathlib import Path
import pandas as pd
import argparse
P = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--work", default=str(P / "tmp" / "evdepth_v2"), help="work dir holding dryrun_root/ (output of scripts/evidence_depth_dryrun.py --sandbox <work>/dryrun_root) and patched_src/ (a private copy of the package with the proposed autopilot patch)")
W = Path(ap.parse_args().work)
sys.path.insert(0, str(P / "src"))
from glp1r_design import autopilot as AP
spec = importlib.util.spec_from_file_location("glp1r_design.autopilot_patched", W / "patched_src/glp1r_design/autopilot.py")
APP = importlib.util.module_from_spec(spec); sys.modules[spec.name] = APP; spec.loader.exec_module(APP)
V = W
old = pd.read_parquet(P / "ledger/rank_autopilot/ranking.parquet")
new = pd.read_parquet(V / "dryrun_root/ledger/ranking.parquet")
rep_old = json.load(open(P / "ledger/rank_autopilot/ranking_report.json")); rep_new = json.load(open(V / "dryrun_root/ledger/ranking_report.json"))
print("old table: candidates", len(old), "base", str(rep_old["ledger_base_signature"])[:12], "| new table: candidates", len(new), "base", str(rep_new["ledger_base_signature"])[:12])
depth = new.set_index("cand_id")["rank_evidence_depth"]
def tier0(mod, tab):
    pr = mod.rank_priority(tab)
    return {c for c, (t, _) in pr.items() if t == 0}
t_today = tier0(AP, old); t_unp = tier0(AP, new); t_pat = tier0(APP, new)
def dsum(s):
    d = depth.reindex(sorted(s)).fillna("absent").value_counts().to_dict()
    return {"n": len(s), "by_depth_in_new_table": d}
out = {"tier0_today_oldcode_oldtable": dsum(t_today), "tier0_unpatched_newtable": dsum(t_unp), "tier0_patched_newtable": dsum(t_pat)}
inc = lambda s: {c for c in s if depth.get(c) != "complete"}
out["incomplete_in_tier0"] = {"today": len(inc(t_today)), "unpatched_new": len(inc(t_unp)), "patched_new": len(inc(t_pat))}
out["today_tier0_picks_that_lose_tier0_unpatched"] = len(t_today - t_unp)
out["today_tier0_picks_that_lose_tier0_patched"] = len(t_today - t_pat)
out["patched_minus_today"] = len(t_pat - t_today)
expl = set(new.loc[new.rank_selected_exploratory.fillna(False).astype(bool), "cand_id"]); exr = set(new.loc[new.rank_reserve_exploratory.fillna(False).astype(bool), "cand_id"])
out["exploratory_selected_n"] = len(expl); out["exploratory_reserve_n"] = len(exr)
out["exploratory_incomplete_in_tier0"] = {"unpatched": len((expl | exr) & inc(t_unp) ), "patched": len((expl | exr) & inc(t_pat)), "of_incomplete_exploratory_total": len(inc(expl | exr))}
pos = new.set_index("cand_id")["rank_position"]
out["exploratory_rank_positions"] = {"selected_max": int(pos.reindex(sorted(expl)).max()), "reserve_max": int(pos.reindex(sorted(exr)).max())}
# novelty shortlist (state['promoted'] from the live autopilot state, read-only)
cfg = AP.load_config(); st = json.load(open(P / "ledger/autopilot_state.json"))
res = {}
for label, mod, tab in (("today", AP, old), ("unpatched_new", AP, new), ("patched_new", APP, new)):
    mod.load_rank_table = lambda tab=tab: tab
    res[label] = set(mod.shortlist_ids(cfg, st))
out["novelty_shortlist"] = {k: len(v) for k, v in res.items()}
out["novelty_shortlist_exploratory_picks_missing"] = {"unpatched_new": len((expl | exr) & set(st["promoted"]) - res["unpatched_new"]), "patched_new": len((expl | exr) & set(st["promoted"]) - res["patched_new"])}
# finalist_eligible is untouched by the change: identical on old and new
out["finalist_eligible_n"] = {"today": len(AP.finalist_eligible(old, cfg)), "new": len(AP.finalist_eligible(new, cfg))}
print(json.dumps(out, indent=1, sort_keys=True, default=str))
(V / "priority_analysis.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
