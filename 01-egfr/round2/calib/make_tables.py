import json
D = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/round2/calib"
S = json.load(open(f"{D}/summary.json")); A = {a["id"]: a for a in json.load(open(f"{D}/analysis.json"))}
f = lambda x, d=1: "" if x is None else f"{x:.{d}f}"
order = {"POS_acid": 0, "POS_base": 1, "NEUT_His": 2, "NEG_noHis": 3}
lab = {"POS_acid": "acid-direction positive", "POS_base": "opposite-direction pH-dependent", "NEUT_His": "His-containing, weak/no pH evidence", "NEG_noHis": "neutral, no interface His"}
rows = []
rows.append("| complex id | PDB (res, A) | control class | evidence note | n interface His | His (source numbering) | his_acid_contacts | dG_neutral | dG_prot | ddG_pH (min of packs) | ddG_mean | pack spread N / P | ddG_pH, 3 pack repeats | ddG_pH, 4 independent relaxes: mean +- SD (range) |")
rows.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in sorted(S, key=lambda s: (order[s["cls"]], s["id"])):
    if s["id"] == "3HFL_HyHEL10_HEL": continue   # obsolete entry, replaced by 1YQV
    if s["status"] != "ok": continue
    if s["n_his"] == 0:
        rows.append(f"| {s['id']} | {s['src']} ({s['res']}) | {lab[s['cls']]} | {s['ev']} | 0 | - | 0 | blank | blank | blank (script returns no score) | | | | |"); continue
    a = A[s["id"]]
    four = f"{f(a['mean'])} +- {f(a['sd'])} ({f(a['mn'])} to {f(a['mx'])})" if a["extra"] else "not run"
    rows.append(f"| {s['id']} | {s['src']} ({s['res']}) | {lab[s['cls']]} | {s['ev']} | {s['n_his']} | {s['his']} | {s['acid']} | {f(s['dGn'])} | {f(s['dGp'])} | {f(s['ddg1'])} | {f(s['dm1'])} | {f(s['spn'])} / {f(s['spp'])} | {'/'.join(f(x) for x in s['ddg_reps'])} | {four} |")
open(f"{D}/tables.md", "w").write("\n".join(rows) + "\n")
print(len(rows))
