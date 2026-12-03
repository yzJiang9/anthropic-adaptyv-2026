"""Helpers for the wave driver. usage: python r3_wave_lists.py vallist <tag> | merge <tag>
vallist: shortlist (audit NEEDS_VALIDATION, >=1 His-acid contact, ddG min <= -1.5, not validated yet) -> round2/sel/val_list_<tag>.csv + round2/boltz/<tag>/list_{0,1}.csv
merge:   append this wave's AF2 validation and Boltz-2 parses to round2/designs/validate_AF2.csv and round2/boltz/boltz_summary.csv"""
import csv, sys, os, glob, subprocess
E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"; cmd, tag = sys.argv[1], sys.argv[2]
vf = f"{E}/round2/designs/validate_AF2.csv"; bf = f"{E}/round2/boltz/boltz_summary.csv"
if cmd == "vallist":
    done = {(r["backbone"], r["variant"]) for r in csv.DictReader(open(vf))} if os.path.exists(vf) else set()
    rows = [r for r in csv.DictReader(open(f"{E}/round2/audit/audit_table.csv")) if r["status"] == "NEEDS_VALIDATION" and int(r["his_acid_contacts"]) >= 1 and float(r["ddG_min"]) <= -1.5 and (r["backbone"], r["variant"]) not in done]
    rows.sort(key=lambda r: float(r["ddG_mean"]))
    out = [dict(backbone=r["backbone"], variant=r["variant"], seq=r["seq"], pdb=f"{E}/round2/relaxed_v2/{r['backbone']}__{r['variant']}_m1_relaxed.pdb") for r in rows]
    out = [r for r in out if os.path.exists(r["pdb"])]
    os.makedirs(f"{E}/round2/boltz/{tag}", exist_ok=True)
    for path, sub in ((f"{E}/round2/sel/val_list_{tag}.csv", out), (f"{E}/round2/boltz/{tag}/list_0.csv", out[0::2]), (f"{E}/round2/boltz/{tag}/list_1.csv", out[1::2])):
        w = csv.DictWriter(open(path, "w", newline=""), fieldnames=["backbone", "variant", "seq", "pdb"]); w.writeheader(); w.writerows(sub)
    print(len(out), "to validate")
elif cmd == "merge":
    have = {(r["backbone"], r["variant"]) for r in csv.DictReader(open(vf))}
    new = [r for f in sorted(glob.glob(f"{E}/round2/designs/validate_AF2_{tag}_*.csv")) for r in csv.DictReader(open(f))]
    cols = list(csv.DictReader(open(vf)).fieldnames) if False else open(vf).readline().strip().split(",")
    with open(vf, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        for r in new:
            if (r["backbone"], r["variant"]) not in have: w.writerow(r); have.add((r["backbone"], r["variant"]))
    bhave = {(r["backbone"], r["variant"]) for r in csv.DictReader(open(bf))}
    n = 0
    for k in (0, 1):
        lst = f"{E}/round2/boltz/{tag}/list_{k}.csv"; out = f"{E}/round2/boltz/{tag}/summary_{k}.csv"
        if not os.path.exists(lst) or len(open(lst).readlines()) < 2: continue
        subprocess.run([f"{E}/tools/boltz_venv/bin/python", f"{E}/scripts/r2_boltz_parse.py", f"{E}/round2/boltz/{tag}/out_{k}", lst, out], check=True, capture_output=True)
        with open(bf, "a", newline="") as fh:
            w = csv.writer(fh)
            for r in csv.reader(open(out)):
                if r and r[0] != "backbone" and (r[0], r[1]) not in bhave: w.writerow(r); bhave.add((r[0], r[1])); n += 1
    print("merged", len(new), "AF2 validation rows and", n, "Boltz rows")
