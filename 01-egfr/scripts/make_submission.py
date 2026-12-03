"""Build and validate the Challenge-1 submission CSV (Track 2: max 20 designs).
usage: python make_submission.py <selection.json> [out.csv]    selection.json = list of dicts with name, seq, and optional metric fields."""
import sys, csv, json, re
ALLOWED = {"protein", "nanobody", "scfv", "fab_kappa", "fab_lambda"}; AA = set("ACDEFGHIKLMNPQRSTVWY")
MAXD = 20
def validate(rows):
    errs = []
    if not 1 <= len(rows) <= MAXD: errs.append(f"{len(rows)} designs, allowed 1-{MAXD}")
    names, seqs = set(), set()
    for r in rows:
        s = r["sequence"]
        if r["molecule_class"] not in ALLOWED: errs.append(f"{r['name']}: bad molecule_class {r['molecule_class']}")
        if not 10 <= len(s) <= 250: errs.append(f"{r['name']}: length {len(s)} outside 10-250")
        if set(s) - AA: errs.append(f"{r['name']}: non-standard residues {sorted(set(s)-AA)}")
        if r["name"] in names: errs.append(f"duplicate name {r['name']}")
        if s in seqs: errs.append(f"duplicate sequence {r['name']}")
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", r["name"]): errs.append(f"{r['name']}: name should be alphanumeric/_/-")
        names.add(r["name"]); seqs.add(s)
    return errs
if __name__ == "__main__":
    sel = json.load(open(sys.argv[1])); out = sys.argv[2] if len(sys.argv) > 2 else "submission/egfr_submission.csv"
    extra = [k for k in sel[0] if k not in ("name", "seq", "sequence", "molecule_class")]
    rows = [dict(name=d["name"], sequence=d.get("sequence", d.get("seq")), molecule_class=d.get("molecule_class", "protein"), **{k: d.get(k, "") for k in extra}) for d in sel]
    errs = validate(rows)
    if errs: print("VALIDATION FAILED:"); [print(" -", e) for e in errs]; sys.exit(1)
    w = csv.DictWriter(open(out, "w", newline=""), fieldnames=["name", "sequence", "molecule_class"] + extra); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}: {len(rows)} designs, all checks passed (length 10-250, standard residues, unique names and sequences, class in {sorted(ALLOWED)})")
