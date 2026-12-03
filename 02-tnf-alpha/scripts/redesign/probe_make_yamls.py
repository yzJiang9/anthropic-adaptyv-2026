#!/usr/bin/env python
"""D4 probe: build the Boltz-2 input YAMLs for the fixed-protonation-state structure probe.

Pre-registered in reports/redesign_20261010/D4_preregistration.md (sha256 frozen in work/redesign/probe/prereg_sha256.tsv
BEFORE any job was submitted).

A fixed-protonation input is NEVER a pH 6.0 prediction. HNEU = neutral His (ND1 formal charge 0, eps tautomer),
HCAT = cationic control with exactly the chemistry of the standard CCD HIS but routed through the modification channel
(res_type -> UNK, modified -> 1, center/disto atom -> N). base = unmodified YAML (standard HIS, already ND1 +1).
HNEU - HCAT  = formal-charge effect.   HCAT - base = modification-channel artefact.

Complex arms: full human TNF trimer (A,B,C) + binder (Z), forced template, seeds 1-5.
Monomer arms: binder only (Z), no template, seeds 1-3.

Prediction stems deliberately end in __probecx / __probemono so that they are NOT matched by
scripts/quality/structure_index.py's discovery glob  validation/*/boltz_results_*<design>__<species>__trimer/...

usage: probe_make_yamls.py [--out-dir work/redesign/probe/yaml] [--runs-table work/redesign/probe/yaml_index.tsv]
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys

import yaml

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
PRIV = f"{PROJ}/work/ph/boltz_hip_test/private_cache"
MAKER = f"{PROJ}/scripts/ph/make_boltz_hip_yaml.py"
BZPY = "/gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/boltz_venv/bin/python"

# design_id -> (short, sequence, source human-trimer YAML relative to PROJ)
DESIGNS = {
    "tnf_db5e518eb906": ("db5", "PTPEQRGQAIHLAGSAVGLGLTGAKTQEQIDEALKYKAEVKKALYAGDLVGAAEAAKKAAEAAGGDGVKAADRALELARA",
                         "boltz_inputs/afs1/c07/r088__tnf_db5e518eb906__human__trimer.yaml"),
    "tnf_53fc93d7102e": ("53fc", "PTPEQRGEAIHLAGSAVGLGLTGAKTQEQIEEALKYKHEVTKALKAGDLVGAAEAAKKAAEAAGGDGVKAADRALELARA",
                         "boltz_inputs/afs1/c02/r032__tnf_53fc93d7102e__human__trimer.yaml"),
    "tnf_bf56a638a2d7": ("bf56", "PTPEQRGEAIHLAGSAVALGLTGAKTQEQIDEAMKYRAEVKKALLAGDLVGAAEAAKKAAEAAGGDGVKAADRALELARA",
                         "boltz_inputs/afs1/c05/r071__tnf_bf56a638a2d7__human__trimer.yaml"),
    "tnf_6f7731a6dde0": ("6f77", "PTPEQRGEAEELAGSAVGLGLTGAKTQEQIEEALKYKQEVTKALKAGDLVGAAEAAKKAAEAAGGDGVKAADRALELARA",
                         "boltz_inputs/panel2/c01/r023__tnf_6f7731a6dde0__human__trimer.yaml"),
}
# arm name -> {position: ccd}   (empty dict = unmodified baseline)
ARMS = {
    "tnf_db5e518eb906": {"base": {}, "h11cat": {11: "HCAT"}, "h11neu": {11: "HNEU"}},
    "tnf_bf56a638a2d7": {"base": {}, "h11cat": {11: "HCAT"}, "h11neu": {11: "HNEU"}},
    "tnf_53fc93d7102e": {"base": {},
                         "h11cat_h38cat": {11: "HCAT", 38: "HCAT"},
                         "h11neu_h38neu": {11: "HNEU", 38: "HNEU"},
                         "h11neu_h38cat": {11: "HNEU", 38: "HCAT"},
                         "h11cat_h38neu": {11: "HCAT", 38: "HNEU"}},
    "tnf_6f7731a6dde0": {"base": {}},
}
COMPLEX_SEEDS = (1, 2, 3, 4, 5)
MONO_SEEDS = (1, 2, 3)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binder_entity(doc, chain="Z"):
    for i, item in enumerate(doc["sequences"]):
        body = item.get("protein")
        if body is None:
            continue
        ids = body["id"]
        ids = [ids] if isinstance(ids, str) else [str(x) for x in ids]
        if ids == [chain]:
            return i, body
    raise SystemExit(f"no protein entity with id == ['{chain}']")


def make_mono_doc(src_doc):
    """binder-only YAML: keep ONLY the chain Z protein entity, drop templates."""
    _, body = binder_entity(src_doc)
    return {"version": src_doc.get("version", 1),
            "sequences": [{"protein": {"id": body["id"], "sequence": body["sequence"], "msa": body.get("msa", "empty")}}]}


def apply_mods_via_maker(src_yaml, out_yaml, mods, log):
    """Call the frozen scripts/ph/make_boltz_hip_yaml.py once per CCD code (it takes one --ccd per call)."""
    cur = src_yaml
    tmps = []
    for n, (ccd, positions) in enumerate(sorted(_by_ccd(mods).items())):
        dst = out_yaml if n == len(_by_ccd(mods)) - 1 else out_yaml + f".step{n}"
        cmd = [BZPY, MAKER, "--in", cur, "--out", dst, "--binder-chain-id", "Z",
               "--positions", ",".join(str(p) for p in positions), "--ccd", ccd,
               "--mols-dir", f"{PRIV}/mols", "--overwrite"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log.append(dict(cmd=" ".join(cmd), rc=r.returncode, stdout=r.stdout.strip()[-2000:], stderr=r.stderr.strip()[-2000:]))
        if r.returncode != 0:
            raise SystemExit(f"make_boltz_hip_yaml.py failed (rc={r.returncode}) for {out_yaml}:\n{r.stdout}\n{r.stderr}")
        if n < len(_by_ccd(mods)) - 1:
            tmps.append(dst)
        cur = dst
    for t in tmps:
        os.remove(t)


def _by_ccd(mods):
    out = {}
    for pos, ccd in sorted(mods.items()):
        out.setdefault(ccd, []).append(pos)
    return out


def verify(path, design_id, seq, mods, kind, src_path):
    """Pre-registered YAML checks (a)-(d). Returns a dict of check results; raises on failure."""
    doc = yaml.safe_load(open(path))
    _, body = binder_entity(doc)
    assert body["sequence"] == seq, f"{path}: binder sequence != registry sequence"
    got = {int(m["position"]): m["ccd"] for m in body.get("modifications", [])}
    assert got == {int(k): v for k, v in mods.items()}, f"{path}: modifications {got} != requested {mods}"
    for pos in mods:
        assert seq[pos - 1] == "H", f"{path}: position {pos} is {seq[pos-1]}, not H"
    for ccd in set(mods.values()):
        assert os.path.exists(f"{PRIV}/mols/{ccd}.pkl"), f"{ccd}.pkl missing from private mols dir"
    n_prot = sum(1 for it in doc["sequences"] if "protein" in it)
    if kind == "complex":
        src = yaml.safe_load(open(src_path))
        # everything except the binder modifications must equal the source document
        a, b = yaml.safe_load(open(path)), src
        _, ab = binder_entity(a)
        ab.pop("modifications", None)
        assert a == b, f"{path}: differs from source YAML beyond binder modifications"
        assert n_prot == 2 and doc.get("templates"), f"{path}: complex YAML must have 2 protein entities + templates"
    else:
        assert n_prot == 1 and not doc.get("templates"), f"{path}: monomer YAML must have 1 protein entity and no templates"
    return dict(n_protein_entities=n_prot, has_templates=bool(doc.get("templates")), n_mods=len(got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=f"{PROJ}/work/redesign/probe/yaml")
    ap.add_argument("--index", default=f"{PROJ}/work/redesign/probe/yaml_index.tsv")
    ap.add_argument("--log", default=f"{PROJ}/work/redesign/probe/make_yaml_log.jsonl")
    a = ap.parse_args()

    rows, log = [], []
    for design_id, (short, seq, src_rel) in DESIGNS.items():
        src = f"{PROJ}/{src_rel}"
        src_doc = yaml.safe_load(open(src))
        _, sb = binder_entity(src_doc)
        assert sb["sequence"] == seq, f"{src_rel}: binder sequence != registry sequence for {design_id}"
        # monomer source: written once per design, then modified by the maker script
        mono_src = f"{a.out_dir}/_src/{short}__mono_src.yaml"
        os.makedirs(os.path.dirname(mono_src), exist_ok=True)
        with open(mono_src, "w") as fh:
            yaml.safe_dump(make_mono_doc(src_doc), fh, default_flow_style=False, sort_keys=False)
        for arm, mods in ARMS[design_id].items():
            for kind, seeds, s_path in (("complex", COMPLEX_SEEDS, src), ("mono", MONO_SEEDS, mono_src)):
                suffix = "probecx" if kind == "complex" else "probemono"
                for seed in seeds:
                    stem = f"rd4probe_{short}_{arm}_s{seed}__{design_id}__{suffix}"
                    d = f"{a.out_dir}/{kind}_s{seed}"
                    os.makedirs(d, exist_ok=True)
                    out = f"{d}/{stem}.yaml"
                    if mods:
                        apply_mods_via_maker(s_path, out, mods, log)
                    else:
                        with open(out, "w") as fh:
                            yaml.safe_dump(yaml.safe_load(open(s_path)), fh, default_flow_style=False, sort_keys=False)
                    chk = verify(out, design_id, seq, mods, kind, s_path)
                    rows.append(dict(stem=stem, design_id=design_id, short=short, arm=arm, kind=kind, seed=seed,
                                     mods=";".join(f"{p}:{c}" for p, c in sorted(mods.items())) or "none",
                                     yaml=os.path.relpath(out, PROJ), yaml_sha256=sha256_file(out),
                                     src_yaml=os.path.relpath(s_path, PROJ), src_sha256=sha256_file(s_path), **chk))
    cols = list(rows[0].keys())
    tmp = a.index + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.index)
    import json
    with open(a.log, "w") as fh:
        for e in log:
            fh.write(json.dumps(e) + "\n")
    n_cx = sum(1 for r in rows if r["kind"] == "complex")
    print(f"wrote {len(rows)} YAMLs ({n_cx} complex, {len(rows)-n_cx} monomer) -> {a.out_dir}")
    print(f"index: {os.path.relpath(a.index, PROJ)}   maker calls logged: {len(log)}")
    for r in rows[:3]:
        print("  e.g.", r["stem"], r["mods"], r["yaml_sha256"][:12])


if __name__ == "__main__":
    sys.exit(main())
