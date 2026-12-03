#!/usr/bin/env python
"""Run identity + input manifest helpers for selection rules v4 (reports/selection_rules_v4.md section 5).

WHY. The independent review of 2026-10-09 (sections 2 and 6) found (a) published lists/reports built from different
snapshots of the evidence tables, and (b) a rule label ('v3 = exclude seed 3') that no longer matched the executed
configuration. A score is only interpretable together with the exact inputs it was computed from, so every v4 output
carries a build_id and the hash of the manifest of ITS inputs.

FIELDS (all strings unless stated otherwise)

  conformer / scoring identity -- identity_of_conformer():
    design_id            design id ('tnf_' + sha256(sequence)[:12])
    seq_sha256           sha256 of the plain uppercase one-letter sequence (no header, no newline)
    structure            repo-relative path of the coordinate file actually scored
    structure_sha256     sha256 of that file's bytes
    predictor            'af2_multimer_v3' | 'boltz2' | 'esmfold' | ...
    model                predictor-internal model name (e.g. 'model_1_multimer_v3'), '' if not applicable
    seed                 integer seed as recorded by the producing pipeline (-1 = unknown / not applicable)
    prep                 'original' | 'relaxed' | 'boltz_target_rebuilt'  (structure preparation)
    prep_protocol_sha256 sha256 of the preparation code (relax script) when prep != 'original', else ''
    scoring_protocol     short label of the scoring protocol, e.g. 'propka3.5.1/variant/shell6A/ph_rule_v2'
    scoring_sha256       sha256 over the sorted (name, sha256) pairs of the scoring code files
    identity_sha256      sha256 over the canonical JSON of all the fields above  <- the cache key

  build identity -- new_build_id(), input_manifest(), manifest_sha256():
    build_id             '<rules>_<UTC compact>_<manifest sha256[:8]>', e.g. 'v4_20261010T0230Z_1a2b3c4d'
    manifest             {repo-relative path: {sha256, size_bytes, mtime_utc, exists}} for EVERY input file read
    manifest_sha256      sha256 over the canonical JSON of the manifest (sorted keys, no whitespace)

RULE. A cache entry / published row may only be reused when identity_sha256 (conformers) or manifest_sha256 (builds)
is unchanged; a new structure never inherits an old score. verify_manifest() re-hashes the files and returns the list
of paths that changed, were deleted or appeared since the manifest was taken -- publish_lists.py aborts on any of them.

usage (self-test):  environment/venv_analysis/bin/python scripts/campaign/run_identity.py --selftest
"""
import argparse
import datetime
import hashlib
import json
import os

PROJ = os.environ.get("TNF_PROJ", "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha")

# Code files whose content defines the scoring protocol version (missing files are recorded as absent with sha256 '',
# never skipped silently).  Verification wave 1 finding F12: the entry used to read 'scripts/quality/apbs_linkage.py',
# which does not exist -- the real site-linkage implementation of P is scripts/ph/apbs_linkage.py, so a change to the
# P formula did not change scoring_sha256.  Fixed, and the PROPKA variant wrapper is hashed as well.
SCORING_CODE = ["scripts/ph/apbs_linkage.py",                 # the P site-linkage formula itself
                "scripts/quality/ph_multiconf_v3.py",         # multi-conformer collection / classification (rule v2)
                "scripts/quality/propka3_variant",            # the PROPKA 3.5.1 wrapper actually invoked
                "scripts/quality/coordinate_quality.py",      # Q_main
                "scripts/quality/conformer_independence.py",  # cluster definition
                "scripts/campaign/final_select_v4.py"]        # gates / ordering


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode())


def sha256_file(path: str) -> str:
    """streamed sha256 of a file; '' when the file does not exist (recorded as exists=False, never as a fake hash)"""
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seq_sha256(seq: str) -> str:
    return sha256_text(str(seq).strip().upper())


def design_id_of(seq: str) -> str:
    """the project convention: 'tnf_' + sha256(sequence)[:12]"""
    return "tnf_" + seq_sha256(seq)[:12]


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: str, proj: str = None) -> str:
    proj = proj or PROJ
    return os.path.relpath(os.path.abspath(path), proj)


# ---------------------------------------------------------------- input manifest / build id

def input_manifest(paths, proj: str = None) -> dict:
    """{repo-relative path: {sha256, size_bytes, mtime_utc, exists}} for every input the build reads (sorted, deduplicated)"""
    proj = proj or PROJ
    man = {}
    for p in sorted({os.path.abspath(os.path.join(proj, p)) for p in paths}):
        r = rel(p, proj)
        if os.path.exists(p):
            st = os.stat(p)
            man[r] = dict(sha256=sha256_file(p), size_bytes=st.st_size,
                          mtime_utc=datetime.datetime.fromtimestamp(st.st_mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          exists=True)
        else:
            man[r] = dict(sha256="", size_bytes=-1, mtime_utc="", exists=False)
    return man


def manifest_sha256(manifest: dict) -> str:
    return sha256_text(canonical_json(manifest))


def verify_manifest(manifest: dict, proj: str = None, glob_patterns=None) -> list:
    """re-hash every manifest entry; returns a list of human-readable differences (empty = inputs unchanged).

    `glob_patterns` (verification finding F07): the shell patterns the manifest was expanded from.  Re-globbing them
    detects input files that APPEARED after the manifest was taken -- e.g. a new novelty/research_set_v*/ summary --
    which a path-by-path re-hash can never see.  Without this the published set looked fresh while new evidence for
    pool designs was already on disk."""
    proj = proj or PROJ
    diffs = []
    for r, m in sorted(manifest.items()):
        p = os.path.join(proj, r)
        now_exists = os.path.exists(p)
        if now_exists != bool(m.get("exists")):
            diffs.append(f"{r}: exists {m.get('exists')} -> {now_exists}")
            continue
        if not now_exists:
            continue
        h = sha256_file(p)
        if h != m.get("sha256"):
            diffs.append(f"{r}: sha256 {str(m.get('sha256'))[:12]} -> {h[:12]}")
    import glob as _glob
    for pat in (glob_patterns or []):
        for p in sorted(_glob.glob(os.path.join(proj, pat))):
            r = rel(p, proj)
            if r not in manifest:
                diffs.append(f"{r}: NEW input file matching '{pat}' appeared after the manifest was taken")
    return diffs


def new_build_id(manifest: dict, rules: str = "v4", utc: str = None) -> str:
    utc = utc or utc_now()
    stamp = utc.replace("-", "").replace(":", "").replace("Z", "Z")
    return f"{rules}_{stamp}_{manifest_sha256(manifest)[:8]}"


# ---------------------------------------------------------------- conformer / scoring identity

def scoring_protocol_identity(proj: str = None, extra_code=()) -> dict:
    """label + hash of the code that turns coordinates into P / Q_main; absent files are listed with sha256 '' and
    named in `missing_code` so a wrong path cannot silently freeze scoring_sha256 (verification finding F12)"""
    proj = proj or PROJ
    files = {rel(os.path.join(proj, f), proj): sha256_file(os.path.join(proj, f)) for f in list(SCORING_CODE) + list(extra_code)}
    return dict(scoring_protocol="propka3.5.1/variant/shell6A/termini_on_off/ph_mechanism_rule_v2",
                scoring_code=files, missing_code=sorted(k for k, v in files.items() if not v),
                scoring_sha256=sha256_text(canonical_json(files)))


def identity_of_conformer(design_id, sequence, structure, predictor, model="", seed=-1, prep="original",
                          prep_protocol_sha256="", scoring=None, proj: str = None) -> dict:
    """full run identity of ONE scored conformer; identity_sha256 is the cache key (see module docstring)"""
    proj = proj or PROJ
    sc = scoring or scoring_protocol_identity(proj)
    sp = os.path.join(proj, structure) if not os.path.isabs(structure) else structure
    d = dict(design_id=design_id, seq_sha256=seq_sha256(sequence), structure=rel(sp, proj), structure_sha256=sha256_file(sp),
             predictor=predictor, model=model, seed=int(seed), prep=prep, prep_protocol_sha256=prep_protocol_sha256,
             scoring_protocol=sc["scoring_protocol"], scoring_sha256=sc["scoring_sha256"])
    d["identity_sha256"] = sha256_text(canonical_json(d))
    return d


def sha256_of_outputs(paths, proj: str = None) -> dict:
    proj = proj or PROJ
    return {rel(os.path.join(proj, p), proj): sha256_file(os.path.join(proj, p)) for p in paths}


# ---------------------------------------------------------------- self-test

def _selftest():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="tnf_runid_")
    a, b = os.path.join(tmp, "a.tsv"), os.path.join(tmp, "b.tsv")
    open(a, "w").write("x\n1\n"); open(b, "w").write("y\n2\n")
    m = input_manifest(["a.tsv", "b.tsv", "missing.tsv"], proj=tmp)
    assert m["a.tsv"]["exists"] and not m["missing.tsv"]["exists"], "manifest exists flags"
    h0 = manifest_sha256(m)
    assert verify_manifest(m, proj=tmp) == [], "unchanged inputs must verify"
    open(a, "w").write("x\n2\n")
    d = verify_manifest(m, proj=tmp)
    assert len(d) == 1 and d[0].startswith("a.tsv"), f"changed input must be detected: {d}"
    open(os.path.join(tmp, "missing.tsv"), "w").write("z\n")
    assert len(verify_manifest(m, proj=tmp)) == 2, "an input that appears later must be detected"
    # F07: a NEW file matching a glob pattern the manifest was expanded from must be reported
    os.makedirs(os.path.join(tmp, "novelty/research_set_vX"), exist_ok=True)
    open(os.path.join(tmp, "novelty/research_set_vX/novelty_summary.tsv"), "w").write("design_id\n")
    pat = "novelty/research_set_v*/novelty_summary.tsv"
    assert verify_manifest({}, proj=tmp, glob_patterns=[pat]) and "NEW input file" in verify_manifest({}, proj=tmp, glob_patterns=[pat])[0], "a new glob-matched input must be detected"
    assert verify_manifest({}, proj=tmp) == [], "without glob patterns an empty manifest verifies"
    # F12: the scoring identity must name missing code files instead of freezing the hash
    si = scoring_protocol_identity(proj=tmp)
    assert si["missing_code"] and "scripts/ph/apbs_linkage.py" in si["missing_code"], si["missing_code"]
    os.makedirs(os.path.join(tmp, "scripts/ph"), exist_ok=True)
    open(os.path.join(tmp, "scripts/ph/apbs_linkage.py"), "w").write("RT=1.364\n")
    si2 = scoring_protocol_identity(proj=tmp)
    open(os.path.join(tmp, "scripts/ph/apbs_linkage.py"), "w").write("RT=1.3640001\n")
    si3 = scoring_protocol_identity(proj=tmp)
    assert si2["scoring_sha256"] != si["scoring_sha256"] != si3["scoring_sha256"] and si2["scoring_sha256"] != si3["scoring_sha256"], \
        "changing scripts/ph/apbs_linkage.py must change scoring_sha256 (F12)"
    bid = new_build_id(m, utc="2026-10-10T02:30:00Z")
    assert bid == f"v4_20261010T023000Z_{h0[:8]}", bid
    assert design_id_of("PEPTIDE") == "tnf_" + sha256_text("PEPTIDE")[:12]
    i1 = identity_of_conformer("tnf_x", "PEPTIDE", a, "af2_multimer_v3", "model_1_multimer_v3", 0, "original", proj=tmp)
    i2 = identity_of_conformer("tnf_x", "PEPTIDE", a, "af2_multimer_v3", "model_1_multimer_v3", 0, "relaxed", proj=tmp)
    assert i1["identity_sha256"] != i2["identity_sha256"], "prep must change the cache key"
    open(a, "w").write("x\n3\n")
    i3 = identity_of_conformer("tnf_x", "PEPTIDE", a, "af2_multimer_v3", "model_1_multimer_v3", 0, "original", proj=tmp)
    assert i3["identity_sha256"] != i1["identity_sha256"], "a changed structure must change the cache key"
    print("run_identity selftest: PASS (14 checks)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        print(json.dumps(scoring_protocol_identity(), indent=1))
