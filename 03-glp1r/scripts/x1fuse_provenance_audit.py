#!/usr/bin/env python
"""x1fuse provenance and resemblance audit (CPU, read-only on the campaign; writes only below --out). Run with sbatch -p day for large candidate sets.

Per finished x1fuse task directory (recipes smoke_x1fuse_* / prod_x1fuse_*):
  P1  every file entity of the spec points to the task's own parent/ copy (no other path); no protein entity carries a literal amino-acid sequence (only a length);
  P2  the parent copy equals the recorded sha256; its chains are exactly {A: campaign-generated tip, B: receptor crop}, no HETATM, no ligand chain; the parent lineage exists as an accepted
      stage-1 tip of the production run named in selection.json; the tip sequence is the prefix of every candidate sequence;
  P3  hotspot residues (anchor) are residues of the regions.json set named in the task (anchor_core) with a recorded evidence tag;
  P4  candidates.tsv: gen_known_ligand_input is false, gen_root_lineage_id / gen_tip_sequence / optimization_steps (parent recorded, domain recorded) are non-empty, sequences canonical;
  P5  resemblance (DESCRIPTIVE; the formal novelty/origin decision is the novelty module's): 6-mer overlap of the FULL sequence with controls.fasta (generate.control_kmer_overlap) and
      with the expanded known-GLP1R-ligand set, and the maximum number of identical residues in any ungapped 12-residue window against each reference (the unit of the origin rule that
      flagged D44/D13 earlier: 10/12 hard, 9/12 review).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ.get("GLP1R_ROOT", "/gpfs/gibbs/pi/gerstein/yj329/GLP1R")).resolve()
sys.path.insert(0, str(ROOT / "src"))
CANON = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(p: Path) -> dict[str, str]:
    out, name = {}, None
    for ln in p.read_text().splitlines():
        if ln.startswith(">"):
            name = ln[1:].split("|")[0].strip().split()[0]
            out[name] = ""
        elif name:
            out[name] += ln.strip().upper()
    return {k: "".join(c for c in v if c.isalpha()) for k, v in out.items() if v}


def max_window_identity(q: str, r: str, w: int = 12) -> int:
    if len(q) < w or len(r) < w:
        return 0
    qa, ra = np.frombuffer(q.encode(), np.uint8), np.frombuffer(r.encode(), np.uint8)
    M = (qa[:, None] == ra[None, :]).astype(np.int8)
    ker = np.ones(w, np.int8)
    best = 0
    for d in range(-(len(qa) - w), len(ra) - w + 1):
        diag = np.diagonal(M, offset=d)
        if len(diag) >= w:
            best = max(best, int(np.convolve(diag, ker, "valid").max()))
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes", nargs="+", default=["smoke_x1fuse_*", "prod_x1fuse_*"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-resemblance", action="store_true")
    ns = ap.parse_args(argv)
    import gemmi

    from glp1r_design import generate as G

    out = Path(ns.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = {}
    for f in (ROOT / "data/processed/controls/controls.fasta", ROOT / "data/processed/novelty/known_glp1r_ligands.expanded.fasta"):
        if f.exists():
            refs.update({f"{f.stem}:{k}": v for k, v in read_fasta(f).items()})
    rows, tasks = [], []
    for run in sorted((ROOT / "runs").glob("*")):
        cfg = run / "run_config.yaml"
        if not cfg.exists() or not (run / "tasks").is_dir():
            continue
        rid = (yaml.safe_load(cfg.read_text()).get("recipe") or {}).get("recipe_id") or ""
        if not any(fnmatch.fnmatch(rid, p) for p in ns.recipes):
            continue
        for td in sorted((run / "tasks").iterdir()):
            if not (td / "DONE.json").exists() or not (td / "task.json").exists():
                continue
            t = json.loads((td / "task.json").read_text())
            rec = {"task_id": td.name, "recipe_id": rid, "ok": True, "problems": []}
            bad = rec["problems"]
            sp = next(iter((td / "spec").glob("*.yaml")), None)
            spec = yaml.safe_load(sp.read_text()) if sp else None
            if spec is None:
                bad.append("P1: spec missing")
            else:
                for ent in spec["entities"]:
                    kind = next(iter(ent))
                    body = ent[kind]
                    if kind == "file":
                        tgt = (sp.parent / body["path"]).resolve()
                        if tgt.parent != (td / "parent").resolve():
                            bad.append(f"P1: file entity outside the task parent/ copy: {body['path']}")
                        if body.get("include") == "all" or body.get("include") is None:
                            bad.append("P1: file entity without explicit include")
                    elif kind == "protein":
                        seq = str(body.get("sequence"))
                        if not seq.isdigit():
                            bad.append(f"P1: protein entity with a literal sequence {seq[:20]}")
                    else:
                        bad.append(f"P1: unexpected entity kind {kind}")
            st2 = t.get("stage2") or {}
            comb = ROOT / st2.get("combined_input", "")
            parent_copy = ROOT / st2.get("parent_copy", "")
            if not parent_copy.exists() or hashlib.sha256(parent_copy.read_bytes()).hexdigest() != st2.get("parent_copy_sha256"):
                bad.append("P2: parent copy missing or sha256 differs from the record")
            if comb.exists():
                s = gemmi.read_structure(str(comb))
                chains = sorted(ch.name for ch in s[0])
                het = sum(1 for ch in s[0] for r in ch if r.het_flag == "H")
                if chains != ["A", "B"]:
                    bad.append(f"P2: combined input chains {chains}")
                if het:
                    bad.append(f"P2: {het} HETATM residues in the combined input")
            else:
                bad.append("P2: combined input missing")
            step = (t.get("optimization_steps") or [{}])[0]
            sel = ROOT / "runs" / str(step.get("parent_run_id", "")) / "selection.json"
            if sel.exists():
                sj = json.loads(sel.read_text())
                if step.get("parent_lineage_id") not in set(sj.get("backbone_sha256", {})):
                    bad.append("P2: parent lineage not in the frozen selection view")
                elif sj["backbone_sha256"][step["parent_lineage_id"]] != step.get("parent_backbone_sha256"):
                    bad.append("P2: parent backbone sha256 differs from the selection view")
            else:
                bad.append("P2: selection.json of the parent view missing")
            if not (step.get("parent_lineage_id") and step.get("parent_tip_sequence") and step.get("note")):
                bad.append("P4: optimization step lacks parent lineage / tip sequence")
            if t.get("domain") and "domain" not in step:
                bad.append("P4: domain pattern not recorded in the optimization step")
            hs = (t.get("hotspots") or {}).get("roles", {})
            for role, h in hs.items():
                if h.get("set") != "anchor_core" or not all(e in ("measured_function", "observed_contact") for e in h.get("evidence", [])):
                    bad.append(f"P3: hotspot role {role} set={h.get('set')} evidence={set(h.get('evidence', []))}")
            cd = pd.read_csv(td / "candidates.tsv", sep="\t", keep_default_na=False, dtype=str) if (td / "candidates.tsv").exists() else pd.DataFrame()
            for r in cd.itertuples(index=False):
                seq = r.sequence
                pr = []
                if str(r.gen_known_ligand_input).lower() != "false":
                    pr.append("P4: gen_known_ligand_input is not false")
                if not (r.gen_root_lineage_id and r.gen_tip_sequence and r.optimization_steps and r.gen_parent_lineage_id):
                    pr.append("P4: empty provenance field")
                if r.gen_tip_sequence and not seq.startswith(r.gen_tip_sequence):
                    pr.append("P2: tip is not the prefix of the sequence")
                if set(seq) - CANON:
                    pr.append("P4: non-canonical residue")
                row = {"task_id": td.name, "recipe_id": rid, "cand_id": r.cand_id, "lineage_id": r.lineage_id, "len": len(seq), "problems": ";".join(pr)}
                if not ns.no_resemblance:
                    kc = G.control_kmer_overlap(seq, 6)
                    row["controls_6mer_hits"] = len(kc.get("hits", []))
                    k6 = {seq[i:i + 6] for i in range(len(seq) - 5)}
                    row["known_ligand_6mer_hits"] = sum(1 for nm, rs in refs.items() if not nm.startswith("controls") and any(k in rs for k in k6))
                rows.append(row)
            tasks.append(rec)
            rec["n_candidates"] = len(cd)
            rec["ok"] = not bad
    tdf, cdf = pd.DataFrame(tasks), pd.DataFrame(rows)
    if not ns.no_resemblance and len(cdf):
        seqs = {}
        for run in (ROOT / "runs").glob("*/tasks/*x1fuse*/candidates.tsv"):
            d = pd.read_csv(run, sep="\t", keep_default_na=False, dtype=str)
            seqs.update(dict(zip(d.cand_id, d.sequence)))
        best = {}
        for cid in sorted(set(cdf.cand_id)):
            s = seqs[cid]
            m = {nm: max_window_identity(s, rs, 12) for nm, rs in refs.items()}
            nm, v = max(m.items(), key=lambda kv: kv[1])
            best[cid] = {"max_identical_in_12_window": v, "best_reference": nm}
        cdf["max_identical_in_12_window"] = cdf.cand_id.map(lambda c: best[c]["max_identical_in_12_window"])
        cdf["best_reference"] = cdf.cand_id.map(lambda c: best[c]["best_reference"])
    tdf.to_csv(out / "provenance_tasks.tsv", sep="\t", index=False)
    cdf.to_csv(out / "provenance_candidates.tsv", sep="\t", index=False)
    summ = {"tasks": int(len(tdf)), "tasks_with_problems": int((~tdf.ok).sum()) if len(tdf) else 0, "candidate_rows": int(len(cdf)),
            "candidate_rows_with_problems": int((cdf.problems != "").sum()) if len(cdf) else 0, "n_reference_sequences": len(refs)}
    if not ns.no_resemblance and len(cdf):
        u = cdf.drop_duplicates("cand_id")
        summ.update({"unique_sequences": int(len(u)), "controls_6mer_hits_total": int(cdf.controls_6mer_hits.sum()), "known_ligand_6mer_hits_rows": int((cdf.known_ligand_6mer_hits > 0).sum()),
                     "window12_ge9": int((u.max_identical_in_12_window >= 9).sum()), "window12_ge10": int((u.max_identical_in_12_window >= 10).sum()),
                     "window12_distribution": u.max_identical_in_12_window.value_counts().sort_index().to_dict()})
    (out / "provenance_summary.json").write_text(json.dumps(summ, indent=1, default=int))
    print(json.dumps(summ, indent=1, default=int))
    if len(tdf):
        print(tdf[~tdf.ok].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
