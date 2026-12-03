#!/usr/bin/env python
"""Track 'mouse': write the Boltz-2 YAML inputs of every factor variant (one factor changed at a time) + the task manifest.

Baseline YAML (identical to scripts/pilot/make_boltz_inputs.py, mode 'trimer'): target chains A,B,C (official sequence of the species, 157 / 156 aa) with
'msa: empty', binder chain Z with 'msa: empty', forced template (force: true, threshold 2) = targets/prepared/<species>_trimer.cif for chains A,B,C.
The binder NEVER receives a template or an MSA. Per-factor changes (see configs/mouse_diag/plan.yaml):
  B1  target msa: work/mouse_diag/msa/<species>_msa.a3m on the TNF entity only
  B2  template: mouse -> work/mouse_diag/templates/mouse_7KP7_trimer.cif ; human control -> human_9BN7_trimer.cif
  B3  no templates block
  B6a force: false (no threshold)   B6b threshold 5   B6c threshold 10
  B4a / B4b / B5 / seeds change CLI arguments only (same YAML as baseline)
Run order inside a task = POS, NEG9, DECOY, mouse before human (file-name prefix r###__), so that a job cut by the time limit still has the informative part.

usage: make_inputs_diag.py            (writes work/mouse_diag/inputs/<tag>/*.yaml and configs/mouse_diag/boltz_tasks.tsv)
"""
import csv
import os
import sys

import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HUMAN = open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", "")
MOUSE = open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", "")
SEQ = {"human": HUMAN, "mouse": MOUSE}
CAMPAIGN_TPL = {sp: f"{PROJ}/targets/prepared/{sp}_trimer.cif" for sp in SEQ}
ALT_TPL = {"mouse": f"{PROJ}/work/mouse_diag/templates/mouse_7KP7_trimer.cif", "human": f"{PROJ}/work/mouse_diag/templates/human_9BN7_trimer.cif"}
MSA = {sp: f"{PROJ}/work/mouse_diag/msa/{sp}_msa.a3m" for sp in SEQ}
MSA_UNIREF = {sp: f"{PROJ}/work/mouse_diag/msa/{sp}_uniref90.a3m" for sp in SEQ}      # addendum 1 (B1b): DIAMOND / UniRef90
AA = set("ACDEFGHIKLMNPQRSTVWY")

# tag -> (factor, level description, yaml options, CLI options)
BASE_CLI = dict(seed=1, recycling=3, sampling=200, samples=1)
VARIANTS = {
    "mdiag_b0_s1":  ("B0", "baseline seed 1 (reproduction of cal2)", dict(), dict()),
    "mdiag_b0_s2":  ("B0", "baseline seed 2 (noise floor)", dict(), dict(seed=2)),
    "mdiag_b0_s3":  ("B0", "baseline seed 3 (noise floor)", dict(), dict(seed=3)),
    "mdiag_b1_msa": ("B1", "target-side MSA (Swiss-Prot+PDB, MMseqs2)", dict(msa=True), dict()),
    "mdiag_b1b_msa_uniref": ("B1b", "target-side MSA from UniRef90 (DIAMOND), addendum 1", dict(msa="uniref"), dict()),
    "mdiag_b2_tpl": ("B2", "template 7KP7 (mouse) / 9BN7 (human control)", dict(alt_template=True), dict()),
    "mdiag_b3_notpl": ("B3", "no template", dict(no_template=True), dict()),
    "mdiag_b4a_rec10": ("B4a", "recycling_steps 10", dict(), dict(recycling=10)),
    "mdiag_b4b_steps500": ("B4b", "sampling_steps 500", dict(), dict(sampling=500)),
    "mdiag_b5_ds5": ("B5", "diffusion_samples 5", dict(), dict(samples=5)),
    "mdiag_b6a_forcefalse": ("B6a", "template force false", dict(force=False), dict()),
    "mdiag_b6b_thr5": ("B6b", "template threshold 5 A", dict(threshold=5), dict()),
    "mdiag_b6c_thr10": ("B6c", "template threshold 10 A", dict(threshold=10), dict()),
}


def yaml_text(species, binder, msa=False, alt_template=False, no_template=False, force=True, threshold=2):
    ids = "[A, B, C]"
    msa_line = (MSA_UNIREF[species] if msa == "uniref" else MSA[species]) if msa else "empty"
    text = f"""version: 1
sequences:
  - protein:
      id: {ids}
      sequence: {SEQ[species]}
      msa: {msa_line}
  - protein:
      id: Z
      sequence: {binder}
      msa: empty
"""
    if not no_template:
        tpl = ALT_TPL[species] if alt_template else CAMPAIGN_TPL[species]
        text += f"""templates:
  - cif: {tpl}
    chain_id: {ids}
    template_id: {ids}
    force: {'true' if force else 'false'}
"""
        if force:
            text += f"    threshold: {threshold}\n"
    return text


def main():
    s = pd.read_csv(f"{PROJ}/tables/mouse_diag_set.tsv", sep="\t")
    assert len(s) == 14 and s.design_id.is_unique
    order = {"POS": 0, "NEG9": 1, "DECOY": 2}
    s = s.assign(o=s.role.map(order)).sort_values(["o", "design_id"]).reset_index(drop=True)
    for sq in s.sequence:
        assert not set(sq) - AA and 70 <= len(sq) <= 100
    for sp in ("human", "mouse"):
        assert os.path.exists(CAMPAIGN_TPL[sp]) and os.path.exists(ALT_TPL[sp]) and os.path.exists(MSA[sp]), sp
    tasks = []
    only = set(sys.argv[1:])                      # optional: restrict to some tags (e.g. the UniRef variant after its MSA exists)
    for tag, (factor, level, yo, co) in VARIANTS.items():
        if only and tag not in only:
            continue
        if yo.get("msa") == "uniref":
            assert all(os.path.exists(MSA_UNIREF[sp]) for sp in SEQ), "UniRef90 MSAs not built yet"
        d = f"{PROJ}/work/mouse_diag/inputs/{tag}"
        os.makedirs(d, exist_ok=True)
        k = 0
        for r in s.itertuples():
            for sp in ("mouse", "human"):
                k += 1
                with open(f"{d}/r{k:03d}__{r.design_id}__{sp}__trimer.yaml", "w") as fh:
                    fh.write(yaml_text(sp, r.sequence, **yo))
        cli = dict(BASE_CLI, **co)
        tasks.append(dict(tag=tag, kind="boltz", factor=factor, level=level, seed=cli["seed"], recycling=cli["recycling"], sampling=cli["sampling"], samples=cli["samples"],
                          inputs=os.path.relpath(d, PROJ), n_yaml=k))
    with open(f"{PROJ}/configs/mouse_diag/boltz_tasks{'_' + '_'.join(sorted(only)) if only else ''}.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tasks[0].keys()), delimiter="\t")
        w.writeheader(); w.writerows(tasks)
    print(f"wrote {len(tasks)} Boltz variants x {tasks[0]['n_yaml']} yaml files; manifest configs/mouse_diag/boltz_tasks.tsv")


if __name__ == "__main__":
    main()
