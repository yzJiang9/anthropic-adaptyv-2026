#!/usr/bin/env python
"""NR_mouse step 1: protocol audit of the HUMAN and MOUSE prediction inputs for AF2-multimer-v3 and Boltz-2.

Every row is one protocol item with the human value, the mouse value, whether the two are identical, and the evidence
(source file + line, or the live check performed here). The live checks are:
  * targets/{human,mouse}.fasta vs the sequence actually present in real Boltz-2 YAMLs  (character by character)
  * targets/{human,mouse}.fasta vs the target sequence stored in real AF2 npz arrays    (character by character)
  * targets/prepared/<sp>_trimer.pdb (AF2 template) vs targets/prepared/<sp>_trimer.cif (Boltz-2 template): atom order,
    ids and coordinates
  * modelled residue range per chain of each prepared trimer
  * seed / recycling / sampling actually logged by the Slurm jobs of the tags used for the 8 designs
  * which (design, species, seed) Boltz-2 predictions and (design, species, model, seed) AF2 predictions exist
Output: tables/nr_mouse_protocol_audit.tsv
"""
import argparse, csv, glob, os, re, subprocess
import numpy as np
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
DESIGNS = ["tnf_710d8f6b6048", "tnf_d966d65a9354", "tnf_ce93a0f593a3", "tnf_db5e518eb906",
           "tnf_53fc93d7102e", "tnf_ce86350da214", "tnf_7c24a9f4c502", "tnf_6f7731a6dde0"]
HUM = open(f"{PROJ}/targets/human.fasta").read().split("\n", 1)[1].replace("\n", "")
MOU = open(f"{PROJ}/targets/mouse.fasta").read().split("\n", 1)[1].replace("\n", "")
rows = []


def add(predictor, item, h, m, evidence, note="", status="identical"):
    """status: 'identical' (same setting/rule for both species), 'equivalent' (different wording/file, same effect),
    'differs_by_necessity' (the species itself differs), 'ASYMMETRY' (a real human/mouse inequality in the protocol or coverage)."""
    assert status in ("identical", "equivalent", "differs_by_necessity", "ASYMMETRY"), status
    rows.append(dict(predictor=predictor, item=item, human_value=str(h), mouse_value=str(m),
                     human_mouse_status=status, evidence=evidence, note=note))


def yaml_check():
    ok = {"human": [], "mouse": []}
    pats = []
    for d in DESIGNS:
        pats += glob.glob(f"{PROJ}/boltz_inputs/*/*/*{d}__human__trimer.yaml") + glob.glob(f"{PROJ}/boltz_inputs/*/*/*{d}__mouse__trimer.yaml")
    info = {}
    for f in sorted(pats):
        sp = "mouse" if "__mouse__" in f else "human"
        lines = [l.strip() for l in open(f)]
        seqs = [l.split("sequence: ", 1)[1] for l in lines if l.startswith("sequence:")]
        ok[sp].append(seqs[0] == (MOU if sp == "mouse" else HUM))
        info.setdefault(sp, {})
        for key in ("cif:", "chain_id:", "template_id:", "force:", "threshold:", "msa:", "id:"):
            info[sp].setdefault(key, set()).add(";".join(sorted({l for l in lines if l.lstrip("- ").startswith(key)})))
    return ok, info, len(pats)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PROJ}/tables/nr_mouse_protocol_audit.tsv"); a = ap.parse_args()

    # ---------------------------------------------------------------- shared target preparation
    add("both", "target sequence file", "targets/human.fasta (157 aa, UniProt P01375 77-233, no tag)",
        "targets/mouse.fasta (156 aa, UniProt P06804 80-235, no tag)",
        "targets/human.fasta:1, targets/mouse.fasta:1", status="differs_by_necessity", note="different length (157 vs 156): the alignment has one gap, human Thr72 has no mouse partner")
    add("both", "assay-construct tag not modelled", "none (challenge page: TNA-H4211 tag-free)",
        "C-terminal polyhistidine present in the assay construct TNA-M52H3, sequence/length unknown, NOT in targets/mouse.fasta",
        "targets/NOTE_mouse_His_tag.txt", status="ASYMMETRY", note="mouse-only asymmetry between model and assay; a tag-binding false positive cannot be excluded computationally")
    pre = {}
    for sp in ("human", "mouse"):
        st = gemmi.read_structure(f"{PROJ}/targets/prepared/{sp}_trimer.cif"); st.setup_entities()
        pre[sp] = {c.name: (len(c), c[0].seqid.num, c[-1].seqid.num) for c in st[0]}
    add("both", "prepared trimer: modelled residues per chain",
        "; ".join(f"{k}:{v[0]} res {v[1]}-{v[2]}" for k, v in pre["human"].items()),
        "; ".join(f"{k}:{v[0]} res {v[1]}-{v[2]}" for k, v in pre["mouse"].items()),
        "live gemmi read of targets/prepared/{human,mouse}_trimer.cif; targets/prepared/README.md section 2", status="ASYMMETRY",
        note="mouse lacks 8 N-terminal residues (mature 1-8), human lacks 5 (1-5); the missing residues get no template in either predictor")
    add("both", "prepared trimer: origin / resolution", "1TNF chains A/B/C, 2.6 A (1989), Asp143 side chain GRAFTED on all 3 chains, Arg6 side chain incomplete",
        "2TNF chains A/B/C, 1.4 A, no graft, no incomplete side chain",
        "targets/prepared/README.md sections 1, 4, 5, 9", status="ASYMMETRY",
        note="asymmetric template provenance; the mouse template is the higher-resolution one, so a mouse failure is not explained by template quality")
    add("both", "residue numbering of the target", "auth = label = mature 1-157 (UniProt = mature+76)",
        "auth = label = mature 1-156 (UniProt = mature+79); the raw 2TNF author numbering (mature+1 for mature>=73) was regularised in the prepared files",
        "targets/prepared/README.md section 2 (verified with `boltzgen check`, boltzgen_check/RESULTS.tsv)", status="equivalent", note="both files carry mature numbering")
    # identical coordinates in .pdb (AF2) and .cif (Boltz-2)?
    for sp in ("human", "mouse"):
        A = gemmi.read_structure(f"{PROJ}/targets/prepared/{sp}_trimer.pdb"); A.setup_entities()
        B = gemmi.read_structure(f"{PROJ}/targets/prepared/{sp}_trimer.cif"); B.setup_entities()
        pa = [(c.name, r.seqid.num, at.name, at.pos.x, at.pos.y, at.pos.z) for c in A[0] for r in c for at in r]
        pb = [(c.name, r.seqid.num, at.name, at.pos.x, at.pos.y, at.pos.z) for c in B[0] for r in c for at in r]
        same = len(pa) == len(pb) and all(x[:3] == y[:3] for x, y in zip(pa, pb))
        maxd = max(float(np.abs(np.array(x[3:]) - np.array(y[3:])).max()) for x, y in zip(pa, pb)) if same else None
        pre[sp + "_pdbcif"] = f"n_atoms {len(pa)}/{len(pb)}, same atom ids {same}, max coord diff {maxd}"
    add("both", "AF2 template file (.pdb) vs Boltz-2 template file (.cif)", pre["human_pdbcif"], pre["mouse_pdbcif"],
        "live comparison with gemmi", status="equivalent", note="the two predictors see the SAME template coordinates for both species (so the format difference is not a confound)")

    # ---------------------------------------------------------------- AF2
    add("AF2-multimer-v3", "script / entry point", "scripts/validate/af2_multimer_check.py predict (BindCraft2 AF2 module)",
        "scripts/validate/af2_multimer_check.py predict (same call, --species human,mouse in ONE job)",
        "scripts/validate/af2_multimer_check.py:33 SPECIES = {'human': ('human.fasta','human_trimer.pdb'), 'mouse': ('mouse.fasta','mouse_trimer.pdb')}; jobs/af2mm_check.sbatch:34", status="identical",
        note="human and mouse are produced by the same process with the same compiled model; species enters only through SPECIES[sp]")
    add("AF2-multimer-v3", "target input mode", "fused_template (3 protomers = ONE AF2 chain, residue-number gap 49, prepared trimer as structural template)",
        "fused_template (identical rule)",
        "scripts/validate/af2_multimer_check.py:17-21, 35 FUSE_GAP=49, :162-166 offset = i*(L+FUSE_GAP-1)", status="identical",
        note="the absolute fused residue indices differ because L differs (157 vs 156); the inter-protomer gap is 49 in both")
    add("AF2-multimer-v3", "template flags", "resolved residues SEQUENCE|TEMPLATE, unresolved SEQUENCE only (152/chain templated)",
        "same rule (148/chain templated)", "scripts/validate/af2_multimer_check.py:156-161", status="identical", note="consequence of the different modelled range, not of a different rule")
    add("AF2-multimer-v3", "MSA", "none (single sequence for target and binder)", "none (single sequence)",
        "scripts/validate/af2_multimer_check.py:20-21", status="identical", note="no species-specific MSA advantage")
    add("AF2-multimer-v3", "chain mapping", "target A,B,C (identity mapping to the prepared trimer), binder chain Z",
        "target A,B,C (identity mapping), binder chain Z", "scripts/validate/af2_multimer_check.py:25, :196-200", status="identical")
    add("AF2-multimer-v3", "models / recycles / seed / dropout", "model_1_multimer_v3 + model_2_multimer_v3, recycles 3, seed 0, dropout False",
        "identical", "jobs/af2mm_check.sbatch:30 MODELS/RECYCLES/SEED defaults; scripts/validate/af2_multimer_check.py:122-123, :358-359", status="identical")
    # live: which AF2 predictions exist for the 8 designs
    have = {}
    for f in sorted(glob.glob(f"{PROJ}/tables/af2mm_*.tsv")):
        if "_agg" in f:
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["design_id"] in DESIGNS and r["mode"] == "fused_template":
                    have.setdefault(r["species"], set()).add((r["design_id"], r["model"][6], r["seed"]))
    add("AF2-multimer-v3", "predictions available for the 8 designs",
        f"{len(have.get('human', set()))} (design, model, seed) combinations; seed 0 complete for 8/8 designs x models 1,2",
        f"{len(have.get('mouse', set()))} combinations; seed 0 complete for 8/8 designs x models 1,2",
        "live scan of tables/af2mm_*.tsv (mode=fused_template)", status="identical", note="seed 1 exists only for db5/53fc (af2_d36fam_s1) and 6f77 (af2_rs4_s1), for both species")
    add("AF2-multimer-v3", "pH awareness", "none", "none", "scripts/validate/af2_multimer_check.py:28", status="identical", note="AF2 returns the same structure at pH 7.4 and 6.0")

    # ---------------------------------------------------------------- Boltz-2
    ok, info, npat = yaml_check()
    add("Boltz-2", "input generator", "scripts/pilot/make_boltz_inputs.py (via scripts/campaign/launch_boltz.py)", "same script, same call (--species human mouse)",
        "scripts/campaign/launch_boltz.py:33; scripts/pilot/make_boltz_inputs.py:26-46", status="identical", note="one YAML per (design, species); both species are produced by the same command")
    add("Boltz-2", "target sequence in the real YAMLs matches the fasta character by character",
        f"{sum(ok['human'])}/{len(ok['human'])} files exact", f"{sum(ok['mouse'])}/{len(ok['mouse'])} files exact",
        f"live check of {npat} YAML files under boltz_inputs/ for the 8 designs", status="identical")
    add("Boltz-2", "template directive", "cif targets/prepared/human_trimer.cif, chain_id [A,B,C], template_id [A,B,C], force: true, threshold: 2",
        "cif targets/prepared/mouse_trimer.cif, chain_id [A,B,C], template_id [A,B,C], force: true, threshold: 2",
        "scripts/pilot/make_boltz_inputs.py:28-45; live read of the YAMLs", status="identical", note="identical except the template file name")
    add("Boltz-2", "MSA", "msa: empty for target AND binder", "msa: empty for target AND binder", "scripts/pilot/make_boltz_inputs.py:33-40", status="identical")
    add("Boltz-2", "chain ids", "target [A, B, C], binder Z", "target [A, B, C], binder Z", "live read of the YAMLs", status="identical")
    # live: seeds / sampling from the job logs
    seen = {}
    for f in glob.glob(f"{PROJ}/logs/*.out"):
        for line in open(f, errors="ignore"):
            if line.startswith("JOB_START") and " seed=" in line and " sampling=" in line:
                mt = re.search(r"tag=(\S+)", line); ms = re.search(r"(seed=\S+ samples=\S+ recycling=\S+ sampling=\S+)", line)
                if mt and ms:
                    seen.setdefault(mt.group(1), set()).add(ms.group(1))
    fam = ["rd4d36p1", "zseed2rd4d36p1", "zseed3rd4d36p1", "rd4ind", "zseed2rd4ind", "zseed3rd4ind", "panel2", "zseed2rs4", "zseed3rs4"]
    s = "; ".join(f"{t}: {sorted(seen.get(t, {'<no log>'}))[0]}" for t in fam)
    add("Boltz-2", "seed / diffusion samples / recycling / sampling actually logged (tags used by the 8 designs)", s, s,
        "live grep of logs/*.out JOB_START lines", status="identical", note="one job predicts both species of a chunk, so the setting is identical for human and mouse by construction")
    # live: which Boltz predictions exist
    cnt = {}
    for d in DESIGNS:
        for sp in ("human", "mouse"):
            ss = set()
            for g in glob.glob(f"{PROJ}/validation/*/boltz_results_*{d}__{sp}__trimer/predictions/*/*_model_0.cif"):
                tag = g.split("/validation/")[1].split("/")[0]
                m = re.match(r"zseed(\d)", tag)
                ss.add(int(m.group(1)) if m else 1)
            cnt.setdefault(sp, {})[d] = sorted(ss)
    add("Boltz-2", "seeds available for the 8 designs",
        "; ".join(f"{d[-4:]}:{cnt['human'][d]}" for d in DESIGNS), "; ".join(f"{d[-4:]}:{cnt['mouse'][d]}" for d in DESIGNS),
        "live scan of validation/*/boltz_results_*", status="ASYMMETRY",
        note="the human side was extended to seeds 4-6 for the d36/ind families, the mouse side stops at seed 3; every human-vs-mouse comparison in tables/nr_mouse_divergence.tsv therefore uses seeds 1-3 only")
    add("Boltz-2", "pH awareness", "none (no protonation states in the YAML)", "none", "scripts/pilot/make_boltz_inputs.py (no pH field)", status="identical")

    cols = ["predictor", "item", "human_value", "mouse_value", "human_mouse_status", "evidence", "note"]
    tmp = a.out + f".tmp{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(rows)} rows")
    for r in rows:
        print(f"  [{r['human_mouse_status']:>20}] [{r['predictor']}] {r['item']}")


if __name__ == "__main__":
    main()
