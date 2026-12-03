#!/usr/bin/env python3
"""Boltz-2 co-folding of binder + pMHC in MATCHED states (G12D, WT, peptide-free) -- no binder coordinates are ever given to the predictor.

    # inputs only (any python with PyYAML):
    python scripts/boltz2_predict_pmhc.py make --binders runs/<run>/binders.tsv --out runs/<run>/boltz2 --states G12D WT NOPEP \
        --template-mode none hla_b2m_common --seeds 1 2 3 --diffusion-samples 3
    # run (inside the Boltz-2 venv, on a GPU node):
    python scripts/boltz2_predict_pmhc.py run --out runs/<run>/boltz2

Matched comparison:
  * identical settings, MSAs and template policy for all three states of one binder; only the peptide chain differs (G12D | WT | absent);
  * target chains: A = HLA (assay construct, MSA from ColabFold, cached), B = beta2m (same), C = peptide, D = binder (msa: empty);
  * template modes:  none            -> no template for any state
                     hla_b2m_common -> HLA+beta2m template from ONE structure (NOPEP_7OW6_c1: receptor-bound HLA/b2m, no peptide, no TCR)
                                       for ALL states (identical conformational prior), peptide never templated
                     state_full     -> state-specific: G12D_7OW6_c1 / WT_7OW5_c1 / NOPEP_7OW6_c1 incl. peptide (sensitivity analysis only)
    A template never contains binder coordinates.  `force` is off unless --template-force THRESH is given.
  * no affinity head, no pocket/contact constraint toward the binder, no potentials unless asked.
  * a prediction is COMPLETE only if confidence json + PAE npz + model cif exist for every requested sample; partial outputs are not counted.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, subprocess, sys, time, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data/processed/target_manifest.json"
STATE_SPEC = {  # state -> (peptide key in manifest or None, full-template structure)
    "G12D": ("PEPTIDE_G12D", "G12D_7OW6_c1"),
    "WT": ("PEPTIDE_WT", "WT_7OW5_c1"),
    "NOPEP": (None, "NOPEP_7OW6_c1"),
    # ablation peptides (position 6 of the G12D peptide replaced): literal sequences, templates as G12D
    "P6A": ("SEQ:VVVGAAGVGK", "G12D_7OW6_c1"),
    "P6K": ("SEQ:VVVGAKGVGK", "G12D_7OW6_c1"),
}
COMMON_TEMPLATE = "NOPEP_7OW6_c1"
utc = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
sha = lambda b: hashlib.sha256(b).hexdigest()


def yaml_text(binder_seq, peptide_seq, template_cifs, force, msa_dir, hla, b2m):
    L = ["version: 1", "sequences:",
         f"  - protein:\n      id: A\n      sequence: {hla}\n      msa: {msa_dir}/HLA.a3m",
         f"  - protein:\n      id: B\n      sequence: {b2m}\n      msa: {msa_dir}/B2M.a3m"]
    if peptide_seq:
        L.append(f"  - protein:\n      id: C\n      sequence: {peptide_seq}\n      msa: empty")
    if binder_seq:
        L.append(f"  - protein:\n      id: D\n      sequence: {binder_seq}\n      msa: empty")
    if template_cifs:
        L.append("templates:")
        for cif, chains in template_cifs:
            L.append(f"  - cif: {cif}\n    chain_id: [{', '.join(chains)}]\n    template_id: [{', '.join(chains)}]")
            if force:
                L.append(f"    force: true\n    threshold: {force}")
    return "\n".join(L) + "\n"


def cmd_make(a):
    man = json.loads(MAN.read_text())
    hla, b2m = man["assay_construct"]["HLA"]["sequence"], man["assay_construct"]["B2M"]["sequence"]
    msa_dir = ROOT / "data/processed/msa"
    for k in ("HLA", "B2M"):
        assert (msa_dir / f"{k}.a3m").exists(), f"missing cached MSA {k}; run scripts/make_target_msa.py"
    if a.no_binder:
        binders = [dict(name="pMHC", sequence="")]          # target-only conformer generation: no chain D at all
    else:
        binders = list(csv.DictReader(open(a.binders), delimiter="\t"))
        assert binders and {"name", "sequence"} <= set(binders[0]), "binders TSV needs columns name, sequence"
    out = Path(a.out); (out / "inputs").mkdir(parents=True, exist_ok=True)
    items = []
    for b in binders:
        seq = b["sequence"].strip().upper()
        assert (a.no_binder and seq == "") or (seq.isalpha() and 10 <= len(seq) <= 250), f"{b['name']}: bad sequence"
        for tm in a.template_mode:
            for st in a.states:
                pep_key, full = STATE_SPEC[st]
                pep = (pep_key[4:] if pep_key and pep_key.startswith("SEQ:") else (man["assay_construct"][pep_key]["sequence"] if pep_key else None))
                assert pep is None or (len(pep) == 10 and sum(x != y for x, y in zip(pep, man["assay_construct"]["PEPTIDE_G12D"]["sequence"])) <= 2), "ablation peptide must stay a 10-mer within 2 substitutions of G12D"
                if tm == "none":
                    tpl = []
                elif tm == "hla_b2m_common":
                    tpl = [(str(ROOT / f"data/processed/structures/{COMMON_TEMPLATE}.cif"), ["A", "B"])]
                elif tm.startswith("hla_b2m:"):
                    sid = tm.split(":", 1)[1]
                    assert (ROOT / f"data/processed/structures/{sid}.cif").exists(), f"unknown template state {sid}"
                    tpl = [(str(ROOT / f"data/processed/structures/{sid}.cif"), ["A", "B"])]
                elif tm == "state_full":
                    tpl = [(str(ROOT / f"data/processed/structures/{full}.cif"), ["A", "B"] + (["C"] if pep else []))]
                else:
                    sys.exit(f"unknown template mode {tm}")
                key = f"{b['name']}__{st}__{tm.replace(':', '-')}"
                txt = yaml_text(seq, pep, tpl, a.template_force, msa_dir, hla, b2m)
                (out / "inputs" / f"{key}.yaml").write_text(txt)
                items.append(dict(key=key, binder=b["name"], binder_sha256=sha(seq.encode()) if seq else "", state=st, template_mode=tm,
                                  input_sha256=sha(txt.encode()), template_files={Path(c).name: sha(Path(c).read_bytes()) for c, _ in tpl}))
    man_out = dict(created_utc=utc(), seeds=a.seeds, diffusion_samples=a.diffusion_samples, recycling_steps=a.recycling_steps,
                   sampling_steps=a.sampling_steps, template_force=a.template_force, no_kernels=True, boltz_cache=os.environ.get("BOLTZ2_CACHE", ""),
                   msa_sha256={k: sha((msa_dir / f"{k}.a3m").read_bytes()) for k in ("HLA", "B2M")}, items=items)
    (out / "manifest.json").write_text(json.dumps(man_out, indent=1))
    print(f"wrote {len(items)} inputs ({len(binders)} binders x {len(a.states)} states x {len(a.template_mode)} template modes) -> {out}/inputs")


def expected_files(out: Path, seed: int, key: str, n: int):
    sys.path.insert(0, str(ROOT / "scripts"))
    from pmhc_checks import boltz_pred_dir
    pdir = boltz_pred_dir(out, seed, key)
    fs = []
    for i in range(n):
        fs += [pdir / f"{key}_model_{i}.cif", pdir / f"confidence_{key}_model_{i}.json", pdir / f"pae_{key}_model_{i}.npz"]
    return fs


def complete(out: Path, seed: int, key: str, n: int) -> bool:
    return all(f.exists() and f.stat().st_size > 0 for f in expected_files(out, seed, key, n))


def cmd_run(a):
    out = Path(a.out)
    m = json.loads((out / "manifest.json").read_text())
    status = {}
    seeds = a.only_seeds if getattr(a, "only_seeds", None) else m["seeds"]
    for seed in seeds:
        todo = [it for it in m["items"] if not complete(out, seed, it["key"], m["diffusion_samples"])]
        print(f"[seed {seed}] {len(m['items']) - len(todo)} already complete, {len(todo)} to run", flush=True)
        for it in m["items"]:
            if it not in todo:
                status[(seed, it["key"])] = "complete"      # already complete on disk: recorded, not skipped silently
        if not todo:
            continue
        sdir = out / f"seed_{seed}"; (sdir / "inputs").mkdir(parents=True, exist_ok=True)
        for f in (sdir / "inputs").glob("*.yaml"):
            f.unlink()
        for it in todo:
            (sdir / "inputs" / f"{it['key']}.yaml").write_text((out / "inputs" / f"{it['key']}.yaml").read_text())
        cmd = ["boltz", "predict", str(sdir / "inputs"), "--out_dir", str(sdir / "boltz_out"), "--cache", os.environ["BOLTZ2_CACHE"],
               "--accelerator", "gpu", "--devices", "1", "--recycling_steps", str(m["recycling_steps"]), "--sampling_steps", str(m["sampling_steps"]),
               "--diffusion_samples", str(m["diffusion_samples"]), "--seed", str(seed), "--output_format", "mmcif", "--write_full_pae",
               "--num_workers", "2", "--override"]
        if m.get("no_kernels", True):   # the reused Boltz-2 venv has no cuequivariance_torch (R003 first attempt: ModuleNotFoundError) -> PyTorch path
            cmd.append("--no_kernels")
        t0 = time.time()
        with open(sdir / "boltz.stdout", "a") as so, open(sdir / "boltz.stderr", "a") as se:
            rc = subprocess.run(cmd, stdout=so, stderr=se).returncode
        el = time.time() - t0
        print(f"[seed {seed}] boltz exit={rc} elapsed={el:.0f}s for {len(todo)} inputs", flush=True)
        # boltz writes predictions/<input stem>/ ; locate and count only COMPLETE ones
        n_ok = 0
        for it in todo:
            ok = complete(out, seed, it["key"], m["diffusion_samples"])
            status[(seed, it["key"])] = "complete" if ok else ("failed" if rc != 0 else "incomplete")
            n_ok += ok
        print(f"[seed {seed}] complete {n_ok}/{len(todo)}", flush=True)
    rows = [dict(seed=s, key=k, status=v) for (s, k), v in sorted(status.items())]
    (out / f"run_status_seeds_{'_'.join(map(str, seeds))}.json").write_text(json.dumps(dict(updated_utc=utc(), n_complete=sum(r["status"] == "complete" for r in rows), n_not_complete=sum(r["status"] != "complete" for r in rows), rows=rows), indent=1))
    bad = [r for r in rows if r["status"] != "complete"]
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="c", required=True)
    m = sub.add_parser("make"); m.add_argument("--binders"); m.add_argument("--no-binder", action="store_true"); m.add_argument("--out", required=True)
    m.add_argument("--states", nargs="+", default=["G12D", "WT", "NOPEP"], choices=list(STATE_SPEC))
    m.add_argument("--template-mode", nargs="+", default=["none"], help="none | hla_b2m_common | state_full | hla_b2m:<STATE_ID>")
    m.add_argument("--template-force", type=float, default=None)
    m.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3]); m.add_argument("--diffusion-samples", type=int, default=3)
    m.add_argument("--recycling-steps", type=int, default=3); m.add_argument("--sampling-steps", type=int, default=200)
    r = sub.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--only-seeds", nargs="+", type=int, default=None)
    a = ap.parse_args()
    if a.c == "make":
        if not a.no_binder and not a.binders:
            ap.error("--binders is required unless --no-binder")
        for tm in a.template_mode:
            if tm not in ("none", "hla_b2m_common", "state_full") and not tm.startswith("hla_b2m:"):
                ap.error(f"unknown template mode {tm}")
    (cmd_make if a.c == "make" else cmd_run)(a)


if __name__ == "__main__":
    main()
