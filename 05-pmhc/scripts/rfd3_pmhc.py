#!/usr/bin/env python3
"""RFdiffusion3 (RosettaCommons Foundry; shared read-only env GLP1R/envs/foundry) backbones for the pMHC campaign, route C, + Foundry ProteinMPNN sequences.
LICENCE STATUS (earlier project's review, GLP1R reports/foundry_route.md): code BSD-3-Clause; the RFD3/RF3 weights have NO stated licence (publicly served, no model card).
Used because the researcher stated that earlier campaigns already used this model family; the status is recorded in methods/limitations and the route can be removed on request.

    rfd3_pmhc.py prepare --out DIR --target-state G12D_7OW6_c1 [--length 60-100] [--pep-pos 4 5 6 7 8] [--n-batches 2] [--diffusion-batch-size 4] [--seed 1]
    rfd3_pmhc.py design  --out DIR                      (runs `rfd3 design`; GPU)
    rfd3_pmhc.py mpnn    --out DIR [--n-seqs 8] [--temperature 0.1]   (runs `mpnn` on the designed chain; GPU)
    rfd3_pmhc.py collect --out DIR                      -> DIR/binders_rfd3.tsv (name, sequence, parent backbone, seeds)
Target chains stay FIXED (select_fixed_atoms ALL); residues are the processed states' construct numbering (HLA 1-275 = what has coordinates, beta2m 1-99, peptide 1-10).
RFD3 output chain order: designed chain first (A), then the target segments in contig order (B=HLA, C=beta2m, D=peptide); roles are re-identified from SEQUENCES downstream."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FOUNDRY = Path("/gpfs/gibbs/pi/gerstein/yj329/GLP1R/envs/foundry")
CK = FOUNDRY / "checkpoints"


def fenv():
    e = dict(os.environ); e.update({"PATH": f"{FOUNDRY/'bin'}:{e.get('PATH','')}", "FOUNDRY_CHECKPOINT_DIRS": str(CK), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled",
                                    "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}); return e


def segs(nums):
    nums = sorted(nums); out, s = [], nums[0]
    for p, q in zip(nums, nums[1:] + [None]):
        if q != p + 1: out.append((s, p)); s = q
    return out


def cmd_prepare(a):
    import gemmi
    out = Path(a.out).resolve(); (out / "input").mkdir(parents=True, exist_ok=True)   # absolute: rfd3 runs with cwd=out
    src = ROOT / "data/processed" / ("modeled" if a.target_state.startswith("G12Dm") else "structures") / f"{a.target_state}.cif"
    # Foundry's CIF reader needs integer entity ids; the processed states name them HLA/B2M/PEPTIDE (same fix as rf3_pmhc.rf3_cif). Derived copy, data/processed untouched.
    tx = src.read_text()
    for k, v in {"HLA": "1", "B2M": "2", "PEPTIDE": "3"}.items(): tx = re.sub(rf"(?<![A-Za-z0-9_]){k}(?![A-Za-z0-9_])", v, tx)
    (out / "input/target.cif").write_text(tx); m = gemmi.read_structure(str(src))[0]
    parts, fixed = [a.length.replace("-", "-"), "/0"], {}
    tok = lambda c, s, e: f"{c}{s}" if s == e else f"{c}{s}-{e}"
    chain_tokens = []
    for ch in ("A", "B", "C"):
        for s, e in segs([r.seqid.num for r in m[ch]]): chain_tokens.append(tok(ch, s, e)); fixed[tok(ch, s, e)] = "ALL"
    contig = ",".join([a.length, "/0"] + [x for t in chain_tokens for x in (t, "/0")][:-1])
    hot = {}
    for r in m["C"]:
        if r.seqid.num in a.pep_pos:
            names = [at.name for at in r]; hot[f"C{r.seqid.num}"] = ",".join(names)
    spec = {"dialect": 2, "input": str(out / "input/target.cif"), "contig": contig, "select_fixed_atoms": fixed, "select_hotspots": hot, "redesign_motif_sidechains": False, "infer_ori_strategy": "hotspots"}
    name = f"rfd3_{a.target_state}_p{''.join(map(str, a.pep_pos))}"
    (out / "rfd3_spec.json").write_text(json.dumps({name: spec}, indent=1))
    (out / "task.json").write_text(json.dumps(dict(name=name, target_state=a.target_state, length=a.length, pep_pos=a.pep_pos, n_batches=a.n_batches, diffusion_batch_size=a.diffusion_batch_size, seed=a.seed,
                                                    contig=contig, hotspots=hot, target_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), rfd3_ckpt_sha256=open(CK / "SHA256SUMS.txt").read().split("rfd3_latest.ckpt")[0].split()[-1] if False else None), indent=1))
    print("contig:", contig); print("hotspots:", hot)


def cmd_design(a):
    out = Path(a.out).resolve(); t = json.loads((out / "task.json").read_text())
    cmd = [str(FOUNDRY / "bin/rfd3"), "design", f"inputs={out/'rfd3_spec.json'}", f"out_dir={out/'rfd3_out'}", f"ckpt_path={CK/'rfd3_latest.ckpt'}", f"n_batches={t['n_batches']}",
           f"diffusion_batch_size={t['diffusion_batch_size']}", "skip_existing=True", "prevalidate_inputs=True", "dump_trajectories=False", f"seed={t['seed']}"]
    with open(out / "rfd3.log", "w") as fh: rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=fenv(), cwd=str(out)).returncode
    n = len(list((out / "rfd3_out").glob("*_model_*.cif*"))); print(f"rfd3 exit={rc} outputs={n}"); return rc if n else (rc or 3)


def cmd_mpnn(a):
    out = Path(a.out).resolve(); cifs = sorted((out / "rfd3_out").glob("*_model_*.cif*"))
    if getattr(a, "only", None): cifs = [c for c in cifs if any(o in c.name for o in a.only)]      # resample sequences on selected backbones only
    assert cifs, "no RFD3 outputs (after --only filter)"
    mdir = out / "mpnn"; mdir.mkdir(exist_ok=True)
    inputs = [{"structure_path": str(c), "name": re.sub(r"\.cif(\.gz)?$", "", c.name), "seed": a.seed + i, "batch_size": a.n_seqs, "number_of_batches": 1, "designed_chains": ["A"], "temperature": a.temperature, "omit": ["UNK", "CYS"]} for i, c in enumerate(cifs)]
    cfg = {"model_type": "protein_mpnn", "checkpoint_path": str(CK / "proteinmpnn_v_48_020.pt"), "is_legacy_weights": True, "out_directory": str(mdir / "out"), "write_fasta": True, "write_structures": True, "inputs": inputs}
    (mdir / "mpnn_config.json").write_text(json.dumps(cfg, indent=1))
    with open(mdir / "mpnn.log", "w") as fh: rc = subprocess.run([str(FOUNDRY / "bin/mpnn"), "--config_json", str(mdir / "mpnn_config.json")], stdout=fh, stderr=subprocess.STDOUT, env=fenv(), cwd=str(mdir)).returncode
    print("mpnn exit", rc); return rc


def clean_copy(f, dst_dir):
    """Foundry's MPNN writer leaves NaN coordinates on terminal OXT atoms (and the designed chain carries backbone atoms only); drop non-finite atoms so gemmi/NeighborSearch can read the file."""
    import gemmi, math
    st = gemmi.read_structure(str(f))
    for mdl in st:
        for ch in mdl:
            for r in ch:
                for i in reversed(range(len(r))):
                    if not math.isfinite(r[i].pos.x + r[i].pos.y + r[i].pos.z): del r[i]
    dst = Path(dst_dir) / Path(f).name; dst.parent.mkdir(parents=True, exist_ok=True); st.make_mmcif_document().write_file(str(dst)); return dst


def cmd_collect(a):
    import gemmi
    sys.path.insert(0, str(ROOT / "scripts")); import pmhc_checks as C, analyze_complex as AC
    out = Path(a.out).resolve(); t = json.loads((out / "task.json").read_text()); rows, seen = [], set()
    for f in sorted((out / "mpnn/out").glob("*_b*_d*.cif*")):
        m = re.match(r"(.+)_b(\d+)_d(\d+)\.cif", f.name)
        try:
            ident = C.structure_roles(clean_copy(f, out / 'mpnn/clean'))
        except Exception as e:
            rows.append(dict(name="", status=f"roles_failed:{type(e).__name__}", file=f.name)); continue
        bc = [c for c, x in ident.items() if x == "BINDER"][0]
        seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in gemmi.read_structure(str(f))[0][bc])
        cf = clean_copy(f, out / "mpnn/clean")
        integ = C.check_target_integrity(cf, "G12D")
        g = AC.analyze(cf, None, None, bc, {c: x for c, x in ident.items() if x != "BINDER"})   # BACKBONE-ONLY geometry of the RFD3 design (descriptive; not a refold)
        nm = "r3_" + hashlib.sha256(seq.encode()).hexdigest()[:9]
        if seq in seen: continue
        seen.add(seq); rows.append(dict(name=nm, sequence=seq, length=len(seq), parent_backbone=m.group(1), mpnn_batch=m.group(2), mpnn_design=m.group(3), route="C_rfd3", target_state=t["target_state"], rfd3_seed=t["seed"],
                                       target_integrity="ok" if not integ else integ[0][:60], status="ok", file=f.name,
                                       bb_contacts_PEPTIDE=g.get("contact_pairs_PEPTIDE"), bb_contacts_HLA=g.get("contact_pairs_HLA"), bb_contacts_B2M=g.get("contact_pairs_B2M"),
                                       bb_peptide_positions=",".join(map(str, g["peptide_positions_in_contact"])) if g.get("peptide_positions_in_contact") else "", bb_dSASA_PEPTIDE=g.get("dSASA_binder_PEPTIDE")))
    import pandas as pd
    d = pd.DataFrame(rows); d.to_csv(out / "binders_rfd3_all.tsv", sep="\t", index=False)
    ok = d[(d.status == "ok") & (d.target_integrity == "ok")]; ok[["name", "sequence"]].to_csv(out / "binders_rfd3.tsv", sep="\t", index=False)
    print(f"{len(d)} unique sequences; target integrity ok: {len(ok)}; backbones: {d.parent_backbone.nunique()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prepare", "design", "mpnn", "collect"]); ap.add_argument("--out", required=True)
    ap.add_argument("--target-state", default="G12D_7OW6_c1"); ap.add_argument("--length", default="60-100"); ap.add_argument("--pep-pos", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    ap.add_argument("--n-batches", type=int, default=2); ap.add_argument("--diffusion-batch-size", type=int, default=4); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="mpnn: restrict to backbones whose file name contains one of these strings"); ap.add_argument("--n-seqs", type=int, default=8); ap.add_argument("--temperature", type=float, default=0.1)
    a = ap.parse_args(); sys.exit({"prepare": cmd_prepare, "design": cmd_design, "mpnn": cmd_mpnn, "collect": cmd_collect}[a.cmd](a) or 0)
