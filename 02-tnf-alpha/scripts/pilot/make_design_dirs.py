#!/usr/bin/env python
"""Create designs/<design_id>/ for every registered design of a run: sequence.fasta, provenance.json, generation_model.cif (BoltzGen design-time
backbone), monomer/ (Boltz-2 binder-alone refold), human_complex/ (BoltzGen cropped refold + Boltz-2 full trimer when available),
mouse_complex/ (Boltz-2 full trimer when available), ph_analysis/ (kept if present), metrics.json (one row of the evidence table).
Files are COPIED (they are small) so the design folders are self-contained; checksums go into provenance.json.
usage: make_design_dirs.py --designs tables/pilot1_tiers.tsv --run designs_raw/pilot1 --val validation/val1 [--val validation/var1 ...] --jobs 12012966
"""
import argparse, glob, hashlib, json, os, re, shutil, sys
from types import SimpleNamespace
import pandas as pd

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def cp(src, dst, record):
    if src and os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        record[os.path.relpath(dst, PROJ)] = dict(source=os.path.relpath(src, PROJ) if src.startswith(PROJ) else src, sha256=sha(dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True); ap.add_argument("--run", required=True); ap.add_argument("--val", action="append", default=[])
    ap.add_argument("--jobs", default="")
    a = ap.parse_args()
    df = pd.read_csv(a.designs, sep="\t")
    run = os.path.abspath(a.run)
    for rec in df.to_dict("records"):
        r = SimpleNamespace(**rec)
        did = r.design_id
        d = f"{PROJ}/designs/{did}"
        os.makedirs(d, exist_ok=True)
        files = {}
        open(f"{d}/sequence.fasta", "w").write(f">{did}\n{r.sequence}\n")
        bid = r.boltzgen_id
        # generation_model.cif = design backbone WITH the final (inverse-folded) sequence; side-chain atoms of the designed chain are (0,0,0) placeholders.
        # The raw diffusion output carries the diffusion head's own preliminary sequence, which DIFFERS from the final sequence - kept separately for provenance only.
        cp(f"{run}/intermediate_designs_inverse_folded/{bid}.cif", f"{d}/generation_model.cif", files)
        cp(f"{run}/intermediate_designs/{bid}.cif", f"{d}/generation_backbone_diffusion_output_preliminary_sequence.cif", files)
        cp(f"{run}/intermediate_designs_inverse_folded/refold_design_cif/{bid}.cif", f"{d}/monomer/binder_alone_boltz2_refold.cif", files)
        cp(f"{run}/intermediate_designs_inverse_folded/refold_cif/{bid}.cif", f"{d}/human_complex/boltzgen_cropped_refold.cif", files)
        for v in a.val:
            for sp, sub in (("human", "human_complex"), ("mouse", "mouse_complex")):
                for f in glob.glob(f"{v}/boltz_results_*{did}__{sp}__trimer/predictions/*/*_model_0.cif"):
                    cp(f, f"{d}/{sub}/boltz2_full_trimer_{os.path.basename(v)}_{sp}.cif", files)
                for f in glob.glob(f"{v}/boltz_results_*{did}__{sp}__trimer/predictions/*/confidence_*_model_0.json"):
                    cp(f, f"{d}/{sub}/boltz2_full_trimer_{os.path.basename(v)}_{sp}_confidence.json", files)
        spec_json = f"{PROJ}/configs/specs/pilot/{r.spec_name}.json"
        side = json.load(open(spec_json)) if os.path.exists(spec_json) else {}
        prov = dict(design_id=did, sequence_sha256=hashlib.sha256(r.sequence.encode()).hexdigest(), sequence=r.sequence, length=len(r.sequence),
                    generator="BoltzGen", generator_version="0.3.2 (EGFR/tools/boltzgen_venv, weights boltzgen1_diverse + boltzgen1_adherence + boltzgen1_ifold + boltz2_conf_final)",
                    seed="not seedable (BoltzGen exposes no seed flag; sampling is not reproducible bit-for-bit)", run_dir=os.path.relpath(run, PROJ), boltzgen_id=bid,
                    slurm_jobs=a.jobs, spec=os.path.relpath(spec_json, PROJ) if side else None, spec_sha256=side.get("spec_sha256"), target_file=side.get("target"),
                    target_sha256=side.get("target_sha256"), epitope=side.get("epitope"), groove=side.get("groove"), crop=side.get("crop"), secondary_structure_condition=side.get("ss_helix"),
                    hotspots=side.get("hotspots"), not_binding_residues=side.get("not_binding"), parent_id=None, backbone_sha256=getattr(r, "backbone_sha256", None),
                    modifications="none (as generated; inverse folding by BoltzGen with --inverse_fold_avoid C)", files=files,
                    sequence_note="final sequence = BoltzGen inverse-folding output; generation_backbone_diffusion_output_preliminary_sequence.cif carries the diffusion head's preliminary residue identities (different sequence, same backbone)",
                    notes="pilot1 used the driver version WITHOUT '--config analysis num_processes=4' (analysis step ran with BoltzGen's default workers)")
        json.dump(prov, open(f"{d}/provenance.json", "w"), indent=1, default=str)
        row = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in rec.items()}
        json.dump(row, open(f"{d}/metrics.json", "w"), indent=1, default=str)
    print(f"design folders written for {len(df)} designs under {PROJ}/designs/")


if __name__ == "__main__":
    main()
