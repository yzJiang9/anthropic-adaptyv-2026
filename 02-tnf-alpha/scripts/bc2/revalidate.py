#!/usr/bin/env python
"""Diagnostic: re-predict given binder sequences against the SAME target crops / hotspots as a BC2 campaign config, with a chosen set of AF2 models, using BC2's own
prediction code and BC2's own filter metrics (i_pTM, Hotspot_Contact_Fraction, Interface_Residues, i_pAE).  Purpose: find out whether BC2's held-out validation
models (default: monomer model_1_ptm / model_2_ptm) reject ProteinMPNN-redesigned sequences because the sequences do not bind or because the monomer models cannot
see a multi-chain TNF interface (compare against multimer models).
Run with the BC2 venv python (GPU, or CPU for a plumbing/diagnostic run on partition 'day' with JAX_PLATFORMS=cpu).
usage: revalidate.py --cfg configs/bc2/<cfg>.json --seqs seqs.tsv --models model_1_ptm,model_2_ptm,model_4_multimer_v3,model_5_multimer_v3 --out out.tsv [--recycles 3]
seqs.tsv: columns name, sequence
"""
import argparse, csv, os, sys, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True); ap.add_argument("--seqs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="model_1_ptm,model_2_ptm,model_4_multimer_v3,model_5_multimer_v3")
    ap.add_argument("--recycles", type=int, default=3)
    a = ap.parse_args()
    os.environ.setdefault("BINDCRAFT_AF2_PARAMS", "/gpfs/gibbs/data/alphafold-2.3/params")
    import jax, jax.numpy as jnp
    from bindcraft.settings import read_settings, build_design_settings
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.protein_preparation import prepare_targets
    from bindcraft.protein import Protein, ResidueFlags, AMINO_ACIDS, target_chain_name
    from bindcraft import af2, filters
    from bindcraft.model_weights import model_weights

    settings = cleaned_campaign_settings(read_settings(a.cfg))
    ds = build_design_settings(settings)
    targets = prepare_targets(ds)
    af2_weights, _ = model_weights()
    models = tuple(a.models.split(","))
    prefix = settings.get("target_chain", "target")
    seqs = list(csv.DictReader(open(a.seqs), delimiter="\t"))
    print(f"backend={jax.default_backend()} models={models} targets={ {k: len(v) for k, v in targets.items()} } sequences={len(seqs)}", flush=True)
    pad = af2.padded_prediction_length(max(len(t) for t in targets.values()), 32)
    model = af2.AlphaFoldDesignModel(presets=models, data_dir=af2_weights, num_recycle=a.recycles, dropout=False, subbatch_size="auto", length_bucket_size=32, target_pad_length=pad)
    rows = []
    for s in seqs:
        seq = s["sequence"].strip()
        binder = Protein(sequence=jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(x) for x in seq]), 20, dtype=jnp.float16), atoms=jnp.zeros((len(seq), 37, 3), jnp.float16),
                         atom_mask=jnp.zeros((len(seq), 37), bool), flags=jnp.full((len(seq),), int(ResidueFlags.DESIGN), dtype=jnp.uint8), residue_index=jnp.arange(1, len(seq) + 1, dtype=jnp.int32))
        for mn in models:
            for state, tgt in targets.items():
                tname = target_chain_name(prefix, state)
                states = {state: {"binder": binder, tname: tgt}}
                t0 = time.time()
                pred = model.predict(states, model=mn)
                m = pred[state].metrics
                dt = time.time() - t0
                row = dict(name=s["name"], length=len(seq), target=state, model=mn, iptm=float(m["iptm"]), ptm=float(m["ptm"]), binder_plddt=float(np.mean(np.asarray(m["plddt"])[-len(seq):])), seconds=round(dt, 1))
                try:
                    row["hotspot_frac"] = filters.hotspot_contact_metric(states, pred, prediction_state=state, binder="binder", target=tname)
                    row["interface_residues"] = filters.interface_residues_metric(states, pred, prediction_state=state, binder="binder", target=tname)
                except Exception as e:                                   # keep going; the diagnostic must not die on a metric call
                    row["metric_error"] = repr(e)[:120]
                rows.append(row)
                print(row, flush=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval=""); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
