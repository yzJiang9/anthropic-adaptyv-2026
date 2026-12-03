#!/usr/bin/env python
"""Re-run BoltzGen's filtering step on CPU (no GPU needed), with different budget / alpha / thresholds.

`boltzgen run --steps filtering ...` instantiates the whole pipeline and therefore needs a visible CUDA device
(it dies on the login node with "No CUDA GPUs are available"), so this calls the Filter task directly,
with exactly the arguments `boltzgen run --protocol protein-anything` would pass.

  source /gpfs/gibbs/pi/gerstein/yj329/EGFR/boltzgen/env.sh
  tools/boltzgen_venv/bin/python boltzgen/refilter.py boltzgen/out/prodA_S --budget 100 --alpha 0.3 \
      --rmsd 3.0 --outdir boltzgen/out/prodA_S_refilter --extra 'design_to_target_iptm>0.5' 'bindsite_under_5rmsd>0.3'

Results go to <outdir>/final_ranked_designs/ (default: overwrites <run>/final_ranked_designs, which collect.py reads).
"""
import argparse
import re

from boltzgen.task.filter.filter import Filter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rmsd", type=float, default=2.5, help="refolding RMSD threshold (A)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="extra hard filters 'feature>thr' (higher better) or 'feature<thr'")
    ap.add_argument("--filter-biased", default="true")
    ap.add_argument("--no-cys", action="store_true", default=True)
    args = ap.parse_args()

    extra = []
    for s in args.extra:
        m = re.match(r"^(.+?)([<>])([-+0-9.eE]+)$", s)
        if not m:
            raise SystemExit(f"bad filter {s}")
        extra.append({"feature": m.group(1), "lower_is_better": m.group(2) == "<", "threshold": float(m.group(3))})

    run = args.run_dir.rstrip("/")
    f = Filter(
        design_dir=f"{run}/intermediate_designs_inverse_folded",
        outdir=args.outdir or run,
        budget=args.budget,
        alpha=args.alpha,
        from_inverse_folded=True,
        use_affinity=False,
        filter_designfolding=True,
        filter_cysteine=args.no_cys,
        filter_biased=args.filter_biased.lower() == "true",
        refolding_rmsd_threshold=args.rmsd,
        additional_filters=extra,
    )
    f.run()


if __name__ == "__main__":
    main()
