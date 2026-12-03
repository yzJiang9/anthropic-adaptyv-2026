#!/usr/bin/env python
"""Interface-aware ProteinMPNN redesign of a binder in a binder-TNF complex backbone with pH-motivated amino-acid biases (acid-OFF).

Three stages (each restart-safe; they need DIFFERENT pythons, so the sbatch jobs/mpnn_redesign.sbatch chains them):
  plan     [$TNF_PY]            classify binder interface positions, buried-nonpolar-area table, strategy plans (design positions + biases)
  sample   [BindCraft module]   ColabDesign mk_mpnn_model(weights='soluble'), jax; one shard file per (complex, strategy, temperature)
  collect  [$TNF_PY]            quality control (duplicates, parent-identical, His fraction cap, seqflags), metrics, registry, final TSV

Strategies (details and rationale in reports/mpnn_notes.md; positions/partners defined in scripts/design/mpnn_interface.py):
  S0 control            no bias on the designable interface positions
  S1 his_cation         His bias where the binder faces a conserved target cation (Arg/Lys); Asp/Glu forbidden there; His forbidden facing target carboxylates
  S2 rk_carboxylate     Arg/Lys bias where the binder faces target carboxylates (E146, D143, ...); Asp/Glu/His forbidden there; His only where facing cations
  S3 his_mixed          S1 + S2
  S4 small_interface    S3 biases restricted to a SUBSET of interface positions (charge/His-facing or polar-environment positions); apolar contacts stay at the parent
                        residue; large hydrophobics penalised at the redesigned positions; reports the estimated buried-nonpolar-area change
  S4c                   control for S4 (same subset, no bias)
  S5 rk_target_his      Arg/Lys bias where the binder faces a target His (human His73); Asp/Glu forbidden there (optional, human-specific)

usage
  mpnn_redesign.py plan    --complexes complexes.tsv --run-dir work/mpnn/RUN --strategies S0,S1,S2,S3,S4
  mpnn_redesign.py sample  --run-dir work/mpnn/RUN --n 32 --temps 0.2
  mpnn_redesign.py collect --run-dir work/mpnn/RUN --out-prefix tables/mpnn_test --n 32
complexes.tsv columns: tag, complex_cif, binder_chain, target_chains (comma list), [parent_id], [target_species human|mouse], [binder_sequence]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJ, "scripts", "pilot"))
VERSION = "mpnn_redesign.py v1 (2026-10-06)"
ALL_STRATEGIES = ["S0", "S1", "S2", "S3", "S4", "S4c", "S5"]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unit_name(tag, strategy, temp):
    return f"{tag}__{strategy}__T{temp}"


def unit_seed(seed, tag, strategy, temp):
    return int(hashlib.sha256(f"{seed}|{tag}|{strategy}|{temp}".encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


# ----------------------------------------------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------------------------------------------
def cmd_plan(a):
    import mpnn_interface as mi
    params = {}
    if a.params_json:
        params.update(json.loads(a.params_json))
    for k in ("his_bias", "rk_bias", "hphob_penalty", "reach", "partner_filter", "iface_cut"):
        v = getattr(a, k)
        if v is not None:
            params[k] = v
    os.makedirs(a.run_dir, exist_ok=True)
    rows = mi.read_complex_list(a.complexes)
    strategies = a.strategies.split(",")
    for r in rows:
        ppath = os.path.join(a.run_dir, "plans", f"{r['tag']}.json")
        if os.path.exists(ppath) and not a.force:
            print(f"PLAN exists, kept: {ppath}")
            continue
        plan, df = mi.build_plan(r, a.run_dir, strategies, params)
        c = df[df.contact]
        print(f"PLAN {r['tag']}: binder {plan['binder_length']} aa, {int(df.contact.sum())} contact positions, designable {int(df.designable.sum())}; "
              f"kinds among contact: {c.kind.value_counts().to_dict()}")
        for s, st in plan["strategies"].items():
            print(f"   {s}: {len(st['design_positions'])} design positions, sets={ {k: len(v) for k, v in st['sets'].items()} } {st['notes']}")
    with open(os.path.join(a.run_dir, "plan_params.json"), "w") as fh:
        json.dump(dict(version=VERSION, utc=utc(), strategies=strategies, params=params, complexes=a.complexes), fh, indent=1)


# ----------------------------------------------------------------------------------------------------------------------------
# sample  (BindCraft-module python: jax + colabdesign)
# ----------------------------------------------------------------------------------------------------------------------------
def cmd_sample(a):
    import numpy as np
    import jax
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants
    aa_order = residue_constants.restype_order
    order_aa = {v: k for k, v in aa_order.items()}
    dev = jax.devices()[0]
    devname = f"{dev.platform}:{getattr(dev, 'device_kind', '')}"
    print(f"SAMPLE_START utc={utc()} device={devname} jax={jax.__version__} n={a.n} temps={a.temps} oversample={a.oversample} batch={a.batch}", flush=True)
    plan_dir = os.path.join(a.run_dir, "plans")
    plans = sorted(f for f in os.listdir(plan_dir) if f.endswith(".json"))
    if a.shard:
        k, nk = [int(x) for x in a.shard.split("/")]
        plans = plans[k::nk]
    want = a.strategies.split(",") if a.strategies else None
    out_dir = os.path.join(a.run_dir, "samples")
    os.makedirs(out_dir, exist_ok=True)
    timing_path = os.path.join(a.run_dir, "timing.tsv")
    model = mk_mpnn_model(backbone_noise=0.0, model_name=a.model_name, weights=a.weights, seed=a.seed)
    n_raw = int(np.ceil(a.n * a.oversample / a.batch)) * a.batch
    for pf in plans:
        plan = json.load(open(os.path.join(plan_dir, pf)))
        tag = plan["tag"]
        units = [(s, t) for s in plan["strategies"] if (want is None or s in want) for t in a.temps.split(",")]
        todo = []
        for s, t in units:
            fin = os.path.join(out_dir, unit_name(tag, s, t) + ".tsv")
            if os.path.exists(fin) and not a.force:
                print(f"SKIP existing {os.path.basename(fin)}", flush=True)
            elif not plan["strategies"][s]["design_positions"]:
                print(f"SKIP {tag} {s}: no design positions", flush=True)
            else:
                todo.append((s, t))
        if not todo:
            continue
        model.prep_inputs(pdb_filename=plan["backbone_pdb"], chain=",".join(plan["chain_order"]), rm_aa="C")
        inp = model._inputs
        L, Lb = int(inp["S"].shape[0]), int(model._lengths[-1])
        Lt = L - Lb
        got = "".join(order_aa[int(x)] for x in inp["S"][Lt:])
        assert got == plan["binder_sequence"], f"{tag}: binder sequence in the backbone file differs from the plan"
        assert Lb == plan["binder_length"]
        S1h = np.eye(21)[inp["S"]][:, :20]
        tgt_seq = "".join(order_aa[int(x)] for x in inp["S"][:Lt])          # all target chains concatenated; must come back unchanged from every sample
        first_chunk_of_plan = True
        for s, t in todo:
            st = plan["strategies"][s]
            design_g = np.array([Lt + int(p) - 1 for p in st["design_positions"]])
            fixed = np.array(sorted(set(range(L)) - set(design_g.tolist())))
            bias = np.zeros((L, 20))
            bias[:, aa_order["C"]] -= 1e6                                   # no Cys anywhere that is designed
            for pos, d in st["bias"].items():
                for aa, v in d.items():
                    bias[Lt + int(pos) - 1, aa_order[aa]] += v
            bias[fixed] = 1e7 * S1h[fixed]                                  # everything else keeps its parent/target identity
            inp["bias"] = bias
            # constant-length fix_pos (padding repeats index 0, which is always a fixed target residue) -> one jit compilation per complex
            inp["fix_pos"] = np.concatenate([fixed, np.full(L - len(fixed), fixed[0], dtype=fixed.dtype)])
            seed = unit_seed(a.seed, tag, s, t)
            model.set_seed(seed)
            if a.dry_run:                      # inputs, bias and fixed positions are built and checked, but no inference is run
                nb = {aa: int((bias[design_g][:, aa_order[aa]] > 0.5).sum()) for aa in "HRK"}
                nf = {aa: int((bias[design_g][:, aa_order[aa]] < -1e5).sum()) for aa in "HDECRK"}
                print(f"DRY_RUN {tag} {s} T={t}: L={L} (target {Lt}, binder {Lb}); design {len(design_g)}, fixed {len(fixed)}; positive-bias positions {nb}; forbidden positions {nf}; seed {seed}", flush=True)
                continue
            rows, t_warm, n_warm, t_all = [], 0.0, 0, 0.0
            for ch in range(n_raw // a.batch):
                t0 = time.time()
                out = model.sample(num=1, batch=a.batch, temperature=float(t))
                dt = time.time() - t0
                t_all += dt
                if not first_chunk_of_plan:
                    t_warm += dt
                    n_warm += a.batch
                first_chunk_of_plan = False
                for j in range(a.batch):
                    assert "".join(out["seq"][j].split("/")[:-1]) == tgt_seq, f"{tag} {s}: a target chain changed in sample {j}: fixed-position mechanism failed"
                    rows.append((len(rows), out["seq"][j].split("/")[-1], float(out["score"][j]), float(out["seqid"][j])))
            fin = os.path.join(out_dir, unit_name(tag, s, t) + ".tsv")
            with open(fin + ".tmp", "w", newline="") as fh:
                w = csv.writer(fh, delimiter="\t")
                w.writerow(["tag", "strategy", "temperature", "sample_k", "seed", "sequence", "mpnn_score", "mpnn_recovery_design_positions"])
                for k, sq, sc, sid in rows:
                    w.writerow([tag, s, t, k, seed, sq, f"{sc:.4f}", f"{sid:.4f}"])
            os.replace(fin + ".tmp", fin)
            newf = not os.path.exists(timing_path)
            with open(timing_path, "a", newline="") as fh:
                w = csv.writer(fh, delimiter="\t")
                if newf:
                    w.writerow(["utc", "tag", "strategy", "temperature", "n_raw", "seconds_total", "n_warm", "seconds_warm", "residues_in_model", "device"])
                w.writerow([utc(), tag, s, t, len(rows), f"{t_all:.2f}", n_warm, f"{t_warm:.2f}", L, devname])
            print(f"UNIT {tag} {s} T={t} n_raw={len(rows)} seconds={t_all:.1f} warm_seq_per_min={(60 * n_warm / t_warm) if t_warm else float('nan'):.1f}", flush=True)
    print(f"SAMPLE_END utc={utc()}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------------------------------------------------------
def mutations(parent, seq):
    return ";".join(f"{x}{i}{y}" for i, (x, y) in enumerate(zip(parent, seq), start=1) if x != y)


def cmd_collect(a):
    import pandas as pd
    import mpnn_interface as mi
    import registry as rg
    from seqflags import flag_sequence
    plan_dir = os.path.join(a.run_dir, "plans")
    plans = [json.load(open(os.path.join(plan_dir, f))) for f in sorted(os.listdir(plan_dir)) if f.endswith(".json")]
    shared = rg.read()
    order = {s: i for i, s in enumerate(ALL_STRATEGIES)}
    rows, qc_rows, seen = [], [], {}
    for plan in plans:
        tag, parent = plan["tag"], plan["binder_sequence"]
        cls = pd.read_csv(plan["classification_tsv"], sep="\t").set_index("position")
        bur = None
        if plan.get("buried_nonpolar_parent_A2") is not None:
            bur = cls[["sasa_free", "buried_total"]].reset_index(drop=True)
        pos_contact = {int(i) for i in cls.index[cls.contact]}
        pos_cat = {int(i) for i in cls.index[cls.facing_cation]}
        pos_carb = {int(i) for i in cls.index[cls.facing_carboxylate]}
        for s in sorted(plan["strategies"], key=lambda x: order.get(x, 99)):
            st = plan["strategies"][s]
            if a.strategies and s not in a.strategies.split(","):
                continue
            if not st["design_positions"]:
                qc_rows.append(dict(tag=tag, strategy=s, temperature="", status="skipped: " + st["notes"], n_raw=0, n_accepted=0))
                continue
            for t in a.temps.split(","):
                f = os.path.join(a.run_dir, "samples", unit_name(tag, s, t) + ".tsv")
                if not os.path.exists(f):
                    qc_rows.append(dict(tag=tag, strategy=s, temperature=t, status="no_samples", n_raw=0, n_accepted=0))
                    continue
                raw = pd.read_csv(f, sep="\t", dtype={"temperature": str})
                cnt = dict(tag=tag, parent_id=plan["parent_id"], strategy=s, temperature=t, n_raw=len(raw), identical_to_parent=0, duplicate=0,
                           his_fraction=0, seqflag_error=0, invalid=0, n_accepted=0)
                acc = 0
                for r in raw.itertuples():
                    seq = r.sequence
                    if acc >= a.n:
                        break
                    if len(seq) != len(parent) or set(seq) - set(mi.AA20):
                        cnt["invalid"] += 1; continue
                    if seq == parent:
                        cnt["identical_to_parent"] += 1; continue
                    if seq in seen:
                        cnt["duplicate"] += 1; seen[seq]["also_from"].append(f"{s}"); continue
                    if seq.count("H") / len(seq) > a.max_his_frac:
                        cnt["his_fraction"] += 1; continue
                    fl = flag_sequence(seq)
                    errs = [n for n, lv, _ in fl["flags"] if lv == "error"]
                    warns = [n for n, lv, _ in fl["flags"] if lv == "warn"]
                    if errs:
                        cnt["seqflag_error"] += 1; continue
                    pos_his = {i for i, c in enumerate(seq, 1) if c == "H"}
                    pos_rk = {i for i, c in enumerate(seq, 1) if c in "RK"}
                    pos_de = {i for i, c in enumerate(seq, 1) if c in "DE"}
                    mut = mutations(parent, seq)
                    rec = dict(design_id=mi.make_id(seq), parent_id=plan["parent_id"], strategy=s, strategy_name=mi.STRATEGY_NAMES[s], temperature=t,
                               sample_k=int(r.sample_k), sequence=seq, length=len(seq), n_mut=len(mut.split(";")) if mut else 0, mutations=mut,
                               n_his=len(pos_his), his_fraction=round(len(pos_his) / len(seq), 4), n_his_interface=len(pos_his & pos_contact),
                               n_his_at_cation_facing=len(pos_his & pos_cat), n_his_at_carboxylate_facing=len(pos_his & pos_carb),
                               n_rk_at_carboxylate_facing=len(pos_rk & pos_carb), n_acid_at_cation_facing=len(pos_de & pos_cat),
                               parent_n_his=parent.count("H"), parent_n_his_at_cation_facing=len({i for i, c in enumerate(parent, 1) if c == "H"} & pos_cat),
                               parent_n_rk_at_carboxylate_facing=len({i for i, c in enumerate(parent, 1) if c in "RK"} & pos_carb),
                               parent_n_acid_at_cation_facing=len({i for i, c in enumerate(parent, 1) if c in "DE"} & pos_cat),
                               mpnn_score=float(r.mpnn_score), n_design_positions=len(st["design_positions"]),
                               seq_identity_parent=round(sum(x == y for x, y in zip(parent, seq)) / len(seq), 4),
                               d_buried_nonpolar_est_A2=(round(mi.estimate_delta_bnp(parent, seq, bur), 1) if bur is not None else ""),
                               seqflags=";".join(warns), in_shared_registry=mi.make_id(seq) in shared, tag=tag, seed=int(r.seed),
                               also_from=[], run_tag=a.run_tag or os.path.basename(os.path.abspath(a.run_dir)))
                    rows.append(rec)
                    seen[seq] = rec
                    acc += 1
                cnt["n_accepted"] = acc
                cnt["shortfall"] = max(0, a.n - acc)
                qc_rows.append(cnt)
    df = pd.DataFrame(rows)
    qc = pd.DataFrame(qc_rows)
    if len(df):
        df["also_from"] = [";".join(x) for x in df["also_from"]]
    prefix = a.out_prefix if os.path.isabs(a.out_prefix) else os.path.join(PROJ, a.out_prefix)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    # registry (private by default; the shared registry is only touched when --registry points to it)
    if len(df) and a.registry:
        regpath = a.registry if os.path.isabs(a.registry) else os.path.join(PROJ, a.registry)
        import fcntl
        reg_new = []
        for r in df.to_dict("records"):
            prow = shared.get(r["parent_id"], {})
            pl = next(p for p in plans if p["tag"] == r["tag"])
            reg_new.append(dict(sequence=r["sequence"], generator="proteinmpnn_soluble_redesign",
                                generator_version=f"{VERSION}; colabdesign 1.1.3 mpnn v_48_020 soluble", run_tag=r["run_tag"],
                                generator_native_id=f"{r['parent_id']}:{r['strategy']}:T{r['temperature']}:{r['sample_k']}",
                                spec_name=prow.get("spec_name", ""), epitope_id=prow.get("epitope_id", ""), groove=prow.get("groove", ""), crop=prow.get("crop", ""),
                                ss_condition=prow.get("ss_condition", ""), target_species_generation=pl["target_species"], target_file=prow.get("target_file", ""),
                                target_sha256=prow.get("target_sha256", ""), parent_id=r["parent_id"], backbone_sha256=pl["complex_sha256"],
                                notes=f"strategy {r['strategy']} ({r['strategy_name']}); mutations {r['mutations']}; backbone {pl['complex_cif']}"))
        with open(regpath + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            ids = rg.register(reg_new, path=regpath)
            fcntl.flock(lk, fcntl.LOCK_UN)
        assert ids == list(df["design_id"]), "registry ids differ from sha-based ids"
        print(f"REGISTRY {regpath}: {len(set(ids))} unique ids registered/confirmed")
    df.to_csv(prefix + "_variants.tsv", sep="\t", index=False)
    qc.to_csv(prefix + "_qc.tsv", sep="\t", index=False)
    if len(df):
        comp = (df.groupby(["parent_id", "strategy"], sort=False)
                .agg(n=("design_id", "size"), n_unique_ids=("design_id", "nunique"), n_design_positions=("n_design_positions", "first"),
                     his_mean=("n_his", "mean"), his_min=("n_his", "min"), his_max=("n_his", "max"), parent_n_his=("parent_n_his", "first"),
                     his_interface_mean=("n_his_interface", "mean"),
                     his_at_cation_mean=("n_his_at_cation_facing", "mean"), parent_his_at_cation=("parent_n_his_at_cation_facing", "first"),
                     frac_seq_with_his_at_cation=("n_his_at_cation_facing", lambda x: float((x > 0).mean())),
                     his_at_carboxylate_mean=("n_his_at_carboxylate_facing", "mean"),
                     rk_at_carboxylate_mean=("n_rk_at_carboxylate_facing", "mean"), parent_rk_at_carboxylate=("parent_n_rk_at_carboxylate_facing", "first"),
                     acid_at_cation_mean=("n_acid_at_cation_facing", "mean"), parent_acid_at_cation=("parent_n_acid_at_cation_facing", "first"),
                     identity_min=("seq_identity_parent", "min"), identity_mean=("seq_identity_parent", "mean"), identity_max=("seq_identity_parent", "max"),
                     mpnn_score_mean=("mpnn_score", "mean"), n_mut_mean=("n_mut", "mean"))
                .reset_index())
        if (df.d_buried_nonpolar_est_A2 != "").any():
            d = df[df.d_buried_nonpolar_est_A2 != ""].assign(dbnp=lambda x: x.d_buried_nonpolar_est_A2.astype(float))
            comp = comp.merge(d.groupby(["parent_id", "strategy"]).agg(d_bnp_est_mean=("dbnp", "mean"), d_bnp_est_min=("dbnp", "min"), d_bnp_est_max=("dbnp", "max")).reset_index(),
                              on=["parent_id", "strategy"], how="left")
        comp = comp.round(3)
        comp.to_csv(prefix + "_comparison.tsv", sep="\t", index=False)
        dist = (df.groupby(["strategy", "n_his"]).size().unstack(fill_value=0))
        dist.to_csv(prefix + "_his_distribution.tsv", sep="\t")
        print(comp.to_string(index=False))
    print(qc.to_string(index=False))
    print(f"COLLECT wrote {len(df)} accepted sequences ({df.design_id.nunique() if len(df) else 0} unique) -> {prefix}_variants.tsv")
    tp = os.path.join(a.run_dir, "timing.tsv")
    if os.path.exists(tp):
        tm = pd.read_csv(tp, sep="\t")
        w = tm[tm.seconds_warm > 0]
        if len(w):
            for dev, g in w.groupby("device"):
                print(f"THROUGHPUT device={dev}: {60 * g.n_warm.sum() / g.seconds_warm.sum():.1f} sequences/min (warm chunks only, {int(g.n_warm.sum())} sequences)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--complexes", required=True); p.add_argument("--run-dir", required=True)
    p.add_argument("--strategies", default="S0,S1,S2,S3,S4"); p.add_argument("--force", action="store_true")
    p.add_argument("--his-bias", type=float); p.add_argument("--rk-bias", type=float); p.add_argument("--hphob-penalty", type=float)
    p.add_argument("--reach", type=float); p.add_argument("--iface-cut", type=float); p.add_argument("--partner-filter", choices=["conserved", "all"])
    p.add_argument("--params-json", help="JSON dict overriding any key of mpnn_interface.DEFAULT_PARAMS")
    s = sub.add_parser("sample")
    s.add_argument("--run-dir", required=True); s.add_argument("--n", type=int, default=32); s.add_argument("--temps", default="0.2")
    s.add_argument("--oversample", type=float, default=1.5, help="raw samples = n*oversample (rounded up to a multiple of --batch) to survive QC drops")
    s.add_argument("--batch", type=int, default=16); s.add_argument("--seed", type=int, default=1); s.add_argument("--strategies")
    s.add_argument("--shard", help="k/n: process every n-th plan starting at k"); s.add_argument("--force", action="store_true")
    s.add_argument("--dry-run", action="store_true", help="build and check inputs/bias only; run NO inference (safe on the interactive node)")
    s.add_argument("--model-name", default="v_48_020"); s.add_argument("--weights", default="soluble")
    c = sub.add_parser("collect")
    c.add_argument("--run-dir", required=True); c.add_argument("--out-prefix", required=True); c.add_argument("--n", type=int, default=32)
    c.add_argument("--temps", default="0.2"); c.add_argument("--max-his-frac", type=float, default=0.12)
    c.add_argument("--registry", default="tables/mpnn_registry.tsv", help="registry file ('' = none). The shared tables/designs_registry.tsv is only touched if given explicitly")
    c.add_argument("--run-tag"); c.add_argument("--strategies", help="comma list; default = every strategy in the plans")
    a = ap.parse_args()
    {"plan": cmd_plan, "sample": cmd_sample, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
