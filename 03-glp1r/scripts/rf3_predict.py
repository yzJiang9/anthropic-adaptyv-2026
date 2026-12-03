#!/usr/bin/env python3
"""rf3_predict.py -- prototype adapter: RoseTTAFold3 (RosettaCommons Foundry) receptor + binder complex prediction.

PROTOTYPE (wave1b foundry_route).  A prediction is a computational model output, never experimental evidence.  Run it with the
Foundry venv interpreter (``envs/foundry/bin/python``) inside a GPU job.

What it does
  * builds the RF3 JSON input from a receptor structure and a binder SEQUENCE ONLY (no binder coordinates are ever read or written);
  * template modes (recorded in every output, never merged):
        receptor_template_only  the receptor coordinates are given as a token-level template (``template_selection``) and the
                                binder is free: an "independent of the design pose" evaluation in the sense of data_contracts.md;
        none                    receptor given as sequence only, no coordinates at all (the strictest independent setting);
  * terminal scenarios: ``mature`` (sequence as designed) or ``met_extended`` (Met prepended); other tag scenarios are the caller's
    responsibility (pass the already-extended sequence and set --terminal-scenario tag_<name>);
  * runs ``rf3 fold``, then parses RF3's own metrics (ptm, iptm, ranking_score, chain-pair PAE minima, pLDDT) and adds adapter-computed
    ones (binder pLDDT, interface PAE means, ipSAE from the PAE matrix, receptor-aligned geometry vs receptor-derived anchors).

The software-test sequence ``TESTSEQ`` is NOT a candidate (see --binder-name).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rfd3_design as rd  # noqa: E402  (shared helpers: receptor reading, kabsch, GPU poller, JSON/TSV IO)

ROOT = rd.ROOT
RF3_CKPT = rd.CKPT_DIR / "rf3_foundry_01_24_latest_remapped.ckpt"
ADAPTER_VERSION = "0.1.0-prototype"
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")


def ipsae_from_pae(pae: np.ndarray, token_chain: Sequence[str], chain_a: str, chain_b: str, pae_cutoff: float = 10.0) -> dict[str, float | None]:
    """ipSAE (Dunbrack 2025; d0 per residue variant) computed from a token-level PAE matrix.

    For every residue i of chain X: the valid partners j of chain Y are those with PAE(i, j) < cutoff; n0 = number of valid partners;
    d0 = 1.24 * (max(n0, 27) - 15)^(1/3) - 1.8 (min 1.0); score_i = mean_j 1 / (1 + (PAE(i, j)/d0)^2); ipSAE_X->Y = max_i score_i
    (0 when no valid partner).  Reported per direction and as the maximum.  PAE rows are 'aligned on i' (AF3 convention).
    Computed by this adapter from RF3's PAE output; it is not an RF3-native metric.
    """
    tc = np.asarray(token_chain)
    ia = np.where(tc == chain_a)[0]
    ib = np.where(tc == chain_b)[0]
    if len(ia) == 0 or len(ib) == 0:
        return {"ipsae_a_to_b": None, "ipsae_b_to_a": None, "ipsae_max": None}

    def direction(src: np.ndarray, dst: np.ndarray) -> float:
        best = 0.0
        sub = pae[np.ix_(src, dst)]
        for row in sub:
            valid = row < pae_cutoff
            n0 = int(valid.sum())
            if n0 == 0:
                continue
            d0 = max(1.0, 1.24 * (max(n0, 27) - 15) ** (1.0 / 3.0) - 1.8)
            best = max(best, float(np.mean(1.0 / (1.0 + (row[valid] / d0) ** 2))))
        return best

    ab, ba = direction(ia, ib), direction(ib, ia)
    return {"ipsae_a_to_b": round(ab, 4), "ipsae_b_to_a": round(ba, 4), "ipsae_max": round(max(ab, ba), 4)}


def build_rf3_input(args: argparse.Namespace, run_dir: Path) -> tuple[Path, dict[str, Any]]:
    atoms, info = rd.read_receptor_atoms(args.receptor_cif, args.receptor_chain, args.id_scheme)
    atoms = atoms[np.argsort(atoms.res_id, kind="stable")]
    keep_ids = sorted(set(int(x) for x in atoms.res_id))
    if args.keep_residues:
        wanted = set()
        for tok in args.keep_residues.split(","):
            a, _, b = tok.partition("-")
            wanted |= set(range(int(a), int(b or a) + 1))
        keep_ids = [r for r in keep_ids if r in wanted]
    seq = args.binder_seq.strip().upper()
    bad = sorted(set(seq) - CANONICAL)
    if bad or not (2 <= len(seq) <= 400):
        rd.die(f"binder sequence must be canonical amino acids (found {bad}) and 2-400 long (len {len(seq)})")
    scenario = args.terminal_scenario
    if scenario == "met_extended":
        seq_used = "M" + seq
    else:
        seq_used = seq
    chain_rec = args.input_chain
    chain_bnd = args.binder_chain
    if chain_rec == chain_bnd:
        rd.die("receptor and binder chain ids must differ")
    comps: list[dict[str, Any]] = []
    rec_cif = run_dir / "input" / "receptor_template.cif"
    if args.template_mode == "receptor_template_only":
        atoms_out = atoms.copy()
        atoms_out.chain_id[:] = chain_rec
        rd.write_receptor_cif(atoms_out, keep_ids, chain_rec, rec_cif)
        guard = rd.guard_receptor_only(rec_cif, {chain_rec})
        comps.append({"path": str(rec_cif)})
    elif args.template_mode == "none":
        # sequence only; contiguous runs become separate chains so unresolved gaps are not silently closed
        guard = {"coordinates_given": False}
        res_names: dict[int, str] = {}
        for rid, rn in zip(atoms.res_id.tolist(), atoms.res_name.tolist()):
            res_names[int(rid)] = rn
        segs = rd.contiguous_segments(keep_ids)
        for k, (a, b) in enumerate(segs):
            cid = chain_rec if len(segs) == 1 else f"{chain_rec}{k + 1}"
            comps.append({"seq": "".join(rd.THREE_TO_ONE[res_names[r]] for r in range(a, b + 1)), "chain_id": cid})
    else:
        rd.die(f"unknown template mode {args.template_mode}")
    comps.append({"seq": seq_used, "chain_id": chain_bnd})
    entry: dict[str, Any] = {"name": args.binder_name, "components": comps}
    if args.template_mode == "receptor_template_only":
        entry["template_selection"] = [chain_rec]
    spec_path = run_dir / "rf3_input.json"
    rd.write_json(spec_path, [entry])
    meta = {
        "receptor_input": info, "written_input_guard": guard, "binder_sequence_designed": seq, "binder_sequence_used": seq_used,
        "terminal_scenario": scenario, "template_mode": args.template_mode, "receptor_chain_in_input": chain_rec,
        "binder_chain": chain_bnd, "n_receptor_residues": len(keep_ids), "receptor_segments": rd.contiguous_segments(keep_ids),
        "binder_coordinates_used": False,
    }
    return spec_path, meta


def parse_outputs(out_dir: Path, name: str, meta: dict[str, Any], anchors_path: str | None, ref_atoms, ecd_end: int,
                  design_ca: np.ndarray | None = None) -> list[dict[str, Any]]:
    anchors = None
    void_pts: dict[str, np.ndarray] = {}
    if anchors_path:
        a = rd.read_json(anchors_path)
        anchors = {"tip_xyz": (a.get("tip_anchor_override") or a["tip_anchor"])["xyz"],
                   "groove_xyz": a["groove_anchor"]["xyz"] if a.get("groove_anchor") else None}
        npz = Path(anchors_path).with_suffix(".npz")
        if npz.exists():
            z = np.load(npz)
            void_pts = {k.replace("void_", ""): z[k].astype(float) for k in z.files}
    rows: list[dict[str, Any]] = []
    for sj in sorted(out_dir.rglob(f"{name}_seed-*_sample-*_summary_confidences.json")):
        m = re.search(r"_seed-(\d+)_sample-(\d+)_summary_confidences\.json$", sj.name)
        base = sj.name[: -len("_summary_confidences.json")]
        cif = next(iter(sorted(sj.parent.glob(base + "_model.cif*"))), None)
        row: dict[str, Any] = {"prediction_name": name, "seed_in_filename": int(m.group(1)), "sample": int(m.group(2)),
                               "structure_file": str(cif) if cif else None}
        summ = rd.read_json(sj)
        for k in ("ptm", "iptm", "ranking_score", "has_clash", "overall_plddt", "overall_pae", "overall_pde", "fraction_disordered"):
            row[f"rf3_{k}"] = summ.get(k)
        conf_path = sj.with_name(base + "_confidences.json")
        if conf_path.exists():
            conf = rd.read_json(conf_path)
            pae = np.array(conf["pae"], dtype=float)
            # token chain ids are chain_iid strings ("R_1", "B_1"); atom chain ids are plain ("R", "B")
            tc = np.array([re.sub(r"_\d+$", "", str(x)) for x in conf["token_chain_ids"]])
            ac = np.array(conf["atom_chain_ids"])
            pl = np.array(conf["atom_plddts"], dtype=float)
            bchain = meta["binder_chain"]
            rec_chains = sorted(set(tc.tolist()) - {bchain})
            row["rf3_binder_mean_plddt"] = round(float(pl[ac == bchain].mean()), 2) if (ac == bchain).any() else None
            row["rf3_receptor_mean_plddt"] = round(float(pl[np.isin(ac, rec_chains)].mean()), 2)
            ib = np.where(tc == bchain)[0]
            ir = np.where(np.isin(tc, rec_chains))[0]
            if len(ib) and len(ir):
                row["adapter_interface_pae_mean_binder_to_receptor_A"] = round(float(pae[np.ix_(ib, ir)].mean()), 2)
                row["adapter_interface_pae_mean_receptor_to_binder_A"] = round(float(pae[np.ix_(ir, ib)].mean()), 2)
                row["adapter_interface_pae_min_A"] = round(float(min(pae[np.ix_(ib, ir)].min(), pae[np.ix_(ir, ib)].min())), 2)
                # ipSAE over the union of receptor chains (relabel receptor tokens as one chain)
                tc2 = np.where(np.isin(tc, rec_chains), "REC", tc)
                row.update({f"adapter_{k}": v for k, v in rd_ipsae(pae, tc2, bchain, "REC").items()})
        if cif is not None and ref_atoms is not None:
            try:
                row.update(geometry_vs_receptor(cif, meta, anchors, void_pts, ref_atoms, ecd_end, design_ca))
            except Exception as e:  # keep a visible marker
                row["geometry_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return rows


def rd_ipsae(pae, tc2, a, b):
    return ipsae_from_pae(pae, tc2, a, b)


def geometry_vs_receptor(cif: Path, meta: dict[str, Any], anchors, void_pts, ref_atoms, ecd_end: int,
                         design_ca: np.ndarray | None = None) -> dict[str, Any]:
    """Receptor-aligned geometry of the predicted binder (same definitions as rfd3_design.analyze_design)."""
    arr = rd.read_cif_any(cif)
    bchain = meta["binder_chain"]
    binder = arr[arr.chain_id == bchain]
    rec = arr[arr.chain_id != bchain]
    ref_ca = ref_atoms[ref_atoms.atom_name == "CA"]
    key_ref = {int(r): c for r, c in zip(ref_ca.res_id, ref_ca.coord)}
    rec_ca = rec[rec.atom_name == "CA"]
    pairs = [(c, key_ref[int(r)]) for r, c in zip(rec_ca.res_id, rec_ca.coord) if int(r) in key_ref]
    out: dict[str, Any] = {"receptor_ca_pairs_for_alignment": len(pairs)}
    if len(pairs) < 20:
        out["frame_fit_error"] = "fewer than 20 matched receptor CA atoms"
        return out
    P = np.array([p[0] for p in pairs], float)
    Q = np.array([p[1] for p in pairs], float)
    R, t, rmsd = rd.kabsch(P, Q)
    out["receptor_frame_fit_rmsd_A"] = round(rmsd, 3)     # how far the PREDICTED receptor moved from the input receptor
    bxyz = binder.coord.astype(float) @ R.T + t
    b_ca = binder.atom_name == "CA"
    ca_first, ca_last = bxyz[b_ca][0], bxyz[b_ca][-1]
    # sequence index 0 is the Met in the met_extended scenario: report both the chain terminus and the first designed residue
    out["binder_n_residues"] = int(b_ca.sum())
    if design_ca is not None:
        # compare the designed backbone (post-hoc, receptor-aligned) with the prediction; the Met of met_extended is skipped
        pred_ca = bxyz[b_ca]
        if meta["terminal_scenario"] == "met_extended":
            pred_ca = pred_ca[1:]
        if len(pred_ca) == len(design_ca):
            out["binder_ca_rmsd_to_design_receptor_aligned_A"] = round(float(np.sqrt(((pred_ca - design_ca) ** 2).sum(1).mean())), 2)
        else:
            out["binder_ca_rmsd_to_design_receptor_aligned_A"] = None
    if anchors and anchors.get("tip_xyz") is not None:
        tip = np.array(anchors["tip_xyz"], float)
        out["nterm_ca_to_tip_anchor_A"] = round(float(np.linalg.norm(ca_first - tip)), 2)
        out["cterm_ca_to_tip_anchor_A"] = round(float(np.linalg.norm(ca_last - tip)), 2)
        out["nterm_closer_to_tip_anchor"] = bool(out["nterm_ca_to_tip_anchor_A"] < out["cterm_ca_to_tip_anchor_A"])
        out["min_binder_atom_to_tip_anchor_A"] = round(float(np.linalg.norm(bxyz - tip, axis=1).min()), 2)
    if anchors and anchors.get("groove_xyz") is not None:
        groove = np.array(anchors["groove_xyz"], float)
        out["cterm_ca_to_groove_anchor_A"] = round(float(np.linalg.norm(ca_last - groove)), 2)
        out["nterm_ca_to_groove_anchor_A"] = round(float(np.linalg.norm(ca_first - groove)), 2)
    from scipy.spatial import cKDTree
    if "pocket" in void_pts:
        d, _ = cKDTree(bxyz).query(void_pts["pocket"], k=1)
        out["pocket_void_frac_within_1p5A_of_binder_atom"] = round(float((d <= 1.5).mean()), 4)
    rxyz = ref_atoms.coord.astype(float)
    dmin, nn = cKDTree(rxyz).query(bxyz, k=1)
    # NOTE: the two metrics below compare the predicted binder (receptor-aligned) with the INPUT receptor atoms (the fixed
    # reference frame, same definition as the RFD3 design metrics), NOT with RF3's own predicted receptor, whose side chains move
    # slightly (receptor_frame_fit_rmsd_A is the CA drift).  The RF3-internal overlap is reported separately just below.
    out["min_binder_receptor_atom_distance_A"] = round(float(dmin.min()), 2)
    out["n_binder_atoms_closer_than_2p2A_to_receptor"] = int((dmin < 2.2).sum())
    if len(rec):
        d_own, _ = cKDTree(rec.coord.astype(float)).query(binder.coord.astype(float), k=1)
        out["min_binder_atom_to_rf3_receptor_atom_A"] = round(float(d_own.min()), 2)
        out["n_binder_atoms_closer_than_2p2A_to_rf3_receptor"] = int((d_own < 2.2).sum())
    rr = ref_atoms.res_id[nn]
    contact = dmin <= 4.5
    out["n_binder_residues_contacting_ecd_4p5A"] = len({int(r) for r, c, q in zip(binder.res_id, contact, rr) if c and q <= ecd_end})
    out["n_binder_residues_contacting_tmd_4p5A"] = len({int(r) for r, c, q in zip(binder.res_id, contact, rr) if c and q > ecd_end})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rd.add_common_receptor_args(ap)
    ap.add_argument("--receptor-chain", dest="receptor_chain", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--binder-seq", required=True, help="binder sequence (canonical 20 aa); NO coordinates are ever given")
    ap.add_argument("--binder-name", required=True, help="prediction name; the software-test sequence must be named TESTSEQ")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template-mode", choices=["receptor_template_only", "none"], default="receptor_template_only")
    ap.add_argument("--terminal-scenario", default="mature", help="mature | met_extended | tag_<name> (recorded; met_extended prepends M)")
    ap.add_argument("--keep-residues", default=None, help="receptor residues to keep (source numbering), e.g. 29-48,62-104")
    ap.add_argument("--input-chain", default="R")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--n-samples", type=int, default=5, help="diffusion_batch_size: structures from one trunk pass")
    ap.add_argument("--n-recycles", type=int, default=10)
    ap.add_argument("--num-steps", type=int, default=50, help="RF3 config default 50 (README quotes 200 as the standard)")
    ap.add_argument("--early-stop-plddt", default="null", help="'null' disables early stopping (recommended without MSAs); or a float")
    ap.add_argument("--anchors", default=None, help="anchors.json from rfd3_design.py anchors (receptor-derived; geometry only)")
    ap.add_argument("--design-cif", default=None, help="OPTIONAL post-hoc comparison only: RFD3 design output (cif.gz) whose binder "
                                                       "CA trace is compared with each prediction after receptor alignment; its "
                                                       "coordinates are never given to RF3")
    ap.add_argument("--design-input-cif", default=None, help="receptor_input.cif of the RFD3 task that produced --design-cif (frame reference)")
    ap.add_argument("--ecd-end", type=int, default=139)
    ap.add_argument("--extra-arg", action="append")
    ap.add_argument("--reparse-only", action="store_true", help="do not run RF3; re-parse the outputs already in --out-dir")
    args = ap.parse_args(argv)
    if args.receptor_chain is None:
        args.receptor_chain = args.chain
    if args.binder_name.upper().startswith("TESTSEQ") is False and args.binder_name.upper().startswith("G1R-") is False:
        print("note: binder name does not start with TESTSEQ or G1R-; it is recorded as given", file=sys.stderr)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path, meta = build_rf3_input(args, out_dir)
    ckpt = RF3_CKPT
    if args.reparse_only:
        atoms, _ = rd.read_receptor_atoms(args.receptor_cif, args.receptor_chain, args.id_scheme)
        design_ca = None
        if args.design_cif:
            ref_in = rd.read_cif_any(Path(args.design_input_cif))
            ref_in = ref_in[ref_in.chain_id == args.input_chain]
            design_ca, _ = rd.design_binder_ca_in_input_frame(Path(args.design_cif), ref_in)
        rows = parse_outputs(out_dir / "rf3_out", args.binder_name, meta, args.anchors, atoms, args.ecd_end, design_ca)
        for r in rows:
            r.update({"template_mode": args.template_mode, "terminal_scenario": args.terminal_scenario, "predictor": "rf3"})
        rd.write_tsv(out_dir / "rf3_samples.tsv", rows)
        print(f"re-parsed {len(rows)} samples -> {out_dir / 'rf3_samples.tsv'}")
        return 0
    cmd = [str(rd.FOUNDRY_BIN / "rf3"), "fold", f"inputs={spec_path}", f"out_dir={out_dir / 'rf3_out'}", f"ckpt_path={ckpt}",
           f"seed={args.seed}", f"diffusion_batch_size={args.n_samples}", f"n_recycles={args.n_recycles}",
           f"num_steps={args.num_steps}", f"early_stopping_plddt_threshold={args.early_stop_plddt}", "skip_existing=False",
           "annotate_b_factor_with_plddt=True"] + list(args.extra_arg or [])
    env = rd.foundry_env()
    log = out_dir / "rf3.log"
    t0 = time.time()
    started = rd.utc_now()
    poller = rd.GpuMemPoller()
    poller.start()
    with open(log, "w") as fh:
        fh.write(f"# {started} cmd: {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(out_dir))
    poller.stop_flag.set()
    wall = time.time() - t0
    result: dict[str, Any] = {
        "adapter": "rf3_predict.py", "adapter_version": ADAPTER_VERSION, "exit_code": proc.returncode, "wall_s": round(wall, 1),
        "gpu_peak_used_mib_nvidia_smi": poller.peak_mib or None, "gpu_name": poller.name_gpu, "started_utc": started,
        "finished_utc": rd.utc_now(), "command": cmd, "checkpoint": str(ckpt), "checkpoint_sha256": rd._ckpt_sha(ckpt),
        "foundry_commit": "c97ad246877e2c7cb3b50e60aab7d76d02e8d393", "seed": args.seed, "n_samples": args.n_samples,
        "n_recycles": args.n_recycles, "num_steps": args.num_steps, "early_stopping_plddt_threshold": args.early_stop_plddt,
        "predictor": "rf3", "model_id": None, "meta": meta,
        "interpretation_note": "predicted structure/confidences are model outputs; early-stopped predictions carry no structure and "
                               "must be treated as failed/low-confidence runs, not as non-binders",
    }
    if proc.returncode != 0:
        result["reason"] = "rf3 exited non-zero; see rf3.log"
        rd.write_json(out_dir / "FAILED.json", result)
        print(f"RF3 FAILED exit={proc.returncode}; see {log}", file=sys.stderr)
        return proc.returncode
    atoms, _ = rd.read_receptor_atoms(args.receptor_cif, args.receptor_chain, args.id_scheme)
    design_ca = None
    if args.design_cif:
        if not args.design_input_cif:
            rd.die("--design-cif needs --design-input-cif (the RFD3 task input used as the frame reference)")
        ref_in = rd.read_cif_any(Path(args.design_input_cif))
        ref_in = ref_in[ref_in.chain_id == args.input_chain]
        design_ca, _ = rd.design_binder_ca_in_input_frame(Path(args.design_cif), ref_in)
    rows = parse_outputs(out_dir / "rf3_out", args.binder_name, meta, args.anchors, atoms, args.ecd_end, design_ca)
    for r in rows:
        r.update({"template_mode": args.template_mode, "terminal_scenario": args.terminal_scenario, "predictor": "rf3"})
    result["n_samples_found"] = len(rows)
    if not rows:
        result["reason"] = "rf3 exited 0 but produced no sample outputs (early stop?)"
        rd.write_json(out_dir / "FAILED.json", result)
        print("RF3 produced no outputs; recorded FAILED", file=sys.stderr)
        return 3
    rd.write_tsv(out_dir / "rf3_samples.tsv", rows)
    rd.write_json(out_dir / "rf3_result.json", result)
    print(f"RF3 done: {len(rows)} samples in {wall:.0f}s; peak GPU mem (nvidia-smi) {poller.peak_mib} MiB; "
          f"ranking_scores {[r.get('rf3_ranking_score') for r in rows]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
