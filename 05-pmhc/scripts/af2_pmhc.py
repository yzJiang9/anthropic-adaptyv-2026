#!/usr/bin/env python3
"""AF2-multimer (v3 parameters) re-prediction of binder + pMHC in MATCHED states -- an INDEPENDENT model family from the Boltz generator/re-predictor.

    python scripts/af2_pmhc.py prepare --out DIR                                   (analysis python: gemmi)   -> DIR/targets.npz
    python scripts/af2_pmhc.py predict --out DIR --binders b.tsv --states G12D WT NOPEP --models model_1_multimer_v3 model_2_multimer_v3 \
                                       [--template-mode hla_b2m_common|none] [--recycles 3]                      (BindCraft2 venv: JAX, GPU)  -> DIR/raw/*.npz
    python scripts/af2_pmhc.py analyze --out DIR                                    (analysis python)            -> DIR/af2_models.tsv

Design (same fairness rules as scripts/boltz2_predict_pmhc.py):
  * chains: target_A = HLA (281-aa assay construct), target_B = beta2m (99), target_C = peptide (G12D | WT | absent), binder = designed chain (sequence only);
  * MSA: single sequence for every chain (no MSA, offline, identical for all states); no binder template, no initial guess, no pocket/contact constraint;
  * template (mode hla_b2m_common): HLA + beta2m coordinates of ONE structure (NOPEP_7OW6_c1: receptor-bound HLA/b2m, no peptide, no TCR) for ALL states, peptide never templated;
    mode hla_b2m_pep_bb: as above PLUS the peptide BACKBONE (N,CA,C,O of 7OW6 chain C) for every peptide-bearing state (G12D and WT identical, no side chains);
    mode single_target: pMHC as ONE target chain (200-residue index gaps), templates HLA/b2m + peptide backbone as above, ipTM = binder vs whole target only;
    mode none: no template at all.  Inter-chain template pair features are masked by the AF2 template featurisation, so the binder pose is predicted from sequence;
  * dropout OFF -> deterministic per model; independent evidence therefore comes from model_N and from binders, not from seeds;
  * AF2 code = BindCraft2 1.0.1 copy, parameters = cluster AF2 2.3 multimer v3 (CC BY 4.0), no PyRosetta, no relaxation.
Reported: AF2 ipTM (binder vs all target chains), ipSAE (official script) binder->HLA / ->peptide, contacts, dSASA, pos-6 distances (scripts/analyze_complex.py).
AF2 ipTM is NOT comparable in absolute value to Boltz-2 ipTM; only within-AF2 state differences and rank agreement are meaningful.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time, hashlib, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ATOM37 = ['N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', 'OG', 'OG1', 'SG', 'CD', 'CD1', 'CD2', 'ND1', 'ND2', 'OD1', 'OD2', 'SD', 'CE', 'CE1', 'CE2', 'CE3',
          'NE', 'NE1', 'NE2', 'OE1', 'OE2', 'CH2', 'NH1', 'NH2', 'OH', 'CZ', 'CZ2', 'CZ3', 'NZ', 'OXT']
utc = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
CANON = "ACDEFGHIKLMNPQRSTVWY"
ONE2THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
TEMPLATE_STATE = "NOPEP_7OW6_c1"


def stage_prepare(a):
    import numpy as np, gemmi
    man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())["assay_construct"]
    st = gemmi.read_structure(str(ROOT / f"data/processed/structures/{TEMPLATE_STATE}.cif"))
    out = {}
    for ch, key in (("A", "HLA"), ("B", "B2M")):
        seq = man[key]["sequence"]; n = len(seq)
        atoms = np.zeros((n, 37, 3), np.float32); mask = np.zeros((n, 37), bool)
        for r in st[0][ch]:
            i = r.seqid.num - 1                                    # processed states: label_seq_id == assay-construct position
            assert seq[i] == gemmi.find_tabulated_residue(r.name).one_letter_code.upper(), (ch, r.seqid.num)
            for at in r:
                if at.name in ATOM37:
                    j = ATOM37.index(at.name); atoms[i, j] = (at.pos.x, at.pos.y, at.pos.z); mask[i, j] = True
        bb = mask[:, 0] & mask[:, 1] & mask[:, 2]
        atoms[~bb] = 0; mask[~bb] = False
        out[f"{key}_seq"] = np.array(seq); out[f"{key}_atoms"] = atoms; out[f"{key}_mask"] = mask; out[f"{key}_bb"] = bb
    pst = gemmi.read_structure(str(ROOT / "data/processed/structures/G12D_7OW6_c1.cif"))
    pa = np.zeros((10, 37, 3), np.float32); pm = np.zeros((10, 37), bool)
    for r in pst[0]["C"]:
        for at in r:
            if at.name in ("N", "CA", "C", "O"):                       # BACKBONE ONLY: identical conformation for G12D and WT, no Asp6/Gly6 side-chain information
                j = ATOM37.index(at.name); pa[r.seqid.num - 1, j] = (at.pos.x, at.pos.y, at.pos.z); pm[r.seqid.num - 1, j] = True
    out["PEP_atoms"] = pa; out["PEP_mask"] = pm; out["PEP_bb"] = pm[:, 0] & pm[:, 1] & pm[:, 2]
    out["PEPTIDE_G12D"] = np.array(man["PEPTIDE_G12D"]["sequence"]); out["PEPTIDE_WT"] = np.array(man["PEPTIDE_WT"]["sequence"])
    out["template_state"] = np.array(TEMPLATE_STATE); out["template_sha256"] = np.array(hashlib.sha256((ROOT / f"data/processed/structures/{TEMPLATE_STATE}.cif").read_bytes()).hexdigest())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out) / "targets.npz", **out)
    print("prepare: HLA template residues with backbone:", int(out["HLA_bb"].sum()), "/", len(out["HLA_seq"].item()), "| B2M:", int(out["B2M_bb"].sum()), "/", len(out["B2M_seq"].item()))


def stage_predict(a):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    fl = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_command_buffer" not in fl:
        os.environ["XLA_FLAGS"] = (fl + " --xla_gpu_enable_command_buffer=").strip()      # CUDA-graph launch failures seen on this cluster (GLP1R notes)
    os.environ.setdefault("BINDCRAFT_AF2_PARAMS", "/gpfs/gibbs/data/alphafold-2.3/params")
    import numpy as np, jax, jax.numpy as jnp
    from bindcraft import af2
    from bindcraft.protein import Protein, ResidueFlags, AMINO_ACIDS
    out = Path(a.out); (out / "raw").mkdir(exist_ok=True)
    T = np.load(out / "targets.npz", allow_pickle=False)
    binders = [("pMHC", "")] if a.no_binder else [(r["name"], r["sequence"].strip().upper()) for r in csv.DictReader(open(a.binders), delimiter="\t")]
    for n, s in binders:
        assert a.no_binder or (set(s) <= set(CANON) and 10 <= len(s) <= 250), n
    assert jax.default_backend() == "gpu" or a.allow_cpu, "JAX backend is not gpu"
    print(f"AF2_START {utc()} device={jax.devices()[0]} models={a.models} recycles={a.recycles} template={a.template_mode} binders={len(binders)} states={a.states}", flush=True)
    SEQ, TPL = int(ResidueFlags.SEQUENCE), int(ResidueFlags.TEMPLATE)
    onehot = lambda seq: jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(x) for x in seq]), 20, dtype=jnp.float16)
    shift = np.zeros(3, np.float32)
    allbb = np.concatenate([T["HLA_atoms"][T["HLA_bb"], 1], T["B2M_atoms"][T["B2M_bb"], 1]])
    shift = allbb.mean(0).astype(np.float32)

    def chain_protein(key):
        seq = str(T[f"{key}_seq"]); atoms = T[f"{key}_atoms"]; mask = T[f"{key}_mask"]; bb = T[f"{key}_bb"]
        use = a.template_mode in ("hla_b2m_common", "hla_b2m_pep_bb", "single_target")
        at = np.where(mask[..., None], atoms - shift, 0.0).astype(np.float32) if use else np.zeros_like(atoms)
        mk = mask if use else np.zeros_like(mask)
        fl = np.where(bb, SEQ | (TPL if use else 0), SEQ).astype(np.uint8)
        return Protein(sequence=onehot(seq), atoms=jnp.asarray(at, jnp.float16), atom_mask=jnp.asarray(mk), flags=jnp.asarray(fl), residue_index=jnp.arange(1, len(seq) + 1, dtype=jnp.int32)), seq

    def seq_only(seq):
        n = len(seq)
        return Protein(sequence=onehot(seq), atoms=jnp.zeros((n, 37, 3), jnp.float16), atom_mask=jnp.zeros((n, 37), bool), flags=jnp.full((n,), SEQ, dtype=jnp.uint8), residue_index=jnp.arange(1, n + 1, dtype=jnp.int32))

    class DirPAEModel(af2.AlphaFoldDesignModel):
        """BindCraft2 predictor + DIRECTIONAL expected PAE (its own 'pae' is symmetrised); copy of the approach of GLP1R/scripts/af2_predict.py."""
        def _compiled_complex_prediction(self, model, padded_length):
            family = self.model_families[model]; sub = af2.resolve_subbatch_size(padded_length, self.subbatch_size)
            key = ("dirpae", family, padded_length, sub, self.num_recycle, bool(self.dropout)); fn = self.prediction_compile_cache.get(key)
            if fn is None:
                runner = self._alphafold_runner(family, sub)
                def f(params, rng, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, sw, ow, temp, ls):
                    sf, sp = af2.prepare_design_sequence_features(sequence, flags, sw, ow, temp, ls, self.amino_acid_bias)
                    inp = af2.alphafold_input_features(sf, sp, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, self.cyclic_offset_mode, entity_id, self.target_flexibility, self.bigbang_initialization)
                    o = af2.recycled_alphafold_outputs(runner, params, rng, inp, self.num_recycle)
                    pos = o["structure_module"]["final_atom_positions"].astype(jnp.float16); msk = o["structure_module"]["final_atom_mask"].astype(bool)
                    met = af2.alphafold_prediction_metrics(o, seq_mask, interface_asym_id); head = o["predicted_aligned_error"]
                    pr = jax.nn.softmax(head["logits"], axis=-1); w = head["breaks"][1] - head["breaks"][0]
                    cen = jnp.append(head["breaks"] + w / 2, head["breaks"][-1] + 1.5 * w); met["pae_directional"] = (pr * cen).sum(-1)
                    return pos, msk, met
                fn = jax.jit(f); self.prediction_compile_cache.set(key, fn)
            return fn

    summary = []
    model_obj = DirPAEModel(presets=tuple(a.models), data_dir=os.environ["BINDCRAFT_AF2_PARAMS"], key=jax.random.PRNGKey(0), num_recycle=a.recycles, dropout=False,
                            subbatch_size="auto", length_bucket_size=32, max_cache_size=8)
    for name, bseq in binders:
        for state in a.states:
            for mname in a.models:
                tag = f"{name}__{state}__{a.template_mode}__{mname}"; npz = out / "raw" / f"{tag}.npz"
                if npz.exists() and not a.force:
                    summary.append(dict(tag=tag, status="skipped_existing")); continue
                if a.template_mode == "single_target":
                    # HLA + b2m + peptide as ONE target chain (residue_index gaps of 200 between segments) so that template inter-segment geometry is NOT masked;
                    # templates: HLA/b2m coordinates (NOPEP_7OW6_c1) + peptide BACKBONE (7OW6), identical for G12D and WT; AF2 ipTM then counts only binder-vs-target
                    segs = [("A", "HLA"), ("B", "B2M")] + ([("C", "PEPTIDE")] if state != "NOPEP" else [])
                    seqs_l, at_l, mk_l, fl_l, ri_l, seg_names, seg_lens, off_ri = [], [], [], [], [], [], [], 1
                    for chn, key in segs:
                        if key == "PEPTIDE":
                            sq = str(T["PEPTIDE_G12D" if state == "G12D" else "PEPTIDE_WT"]); at, mk, bb = T["PEP_atoms"], T["PEP_mask"], T["PEP_bb"]
                        else:
                            sq = str(T[f"{key}_seq"]); at, mk, bb = T[f"{key}_atoms"], T[f"{key}_mask"], T[f"{key}_bb"]
                        seqs_l.append(sq); at_l.append(np.where(mk[..., None], at - shift, 0.0)); mk_l.append(mk); fl_l.append(np.where(bb, SEQ | TPL, SEQ).astype(np.uint8))
                        ri_l.append(np.arange(off_ri, off_ri + len(sq), dtype=np.int32)); off_ri += len(sq) + 200; seg_names.append(chn); seg_lens.append(len(sq))
                    full = "".join(seqs_l)
                    tgt = Protein(sequence=onehot(full), atoms=jnp.asarray(np.concatenate(at_l).astype(np.float32), jnp.float16), atom_mask=jnp.asarray(np.concatenate(mk_l)),
                                  flags=jnp.asarray(np.concatenate(fl_l)), residue_index=jnp.asarray(np.concatenate(ri_l)))
                    chains = {"target": tgt}; seqs = {"target": full}
                    if bseq: chains["binder"] = seq_only(bseq); seqs["binder"] = bseq
                    A = None
                else:
                    A, sa = chain_protein("HLA"); B, sb = chain_protein("B2M")
                if A is not None:
                    chains = {"target_A": A, "target_B": B}; seqs = {"target_A": sa, "target_B": sb}
                if A is not None and state != "NOPEP":
                    pep = str(T["PEPTIDE_G12D" if state == "G12D" else "PEPTIDE_WT"]); seqs["target_C"] = pep
                    if a.template_mode == "hla_b2m_pep_bb":
                        pat = np.where(T["PEP_mask"][..., None], T["PEP_atoms"] - shift, 0.0).astype(np.float32)
                        chains["target_C"] = Protein(sequence=onehot(pep), atoms=jnp.asarray(pat, jnp.float16), atom_mask=jnp.asarray(T["PEP_mask"]),
                                                     flags=jnp.asarray(np.where(T["PEP_bb"], SEQ | TPL, SEQ).astype(np.uint8)), residue_index=jnp.arange(1, 11, dtype=jnp.int32))
                    else:
                        chains["target_C"] = seq_only(pep)
                if bseq and "binder" not in chains: chains["binder"] = seq_only(bseq); seqs["binder"] = bseq
                try:
                    t0 = time.time(); pred = model_obj.predict({"complex": chains}, model=mname)["complex"]
                    for v in pred.metrics.values():
                        if hasattr(v, "block_until_ready"): v.block_until_ready()
                    order = sorted(chains)                                    # model order: binder, target_A, target_B, target_C
                    lens = [len(seqs[c]) for c in order]; m = pred.metrics
                    cplx = pred.protein_complex
                    np.savez_compressed(npz, order=np.array(order), lens=np.array(lens), plddt=np.asarray(m["plddt"], np.float32), pae=np.asarray(m["pae_directional"], np.float32).astype(np.float16),
                                        iptm=(float(m["iptm"]) if bseq else float("nan")), ptm=float(m["ptm"]), shift=shift, seconds=time.time() - t0, binder_sequence=bseq, state=state, model=mname, template_mode=a.template_mode,
                                        **{f"atoms_{c}": np.asarray(cplx[c].atoms, np.float32) for c in order}, **{f"mask_{c}": np.asarray(cplx[c].atom_mask) for c in order},
                                        **{f"seq_{c}": np.array(seqs[c]) for c in order},
                                        seg_names=np.array(seg_names if a.template_mode == "single_target" else []), seg_lens=np.array(seg_lens if a.template_mode == "single_target" else [], dtype=int))
                    summary.append(dict(tag=tag, status="ok", iptm=(float(m["iptm"]) if bseq else None), seconds=round(time.time() - t0, 1)))
                    print(f"[af2_pmhc] {tag}: iptm={(float(m['iptm']) if bseq else float('nan')):.3f} {time.time() - t0:.1f}s", flush=True)
                except Exception as e:  # recorded as a failure, never a zero
                    summary.append(dict(tag=tag, status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")); print(f"[af2_pmhc] FAILED {tag}: {e}", flush=True)
    (out / f"predict_summary_{int(time.time())}.json").write_text(json.dumps(dict(finished_utc=utc(), jax=jax.__version__, results=summary), indent=1))
    return 5 if any(s["status"] == "failed" for s in summary) else 0


def stage_analyze(a):
    import numpy as np, gemmi, pandas as pd
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_complex as AC
    out = Path(a.out); (out / "cif").mkdir(exist_ok=True)
    rows = []
    role_of = {"target_A": ("A", "HLA"), "target_B": ("B", "B2M"), "target_C": ("C", "PEPTIDE"), "binder": ("D", "BINDER")}
    for f in sorted((out / "raw").glob("*.npz")):
        z = np.load(f, allow_pickle=False); tag = f.stem
        order = [str(x) for x in z["order"]]; lens = [int(x) for x in z["lens"]]
        row = dict(tag=tag, binder=tag.split("__")[0], state=str(z["state"]), template_mode=str(z["template_mode"]), model=str(z["model"]), iptm=float(z["iptm"]), ptm=float(z["ptm"]), status="ok")
        try:
            st = gemmi.Structure(); mdl = gemmi.Model("1"); off = {}; o = 0; plddt = z["plddt"]
            for c in order:
                off[c] = (o, o + len(str(z[f"seq_{c}"]))); o += len(str(z[f"seq_{c}"]))
            # expand a concatenated single target chain into the A/B/C pseudo-chains (same names as the multi-chain modes)
            pieces = {}
            if len(z["seg_names"]):
                t0 = off["target"][0]; k = 0
                for nm, ln in zip([str(x) for x in z["seg_names"]], [int(x) for x in z["seg_lens"]]):
                    key = {"A": "target_A", "B": "target_B", "C": "target_C"}[nm]
                    pieces[key] = (z["atoms_target"][k:k + ln], z["mask_target"][k:k + ln], str(z["seq_target"])[k:k + ln], (t0 + k, t0 + k + ln)); k += ln
                pieces["binder"] = (z["atoms_binder"], z["mask_binder"], str(z["seq_binder"]), off["binder"])
            else:
                for c in order: pieces[c] = (z[f"atoms_{c}"], z[f"mask_{c}"], str(z[f"seq_{c}"]), off[c])
            off = {c: v[3] for c, v in pieces.items()}
            for c in ["target_A", "target_B", "target_C", "binder"]:
                if c not in pieces: continue
                ch = gemmi.Chain(role_of[c][0]); atoms = pieces[c][0] + z["shift"]; mask = pieces[c][1]; seq = pieces[c][2]
                for i, aa in enumerate(seq):
                    r = gemmi.Residue(); r.name = ONE2THREE[aa]; r.seqid = gemmi.SeqId(i + 1, " "); r.het_flag = "A"; r.entity_type = gemmi.EntityType.Polymer; r.subchain = role_of[c][0]; r.label_seq = i + 1
                    for j, nm in enumerate(ATOM37):
                        if mask[i, j]:
                            at = gemmi.Atom(); at.name = nm; at.element = gemmi.Element(nm[0]); at.pos = gemmi.Position(*[float(v) for v in atoms[i, j]]); at.b_iso = float(plddt[off[c][0] + i]) * 100.0; r.add_atom(at)
                    if len(r): ch.add_residue(r)
                mdl.add_chain(ch)
            st.add_model(mdl); st.setup_entities(); st.assign_label_seq_id(force=True); cif = out / "cif" / f"{tag}.cif"; st.make_mmcif_document().write_file(str(cif))
            # PAE in the chain order of the written cif (A, B, [C], D) for analyze_complex / ipSAE
            pae = z["pae"].astype(np.float32); want = [c for c in ["target_A", "target_B", "target_C", "binder"] if c in pieces]
            idx = np.concatenate([np.arange(*off[c]) for c in want]); paeo = pae[np.ix_(idx, idx)]
            pf = out / "cif" / f"pae_{tag}.npz"; np.savez(pf, pae=paeo)
            roles = {role_of[c][0]: role_of[c][1] for c in want if c != "binder"}
            m = AC.analyze(cif, pf, None, "D", roles, ipsae_script=ROOT / "tools/src/ipsae/ipsae.py")
            for k in ("contact_pairs_HLA", "contact_pairs_B2M", "contact_pairs_PEPTIDE", "contact_share_PEPTIDE", "dSASA_binder_HLA", "dSASA_binder_PEPTIDE", "pae_if_mean_HLA", "pae_if_mean_PEPTIDE",
                      "pos6_min_dist_sidechain", "binder_contacts_pos6_sidechain", "binder_plddt_mean"):
                row[k] = m.get(k)
            for r_ in m.get("ipsae", []):
                if r_["type"] == "asym":
                    other = r_["chn2"] if r_["chn1"] == "D" else r_["chn1"]; row[f"ipsae_{'binder_to' if r_['chn1'] == 'D' else 'to_binder'}_{roles.get(other, other)}"] = r_["ipsae"]
            row["analysis_missing"] = ";".join(m["missing"])
        except Exception as e:  # recorded
            row.update(status="analysis_failed", failure_reason=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "af2_models.tsv", sep="\t", index=False)
    print(f"analyze: {len(rows)} models; ok={sum(r['status'] == 'ok' for r in rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["prepare", "predict", "analyze"]); ap.add_argument("--out", required=True)
    ap.add_argument("--binders"); ap.add_argument("--states", nargs="+", default=["G12D", "WT", "NOPEP"]); ap.add_argument("--models", nargs="+", default=["model_1_multimer_v3", "model_2_multimer_v3"])
    ap.add_argument("--template-mode", default="hla_b2m_common", choices=["hla_b2m_common", "hla_b2m_pep_bb", "single_target", "none"]); ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--allow-cpu", action="store_true"); ap.add_argument("--force", action="store_true"); ap.add_argument("--no-binder", action="store_true", help="predict the pMHC alone (calibration of peptide placement)")
    a = ap.parse_args(); sys.exit({"prepare": stage_prepare, "predict": stage_predict, "analyze": stage_analyze}[a.stage](a) or 0)
