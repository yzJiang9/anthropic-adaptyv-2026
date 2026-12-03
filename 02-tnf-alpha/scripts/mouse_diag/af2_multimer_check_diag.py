#!/usr/bin/env python
"""MOUSE-TRACK COPY of scripts/validate/af2_multimer_check.py (the original is untouched; with none of the new options this copy behaves like the original).
Added options (all recorded in <outdir>/protocol.json and checked on re-use of an outdir):
  --template-pdb "human=/path/a.pdb;mouse=/path/b.pdb"   alternative target template (PDB, chains A,B,C, residue number = mature position) per species
  --msa          "human=/path/h.a3m;mouse=/path/m.a3m"   TARGET-SIDE MSA (query first, a3m): every MSA row is placed on the three protomers of the fused target chain, the
                                                          binder block is gap-padded (no MSA, no template for the binder); rows enter msa_feat as in AF2-multimer (one-hot,
                                                          deletion features, per-row cluster profile). Needs --modes fused_template.
Independent AF2-multimer v3 re-prediction of  binder + TNF-alpha TRIMER  (human and mouse), offline, through the BindCraft2 AF2 module.

TWO STAGES (the BC2 venv has jax but no gemmi/pandas; the project analysis venv has gemmi/pandas but no jax):
  predict  (BC2 venv python, GPU)   : designs TSV -> one <outdir>/raw/<design>__<species>__<mode>__<model>.npz per prediction
                                      (atom37 coordinates, per-residue pLDDT, DIRECTIONAL PAE matrix, pTM, ipTM, residue layout, timing).
                                      Restart-safe: finished predictions are skipped.
  metrics  (TNF_PY python, CPU)     : npz -> mmCIF (binder = chain Z, target = A,B,C, residue numbers = mature numbering, B-factor = pLDDT)
                                      + tables/af2mm_<tag>.tsv (one row per prediction) and tables/af2mm_<tag>_agg.tsv (mean/max over models).
Usage:
  $BC2_VENV/bin/python af2_multimer_check.py predict --designs in.tsv --outdir validation/af2mm/<tag> [--species human,mouse] [--modes fused_template]
        [--models model_1_multimer_v3,model_2_multimer_v3] [--recycles 3] [--seed 0] [--limit N]
  $TNF_PY               af2_multimer_check.py metrics --outdir validation/af2mm/<tag> --designs in.tsv --out tables/af2mm_<tag>.tsv
Input TSV: columns design_id, sequence [, epitope_id (E1_upper|E2_lower|E3_center: adds hotspot distances in the groove the binder occupies)].

TARGET INPUT MODES (document of the choice: reports/bc2_notes.md section on the checker)
  fused_template  (DEFAULT)  the three protomers are ONE AF2 chain with residue-number gaps of 49 between protomers (exactly how BindCraft2 itself feeds a
                             multi-chain target) and the prepared trimer (targets/prepared/<species>_trimer.pdb) is given as the structural TEMPLATE; the binder is
                             a second chain, single sequence, no template, no MSA.  This is the closest AF2 analogue of the Boltz-2 runs of this project (prepared trimer
                             as forced template, binder single sequence, msa empty): the question asked is "does AF2 place THIS binder on THE given trimer", not
                             "does AF2 fold TNF".  Inter-protomer geometry comes from the template (a fused chain keeps the template's pair features).
  chains_template            three separate AF2 chains with the same template (AF2-multimer masks template pair features BETWEEN chains, so the trimer must assemble
                             by itself from intra-chain templates); stricter, tests that the trimer is reproduced.
  chains_notemplate          three chains, single sequence, no template at all; strictest (AF2-multimer without MSA is expected to be unable to assemble TNF).
Chain order in all modes: A, B, C (= chains of the prepared trimer, identity mapping, same as the Boltz-2 template_id [A,B,C]).
ipTM is computed between the binder and the WHOLE target (all three protomers pooled), the BC2/ColabDesign convention (AF2's native multimer ipTM
would also average the target-target protomer interfaces).
No pH awareness: AF2 predicts the same structure at pH 7.4 and pH 6.0 (no protonation states in the input).
"""
import argparse, csv, glob, json, os, sys, time

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
SPECIES = {"human": ("human.fasta", "human_trimer.pdb"), "mouse": ("mouse.fasta", "mouse_trimer.pdb")}
MODES = ("fused_template", "chains_template", "chains_notemplate")
FUSE_GAP = 49


def parse_species_paths(text):
    """'human=/a;mouse=/b' -> {'human': '/a', 'mouse': '/b'}"""
    out = {}
    for part in (text or "").replace(",", ";").split(";"):
        if part.strip():
            k, v = part.split("=", 1)
            assert k in SPECIES, k
            out[k] = os.path.abspath(v)
    return out


AF2_ORDER = "ARNDCQEGHILKMFPSTWYV"        # AF2 residue order; asserted equal to bindcraft.protein.AMINO_ACIDS at run time


def load_a3m(path, query_seq):
    """a3m -> (aa [R-1, L] int32 with 20 = unknown and 21 = gap, deletions [R-1, L] int32 = lower-case letters before each aligned column); row 0 must equal query_seq"""
    import numpy as np
    recs = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            recs.append("")
        else:
            recs[-1] += line
    L = len(query_seq)
    aa_rows, del_rows = [], []
    for i, srow in enumerate(recs):
        idx, dels, cnt = [], [], 0
        for ch in srow:
            if ch.islower():
                cnt += 1
                continue
            idx.append(21 if ch == "-" else (AF2_ORDER.index(ch) if ch in AF2_ORDER else 20))
            dels.append(cnt)
            cnt = 0
        assert len(idx) == L, f"{path}: row {i} has {len(idx)} aligned columns, query has {L}"
        if i == 0:
            assert "".join(AF2_ORDER[k] if k < 20 else "X" for k in idx) == query_seq, f"{path}: first a3m row is not the target sequence"
        else:
            aa_rows.append(idx)
            del_rows.append(dels)
    return np.array(aa_rows, np.int32), np.array(del_rows, np.int32)


def msa_extra_features(aa, dele, n_binder, copies, padded_len):
    """AF2-multimer style msa_feat (49 = 23 one-hot + has_deletion + deletion_value + 23 cluster profile + deletion_mean) and msa_mask for MSA rows 1..R-1 of the fused input
    [binder block (n_binder positions, GAP in every extra row, mask 1) | `copies` protomer blocks that all carry the same homologue row | padding (mask 0)].
    Each extra row is its own cluster centre (R-1 < 512), so its cluster profile is its own one-hot. Row 0 (the query row) is built by BC2 as in the baseline."""
    import numpy as np
    r1, L = aa.shape
    feat = np.zeros((r1, padded_len, 49), np.float32)
    mask = np.zeros((r1, padded_len), np.float32)
    feat[:, :n_binder, 21] = 1.0
    feat[:, :n_binder, 25 + 21] = 1.0
    mask[:, :n_binder] = 1.0
    onehot = np.eye(23, dtype=np.float32)[aa]
    hasdel = np.clip(dele, 0, 1).astype(np.float32)
    delv = (np.arctan(dele / 3.0) * (2.0 / np.pi)).astype(np.float32)
    block = np.concatenate([onehot, hasdel[..., None], delv[..., None], onehot, delv[..., None]], axis=-1)
    assert block.shape[-1] == 49
    for c in range(copies):
        st = n_binder + c * L
        feat[:, st:st + L] = block
        mask[:, st:st + L] = 1.0
    return feat, mask


def read_fasta(path):
    return "".join(l.strip() for l in open(path) if not l.startswith(">"))


def read_designs(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        r["sequence"] = r["sequence"].strip().upper()
        bad = set(r["sequence"]) - set("ACDEFGHIKLMNPQRSTVWY")
        if bad:
            raise SystemExit(f"design {r['design_id']}: illegal residues {bad}")
    return rows


# ====================================================================== stage 1: predict (BC2 venv, GPU)
def predict_stage(a):
    os.environ.setdefault("BINDCRAFT_AF2_PARAMS", "/gpfs/gibbs/data/alphafold-2.3/params")
    import numpy as np
    import jax, jax.numpy as jnp
    from bindcraft import af2
    from bindcraft.protein import Protein, ResidueFlags, AMINO_ACIDS

    rows = read_designs(a.designs)
    if a.limit:
        rows = rows[: a.limit]
    species_list = a.species.split(",")
    modes = a.modes.split(",")
    models = tuple(a.models.split(","))
    raw_dir = os.path.join(a.outdir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    # run identity (independent review 2026-10-08): outputs are named by design/species/mode/model only, so a TAG must never be reused with a different seed / recycles / AF2 parameter set
    tpl_override = parse_species_paths(getattr(a, "template_pdb", "")) if getattr(a, "template_pdb", "") else {}
    msa_override = parse_species_paths(getattr(a, "msa", "")) if getattr(a, "msa", "") else {}
    if msa_override and not all(m_.startswith("fused") for m_ in modes):
        raise SystemExit("--msa is implemented for the fused_template mode only")
    protocol = dict(recycles=int(a.recycles), seed=int(a.seed), af2_params=os.environ.get("BINDCRAFT_AF2_PARAMS"),
                    checker="af2_multimer_check_diag.py v1 (mouse track; copy of af2_multimer_check.py v2 2026-10-08)", template_pdb=tpl_override, msa=msa_override)
    pfile = os.path.join(a.outdir, "protocol.json")
    if os.path.exists(pfile):
        old_p = json.load(open(pfile))
        if any((old_p.get(k) or None) != (protocol[k] or None) for k in ("recycles", "seed", "af2_params", "template_pdb", "msa")):
            raise SystemExit(f"PROTOCOL_MISMATCH: {a.outdir} was produced with {old_p}, this run uses {protocol}; use a new TAG")
    else:
        existing = sorted(glob.glob(os.path.join(raw_dir, "*.npz")))
        if existing:                                   # directories created before the protocol file existed: infer from the first stored array, then require agreement
            z0 = np.load(existing[0], allow_pickle=False)
            if int(z0["recycles"]) != protocol["recycles"] or int(z0["seed"]) != protocol["seed"]:
                raise SystemExit(f"PROTOCOL_MISMATCH: existing arrays in {raw_dir} have recycles={int(z0['recycles'])} seed={int(z0['seed'])}; this run uses {protocol['recycles']}/{protocol['seed']}; use a new TAG")
        tmp = pfile + f".tmp{os.getpid()}"; json.dump(protocol, open(tmp, "w")); os.replace(tmp, pfile)
    backend = jax.default_backend()
    dev = jax.devices()[0]
    print(f"AF2MM_START utc={time.strftime('%FT%TZ', time.gmtime())} backend={backend} device={dev} models={models} modes={modes} species={species_list} recycles={a.recycles} designs={len(rows)}", flush=True)
    if backend != "gpu" and not a.allow_cpu:
        raise SystemExit("JAX backend is not gpu (use --allow-cpu for plumbing tests on CPU only)")

    # grouped ipTM: binder vs all target protomers pooled (patch BC2's interface grouping; BC2 itself has ONE fused target chain)
    def grouped_interface_asym_ids(chain_names, chain_lengths):
        return jnp.concatenate([jnp.full((n,), 0 if c.startswith("binder") else 1, dtype=jnp.int32) for c, n in zip(chain_names, chain_lengths)])
    af2.interface_asym_ids = grouped_interface_asym_ids

    class DirPAEModel(af2.AlphaFoldDesignModel):
        """BC2's predictor, with the DIRECTIONAL expected-PAE matrix added to the returned metrics (BC2's own 'pae' is symmetrised, which would
        erase the aligned-on/scored-residue direction that ipSAE needs)."""
        msa_ctx = None        # mouse-track extension: dict(feat, mask) of extra MSA rows; None = original behaviour

        def _compiled_complex_prediction(self, model, padded_length):
            if self.msa_ctx is not None:
                return self._compiled_complex_prediction_msa(model, padded_length)
            return self._compiled_complex_prediction_orig(model, padded_length)

        def _compiled_complex_prediction_msa(self, model, padded_length):
            model_family = self.model_families[model]
            subbatch_size = af2.resolve_subbatch_size(padded_length, self.subbatch_size)
            n_extra = int(self.msa_ctx["feat"].shape[0])
            cache_key = ("dirpae_msa", n_extra, model_family, padded_length, subbatch_size, self.num_recycle)
            fn = self.prediction_compile_cache.get(cache_key)
            if fn is None:
                runner = self._alphafold_runner(model_family, subbatch_size)

                def predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale, msa_feat_extra, msa_mask_extra):
                    seq_feat, seq_profile = af2.prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, self.amino_acid_bias)
                    inputs = af2.alphafold_input_features(seq_feat, seq_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, self.cyclic_offset_mode, entity_id, self.target_flexibility, self.bigbang_initialization)
                    inputs["msa_feat"] = jnp.concatenate([inputs["msa_feat"], msa_feat_extra.astype(inputs["msa_feat"].dtype)], axis=0)
                    inputs["msa_mask"] = jnp.concatenate([inputs["msa_mask"], msa_mask_extra.astype(inputs["msa_mask"].dtype)], axis=0)
                    outputs = af2.recycled_alphafold_outputs(runner, model_parameters, key, inputs, self.num_recycle)
                    pos = outputs["structure_module"]["final_atom_positions"].astype(jnp.float32)
                    msk = outputs["structure_module"]["final_atom_mask"].astype(bool)
                    metrics = af2.alphafold_prediction_metrics(outputs, seq_mask, interface_asym_id)
                    head = outputs["predicted_aligned_error"]
                    probs = jax.nn.softmax(head["logits"], axis=-1)
                    w = head["breaks"][1] - head["breaks"][0]
                    centers = jnp.append(head["breaks"] + w / 2, head["breaks"][-1] + 1.5 * w)
                    metrics["pae_directional"] = (probs * centers).sum(-1)
                    return pos, msk, metrics
                jitted = jax.jit(predict_complex_arrays)

                def fn(*args):
                    c = self.msa_ctx
                    return jitted(*args, c["feat"], c["mask"])
                self.prediction_compile_cache.set(cache_key, fn)
            return fn

        def _compiled_complex_prediction_orig(self, model, padded_length):
            model_family = self.model_families[model]
            subbatch_size = af2.resolve_subbatch_size(padded_length, self.subbatch_size)
            cache_key = ("dirpae", model_family, padded_length, subbatch_size, self.num_recycle)
            fn = self.prediction_compile_cache.get(cache_key)
            if fn is None:
                runner = self._alphafold_runner(model_family, subbatch_size)

                def predict_complex_arrays(model_parameters, key, sequence, atoms, atom_mask, residue_index, asym_id, entity_id, interface_asym_id, seq_mask, flags, dropout, softmax_weight, one_hot_weight, temperature, logit_scale):
                    seq_feat, seq_profile = af2.prepare_design_sequence_features(sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, self.amino_acid_bias)
                    inputs = af2.alphafold_input_features(seq_feat, seq_profile, atoms, atom_mask, residue_index, asym_id, seq_mask, flags, dropout, self.cyclic_offset_mode, entity_id, self.target_flexibility, self.bigbang_initialization)
                    outputs = af2.recycled_alphafold_outputs(runner, model_parameters, key, inputs, self.num_recycle)
                    pos = outputs["structure_module"]["final_atom_positions"].astype(jnp.float32)
                    msk = outputs["structure_module"]["final_atom_mask"].astype(bool)
                    metrics = af2.alphafold_prediction_metrics(outputs, seq_mask, interface_asym_id)
                    head = outputs["predicted_aligned_error"]
                    probs = jax.nn.softmax(head["logits"], axis=-1)
                    w = head["breaks"][1] - head["breaks"][0]
                    centers = jnp.append(head["breaks"] + w / 2, head["breaks"][-1] + 1.5 * w)
                    metrics["pae_directional"] = (probs * centers).sum(-1)
                    return pos, msk, metrics
                fn = jax.jit(predict_complex_arrays)
                self.prediction_compile_cache.set(cache_key, fn)
            return fn

    model = DirPAEModel(presets=models, data_dir=os.environ["BINDCRAFT_AF2_PARAMS"], key=jax.random.PRNGKey(a.seed), num_recycle=a.recycles,
                        dropout=False, subbatch_size="auto", length_bucket_size=32, max_cache_size=16)

    # ---- targets: official full-length sequence + coordinates of the prepared trimer where resolved
    targets = {}
    for sp in species_list:
        fa, pdb = SPECIES[sp]
        seq = read_fasta(os.path.join(PROJ, "targets", fa))
        tpl_pdb = tpl_override.get(sp) or os.path.join(PROJ, "targets", "prepared", pdb)
        print(f"template for {sp}: {tpl_pdb}", flush=True)
        prot = Protein.from_structure(tpl_pdb, chains="A,B,C")
        chains = {}
        for c in "ABC":
            p = prot[c]
            ridx = np.asarray(p.residue_index).astype(int)
            aat = np.asarray(p.sequence).argmax(-1)
            got = "".join(AMINO_ACIDS[i] for i in aat)
            want = "".join(seq[i - 1] for i in ridx)
            assert got == want, f"{sp} chain {c}: prepared structure sequence differs from the official sequence at resolved positions"
            atoms = np.zeros((len(seq), 37, 3), np.float32); amask = np.zeros((len(seq), 37), bool)
            atoms[ridx - 1] = np.asarray(p.atoms, dtype=np.float32); amask[ridx - 1] = np.asarray(p.atom_mask)
            resolved = np.zeros(len(seq), bool); resolved[ridx - 1] = True
            chains[c] = dict(atoms=atoms, mask=amask, resolved=resolved)
        targets[sp] = dict(seq=seq, chains=chains)
        print(f"target {sp}: official length {len(seq)}, resolved residues per chain {[int(chains[c]['resolved'].sum()) for c in 'ABC']}", flush=True)

    def onehot(seq):
        return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(x) for x in seq]), 20, dtype=jnp.float16)

    SEQ, TPL = int(ResidueFlags.SEQUENCE), int(ResidueFlags.TEMPLATE)

    def build_states(binder_seq, sp, mode):
        tg = targets[sp]
        L = len(tg["seq"])
        binder = Protein(sequence=onehot(binder_seq), atoms=jnp.zeros((len(binder_seq), 37, 3), jnp.float16), atom_mask=jnp.zeros((len(binder_seq), 37), bool),
                         flags=jnp.full((len(binder_seq),), SEQ, dtype=jnp.uint8), residue_index=jnp.arange(1, len(binder_seq) + 1, dtype=jnp.int32))
        tpl = mode != "chains_notemplate"
        def chain_protein(c, offset):
            ch = tg["chains"][c]
            flags = np.where(ch["resolved"], SEQ | (TPL if tpl else 0), SEQ).astype(np.uint8)
            return Protein(sequence=onehot(tg["seq"]), atoms=jnp.asarray(ch["atoms"], jnp.float16), atom_mask=jnp.asarray(ch["mask"]),
                           flags=jnp.asarray(flags), residue_index=jnp.arange(1, L + 1, dtype=jnp.int32) + offset)
        if mode.startswith("fused"):
            ps = [chain_protein(c, i * (L + FUSE_GAP - 1)) for i, c in enumerate("ABC")]   # first residue of the next protomer = last of the previous + FUSE_GAP (49), as in BC2's merge_receptor_chains
            fused = Protein(sequence=jnp.concatenate([p.sequence for p in ps]), atoms=jnp.concatenate([p.atoms for p in ps]), atom_mask=jnp.concatenate([p.atom_mask for p in ps]),
                            flags=jnp.concatenate([p.flags for p in ps]), residue_index=jnp.concatenate([p.residue_index for p in ps]))
            return {"complex": {"binder": binder, "target_ABC": fused}}
        return {"complex": {"binder": binder, **{f"target_{c}": chain_protein(c, 0) for c in "ABC"}}}

    msa_data = {}
    if msa_override:
        assert "".join(AMINO_ACIDS) == AF2_ORDER, "BC2 amino-acid order differs from AF2_ORDER"
        for sp in species_list:
            if sp in msa_override:
                aa_, de_ = load_a3m(msa_override[sp], targets[sp]["seq"])
                msa_data[sp] = (aa_, de_)
                print(f"MSA {sp}: {aa_.shape[0] + 1} rows incl. query from {msa_override[sp]}", flush=True)
    todo = [(r, sp, mode, mn) for r in rows for sp in species_list for mode in modes for mn in models]
    # order by padded length so that compiled shapes are reused
    todo.sort(key=lambda t: (len(targets[t[1]]["seq"]) * 3 + len(t[0]["sequence"]) + 31) // 32)
    n_done = n_skip = 0
    for r, sp, mode, mn in todo:
        name = f"{r['design_id']}__{sp}__{mode}__{mn}"
        out = os.path.join(raw_dir, name + ".npz")
        if os.path.exists(out):
            n_skip += 1
            continue
        states = build_states(r["sequence"], sp, mode)
        t0 = time.time()
        if sp in msa_data:
            n_b, L_t = len(r["sequence"]), len(targets[sp]["seq"])
            padded = int(-(-(n_b + 3 * L_t) // 32) * 32)
            feat_, mask_ = msa_extra_features(msa_data[sp][0], msa_data[sp][1], n_b, 3, padded)
            model.msa_ctx = dict(feat=jnp.asarray(feat_), mask=jnp.asarray(mask_))
        else:
            model.msa_ctx = None
        pred = model.predict(states, model=mn)["complex"]
        for v in pred.metrics.values():
            if hasattr(v, "block_until_ready"):
                v.block_until_ready()
        dt = time.time() - t0
        cplx = pred.protein_complex
        names = sorted(cplx)
        coords = np.concatenate([np.asarray(cplx[n].atoms, dtype=np.float32) for n in names])
        amask = np.concatenate([np.asarray(cplx[n].atom_mask) for n in names])
        # residue layout (real residues only; AF2 padding was trimmed by BC2)
        chain_id, resnum = [], []
        L = len(targets[sp]["seq"])
        for n in names:
            ln = len(cplx[n])
            if n == "binder":
                chain_id += ["Z"] * ln; resnum += list(range(1, ln + 1))
            elif n == "target_ABC":
                chain_id += sum([[c] * L for c in "ABC"], []); resnum += list(range(1, L + 1)) * 3
            else:
                chain_id += [n[-1]] * ln; resnum += list(range(1, ln + 1))
        m = pred.metrics
        mem = {}
        try:
            ms = jax.devices()[0].memory_stats() or {}
            mem = dict(peak_bytes_in_use=int(ms.get("peak_bytes_in_use", 0)), bytes_limit=int(ms.get("bytes_limit", 0)))
        except Exception:
            pass
        seq_all = "".join(AMINO_ACIDS[i] for i in np.concatenate([np.asarray(cplx[n].sequence).argmax(-1) for n in names]))
        tmp_out = out[:-4] + f".tmp{os.getpid()}.npz"          # write-then-rename: a killed or concurrent job can never leave a half-written array under the final name
        np.savez_compressed(tmp_out, coords=coords, atom_mask=amask, plddt=np.asarray(m["plddt"], dtype=np.float32), pae=np.asarray(m["pae_directional"], dtype=np.float16),
                            ptm=float(m["ptm"]), iptm=float(m["iptm"]), chain_id=np.array(chain_id), resnum=np.array(resnum, dtype=np.int32), sequence_all=seq_all,
                            design_id=r["design_id"], species=sp, mode=mode, model=mn, recycles=a.recycles, seconds=dt, seed=a.seed, binder_sequence=r["sequence"],
                            n_residues=len(chain_id), padded_residues=int(-(-len(chain_id) // 32) * 32), msa_rows=(int(msa_data[sp][0].shape[0]) + 1 if sp in msa_data else 1), **mem)
        os.replace(tmp_out, out)
        n_done += 1
        print(f"PRED {name} residues={len(chain_id)} seconds={dt:.1f} iptm={float(m['iptm']):.3f} ptm={float(m['ptm']):.3f} binder_plddt={float(np.mean(np.asarray(m['plddt'])[np.array(chain_id) == 'Z'])):.3f} "
              f"peak_gpu_bytes={mem.get('peak_bytes_in_use')} ({n_done + n_skip}/{len(todo)})", flush=True)
    print(f"AF2MM_END done={n_done} skipped={n_skip} utc={time.strftime('%FT%TZ', time.gmtime())}", flush=True)


# ====================================================================== stage 2: metrics (TNF_PY, CPU)
def metrics_stage(a):
    import numpy as np
    import gemmi
    sys.path.insert(0, os.path.join(PROJ, "scripts", "pilot"))
    import trimer_metrics as tm
    import make_specs as ms

    THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")
    ATOM_NAMES = ['N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', 'OG', 'OG1', 'SG', 'CD', 'CD1', 'CD2', 'ND1', 'ND2', 'OD1', 'OD2', 'SD', 'CE', 'CE1', 'CE2', 'CE3', 'NE', 'NE1', 'NE2', 'OE1', 'OE2', 'CH2', 'NH1', 'NH2', 'OH', 'CZ', 'CZ2', 'CZ3', 'NZ', 'OXT']
    designs = {r["design_id"]: r for r in read_designs(a.designs)} if a.designs else {}
    pfile_ = os.path.join(a.outdir, "protocol.json")
    tpl_ref = (json.load(open(pfile_)).get("template_pdb") or {}) if os.path.exists(pfile_) else {}
    prepared = {sp: gemmi.read_structure(tpl_ref.get(sp) or os.path.join(PROJ, "targets", "prepared", f"{sp}_trimer.pdb"))[0] for sp in SPECIES}
    cif_dir = os.path.join(a.outdir, "cif")
    os.makedirs(cif_dir, exist_ok=True)
    rows = []
    for f in sorted(x for x in glob.glob(os.path.join(a.outdir, "raw", "*.npz")) if ".tmp" not in os.path.basename(x)):
        z = np.load(f, allow_pickle=False)
        did, sp, mode, mn = str(z["design_id"]), str(z["species"]), str(z["mode"]), str(z["model"])
        if designs and did not in designs:
            continue
        coords, amask, plddt, pae = z["coords"], z["atom_mask"], z["plddt"], z["pae"].astype(np.float32)
        chain_id, resnum, seq = z["chain_id"], z["resnum"], str(z["sequence_all"])
        # ---- mmCIF
        st = gemmi.Structure(); mdl = gemmi.Model("1")
        for c in ["A", "B", "C", "Z"]:
            idx = np.where(chain_id == c)[0]
            if len(idx) == 0:
                continue
            ch = gemmi.Chain(c)
            for i in idx:
                r = gemmi.Residue(); r.name = THREE[seq[i]]; r.seqid = gemmi.SeqId(int(resnum[i]), " "); r.label_seq = int(resnum[i])
                for k, an in enumerate(ATOM_NAMES):
                    if amask[i, k]:
                        at = gemmi.Atom(); at.name = an; at.element = gemmi.Element(an[0]); at.pos = gemmi.Position(*[float(x) for x in coords[i, k]]); at.b_iso = float(plddt[i] * 100.0); at.occ = 1.0
                        r.add_atom(at)
                ch.add_residue(r)
            mdl.add_chain(ch)
        st.add_model(mdl); st.setup_entities()
        cif = os.path.join(cif_dir, os.path.basename(f)[:-4] + ".cif")
        st.make_mmcif_document().write_file(cif)
        model = st[0]
        # ---- per-token tables (one token per residue; AF2 gives one token per residue)
        tgt = np.isin(chain_id, ["A", "B", "C"]); bnd = chain_id == "Z"
        ca = np.array([coords[i, 1] for i in range(len(chain_id))]); cb = np.array([coords[i, 3] if amask[i, 3] else coords[i, 1] for i in range(len(chain_id))])
        out = dict(prediction=os.path.basename(f)[:-4], design_id=did, species=sp, mode=mode, model=mn, recycles=int(z["recycles"]), seed=int(z["seed"]),
                   n_residues=int(z["n_residues"]), seconds=round(float(z["seconds"]), 1), peak_gpu_bytes=int(z["peak_bytes_in_use"]) if "peak_bytes_in_use" in z.files else None,
                   iptm=round(float(z["iptm"]), 4), ptm=round(float(z["ptm"]), 4), complex_plddt=round(float(plddt.mean()), 4), binder_plddt_median=round(float(np.median(plddt[bnd]) * 100), 1),
                   binder_plddt_mean=round(float(plddt[bnd].mean() * 100), 1), target_plddt_mean=round(float(plddt[tgt].mean() * 100), 1))
        for tc in "ABC":
            out[f"ipsae_Z_to_{tc}"] = round(tm.ipsae_pair(pae, chain_id, "Z", tc)["a_to_b"], 4)
        rall = tm.ipsae_pair(pae, chain_id, "Z", ("A", "B", "C"))
        out["ipsae_binder_to_target"], out["ipsae_target_to_binder"] = round(rall["a_to_b"], 4), round(rall["b_to_a"], 4)
        # same metric with the unresolved N-terminal tail (mature 1-8) removed from the target token set (as scripts/pilot/parse_boltz.py: the tail is disordered in the
        # crystals, differs between human and mouse and is placed arbitrarily by the predictors)
        ex = chain_id.astype(object).copy(); ex[(resnum <= 8) & tgt] = "N"
        out["ipsae_binder_to_target_noNterm"] = round(tm.ipsae_pair(pae, ex, "Z", ("A", "B", "C"))["a_to_b"], 4)
        ip = tm.interface_pae(pae, chain_id, cb, "Z", ("A", "B", "C"))
        out["interface_pae_median"] = None if ip["n_pairs"] == 0 else round(ip["median"], 2); out["interface_pairs"] = ip["n_pairs"]
        # ---- target fidelity: CA RMSD of the predicted protomers to the prepared trimer after one joint superposition (chain identity mapping A->A ...)
        P, Q = [], []
        ref = prepared[sp]
        for c in "ABC":
            refca = {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in ref[c] if r.find_atom("CA", "*") is not None}
            for i in np.where(chain_id == c)[0]:
                if int(resnum[i]) in refca and amask[i, 1]:
                    P.append(ca[i]); Q.append(refca[int(resnum[i])])
        R, t = tm.kabsch(np.array(P), np.array(Q))
        out["target_ca_rmsd_vs_prepared"] = round(float(np.sqrt(np.mean(np.sum(((np.array(P) @ R + t) - np.array(Q)) ** 2, axis=1)))), 2)
        # per-protomer RMSD after individual superposition (is each protomer folded like the template?) and inter-protomer arrangement is the joint number above
        cc = tm.contacts_per_chain(model, "Z", ("A", "B", "C"))
        out.update({f"contacts_{c}": cc[c]["n_target_residues"] for c in "ABC"})
        out["n_contacts_nterm_tail"] = int(sum(1 for c in "ABC" for rn in cc[c]["residues"] if rn <= 8))
        best = max(((frozenset((x, y)), min(cc[x]["n_target_residues"], cc[y]["n_target_residues"])) for x in "ABC" for y in "ABC" if x < y), key=lambda v: v[1])
        out["groove_pair"] = "".join(sorted(best[0])); out["groove_min_contacts"] = best[1]
        GR = {frozenset("AC"): ("A", "C"), frozenset("CB"): ("C", "B"), frozenset("BA"): ("B", "A")}
        donor, neigh = GR[best[0]]
        out["groove_donor"], out["groove_neighbor"] = donor, neigh
        out["bridges_two_protomers"] = bool(best[1] >= 3)
        ep = designs.get(did, {}).get("epitope_id") if designs else None
        if ep in ms.EPITOPES:
            e = ms.mouse_hotspots(ms.EPITOPES[ep]) if sp == "mouse" else ms.EPITOPES[ep]
            hot = {donor: e["donor"], neigh: e["neighbor"]}
            bxyz = np.array([a_.pos.tolist() for r_ in model["Z"] for a_ in r_ if a_.element.name != "H"])
            nh = 0
            for oc, ids in hot.items():
                for rid in ids:
                    res = [r_ for r_ in model[oc] if r_.seqid.num == rid]
                    d = float(np.min(np.linalg.norm(bxyz[:, None] - np.array([a_.pos.tolist() for a_ in res[0]])[None], axis=2))) if res else float("nan")
                    out[f"d_{oc}{rid}"] = round(d, 2); nh += int(d == d and d <= 4.5)
            out["n_hotspots_contacted"] = nh
        out["cif"] = os.path.relpath(cif, PROJ)
        rows.append(out)
    if not rows:
        raise SystemExit("no predictions found")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp_tsv = a.out + f".tmp{os.getpid()}"
    with open(tmp_tsv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(rows)
    os.replace(tmp_tsv, a.out)
    print(f"wrote {a.out}: {len(rows)} predictions")
    # aggregate over models per (design, species, mode)
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["design_id"], r["species"], r["mode"])].append(r)
    aggcols = ["design_id", "species", "mode", "n_models", "iptm_mean", "iptm_max", "ptm_mean", "binder_plddt_median_mean", "ipsae_binder_to_target_mean", "ipsae_binder_to_target_max",
               "interface_pae_median_mean", "target_ca_rmsd_vs_prepared_max", "groove_pair_modal", "n_hotspots_contacted_mean"]
    agg_path = a.out[:-4] + "_agg.tsv" if a.out.endswith(".tsv") else a.out + "_agg.tsv"
    agg_tmp = agg_path + f".tmp{os.getpid()}"
    with open(agg_tmp, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(aggcols)
        for (did, sp, mode), rs in sorted(g.items()):
            def mean(k):
                v = [x[k] for x in rs if x.get(k) not in (None, "")]
                return round(float(np.mean(v)), 4) if v else ""
            def mx(k):
                v = [x[k] for x in rs if x.get(k) not in (None, "")]
                return round(float(np.max(v)), 4) if v else ""
            gp = collections.Counter(x["groove_pair"] for x in rs).most_common(1)[0][0]
            w.writerow([did, sp, mode, len(rs), mean("iptm"), mx("iptm"), mean("ptm"), mean("binder_plddt_median"), mean("ipsae_binder_to_target"), mx("ipsae_binder_to_target"),
                        mean("interface_pae_median"), mx("target_ca_rmsd_vs_prepared"), gp, mean("n_hotspots_contacted")])
    os.replace(agg_tmp, agg_path)
    print(f"wrote {agg_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--designs", required=True); p.add_argument("--outdir", required=True)
    p.add_argument("--species", default="human,mouse"); p.add_argument("--modes", default="fused_template")
    p.add_argument("--models", default="model_1_multimer_v3,model_2_multimer_v3"); p.add_argument("--recycles", type=int, default=3)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--limit", type=int, default=0); p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--template-pdb", default="", help="alternative target template per species, 'human=/a.pdb;mouse=/b.pdb' (default: targets/prepared/<species>_trimer.pdb)")
    p.add_argument("--msa", default="", help="target-side MSA per species, 'human=/h.a3m;mouse=/m.a3m' (fused_template mode only; the binder never gets an MSA)")
    m = sub.add_parser("metrics")
    m.add_argument("--outdir", required=True); m.add_argument("--designs", default=""); m.add_argument("--out", required=True)
    a = ap.parse_args()
    for mode in getattr(a, "modes", "fused_template").split(","):
        assert mode in MODES, mode
    predict_stage(a) if a.cmd == "predict" else metrics_stage(a)


if __name__ == "__main__":
    main()
