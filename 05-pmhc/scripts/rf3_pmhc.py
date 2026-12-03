#!/usr/bin/env python3
"""RoseTTAFold3 (RosettaCommons Foundry, shared read-only env GLP1R/envs/foundry) for pMHC -- independent predictor family for B-06.
LICENCE CAVEAT recorded by the earlier project: RF3/RFD3 weights carry no stated licence -> RF3 output is used as COMPUTATIONAL EVIDENCE ONLY, never as a design source.

    rf3_pmhc.py make     --out DIR --kind calibrate                         write DIR/inputs.json (pMHC alone, G12D/WT, 3 template modes)
    rf3_pmhc.py make     --out DIR --kind binders --binders b.tsv --states G12D WT NOPEP --template-mode none hla_b2m
    rf3_pmhc.py collect  --out DIR [--kind calibrate|binders]               parse rf3 outputs -> DIR/rf3_models.tsv (peptide RMSD / PAE / chain-pair metrics)
Run `rf3 fold inputs=DIR/inputs.json out_dir=DIR/rf3_out ckpt_path=<ckpt> seed=S diffusion_batch_size=K ...` in a GPU job (see slurm/gpu_task.sbatch).
HLA is used as construct residues 1-275 in ALL modes (the part with coordinates / the part BoltzGen designed against); beta2m 99; peptide 10.
Template modes: none (sequences only) | hla_b2m (HLA+b2m coordinates of NOPEP_7OW6_c1, peptide and binder free) | state_full (calibration only: HLA+b2m+peptide of the crystal state).
"""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
man = json.loads((ROOT / "data/processed/target_manifest.json").read_text())["assay_construct"]
HLA, B2M = man["HLA"]["sequence"][:275], man["B2M"]["sequence"]
PEP = {"G12D": man["PEPTIDE_G12D"]["sequence"], "WT": man["PEPTIDE_WT"]["sequence"]}
ST = ROOT / "data/processed/structures"
CRYST = {"G12D": "G12D_7OW6_c1", "WT": "WT_7OW5_c1"}


ENT_IDS = {"HLA": "1", "B2M": "2", "PEPTIDE": "3"}


def rf3_cif(stem, tdir):
    """RF3's CIF reader (atomworks) needs integer entity ids; the processed states name entities HLA/B2M/PEPTIDE (first F4 attempt: ValueError int('HLA')).
    Write a DERIVED copy with ids 1/2/3 under the run directory (data/processed is never modified); coordinates, chain ids and numbering are identical."""
    tdir = Path(tdir); tdir.mkdir(parents=True, exist_ok=True); dst = tdir / f"{stem}.cif"
    if not dst.exists():
        tx = (ST / f"{stem}.cif").read_text()
        for k, v in ENT_IDS.items(): tx = re.sub(rf"(?<![A-Za-z0-9_]){k}(?![A-Za-z0-9_])", v, tx)
        dst.write_text(tx)
    return str(dst)


def trimmed_msa(chain, n, mdir):
    """ColabFold A3M (data/processed/msa) cut to the first n query columns so it matches the modelled construct (HLA 1-275). Lower-case insertions are kept only up to column n."""
    mdir = Path(mdir); mdir.mkdir(parents=True, exist_ok=True); dst = mdir / f"{chain}_{n}.a3m"
    if dst.exists(): return str(dst)
    out, hdr = [], None
    for ln in (ROOT / f"data/processed/msa/{chain}.a3m").read_text().splitlines():
        if ln.startswith(">"): hdr = ln; continue
        col, keep = 0, []
        for ch in ln:
            if ch.islower():
                if col < n: keep.append(ch)
                continue
            if col >= n: break
            keep.append(ch); col += 1
        sq = "".join(keep)
        if sq.replace("-", "") == "" : continue          # nothing aligned inside the cut
        out += [hdr, sq]
    dst.write_text("\n".join(out) + "\n"); return str(dst)


def entry(name, state, mode, binder=None, tdir=None):
    comps, tsel = [], None
    if mode in ("msa", "msa_hla_b2m"):
        md = Path(tdir).parent / "msa"; mh, mb = trimmed_msa("HLA", len(HLA), md), trimmed_msa("B2M", len(B2M), md)
        if mode == "msa":
            comps = [{"seq": HLA, "chain_id": "A", "msa_path": mh}, {"seq": B2M, "chain_id": "B", "msa_path": mb}]
        else:
            comps = [{"path": rf3_cif("NOPEP_7OW6_c1", tdir), "msa_paths": {"A": mh, "B": mb}}]; tsel = ["A", "B"]
        if state != "NOPEP": comps.append({"seq": PEP[state], "chain_id": "C"})
    elif mode == "none":
        comps = [{"seq": HLA, "chain_id": "A"}, {"seq": B2M, "chain_id": "B"}]
        if state != "NOPEP": comps.append({"seq": PEP[state], "chain_id": "C"})
    elif mode == "hla_b2m":
        comps = [{"path": rf3_cif("NOPEP_7OW6_c1", tdir)}]; tsel = ["A", "B"]
        if state != "NOPEP": comps.append({"seq": PEP[state], "chain_id": "C"})
    elif mode == "state_full":
        comps = [{"path": rf3_cif(CRYST[state], tdir)}]; tsel = ["A", "B", "C"]
    else: raise SystemExit(f"unknown mode {mode}")
    if binder: comps.append({"seq": binder, "chain_id": "D"})
    e = {"name": name, "components": comps}
    if tsel: e["template_selection"] = tsel
    return e


def cmd_make(a):
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); es, meta = [], []   # absolute: RF3/RFD3 run from other working directories
    if a.kind == "calibrate":
        for st in ("G12D", "WT"):
            for mode in a.template_mode if a.template_mode != ["none"] else ("none", "hla_b2m", "state_full"):
                n = f"pMHC__{st}__{mode}"; es.append(entry(n, st, mode, tdir=out / "templates")); meta.append(dict(name=n, binder="pMHC", state=st, template_mode=mode))
    else:
        for r in csv.DictReader(open(a.binders), delimiter="\t"):
            for st in a.states:
                for mode in a.template_mode:
                    n = f"{r['name']}__{st}__{mode}"; es.append(entry(n, st, mode, r["sequence"].strip().upper(), tdir=out / "templates")); meta.append(dict(name=n, binder=r["name"], state=st, template_mode=mode))
    (out / "inputs.json").write_text(json.dumps(es, indent=1)); (out / "inputs_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(es)} entries -> {out/'inputs.json'}")


def cmd_collect(a):
    import gemmi
    sys.path.insert(0, str(ROOT / "scripts")); import pmhc_checks as C, analyze_complex as AC
    out = Path(a.out); meta = {m["name"]: m for m in json.loads((out / "inputs_meta.json").read_text())}; rows = []
    def xyz(at): return np.array([at.pos.x, at.pos.y, at.pos.z])
    for sj in sorted((out / "rf3_out").rglob("*_summary_confidences.json")):
        mm = re.match(r"(.+)_seed-(\d+)_sample-(\d+)_summary_confidences\.json$", sj.name)
        if not mm: continue
        name, seed, sample = mm.group(1), int(mm.group(2)), int(mm.group(3)); base = sj.name[: -len("_summary_confidences.json")]
        cif = next(iter(sorted(sj.parent.glob(base + "_model.cif*"))), None); conf = sj.with_name(base + "_confidences.json")
        row = dict(**meta.get(name, dict(name=name)), seed=seed, sample=sample, status="ok", structure_file=str(cif) if cif else "")
        try:
            s = json.loads(sj.read_text()); row.update({f"rf3_{k}": s.get(k) for k in ("ptm", "iptm", "ranking_score", "has_clash", "overall_plddt")})
            st = gemmi.read_structure(str(cif)); m = st[0]
            seqs = {c.name: "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in c) for c in m}
            ident = C.identify_roles(seqs) if meta[name]["binder"] != "pMHC" else None
            if ident is None:                                              # pMHC alone: roles from sequence identity / length
                roles = {}
                for c, q in seqs.items():
                    roles["PEPTIDE" if len(q) == 10 else ("B2M" if len(q) < 110 else "HLA")] = c
            else: roles = {v: k for k, v in ident.items()}
            state = meta[name]["state"]; ref = C.PROC / "structures" / f"{CRYST.get(state, 'G12D_7OW6_c1')}.cif"
            rs = gemmi.read_structure(str(ref))[0]; rh = {r.seqid.num: xyz(r.find_atom("CA", "*")) for r in rs["A"] if r.seqid.num <= 180 and r.find_atom("CA", "*")}
            hla = {i + 1: r for i, r in enumerate(m[roles["HLA"]])}; ids = [i for i in range(1, 181) if i in rh and i in hla and hla[i].find_atom("CA", "*")]
            P = np.array([xyz(hla[i].find_atom("CA", "*")) for i in ids]); Q = np.array([rh[i] for i in ids]); pc, qc = P.mean(0), Q.mean(0)
            U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
            row["hla_fit_rmsd"] = round(float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean())), 2)
            if "PEPTIDE" in roles:
                pep = list(m[roles["PEPTIDE"]]); rp = {r.seqid.num: xyz(r.find_atom("CA", "*")) for r in rs["C"]}
                dd = np.array([np.linalg.norm((xyz(r.find_atom("CA", "*")) - pc) @ R.T + qc - rp[i + 1]) for i, r in enumerate(pep)])
                row["pep_ca_rmsd_all"] = round(float(np.sqrt((dd ** 2).mean())), 2); row["pep_ca_rmsd_centre4_8"] = round(float(np.sqrt((dd[3:8] ** 2).mean())), 2)
            c = json.loads(conf.read_text()); pae = np.array(c["pae"], float); tc = np.array([re.sub(r"_\d+$", "", str(x)) for x in c["token_chain_ids"]])
            blk = lambda x, y: float(pae[np.ix_(tc == roles[x], tc == roles[y])].mean())
            if "PEPTIDE" in roles: row["pae_hla_pep"] = round((blk("HLA", "PEPTIDE") + blk("PEPTIDE", "HLA")) / 2, 1)
            row["pae_hla_b2m"] = round((blk("HLA", "B2M") + blk("B2M", "HLA")) / 2, 1)
            if ident is not None:                                           # binder complexes: RF3 has no per-pair ipTM -> inter-chain PAE blocks + contacts of the predicted structure
                bch = roles["BINDER"]
                for r_ in ("HLA", "B2M", "PEPTIDE"):
                    if r_ in roles: row[f"pae_binder_{r_}"] = round((blk("BINDER", r_) + blk(r_, "BINDER")) / 2, 1)
                g = AC.analyze(Path(cif), None, None, bch, {c_: x for c_, x in ident.items() if x != "BINDER"})
                for k in ("contact_pairs_HLA", "contact_pairs_B2M", "contact_pairs_PEPTIDE", "dSASA_binder_PEPTIDE", "pos6_min_dist_sidechain", "binder_contacts_pos6_sidechain", "binder_plddt_mean"): row[k] = g.get(k)
        except Exception as e:
            row.update(status="analysis_failed", failure_reason=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows); d.to_csv(out / "rf3_models.tsv", sep="\t", index=False); pd.set_option("display.width", 220)
    if (d.get("binder", pd.Series(["pMHC"])) != "pMHC").any():
        cols = [c_ for c_ in ("rf3_iptm", "rf3_ranking_score", "pep_ca_rmsd_all", "pae_binder_HLA", "pae_binder_B2M", "pae_binder_PEPTIDE", "contact_pairs_HLA", "contact_pairs_B2M", "contact_pairs_PEPTIDE", "binder_plddt_mean") if c_ in d]
        sm = d[d.status == "ok"].groupby(["binder", "state", "template_mode"])[cols].median().round(2); sm["n_models"] = d[d.status == "ok"].groupby(["binder", "state", "template_mode"]).size()
        sm.reset_index().to_csv(out / "rf3_binder_summary.tsv", sep="\t", index=False); print(sm.to_string()); print("failed:", int((d.status != "ok").sum()))
    else: print(d.drop(columns=["structure_file"], errors="ignore").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "collect"]); ap.add_argument("--out", required=True); ap.add_argument("--kind", default="calibrate", choices=["calibrate", "binders"])
    ap.add_argument("--binders"); ap.add_argument("--states", nargs="+", default=["G12D", "WT", "NOPEP"]); ap.add_argument("--template-mode", nargs="+", default=["none"])
    a = ap.parse_args(); (cmd_make if a.cmd == "make" else cmd_collect)(a)
