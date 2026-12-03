#!/usr/bin/env python3
"""Docking calibration of a predictor on KNOWN pMHC-binder crystal structures: the high-affinity KRAS-G12D TCR bound to HLA-A*11:01 (7OW6, G12D peptide) and to the WT peptide (7OW5).
The TCR is used ONLY as a calibration / positive control here (campaign rule: TCRs are never starting points for design and never submitted).

    tcr_calibration.py make  --out DIR [--template-mode msa msa_hla_b2m]       RF3 inputs: pMHC (+ColabFold MSAs) + TCR alpha + TCR beta as two single-sequence chains
    tcr_calibration.py score --out DIR                                          DIR/tcr_calibration.tsv (per model) + DIR/tcr_calibration_summary.tsv (median per state/mode)
    tcr_calibration.py make-boltz2 --out DIR [--template-mode none hla_b2m_common] [--seeds 1 2] [--diffusion-samples 3]
                                                                                 Boltz-2 inputs/manifest in the format of boltz2_predict_pmhc.py (run it with that script / launch_boltz2_screen.sh; chain D/E = TCR alpha/beta)
    tcr_calibration.py score-boltz2 --out DIR                                   same metrics for Boltz-2 models (DIR/boltz2 run directory)
Metrics (all from the model vs the crystal, chains matched by SEQUENCE, never by letter): HLA platform CA fit (res 1-180); peptide CA RMSD after that fit; TCR CA RMSD after the same
platform fit (receptor-fixed ligand RMSD, 'L-RMSD'); native-contact recovery f_nat (residue pairs with any heavy-atom distance < 5 A, TCR-peptide and TCR-HLA separately); centre-of-mass shift of the TCR.
"""
import argparse, difflib, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
REF = {"G12D": ("7OW6", "G12D"), "WT": ("7OW5", "WT")}


def entity_seqs(pid):
    import gemmi
    st = gemmi.read_structure(str(ROOT / f"data/raw/structures/{pid}.cif")); st.setup_entities(); out = {}
    for e in st.entities:
        if e.entity_type.name != "Polymer": continue
        seq = "".join(gemmi.find_tabulated_residue(x).one_letter_code.upper() for x in e.full_sequence); out[e.subchains[0]] = seq
    return out   # {'A': HLA, 'B': b2m, 'C': peptide, 'D': TCR alpha, 'E': TCR beta}


def cmd_make(a):
    import rf3_pmhc as R
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); es, meta = [], []
    for st in ("G12D", "WT"):
        sq = entity_seqs(REF[st][0])
        for mode in a.template_mode:
            n = f"TCR__{st}__{mode}"; e = R.entry(n, st, mode, tdir=out / "templates")
            e["components"] += [{"seq": sq["D"], "chain_id": "D"}, {"seq": sq["E"], "chain_id": "E"}]
            es.append(e); meta.append(dict(name=n, binder="TCR", state=st, template_mode=mode, tcr_alpha_len=len(sq["D"]), tcr_beta_len=len(sq["E"])))
    (out / "inputs.json").write_text(json.dumps(es, indent=1)); (out / "inputs_meta.json").write_text(json.dumps(meta, indent=1)); print(f"wrote {len(es)} entries -> {out/'inputs.json'}")


def one(chain):
    import gemmi
    return "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() if gemmi.find_tabulated_residue(r.name) else "X" for r in chain)


def match_chains(ref_m, mod_m):
    """model chain -> reference chain by best sequence similarity (a chain is assigned at most once)."""
    sims = []
    for mc in mod_m:
        for rc in ref_m:
            if rc.name in ("F", "G", "H", "I", "J", "K", "L"): continue
            q = difflib.SequenceMatcher(None, one(mc), one(rc), autojunk=False).ratio() if min(len(mc), len(rc)) else 0.0; sims.append((q, mc.name, rc.name))
    out, used_m, used_r = {}, set(), set()
    for q, mn, rn in sorted(sims, reverse=True):
        if q < 0.6 or mn in used_m or rn in used_r: continue
        out[mn] = rn; used_m.add(mn); used_r.add(rn)
    return out


def res_map(ref_chain, mod_chain):
    """index-matched residue pairs (ref residue, model residue) from the matching blocks of the two one-letter sequences."""
    rs, ms = one(ref_chain), one(mod_chain); sm = difflib.SequenceMatcher(None, rs, ms, autojunk=False); pairs = []
    for b in sm.get_matching_blocks():
        for k in range(b.size): pairs.append((ref_chain[b.a + k], mod_chain[b.b + k], b.b + k + 1))
    return pairs


def ca(r):
    at = r.find_atom("CA", "*"); return None if at is None else np.array(at.pos.tolist())


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, pc, qc    # x' = (x - pc) @ R.T + qc maps P onto Q


def contacts(model, chains_a, chains_b, cutoff=5.0):
    """set of (resA_key, resB_key) with any heavy-atom distance < cutoff; keys = (chain, residue index in that chain)."""
    import gemmi
    ns = gemmi.NeighborSearch(model, gemmi.UnitCell(), 6).populate(include_h=False); out = set()
    for ch in model:
        if ch.name not in chains_a: continue
        for i, r in enumerate(ch):
            for at in r:
                for mk in ns.find_atoms(at.pos, "\0", radius=cutoff):
                    cra = mk.to_cra(model)
                    if cra.chain.name in chains_b: out.add(((ch.name, i), (cra.chain.name, cra.chain.index_in_residue if False else [x.seqid.num for x in cra.chain].index(cra.residue.seqid.num))))
    return out


def score_model(ref_path, mod_path, state):
    import gemmi
    ref = gemmi.read_structure(str(ref_path)); ref.setup_entities(); rm = ref[0]; mod = gemmi.read_structure(str(mod_path)); mm = mod[0]
    cm = match_chains(rm, mm); inv = {v: k for k, v in cm.items()}
    need = ("A", "C", "D", "E")
    if any(n not in inv for n in need): return dict(status="chain_match_failed", matched=str(cm))
    # reference-side residue lists for the polymer chains only
    mp = {rc: res_map(rm[rc].get_polymer(), mm[inv[rc]]) for rc in need}
    fit = [(ca(r), ca(m)) for r, m, idx in mp["A"] if idx <= 180 and ca(r) is not None and ca(m) is not None]
    P = np.array([m for _, m in fit]); Q = np.array([r for r, _ in fit]); R, pc, qc = kabsch(P, Q); T = lambda x: (x - pc) @ R.T + qc
    rms = lambda A, B: float(np.sqrt(((A - B) ** 2).sum(1).mean()))
    row = dict(status="ok", hla_fit_rmsd=round(rms(T(P), Q), 2), n_fit=len(fit))
    pe = [(ca(r), ca(m)) for r, m, _ in mp["C"] if ca(r) is not None and ca(m) is not None]; row["pep_ca_rmsd"] = round(rms(T(np.array([m for _, m in pe])), np.array([r for r, _ in pe])), 2)
    for ch, nm in (("D", "alpha"), ("E", "beta")):
        tt = [(ca(r), ca(m)) for r, m, _ in mp[ch] if ca(r) is not None and ca(m) is not None]
        if not tt: continue
        A_ = T(np.array([m for _, m in tt])); B_ = np.array([r for r, _ in tt]); row[f"tcr_{nm}_lrmsd"] = round(rms(A_, B_), 2); row[f"tcr_{nm}_com_shift"] = round(float(np.linalg.norm(A_.mean(0) - B_.mean(0))), 2)
    tcr = [x for x in ("D", "E")]
    # native contacts in the reference and recovery in the model (same residue correspondence)
    import gemmi as g
    def contact_pairs(model, chain_name_map, a_set, b_set):
        ns = g.NeighborSearch(model, g.UnitCell(), 5).populate(include_h=False); pairs = set()
        for ch in model:
            if ch.name not in a_set: continue
            ridx = {r.seqid: i for i, r in enumerate(ch.get_polymer())}
            for r in ch.get_polymer():
                for at in r:
                    for mk in ns.find_atoms(at.pos, "\0", radius=4.5):
                        cra = mk.to_cra(model)
                        if cra.chain.name in b_set and cra.chain.name != ch.name:
                            oc = [x for x in cra.chain.get_polymer()]; oi = next((i for i, x in enumerate(oc) if x.seqid == cra.residue.seqid), None)
                            if oi is not None: pairs.add(((ch.name, ridx[r.seqid]), (cra.chain.name, oi)))
        return pairs
    rc = contact_pairs(rm, None, {"D", "E"}, {"A", "C"}); mc = contact_pairs(mm, None, {inv["D"], inv["E"]}, {inv["A"], inv["C"]})
    # translate reference residue positions to model positions through the sequence maps
    r2m = {rch: {i: mi for i, (_, _, mi) in enumerate(mp[rch])} for rch in mp}
    # map via explicit enumeration: reference polymer index -> model index
    r2m = {}
    for rch in mp:
        d = {}; refpoly = list(rm[rch].get_polymer())
        for r, m, midx in mp[rch]: d[next(i for i, x in enumerate(refpoly) if x.seqid == r.seqid)] = midx - 1
        r2m[rch] = d
    mset = {((a[0], a[1]), (b[0], b[1])) for a, b in mc}
    def rec(sel):
        tot = hit = 0
        for (ach, ai), (bch, bi) in rc:
            if bch not in sel: continue
            tot += 1
            ma = r2m[ach].get(ai); mb = r2m[bch].get(bi)
            if ma is not None and mb is not None and ((inv[ach], ma), (inv[bch], mb)) in mset: hit += 1
        return tot, hit
    for lab, sel in (("pep", {"C"}), ("hla", {"A"}), ("all", {"A", "C"})):
        t, h = rec(sel); row[f"native_contacts_{lab}"] = t; row[f"fnat_{lab}"] = round(h / t, 3) if t else None
    return row


def cmd_score(a):
    import pandas as pd
    out = Path(a.out).resolve(); meta = {m["name"]: m for m in json.loads((out / "inputs_meta.json").read_text())}; rows = []
    for sj in sorted((out / "rf3_out").rglob("*_summary_confidences.json")):
        mm_ = re.match(r"(.+)_seed-(\d+)_sample-(\d+)_summary_confidences\.json$", sj.name)
        if not mm_: continue
        name, seed, sample = mm_.group(1), int(mm_.group(2)), int(mm_.group(3)); base = sj.name[: -len("_summary_confidences.json")]
        cif = next(iter(sorted(sj.parent.glob(base + "_model.cif*"))), None); s = json.loads(sj.read_text()); md = meta[name]
        row = dict(name=name, state=md["state"], template_mode=md["template_mode"], seed=seed, sample=sample, rf3_iptm=s.get("iptm"), rf3_ranking=s.get("ranking_score"))
        try: row.update(score_model(ROOT / f"data/raw/structures/{REF[md['state']][0]}.cif", cif, md["state"]))
        except Exception as e: row.update(status="score_failed", failure_reason=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(out / "tcr_calibration.tsv", sep="\t", index=False)
    num = [c for c in d.columns if c.startswith(("hla_fit", "pep_ca", "tcr_", "fnat", "rf3_"))]
    sm = d[d.status == "ok"].groupby(["state", "template_mode"])[num].median().round(2); sm["n_ok"] = d[d.status == "ok"].groupby(["state", "template_mode"]).size(); sm["n_not_ok"] = d[d.status != "ok"].groupby(["state", "template_mode"]).size()
    sm.reset_index().to_csv(out / "tcr_calibration_summary.tsv", sep="\t", index=False); pd.set_option("display.width", 250); print(sm.to_string()); print("not ok:", int((d.status != "ok").sum()))
    if (d.status != "ok").any(): print(d[d.status != "ok"][["name", "sample", "status", "failure_reason"]].head().to_string())


def cmd_make_boltz2(a):
    import boltz2_predict_pmhc as B, hashlib
    man = json.loads(B.MAN.read_text()); hla, b2m = man["assay_construct"]["HLA"]["sequence"], man["assay_construct"]["B2M"]["sequence"]
    out = Path(a.out).resolve() / "boltz2"; (out / "inputs").mkdir(parents=True, exist_ok=True); msa_dir = ROOT / "data/processed/msa"; items = []
    sha = lambda b: hashlib.sha256(b).hexdigest()
    for st in ("G12D", "WT"):
        sq = entity_seqs(REF[st][0]); pep_key, full = B.STATE_SPEC[st]; pep = man["assay_construct"][pep_key]["sequence"]
        for tm in a.template_mode:
            tpl = [] if tm == "none" else [(str(ROOT / f"data/processed/structures/{B.COMMON_TEMPLATE}.cif"), ["A", "B"])]
            key = f"TCR__{st}__{tm}"
            txt = B.yaml_text(sq["D"], pep, tpl, None, msa_dir, hla, b2m) .replace("templates:", f"  - protein:\n      id: E\n      sequence: {sq['E']}\n      msa: empty\ntemplates:", 1) if tpl else \
                  B.yaml_text(sq["D"], pep, tpl, None, msa_dir, hla, b2m) + f"  - protein:\n      id: E\n      sequence: {sq['E']}\n      msa: empty\n"
            (out / "inputs" / f"{key}.yaml").write_text(txt)
            items.append(dict(key=key, binder="TCR", binder_sha256=sha((sq["D"] + "/" + sq["E"]).encode()), state=st, template_mode=tm, input_sha256=sha(txt.encode()), template_files={Path(c).name: sha(Path(c).read_bytes()) for c, _ in tpl}))
    m = dict(created_utc=B.utc(), seeds=a.seeds, diffusion_samples=a.diffusion_samples, recycling_steps=3, sampling_steps=200, template_force=None, no_kernels=True, boltz_cache=__import__("os").environ.get("BOLTZ2_CACHE", ""),
             msa_sha256={k: sha((msa_dir / f"{k}.a3m").read_bytes()) for k in ("HLA", "B2M")}, items=items, note="TCR alpha=chain D, beta=chain E; TCR calibration control only")
    (out / "manifest.json").write_text(json.dumps(m, indent=1)); print(f"wrote {len(items)} inputs -> {out}")


def cmd_score_boltz2(a):
    import pandas as pd, pmhc_checks as C
    out = Path(a.out).resolve(); bd = out / "boltz2"; m = json.loads((bd / "manifest.json").read_text()); rows = []
    for it in m["items"]:
        for seed in m["seeds"]:
            pdir = C.boltz_pred_dir(bd, seed, it["key"])
            for i in range(m["diffusion_samples"]):
                cif = pdir / f"{it['key']}_model_{i}.cif"; cj = pdir / f"confidence_{it['key']}_model_{i}.json"
                row = dict(name=it["key"], state=it["state"], template_mode=it["template_mode"], seed=seed, sample=i)
                if not (cif.exists() and cj.exists()): row.update(status="missing"); rows.append(row); continue
                c = json.loads(cj.read_text()); row.update(rf3_iptm=c.get("iptm"), rf3_ranking=c.get("confidence_score"))
                try: row.update(score_model(ROOT / f"data/raw/structures/{REF[it['state']][0]}.cif", cif, it["state"]))
                except Exception as e: row.update(status="score_failed", failure_reason=f"{type(e).__name__}: {str(e)[:200]}")
                rows.append(row)
    d = pd.DataFrame(rows).rename(columns={"rf3_iptm": "iptm", "rf3_ranking": "confidence_score"}); d.to_csv(out / "tcr_calibration_boltz2.tsv", sep="\t", index=False)
    num = [c for c in d.columns if c.startswith(("hla_fit", "pep_ca", "tcr_", "fnat", "iptm", "confidence"))]
    ok = d[d.status == "ok"]; sm = ok.groupby(["state", "template_mode"])[num].median().round(2); sm["n_ok"] = ok.groupby(["state", "template_mode"]).size(); sm["n_not_ok"] = d[d.status != "ok"].groupby(["state", "template_mode"]).size()
    sm.reset_index().to_csv(out / "tcr_calibration_boltz2_summary.tsv", sep="\t", index=False); pd.set_option("display.width", 250); print(sm.to_string()); print("not ok:", int((d.status != "ok").sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["make", "score", "make-boltz2", "score-boltz2"]); ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2]); ap.add_argument("--diffusion-samples", type=int, default=3); ap.add_argument("--out", required=True); ap.add_argument("--template-mode", nargs="+", default=None)
    a = ap.parse_args()
    if a.template_mode is None: a.template_mode = ["none", "hla_b2m_common"] if a.cmd.endswith("boltz2") else ["msa", "msa_hla_b2m"]
    {"make": cmd_make, "score": cmd_score, "make-boltz2": cmd_make_boltz2, "score-boltz2": cmd_score_boltz2}[a.cmd](a)
