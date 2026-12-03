#!/usr/bin/env python
"""Collect BindCraft2 (BC2) campaign outputs into tables/bc2_designs.tsv (one row per BC2-ACCEPTED design) with an INDEPENDENT audit of every
accepted complex (BC2's hotspot filter is a soft/optional requirement in the design loss; EGFR lesson: 59.5 % of accepted EGFR designs had
Hotspot_Contact_Fraction 0).  Nothing is copied by hand: every number comes from the BC2 CSV/CIF files or from the audit code below.

Inputs  : designs_raw/bc2_<epitope>_<crop>_<variant>_<rep>/{campaign_metadata.json, 1_Trajectories/!_Trajectories.csv, 2_Refolded/!_Refolded.csv,
          3_Ranked/!_Ranked.csv, 3_Ranked/<design>_<target>.cif, 1_Trajectories/<name>/<name>_trajectory_<target>.cif, job_history.tsv}
          configs/bc2/provenance.json (epitope, crop, hotspots and crop-exposed residues per species; written by make_config.py)
Outputs : tables/bc2_designs.tsv        one row per accepted design (design_id = tnf_ + sha256(sequence)[:12], registered via scripts/pilot/registry.py)
          tables/bc2_campaigns.tsv      one row per campaign folder: trajectories, termination stages, scored/passed/accepted candidates, filters that
                                        rejected candidates, seconds per trajectory (BC2 'Timing' column), accepted per trajectory
          tables/bc2_jobs.tsv           one row per Slurm job of the BC2 campaigns (sacct: elapsed, GPU type, GPU-hours, MaxRSS, state)
          designs_raw/bc2_collected/<design_id>/{human.cif, mouse.cif, meta.json}   accepted complexes (BC2 predictions; chain A,B,(C) = TNF protomers, last chain = binder)
Flags   : --register (write designs into tables/designs_registry.tsv through registry.register), --no-copy, --include-smoke, --root, --out
Audit definitions (thresholds are constants below and are written into every row's columns, never hidden):
  hotspot contact   = min heavy-atom distance binder - hotspot residue (the species' own numbering; same residues in both species): <= 4.0 A (BC2's own contact
                      definition) and <= 4.5 A (project convention, scripts/pilot/parse_boltz.py)
  audit_hotspots    = in BOTH species >= HOT_MIN of the 4 hotspots within 4.5 A AND at least one hotspot hit on EACH of the two protomers that carry hotspots
  audit_groove      = in BOTH species the protomer pair with most binder contacts is the designed groove pair (A,B) and bridges (>= BRIDGE_MIN contacted residues on each)
  accept_final      = bc2_accepted AND audit_hotspots AND audit_groove AND pass_seq (no sequence-QC error flag)
  frac_crop_artifact = fraction of contacted target residues (4.5 A) that are residues made artificially exposed by the crop (informational; crops only)
"""
import argparse, collections, csv, glob, hashlib, json, os, re, shutil, subprocess, sys
import numpy as np
import pandas as pd
import gemmi

PROJ = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pilot"))
sys.path.insert(0, os.path.join(PROJ, "scripts"))
import registry
import trimer_metrics as tm
import seqflags

HOT_MIN = 2           # of 4 hotspots (4.5 A) per species
BRIDGE_MIN = 3        # contacted target residues (4.5 A) on each protomer of the groove
DESIGNED_GROOVE = frozenset("AB")
SPECIES_ORDER = (("human", "hTNF"), ("mouse", "mTNF"))
METRIC_COLS = [("i_pTM", "iptm"), ("pLDDT", "plddt"), ("pTM", "ptm"), ("i_pAE", "ipae"), ("Target_pLDDT", "target_plddt"), ("Interface_Residues", "interface_residues"),
               ("Hotspot_Contact_Fraction", "hotspot_frac_bc2"), ("Interface_BuriedArea", "buried_area"), ("Binder_RMSD", "binder_rmsd_free_vs_bound"),
               ("Receptor_Chains_Contacted", "receptor_chains_contacted"), ("Epitope_Residues_Contacted", "epitope_residues_contacted")]
SINGLE_COLS = [("i_pDAE", "ipdae"), ("Unbound_Binder_pLDDT", "unbound_binder_plddt"), ("Binder_pI", "bc2_pI"), ("Binder_Net_Charge", "bc2_net_charge_7p4"),
               ("Binder_Helix_Fraction", "helix_frac"), ("Binder_BetaSheet_Fraction", "sheet_frac"), ("Binder_Loop_Fraction", "loop_frac")]


def utc():
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------------------------------------ helpers
def split_cell(val, n):
    """BC2 multi-target cells hold one reading per target separated by ';' (order = 'targets' column); a single value applies to all targets."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
        return [None] * n
    parts = str(val).split(";")
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except ValueError:
            out.append(None)
    if len(out) == 1:
        out = out * n
    return (out + [None] * n)[:n]


def parse_hotspots(s):
    d = collections.defaultdict(list)
    for tok in s.split(","):
        tok = tok.strip()
        m = re.fullmatch(r"([A-Za-z])(\d+)", tok)
        assert m, f"cannot parse hotspot token {tok!r}"
        d[m.group(1)].append(int(m.group(2)))
    return dict(d)


def read_model(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return st[0]


def chain_ca(chain):
    return {r.seqid.num: np.array(r.find_atom("CA", "*").pos.tolist()) for r in chain if r.find_atom("CA", "*") is not None}


def chain_seq(chain):
    return gemmi.one_letter_code([r.name for r in chain])


def residue_heavy_xyz(chain, num):
    for r in chain:
        if r.seqid.num == num:
            return np.array([a.pos.tolist() for a in r if a.element.name != "H"])
    return None


def audit_complex(cif, target_letters, binder_letter, hotspots, not_binding, binder_seq=None):
    """Independent contact audit of ONE predicted complex (one species).  target_letters: chain letters of the TNF protomers in the written file."""
    model = read_model(cif)
    names = [c.name for c in model]
    out = dict(chains="".join(names))
    missing = [c for c in list(target_letters) + [binder_letter] if c not in names]
    if missing:
        out["audit_error"] = f"chains {missing} not in {names}"
        return out
    out["binder_len_in_cif"] = len(model[binder_letter])
    out["seq_match"] = (binder_seq is None) or (chain_seq(model[binder_letter]) == binder_seq)
    bxyz = np.array([a.pos.tolist() for r in model[binder_letter] for a in r if a.element.name != "H" and not tm.is_placeholder(a)])
    d_min = {}
    for ch, ids in hotspots.items():
        for rid in ids:
            x = residue_heavy_xyz(model[ch], rid) if ch in names else None
            d_min[(ch, rid)] = float("nan") if x is None else float(np.min(np.linalg.norm(bxyz[:, None] - x[None], axis=2)))
    for (ch, rid), d in d_min.items():
        out[f"d_{ch}{rid}"] = None if d != d else round(d, 2)
    ok = [d for d in d_min.values() if d == d]
    out["n_hot"] = len(d_min)
    out["n_hot_4A"] = int(sum(d <= 4.0 for d in ok))
    out["n_hot_4p5"] = int(sum(d <= 4.5 for d in ok))
    out["hot_by_chain_4p5"] = ";".join(f"{ch}:{sum(1 for (c, r), d in d_min.items() if c == ch and d == d and d <= 4.5)}/{len(ids)}" for ch, ids in sorted(hotspots.items()))
    out["hot_each_protomer"] = bool(all(any(d_min[(ch, r)] <= 4.5 for r in ids if d_min[(ch, r)] == d_min[(ch, r)]) for ch, ids in hotspots.items()))
    tl = tuple(target_letters)
    cc = tm.contacts_per_chain(model, binder_letter, tl)
    for c in tl:
        out[f"contacts_{c}"] = cc[c]["n_target_residues"]
    pairs = [(frozenset((x, y)), min(cc[x]["n_target_residues"], cc[y]["n_target_residues"])) for x in tl for y in tl if x < y]
    best = max(pairs, key=lambda v: v[1]) if pairs else (frozenset(tl), cc[tl[0]]["n_target_residues"])      # single-protomer target (unit tests on non-TNF files)
    out["groove_pair"] = "".join(sorted(best[0])); out["groove_min_contacts"] = best[1]
    out["bridges_two_protomers"] = bool(best[1] >= BRIDGE_MIN)
    allres = sum(cc[c]["n_target_residues"] for c in tl)
    nart = sum(len(set(cc[c]["residues"]) & set(not_binding.get(c, []))) for c in tl)
    out["n_crop_artifact_contacts"] = int(nart)
    out["frac_crop_artifact"] = round(nart / allres, 3) if allres else None
    return out


def rmsd_to_trajectory(final_cif, traj_cif, target_letters, binder_letter):
    """binder CA RMSD between the accepted (MPNN-redesigned, re-predicted) complex and the pre-MPNN hallucinated trajectory fold:
    (a) after superposing the TARGET CAs (residue numbers common to both files), (b) after superposing the binder alone (fold preservation)."""
    if not os.path.exists(traj_cif):
        return None, None
    a, b = read_model(final_cif), read_model(traj_cif)
    P, Q = [], []
    for c in target_letters:
        if c not in [x.name for x in a] or c not in [x.name for x in b]:
            return None, None
        ca, cb = chain_ca(a[c]), chain_ca(b[c])
        for n in sorted(set(ca) & set(cb)):
            P.append(ca[n]); Q.append(cb[n])
    ba = np.array(list(chain_ca(a[binder_letter]).values())); bb = np.array(list(chain_ca(b[binder_letter]).values()))
    if len(ba) != len(bb) or len(P) < 10:
        return None, None
    R, t = tm.kabsch(np.array(P), np.array(Q))
    r_target_aligned = float(np.sqrt(np.mean(np.sum(((ba @ R + t) - bb) ** 2, axis=1))))
    R2, t2 = tm.kabsch(ba, bb)
    r_binder_aligned = float(np.sqrt(np.mean(np.sum(((ba @ R2 + t2) - bb) ** 2, axis=1))))
    return round(r_target_aligned, 2), round(r_binder_aligned, 2)


def campaign_provenance(folder):
    meta = json.load(open(os.path.join(folder, "campaign_metadata.json")))
    sp = meta.get("settings_path", "")
    prov_all = json.load(open(os.path.join(PROJ, "configs", "bc2", "provenance.json")))
    prov = prov_all.get(os.path.basename(sp))
    name = os.path.basename(folder.rstrip("/"))
    m = re.fullmatch(r"bc2_(E\d_[a-z]+)_([a-z0-9]+)_([a-z]+)_(.+)", name)
    assert prov is not None or m, f"no provenance for {folder}"
    if prov is None:
        prov = dict(epitope=m.group(1), crop=m.group(2), variant=m.group(3), rep=m.group(4), targets={})
    return meta, prov


def table_or_empty(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False) if os.path.exists(path) else pd.DataFrame()


# ------------------------------------------------------------------------------------------------ main
def collect(a):
    root = os.path.join(PROJ, "designs_raw")
    folders = sorted(d for d in glob.glob(os.path.join(root, "bc2_*")) if os.path.isdir(d) and not d.endswith("bc2_collected"))
    if not a.include_smoke:
        folders = [f for f in folders if "smk" not in os.path.basename(f)]
    rows, camp_rows, seen = [], [], {}
    for folder in folders:
        name = os.path.basename(folder)
        if not os.path.exists(os.path.join(folder, "campaign_metadata.json")):
            continue
        meta, prov = campaign_provenance(folder)
        settings = meta["settings"]
        targets = settings["targets"]
        tnames = [t["name"] for t in targets]
        assert tnames == [t for _, t in SPECIES_ORDER], tnames
        tchains = [t["chains"].replace(" ", "").split(",") for t in targets]
        hot = [parse_hotspots(t["hotspots"]) for t in targets]
        notb = []
        for sp in ("human", "mouse"):
            nb = (prov.get("targets", {}).get(sp, {}) or {}).get("not_binding", {}) or {}
            notb.append({k: v for k, v in nb.items()})
        # BC2 writes the target protomers as letters A,B,C in the order of the config 'chains' string and the binder last
        letters = [CH[: len(tc)] for tc, CH in zip(tchains, ["ABC", "ABC"])]
        traj = table_or_empty(os.path.join(folder, "1_Trajectories", "!_Trajectories.csv"))
        refo = table_or_empty(os.path.join(folder, "2_Refolded", "!_Refolded.csv"))
        rank = table_or_empty(os.path.join(folder, "3_Ranked", "!_Ranked.csv"))
        # ---- campaign statistics
        secs = []
        for t in traj.get("Timing", []):
            m = re.search(r"design=([0-9.]+)", t)
            if m:
                secs.append(float(m.group(1)))
        term = collections.Counter(traj["terminated"].replace("", "completed")) if len(traj) else collections.Counter()
        failed = collections.Counter()
        if len(refo) and "failed_filters" in refo:
            for s in refo["failed_filters"]:
                for f in str(s).split(","):
                    f = f.strip()
                    if f:
                        failed[f] += 1
        passed = int((refo["outcome"] == "passed").sum()) if len(refo) and "outcome" in refo else 0
        camp_rows.append(dict(campaign=name, epitope=prov["epitope"], crop=prov["crop"], variant=prov["variant"], rep=prov["rep"], bc2_version=meta.get("version"),
                              n_trajectories=len(traj), terminated=";".join(f"{k}:{v}" for k, v in sorted(term.items())), candidates_scored=len(refo), candidates_passed=passed,
                              accepted=len(rank), accepted_per_trajectory=round(len(rank) / len(traj), 4) if len(traj) else None,
                              median_design_seconds=round(float(np.median(secs)), 1) if secs else None, mean_design_seconds=round(float(np.mean(secs)), 1) if secs else None,
                              total_design_hours=round(sum(secs) / 3600, 2) if secs else None, top_failed_filters=";".join(f"{k}:{v}" for k, v in failed.most_common(6)),
                              aa_bias=json.dumps(settings.get("aa_bias")), seed=settings.get("campaign_seed")))
        # ---- accepted designs
        for _, r in rank.iterrows():
            seq = r["Binder_Sequence"].strip()
            if "/" in seq:
                continue                                    # single binder chain only
            did = registry.make_id(seq)
            dname = r["design"]
            base = re.sub(r"_seq\d+$", "", dname)
            row = dict(design_id=did, sequence=seq, length=len(seq), epitope=prov["epitope"], crop=prov["crop"], variant=prov["variant"], rep=prov["rep"], campaign=name,
                       bc2_design=dname, bc2_hash=r.get("hash", ""), bc2_rank=r.get("rank", ""), bc2_accepted=True)
            for col, key in SINGLE_COLS:
                row[key] = (split_cell(r.get(col), 1)[0] if col in r else None)
            ok_all = True
            for si, (sp, tname) in enumerate(SPECIES_ORDER):
                pre = "h_" if sp == "human" else "m_"
                for col, key in METRIC_COLS:
                    row[pre + key] = split_cell(r.get(col), 2)[si] if col in r else None
                cif = os.path.join(folder, "3_Ranked", f"{dname}_{tname}.cif")
                row[pre + "cif"] = os.path.relpath(cif, PROJ) if os.path.exists(cif) else ""
                if not os.path.exists(cif):
                    row[pre + "audit_error"] = "missing ranked cif"; ok_all = False
                    continue
                tl = letters[si]; bl = chr(ord("A") + len(tl))
                au = audit_complex(cif, tl, bl, hot[si], notb[si], seq)
                for k, v in au.items():
                    row[pre + k] = v
                rt, rb = rmsd_to_trajectory(cif, os.path.join(folder, "1_Trajectories", base, f"{base}_trajectory_{tname}.cif"), tl, bl)
                row[pre + "rmsd_to_traj_target_aligned"], row[pre + "rmsd_to_traj_binder_aligned"] = rt, rb
            hp = all(row.get(p + "n_hot_4p5", 0) >= HOT_MIN and row.get(p + "hot_each_protomer", False) for p in ("h_", "m_"))
            gp = all(row.get(p + "groove_pair") == "".join(sorted(DESIGNED_GROOVE)) and row.get(p + "bridges_two_protomers", False) for p in ("h_", "m_"))
            sf = seqflags.flag_sequence(seq)
            errs = [f for f in sf["flags"] if f[1] == "error"]
            row.update(audit_hotspots=bool(hp), audit_groove=bool(gp), pass_seq=not errs, n_his=sf["metrics"].get("n_his"), pI=sf["metrics"].get("pI"),
                       charge_7p4=sf["metrics"].get("charge_pH7.4"), charge_6p0=sf["metrics"].get("charge_pH6.0"), seq_flags=";".join(f"{f[0]}:{f[1]}" for f in sf["flags"]),
                       seq_ok_all_cifs=bool(all(row.get(p + "seq_match", False) for p in ("h_", "m_"))))
            row["accept_final"] = bool(row["audit_hotspots"] and row["audit_groove"] and row["pass_seq"] and ok_all)
            row["min_iptm"] = min(x for x in (row.get("h_iptm"), row.get("m_iptm")) if x is not None) if (row.get("h_iptm") is not None and row.get("m_iptm") is not None) else None
            if did in seen:
                row["duplicate_of"] = seen[did]
            else:
                seen[did] = f"{name}:{dname}"
                row["duplicate_of"] = ""
            row["collected_utc"] = utc()
            rows.append(row)
    # ---- write tables
    df = pd.DataFrame(rows)
    camp = pd.DataFrame(camp_rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if len(df):
        first = [c for c in ["design_id", "sequence", "length", "epitope", "crop", "variant", "rep", "campaign", "bc2_design", "bc2_rank", "bc2_accepted", "audit_hotspots", "audit_groove",
                             "pass_seq", "accept_final", "min_iptm", "duplicate_of"] if c in df.columns]
        df = df[first + [c for c in df.columns if c not in first]].sort_values(["accept_final", "min_iptm"], ascending=[False, False])
        df.to_csv(a.out, sep="\t", index=False)
    else:
        pd.DataFrame(columns=["design_id", "sequence"]).to_csv(a.out, sep="\t", index=False)
    camp.to_csv(a.camp_out, sep="\t", index=False)
    print(f"wrote {a.out}: {len(df)} accepted designs ({int(df['accept_final'].sum()) if len(df) else 0} accept_final); wrote {a.camp_out}: {len(camp)} campaigns")
    # ---- copy complexes + register
    if len(df) and not a.no_copy:
        for _, r in df.iterrows():
            if r["duplicate_of"]:
                continue
            dst = os.path.join(root, "bc2_collected", r["design_id"])
            os.makedirs(dst, exist_ok=True)
            for sp, pre in (("human", "h_"), ("mouse", "m_")):
                src = os.path.join(PROJ, r[pre + "cif"]) if isinstance(r.get(pre + "cif"), str) and r.get(pre + "cif") else None
                if src and os.path.exists(src):
                    shutil.copyfile(src, os.path.join(dst, f"{sp}.cif"))
            json.dump({k: (None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()}, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    if len(df) and a.register:
        new = []
        for _, r in df.iterrows():
            if r["duplicate_of"]:
                continue
            prov_all = json.load(open(os.path.join(PROJ, "configs", "bc2", "provenance.json")))
            cfgname = [k for k, v in prov_all.items() if v["project_folder"].rstrip("/").endswith(r["campaign"])]
            hum = prov_all[cfgname[0]]["targets"].get("human", {}) if cfgname else {}
            new.append(dict(sequence=r["sequence"], generator="BindCraft2", generator_version="1.0.1", run_tag=r["campaign"], generator_native_id=r["bc2_design"],
                            spec_name=os.path.splitext(cfgname[0])[0] if cfgname else "", epitope_id=r["epitope"], groove="BA", crop=r["crop"], ss_condition="none",
                            target_species_generation="human+mouse", target_file=os.path.relpath(hum.get("path", ""), PROJ) if hum.get("path") else "", target_sha256=hum.get("sha256", ""),
                            seed_or_batch=str(prov_all[cfgname[0]]["seed"]) if cfgname else "", design_cif=os.path.join("designs_raw", "bc2_collected", r["design_id"], "human.cif"),
                            notes=f"bc2 variant={r['variant']} accept_final={r['accept_final']}"))
        ids = registry.register(new)
        print(f"registered {len(ids)} designs in {registry.REGISTRY}")
    # ---- jobs / GPU-hours from sacct
    if a.jobs:
        jobs_table(folders)
    return df


def jobs_table(folders):
    """GPU-hours per Slurm job (sacct: allocated GPUs x elapsed wall-clock), for every job id found in campaign job_history files and logs/campaign_jobs.tsv entries of this task."""
    import ledger
    ids = {}
    for line in open(os.path.join(PROJ, "logs", "campaign_jobs.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3 and (re.search(r"\bBC2\b|af2mm", p[2]) or p[1].startswith(("bc2_", "af2mm_"))):
            ids[p[0]] = p[1:3]
    rows = []
    for jid, (tag, purpose) in sorted(ids.items()):
        try:
            s = ledger.sacct_row(jid)
        except Exception as e:                                           # job not yet in accounting
            rows.append(dict(job_id=jid, tag=tag, purpose=purpose, note=f"sacct failed: {e}"))
            continue
        rows.append(dict(job_id=jid, tag=tag, purpose=purpose, **{k: s.get(k) for k in ("partition", "gpu_type", "n_gpus", "elapsed_hms", "elapsed_hours", "gpu_hours", "state", "exit_code", "max_rss", "cpus", "mem_alloc")}))
    pd.DataFrame(rows).to_csv(os.path.join(PROJ, "tables", "bc2_jobs.tsv"), sep="\t", index=False)
    tot = sum(float(r["gpu_hours"]) for r in rows if r.get("gpu_hours") not in (None, ""))
    print(f"wrote tables/bc2_jobs.tsv: {len(rows)} jobs, {tot:.2f} GPU-hours (sacct)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(PROJ, "tables", "bc2_designs.tsv"))
    ap.add_argument("--camp-out", default=os.path.join(PROJ, "tables", "bc2_campaigns.tsv"))
    ap.add_argument("--register", action="store_true", help="register accepted designs in tables/designs_registry.tsv")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--jobs", action="store_true", help="also write tables/bc2_jobs.tsv from sacct")
    collect(ap.parse_args())
