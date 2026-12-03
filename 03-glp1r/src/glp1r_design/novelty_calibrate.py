"""Calibration of the novelty screen with SOFTWARE FIXTURES built from verified peptides (never experimental labels).

Fixture classes (all labelled `is_fixture=true`; their provenance fields deliberately CLAIM a de novo origin so that the
sequence/structure evidence is what is being tested):
  self_*            verified known ligands used as queries (expected: recovered as self hits, hard match)
  trunc_*           N-terminal fragments of GLP-1(7-36) / exendin-4 of decreasing length (short-peptide sensitivity of each search)
  mut_*             point-mutated derivatives of exendin-4 / GLP-1(7-36) at increasing substitution counts (derivative detection limit)
  graft_*           a known activation fragment embedded in unrelated residues (dilution), several fragment lengths
  pad_*             a complete known peptide padded with unrelated residues
  shuf_*            composition-preserving shuffles of known ligands (false-positive behaviour)
  rand_*            random natural-composition peptides, 10-100 aa (E-value behaviour of short queries)
  helix_*           generic idealised helices (sequence-patterned; coordinates from the NeRF ideal-helix builder = synthetic geometry)
  pb_*              real de novo designs from Proteinbase (null population with organiser-stored novelty annotations)
Synthetic geometry is software verification only; it is not model inference or experimental evidence.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import novelty as N
from . import novelty_refs as R
from . import novelty_seq as S
from . import novelty_struct as T
from . import paths
from .common import atomic_write_json, atomic_write_text, read_json, seq_hash, sha256_file, utc_now_iso

CAL_DIR = R.NOV_DIR / "calibration"
SEED0 = 20261012
AA = S.AA


# ================================================================================================== background + generators
def compute_background(swissprot_fasta: Path) -> dict[str, Any]:
    cnt: Counter = Counter()
    with open(swissprot_fasta) as fh:
        for ln in fh:
            if ln[0] != ">":
                cnt.update(ln.strip())
    tot = sum(cnt[a] for a in AA)
    freqs = {a: cnt[a] / tot for a in AA}
    return {"source_file": str(swissprot_fasta), "source_sha256": sha256_file(swissprot_fasta), "n_residues": tot, "frequencies": freqs,
            "p0_identity": sum(v * v for v in freqs.values()), "computed_utc": utc_now_iso()}


def load_background() -> dict[str, float]:
    p = CAL_DIR / "background_composition.json"
    if p.exists():
        return read_json(p)["frequencies"]
    cfg = N.load_config()
    bg = compute_background(Path(cfg["paths"]["novelty_db"]) / "fasta/swissprot.fasta")
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, bg)
    return bg["frequencies"]


def helix_like(length: int, seed: int, alphabet: str = "AEKLQRS") -> str:
    """Generic amphipathic helix-like sequence (heptad pattern a/d hydrophobic, e/g charged, others polar/Ala). Software fixture."""
    r = random.Random(seed)
    hyd, chg, pol = "LIA", "EKR", "AQSE"
    out = []
    for i in range(length):
        pos = i % 7                       # a b c d e f g
        if pos in (0, 3):
            out.append(r.choice(hyd))
        elif pos in (4, 6):
            out.append(r.choice(chg))
        else:
            out.append(r.choice(pol))
    return "".join(out)


def heptad_repeat(length: int, unit: str = "EELLKKL") -> str:
    return (unit * (length // len(unit) + 1))[:length]


def embed(fragment: str, scaffold: str, where: str) -> str:
    if where == "N":
        return fragment + scaffold
    if where == "C":
        return scaffold + fragment
    k = len(scaffold) // 2
    return scaffold[:k] + fragment + scaffold[k:]


def max_known_window(seq: str, idx: S.TargetIndex, w: int = 8) -> int:
    hs = S.window_scan(seq, idx, [w])[w]
    return hs[0].identical if hs else 0


# ================================================================================================== fixtures
@dataclasses.dataclass
class Fixture:
    cand_id: str
    sequence: str
    fixture_class: str
    expected: str
    derivation: str
    seed: int = 0
    struct_path: str = ""
    organiser_novelty: str = ""
    self_ids: str = ""
    family: str = "X_calibration_fixture"

    def row(self) -> dict[str, str]:
        d = dataclasses.asdict(self)
        d.update({"is_fixture": "true", "lineage_id": f"FIXTURE/{self.fixture_class}/{self.cand_id}", "gen_backend": "calibration_fixture",
                  "gen_model_id": "none", "gen_seed": str(self.seed), "gen_known_ligand_input": "false",
                  "gen_recipe": f"fixture:{self.fixture_class}"})
        return {k: str(v) for k, v in d.items()}


def _known_by_id() -> dict[str, R.KnownLigand]:
    return {r.id: r for r in R.load_known_ligands()}


def build_fixtures(*, n_pb_peptide: int = 30, n_pb_compact: int = 30, seed: int = SEED0) -> list[Fixture]:
    """Deterministic fixture set (seeded). Negative classes are regenerated until they share no exact 8-mer with the known set."""
    known = _known_by_id()
    freqs = load_background()
    glp1 = known["KL-GLP1-7-36"].sequence
    ex4 = known["KL-EXENDIN4"].sequence
    sema = known["KL-SEMAGLUTIDE"].sequence          # Aib -> A canonical approximation
    tirz = known["KL-TIRZEPATIDE"].sequence
    ex9 = known["KL-EXENDIN4-9-39"].sequence
    allt = {}
    for r in known.values():
        if r.category != "antibody_binder":
            for k, v in r.all_sequences().items():
                allt[r.id + k] = v
    idx = S.TargetIndex.build(allt)
    fx: list[Fixture] = []

    def add(cid: str, seq: str, cls: str, expected: str, deriv: str, sd: int = 0, **kw: str) -> None:
        fx.append(Fixture(cid, seq, cls, expected, deriv, sd, **kw))

    # --- self hits (verified sequences)
    for cid, seq, d in (("fx_self_glp1_7_36", glp1, "KL-GLP1-7-36"), ("fx_self_exendin4", ex4, "KL-EXENDIN4"), ("fx_self_semaglutide_canonical", sema, "KL-SEMAGLUTIDE (Aib->A)"),
                        ("fx_self_tirzepatide_canonical", tirz, "KL-TIRZEPATIDE (Aib->A)"), ("fx_self_exendin4_9_39", ex9, "KL-EXENDIN4-9-39")):
        add(cid, seq, "self", "hard_fail identical known ligand; self hit recovered by every database that contains it", d)
    # --- N-terminal truncations (short-peptide sensitivity)
    for name, base in (("glp1", glp1), ("ex4", ex4)):
        for L in (8, 10, 12, 15, 20, 25):
            add(f"fx_trunc_{name}_{L:02d}", base[:L], "trunc", "fragment of a known ligand (hard); tests which search still recovers it", f"{name}[1:{L}]")
    # --- point mutants
    for name, base, ks in (("ex4", ex4, (2, 4, 6, 9, 12, 16, 20, 24)), ("glp1", glp1, (2, 4, 6, 9, 12, 15, 18))):
        for k in ks:
            for rep in range(3):
                sd = seed + 1000 * k + rep + (0 if name == "ex4" else 77)
                add(f"fx_mut_{name}_k{k:02d}_r{rep}", S.point_mutate(base, k, sd), "mut", f"derivative of {name}: hard for small k, detection limit at large k", f"{name} with {k} random substitutions", sd)
    # --- grafts and padding (unrelated residues = natural-composition random or helix-like scaffold)
    for L in (8, 10, 12, 15, 20):
        frag = glp1[:L]
        for rep in range(3):
            sd = seed + 5000 + L * 10 + rep
            for typ in ("rand", "helix"):
                scaf_len = 40 - L
                scaf = S.random_peptide(scaf_len, freqs, sd) if typ == "rand" else helix_like(scaf_len, sd)
                for where in ("N", "mid"):
                    add(f"fx_graft_{L:02d}_{typ}_{where}_r{rep}", embed(frag, scaf, where), "graft", "known activation fragment diluted into unrelated residues: hard for L>=10-12, review/none for short", f"glp1[1:{L}] in {typ} scaffold ({where})", sd)
    for L in (8, 12):                       # fragment with point mutations
        for nm in (1, 2, 3):
            sd = seed + 6000 + L * 10 + nm
            frag = S.point_mutate(glp1[:L], nm, sd)
            add(f"fx_graft_mut_{L:02d}_m{nm}", embed(frag, S.random_peptide(40 - L, freqs, sd), "N"), "graft", "mutated activation fragment in unrelated residues", f"glp1[1:{L}] with {nm} substitutions", sd)
    for n in (10, 20, 40, 80, 150):
        for rep in range(2):
            sd = seed + 7000 + n + rep
            add(f"fx_pad_glp1_{n:03d}_r{rep}", S.random_peptide(n // 2, freqs, sd) + glp1 + S.random_peptide(n - n // 2, freqs, sd + 1), "pad", "complete known peptide padded with unrelated residues: hard (SEQ_CONTAINS_KNOWN)", f"glp1 + {n} flanking residues", sd)
    # --- shuffles of known ligands (composition identical to a known ligand, order destroyed)
    for name, base in (("glp1", glp1), ("ex4", ex4), ("sema", sema)):
        for rep in range(8):
            for tries in range(50):
                sd = seed + 8000 + rep + tries * 100 + len(name)
                s = S.shuffled(base, sd)
                if max_known_window(s, idx, 8) <= 6:
                    break
            add(f"fx_shuf_{name}_r{rep}", s, "shuf", "no strong hit expected (false-positive behaviour)", f"shuffle of {name}", sd)
    # --- random natural-composition peptides
    for L in (10, 15, 20, 25, 30, 40, 50, 75, 100):
        for rep in range(6):
            for tries in range(50):
                sd = seed + 9000 + L * 10 + rep + tries * 7919
                s = S.random_peptide(L, freqs, sd)
                if max_known_window(s, idx, 8) <= 6:
                    break
            add(f"fx_rand_{L:03d}_r{rep}", s, "rand", "no strong hit expected; E-value behaviour of short queries", f"natural-composition random {L}-mer", sd)
    # --- generic helices (+ ideal-helix coordinates)
    for L in (20, 30, 40):
        for rep in range(3):
            sd = seed + 10000 + L + rep
            add(f"fx_helix_amph_{L:02d}_r{rep}", helix_like(L, sd), "helix", "generic helix: review_required (common helix) or no match, with documented reasons", f"heptad-patterned helix {L}-mer", sd)
        add(f"fx_helix_repeat_{L:02d}", heptad_repeat(L, "EELLKKL"), "helix", "generic helix: review_required or no match", f"(EELLKKL)n {L}-mer")
        add(f"fx_helix_ala_{L:02d}", ("AEAAAKEAAAKA" * 4)[:L], "helix", "generic helix (A/E/K): review_required or no match", f"(AEAAAKEAAAKA)n {L}-mer")
    # --- Proteinbase de novo designs (null population; organiser-stored annotations kept as metadata)
    pb = _proteinbase_sample(n_pb_peptide, n_pb_compact, seed)
    for pid, seqs, org, url in pb:
        add(f"fx_pb_{pid}", seqs, "pb", "real de novo design (other targets); expected: no known-ligand hit; Proteinbase self hit must be excluded", f"Proteinbase {pid}", 0,
            organiser_novelty=json.dumps(org, sort_keys=True), self_ids=pid, struct_path=url)
    # --- literature-designed GLP1R binders (reference extension): self hits, and derivatives of one semaglutide-template design and one
    #     de novo miniprotein antagonist (detection limit for derivatives of designed binders that are NOT GLP-1-like)
    for rid, r in sorted(known.items()):
        if r.category != "literature_designed":
            continue
        tag = rid.replace("KL-LIT-", "").replace("_", "").lower()
        expect = ("hard_fail identical known GLP1R ligand (literature-designed)" if r.is_glp1r_ligand
                  else "identical to a known designed class-B binder that is not a GLP1R ligand: review_required or hard (relatives are review-only by policy)")
        add(f"fx_self_lit_{tag}", r.sequence, "self", expect, rid)
    for rid, ks in (("KL-LIT-ADVSCI25-D13", (3, 6, 10)), ("KL-LIT-BAKER25-dGl1_024", (6, 15, 30))):
        if rid not in known:
            continue
        base = known[rid].sequence
        tag = rid.replace("KL-LIT-", "").replace("_", "").lower()
        for k in ks:
            sd = seed + 11000 + k + len(tag)
            add(f"fx_mut_lit_{tag}_k{k:02d}", S.point_mutate(base, k, sd), "mut", f"derivative of literature-designed binder {rid}: hard for small k, detection limit at large k", f"{rid} with {k} random substitutions", sd)
    for f in fx:
        assert f.sequence and set(f.sequence) <= set(AA), f.cand_id
    ids = [f.cand_id for f in fx]
    assert len(ids) == len(set(ids)), "duplicate fixture ids"
    return fx


def _proteinbase_sample(n_pep: int, n_comp: int, seed: int) -> list[tuple[str, str, dict[str, Any], str]]:
    """Stratified sample of Proteinbase entries that have ORGANISER-STORED structural novelty metrics and an ESMFold structure URL."""
    p = R.SOURCES_DIR / "proteinbase_latest.csv.gz"
    if not p.exists():
        return []
    csv.field_size_limit(10 ** 9)
    rows = []
    with gzip.open(p, "rt", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            s = r["sequence"].upper()
            if ":" in s or set(s) - set(AA) or not (20 <= len(s) <= 100):
                continue
            ev = json.loads(r["evaluations"])
            dm = [e for e in ev if e["metric"] == "domainmatch"]
            url = next((e["value"]["url"] for e in ev if e["metric"] == "esmfold_structure_prediction" and isinstance(e["value"], dict) and e["value"].get("url")), "")
            if not dm or not url:
                continue
            org = {"domainmatch": dm[0]["value"], "ted_confidence": next((e["value"] for e in ev if e["metric"] == "ted_confidence"), None),
                   "classification": next((e["value"] for e in ev if e["metric"] == "classification"), None),
                   "foldstring": next((e["value"] for e in ev if e["metric"] == "foldstring"), None),
                   "design_class": next((e["value"] for e in ev if e["metric"] == "design_class"), None), "designMethod": r["designMethod"]}
            rows.append((r["id"], s, org, url))
    r = random.Random(seed)
    pep = [x for x in rows if len(x[1]) <= 50]
    comp = [x for x in rows if len(x[1]) > 50]
    r.shuffle(pep)
    r.shuffle(comp)
    return pep[:n_pep] + comp[:n_comp]


def write_fixtures(out_dir: Path, fx: Sequence[Fixture], *, fetch_structures: bool = True, log=print) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sdir = out_dir / "structures"
    sdir.mkdir(exist_ok=True)
    tmpdir = paths.TMP / "novelty_calibration_structs"
    tmpdir.mkdir(parents=True, exist_ok=True)
    known_struct = {"fx_self_glp1_7_36": "6X18", "fx_self_exendin4": "7LLL", "fx_self_semaglutide_canonical": "7KI0", "fx_self_tirzepatide_canonical": "7RGP",
                    "fx_self_exendin4_9_39": "3C5T"}
    meta: list[dict[str, Any]] = []
    for f in fx:
        if f.fixture_class == "helix":
            st = T.ideal_helix_structure(f.sequence)
            p = sdir / f"{f.cand_id}.pdb"
            st.write_pdb(str(p))
            f.struct_path = str(p)
        elif f.cand_id in known_struct and fetch_structures:
            entry = known_struct[f.cand_id]
            try:
                cif = R.fetch_rcsb_cif(entry, dest_dir=tmpdir)
                f.struct_path = str(cif)
                meta.append({"cand_id": f.cand_id, "pdb": entry, "path": str(cif), "sha256": sha256_file(cif)})
            except Exception as ex:                      # noqa: BLE001
                log(f"structure download failed for {entry}: {ex}")
        elif f.fixture_class == "pb" and f.struct_path.startswith("http") and fetch_structures:
            url = f.struct_path
            try:
                st, hd, body = R.http_get(url)
                p = sdir / f"{f.cand_id}.cif"
                p.write_bytes(body)
                f.struct_path = str(p)
                meta.append({"cand_id": f.cand_id, "url": url, "sha256": R.sha256_bytes(body)})
            except Exception as ex:                      # noqa: BLE001
                f.struct_path = ""
                log(f"structure download failed for {f.cand_id}: {ex}")
        elif f.fixture_class == "pb":
            f.struct_path = ""
    cols = list(fx[0].row().keys())
    lines = ["\t".join(cols)] + ["\t".join(f.row()[c].replace("\t", " ").replace("\n", " ") for c in cols) for f in fx]
    atomic_write_text(out_dir / "fixtures.tsv", "\n".join(lines) + "\n")
    atomic_write_json(out_dir / "fixtures.meta.json", {"built_utc": utc_now_iso(), "seed": SEED0, "n": len(fx), "classes": dict(Counter(f.fixture_class for f in fx)),
                                                        "structure_sources": meta, "note": "software fixtures, not experimental labels; Proteinbase structures are the organiser's ESMFold models (ODC-By)"})
    return {"n": len(fx), "classes": dict(Counter(f.fixture_class for f in fx)), "n_structures": sum(1 for f in fx if f.struct_path)}


# ================================================================================================== local null / power calibration
def _local_flags(seq: str, ls: N.LigandSet, cfg: Mapping[str, Any]) -> dict[str, Any]:
    loc = N.known_ligand_local(seq, ls, cfg)
    rs = N.decide_known_ligand(loc, seq, ls, cfg)
    wins = {w: (loc["windows"]["ligand"][w][0]["identical"] if loc["windows"]["ligand"].get(w) else 0) for w in (int(x) for x in cfg["sequence_decision"]["windows"])}
    sw = loc["sw"]["ligand"][0] if loc["sw"]["ligand"] else None
    return {"hard": any(r.severity == "hard" for r in rs), "review": any(r.severity == "review" for r in rs), "codes": sorted({r.code for r in rs}),
            "win": wins, "ident_query": sw.ident_query if sw else 0.0, "pident": sw.pident if sw else 0.0, "alnlen": sw.alnlen if sw else 0,
            "longest_exact": loc["longest_exact"]["ligand"]["length"]}


def _proteinbase_antibody_seqs() -> set[str]:
    p = R.SOURCES_DIR / "proteinbase_latest.csv.gz"
    out: set[str] = set()
    if not p.exists():
        return out
    csv.field_size_limit(10 ** 9)
    with gzip.open(p, "rt", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            for e in json.loads(r["evaluations"]):
                if e["metric"] == "design_class" and str(e["value"]) in ("Nanobody", "scFv"):
                    out.add(r["sequence"].upper())
    return out


def local_null(cfg: Mapping[str, Any], *, n_shuffle: int = 8, n_random: int = 100, n_helix: int = 60, max_pb: int | None = None, seed: int = SEED0, log=print
               ) -> dict[str, Any]:
    """False-positive behaviour of the known-ligand rules on four null populations."""
    known = R.load_known_ligands()
    ls = N.LigandSet.build(known)
    freqs = load_background()
    sets: dict[str, list[str]] = {}
    # real de novo designs
    pbseq = [ln.strip() for ln in open(R.PB_UNION_FASTA) if not ln.startswith(">")]
    pbseq = [s for s in pbseq if 10 <= len(s) <= 250 and set(s) <= set(AA)]
    ab_like = _proteinbase_antibody_seqs()                  # nanobody/scFv designs share frameworks with the GLP1R Fab chains by construction: not a de novo null
    n_before = len(pbseq)
    pbseq = [s for s in pbseq if s not in ab_like]
    log(f"proteinbase null: {len(pbseq)} designs after removing {n_before - len(pbseq)} antibody-like (design_class Nanobody/scFv/Affibody-free)")
    if max_pb:
        random.Random(seed).shuffle(pbseq)
        pbseq = pbseq[:max_pb]
    sets["proteinbase_designs"] = pbseq
    sets["shuffled_known_ligands"] = [S.shuffled(r.sequence, seed + i * 31 + j) for i, r in enumerate(known) if r.is_glp1r_ligand and 10 <= r.length <= 60 and r.category != "antibody_binder"
                                       for j in range(n_shuffle)]
    sets["random_natural_composition"] = [S.random_peptide(L, freqs, seed + L * 1000 + j) for L in (10, 15, 20, 25, 30, 40, 50, 75, 100) for j in range(n_random // 9 + 1)]
    sets["helix_like_patterned"] = [helix_like(L, seed + L * 31 + j) for L in (20, 25, 30, 35, 40, 50) for j in range(n_helix // 6 + 1)]
    res: dict[str, Any] = {"computed_utc": utc_now_iso(), "config_sha256": cfg["_config_sha256"], "sets": {}}
    wins = [int(w) for w in cfg["sequence_decision"]["windows"]]
    for name, seqs in sets.items():
        recs = []
        for i, s in enumerate(seqs):
            recs.append((len(s), _local_flags(s, ls, cfg)))
            if (i + 1) % 1000 == 0:
                log(f"{name}: {i + 1}/{len(seqs)}")
        n = len(recs)
        bins = [(10, 30), (30, 60), (60, 120), (120, 251)]
        entry: dict[str, Any] = {"n": n, "hard_rate": sum(r["hard"] for _, r in recs) / n, "review_rate": sum(r["review"] for _, r in recs) / n,
                                 "hard_n": sum(r["hard"] for _, r in recs), "review_n": sum(r["review"] for _, r in recs),
                                 "by_length": {}, "window_tail": {}, "codes": dict(Counter(c for _, r in recs for c in r["codes"]))}
        for lo, hi in bins:
            sub = [r for L, r in recs if lo <= L < hi]
            if sub:
                entry["by_length"][f"{lo}-{hi - 1}"] = {"n": len(sub), "hard_n": sum(r["hard"] for r in sub), "review_n": sum(r["review"] for r in sub)}
        for w in wins:
            vals = [r["win"][w] for _, r in recs]
            entry["window_tail"][str(w)] = {str(k): sum(v >= k for v in vals) / n for k in range(max(3, w // 2), w + 1)}
        entry["longest_exact_tail"] = {str(k): sum(r["longest_exact"] >= k for _, r in recs) / n for k in range(5, 13)}
        entry["ident_query_tail"] = {str(t): sum(r["ident_query"] >= t for _, r in recs) / n for t in (0.25, 0.3, 0.35, 0.4, 0.5, 0.6)}
        res["sets"][name] = entry
        log(f"{name}: n={n} hard={entry['hard_n']} review={entry['review_n']}")
    return res


def local_power(cfg: Mapping[str, Any], *, reps: int = 40, seed: int = SEED0, log=print) -> dict[str, Any]:
    """Detection of derivatives: point mutants (k substitutions), grafts (fragment length, substitutions) and paddings."""
    known = _known_by_id()
    ls = N.LigandSet.build(list(known.values()))
    freqs = load_background()
    glp1, ex4 = known["KL-GLP1-7-36"].sequence, known["KL-EXENDIN4"].sequence
    out: dict[str, Any] = {"computed_utc": utc_now_iso(), "config_sha256": cfg["_config_sha256"], "mutants": {}, "grafts": {}, "pads": {}}

    def rate(seqs: Iterable[str]) -> dict[str, Any]:
        n = h = rv = 0
        codes: Counter = Counter()
        for s in seqs:
            f = _local_flags(s, ls, cfg)
            n += 1
            h += f["hard"]
            rv += (f["review"] and not f["hard"])
            for c in f["codes"]:
                codes[c] += 1
        return {"n": n, "hard": h / n, "review_only": rv / n, "none": (n - h - rv) / n, "codes": dict(codes)}

    for name, base in (("exendin4_39aa", ex4), ("glp1_7_36_30aa", glp1)):
        out["mutants"][name] = {}
        for frac in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            k = max(1, round(frac * len(base)))
            out["mutants"][name][f"{frac:.2f} ({k} subst.)"] = rate(S.point_mutate(base, k, seed + 17 * k + j) for j in range(reps))
        log(f"mutants {name} done")
    for L in (6, 7, 8, 9, 10, 11, 12, 14, 15, 18, 20):
        out["grafts"][f"L={L}"] = {}
        for nm in (0, 1, 2, 3):
            if nm >= L // 2:
                continue
            seqs = []
            for j in range(reps):
                sd = seed + 31 * L + 7 * nm + j
                frag = S.point_mutate(glp1[:L], nm, sd) if nm else glp1[:L]
                scaf = S.random_peptide(40 - L, freqs, sd)
                seqs.append(embed(frag, scaf, "N" if j % 2 == 0 else "mid"))
            out["grafts"][f"L={L}"][f"{nm} subst."] = rate(seqs)
    for n in (5, 10, 20, 40, 80, 150, 220):
        seqs = [S.random_peptide(n // 2, freqs, seed + 1000 + n + j) + glp1 + S.random_peptide(n - n // 2, freqs, seed + 2000 + n + j) for j in range(reps)]
        out["pads"][f"+{n} aa flanks (total {n + len(glp1)})"] = rate([s for s in seqs if len(s) <= 250])
    return out


# ================================================================================================== report from a pipeline run
def _read_tsv(p: Path) -> list[dict[str, str]]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def evalue_behaviour(run_dir: Path, fixtures: Mapping[str, Mapping[str, str]], seq_hash_of: Mapping[str, str], db_labels: Sequence[str]) -> list[dict[str, Any]]:
    """Distribution of the best E-value (and best identity) per database for the null query classes, by length bin."""
    out: list[dict[str, Any]] = []
    for db in db_labels:
        p = run_dir / "seq" / f"{db}.hits.tsv"
        if not p.exists():
            continue
        best: dict[str, tuple[float, float, int]] = {}
        for h in S.read_hits(p):
            cur = best.get(h.query)
            if cur is None or h.evalue < cur[0]:
                best[h.query] = (h.evalue, h.pident, h.alnlen)
        for cls in ("rand", "shuf", "helix", "pb"):
            for lo, hi in ((10, 20), (20, 31), (31, 51), (51, 101)):
                ids = [c for c, f in fixtures.items() if f["fixture_class"] == cls and lo <= len(f["sequence"]) < hi]
                if not ids:
                    continue
                es = [best.get(seq_hash_of[c], (float("inf"), 0, 0))[0] for c in ids]
                fin = sorted(e for e in es if e != float("inf"))
                out.append({"db": db, "class": cls, "length_bin": f"{lo}-{hi - 1}", "n_queries": len(ids), "n_with_any_hit": len(fin),
                            "frac_E<=1e-3": sum(e <= 1e-3 for e in es) / len(es), "frac_E<=1e-1": sum(e <= 0.1 for e in es) / len(es), "frac_E<=1": sum(e <= 1 for e in es) / len(es),
                            "median_best_E": (fin[len(fin) // 2] if fin else None), "min_best_E": (fin[0] if fin else None)})
    return out


def self_hit_recovery(run_dir: Path, fixtures: Mapping[str, Mapping[str, str]], seq_hash_of: Mapping[str, str], db_labels: Sequence[str]) -> list[dict[str, Any]]:
    """For truncation / self fixtures: is a hit to a sequence that contains the query (identity >= 95 % over the whole query) found per database?"""
    out = []
    by_db = {}
    for db in db_labels:
        p = run_dir / "seq" / f"{db}.hits.tsv"
        by_db[db] = S.read_hits(p) if p.exists() else None
    for cid, f in fixtures.items():
        if f["fixture_class"] not in ("self", "trunc"):
            continue
        row: dict[str, Any] = {"cand_id": cid, "class": f["fixture_class"], "length": len(f["sequence"])}
        for db, hits in by_db.items():
            if hits is None:
                row[db] = "no_search"
                continue
            q = seq_hash_of[cid]
            cand = [h for h in hits if h.query == q and h.ident_query >= 0.95 and h.qcov >= 0.95]
            if cand:
                b = min(cand, key=lambda h: h.evalue)
                row[db] = f"E={b.evalue:.1e}"
            else:
                anyh = [h for h in hits if h.query == q]
                row[db] = "no_self_hit" + (f" (best E={min(h.evalue for h in anyh):.1e})" if anyh else " (no hits)")
        out.append(row)
    return out


def _param_of(cid: str, cls: str) -> str:
    """Parameter that varies inside a fixture class (substitutions k, fragment length L, padding n, query length): '' if none."""
    if cls == "mut":
        m = re.search(r"_k(\d+)", cid)
        return ("lit_" if "_lit_" in cid else "") + (f"k={int(m.group(1))}" if m else "")
    if cls == "graft":
        m = re.match(r"fx_graft_(?:mut_)?(\d+)_", cid)
        mm = re.search(r"_m(\d)$", cid)
        return (f"L={int(m.group(1))}" if m else "") + (f",subs={mm.group(1)}" if mm else "")
    if cls in ("trunc", "rand", "pad"):
        m = re.search(r"_(\d+)(?:_r\d+)?$", cid)
        return f"n={int(m.group(1))}" if m else ""
    if cls == "helix":
        m = re.search(r"_(\d+)(?:_r\d+)?$", cid)
        return f"L={int(m.group(1))}" if m else ""
    return ""


def outcomes(results_tsv: Path, fixtures: Mapping[str, Mapping[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per fixture class (and per varied parameter) tally of the pipeline's decisions: the empirical detection / false-positive behaviour.

    Hard-fail rate on `shuf`/`rand`/`helix`/`pb` is the FALSE-POSITIVE rate of the hard rules; hard-fail rate on `self`/`trunc`/`pad`/
    `graft`/`mut` is the detection rate (sensitivity) of those derivation types. Review rates are reported separately."""
    rows = [r for r in _read_tsv(results_tsv) if r["cand_id"] in fixtures]
    by_cls: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_par: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        cls = fixtures[r["cand_id"]]["fixture_class"]
        by_cls[cls].append(r)
        by_par[(cls, _param_of(r["cand_id"], cls))].append(r)

    def tally(rs: Sequence[dict[str, str]]) -> dict[str, Any]:
        n = len(rs)
        el = Counter(r["nov_eligibility_review"] for r in rs)
        codes: Counter = Counter()
        for r in rs:
            for c in filter(None, r["nov_eligibility_reasons"].split(";")):
                codes[c] += 1
        hard_seq = sum(r["nov_seq_search_status"] == "complete_hard_match" for r in rs)
        return {"n": n, "rejected": el.get("rejected", 0), "review_required": el.get("review_required", 0), "cleared": el.get("computational_review_cleared", 0),
                "frac_rejected": round(el.get("rejected", 0) / n, 3), "frac_review": round(el.get("review_required", 0) / n, 3), "frac_cleared": round(el.get("computational_review_cleared", 0) / n, 3),
                "seq_hard": hard_seq, "seq_review": sum(r["nov_seq_search_status"] == "complete_review" for r in rs),
                "seq_incomplete": sum(r["nov_seq_search_status"] == "incomplete" for r in rs), "struct_incomplete": sum(r["nov_struct_search_status"] == "incomplete" for r in rs),
                "struct_review": sum(r["nov_struct_search_status"] == "complete_review" for r in rs),
                "top_reason_codes": ",".join(f"{k}:{v}" for k, v in codes.most_common(6))}

    cls_rows = [{"class": c, **tally(rs)} for c, rs in sorted(by_cls.items())]
    par_rows = [{"class": c, "parameter": p, **tally(rs)} for (c, p), rs in sorted(by_par.items(), key=lambda kv: (kv[0][0], [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", kv[0][1])])) if p]
    return cls_rows, par_rows


def sensitivity_table(run_dir: Path, fixtures: Mapping[str, Mapping[str, str]]) -> list[dict[str, Any]]:
    """For each sensitivity scenario of the config: how many fixtures change eligibility status relative to the baseline, and in which direction."""
    rank = {"computational_review_cleared": 0, "review_required": 1, "rejected": 2}
    base = {r["cand_id"]: r["nov_eligibility_review"] for r in _read_tsv(run_dir / "novelty_results.tsv")}
    per: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in _read_tsv(run_dir / "novelty_sensitivity.tsv"):
        per[r["scenario"]].append(r)
    out = []
    for name, rows in per.items():
        ch: Counter = Counter()
        stricter = looser = 0
        for r in rows:
            b, e = base[r["cand_id"]], r["eligibility_review"]
            if b != e:
                ch[fixtures[r["cand_id"]]["fixture_class"]] += 1
                stricter += rank[e] > rank[b]
                looser += rank[e] < rank[b]
        out.append({"scenario": name, "n": len(rows), "changed": sum(ch.values()), "stricter": stricter, "less_strict": looser,
                    "changed_by_class": ",".join(f"{k}:{v}" for k, v in sorted(ch.items()))})
    return out


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        atomic_write_text(path, "")
        return
    cols = list(rows[0].keys())
    atomic_write_text(path, "\n".join(["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]) + "\n")


# ================================================================================================== CLI
def cmd_calibrate(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else CAL_DIR
    out.mkdir(parents=True, exist_ok=True)
    cfg = N.load_config(args.config)
    if args.cal_cmd == "background":
        bg = compute_background(Path(cfg["paths"]["novelty_db"]) / "fasta/swissprot.fasta")
        atomic_write_json(CAL_DIR / "background_composition.json", bg)
        print(json.dumps({k: v for k, v in bg.items() if k != "frequencies"}, indent=1))
        return 0
    if args.cal_cmd == "fixtures":
        fx = build_fixtures(n_pb_peptide=args.n_pb_peptide, n_pb_compact=args.n_pb_compact)
        info = write_fixtures(out, fx, fetch_structures=not args.no_structures)
        print(json.dumps(info, indent=1))
        return 0
    if args.cal_cmd == "local":
        res = {"null": local_null(cfg, max_pb=args.max_pb), "power": local_power(cfg, reps=args.reps)}
        atomic_write_json(out / "local_calibration.json", res)
        print(json.dumps({k: {n: (v["hard_n"], v["review_n"], v["n"]) for n, v in res["null"]["sets"].items()} for k in ("null",)}, indent=1))
        return 0
    if args.cal_cmd == "outcomes":
        run_dir = Path(args.run)
        fx_rows = {r["cand_id"]: r for r in _read_tsv(Path(args.fixtures))}
        cls_rows, par_rows = outcomes(run_dir / "novelty_results.tsv", fx_rows)
        write_tsv(out / "outcomes_by_class.tsv", cls_rows)
        write_tsv(out / "outcomes_by_parameter.tsv", par_rows)
        for r in cls_rows:
            print({k: r[k] for k in ("class", "n", "rejected", "review_required", "cleared", "seq_incomplete", "struct_incomplete")})
        return 0
    if args.cal_cmd == "sensitivity":
        fx_rows = {r["cand_id"]: r for r in _read_tsv(Path(args.fixtures))}
        rows = sensitivity_table(Path(args.run), fx_rows)
        write_tsv(out / "sensitivity_by_scenario.tsv", rows)
        for r in rows:
            print(r)
        return 0
    if args.cal_cmd == "report":
        run_dir = Path(args.run)
        fx_rows = {r["cand_id"]: r for r in _read_tsv(Path(args.fixtures))}
        hash_of = {c: seq_hash(r["sequence"]) for c, r in fx_rows.items()}
        labels = [d["label"] for d in cfg["databases"]["sequence"] if d["kind"] != "internal_known"]
        write_tsv(out / "evalue_behaviour.tsv", evalue_behaviour(run_dir, fx_rows, hash_of, labels))
        write_tsv(out / "selfhit_recovery.tsv", self_hit_recovery(run_dir, fx_rows, hash_of, labels))
        print("wrote", out / "evalue_behaviour.tsv", out / "selfhit_recovery.tsv")
        return 0
    return 2


def register_calibrate(nsub: argparse._SubParsersAction) -> None:
    c = nsub.add_parser("calibrate", help="software-fixture calibration of the novelty rules (see reports/novelty_policy.md)")
    c.add_argument("cal_cmd", choices=["background", "fixtures", "local", "report", "outcomes", "sensitivity"])
    c.add_argument("--out", default=None)
    c.add_argument("--config", default=None)
    c.add_argument("--n-pb-peptide", type=int, default=30)
    c.add_argument("--n-pb-compact", type=int, default=30)
    c.add_argument("--no-structures", action="store_true")
    c.add_argument("--max-pb", type=int, default=None)
    c.add_argument("--reps", type=int, default=40)
    c.add_argument("--run", help="report: novelty run directory on the fixtures")
    c.add_argument("--fixtures", help="report: fixtures.tsv")
    c.set_defaults(func=cmd_calibrate)
