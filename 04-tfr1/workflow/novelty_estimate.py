#!/usr/bin/env python3
"""novelty_estimate.py -- OUR OWN ESTIMATE of the Proteinbase novelty level (1-4) of designed binders.

    *** Every number written by this script is an ESTIMATE made with our own approximations.  It is NOT the novelty level
    *** that the organisers (Adaptyv / Proteinbase ProteinTyper) will assign.  Rows carry label=ESTIMATE_NOT_ORGANIZER_ASSIGNED.

Rules implemented (https://www.adaptyvbio.com/blog/novelty ; text in references/sources/text/novelty_blog.txt):
  general scale (non-antibody)   4 = seq <= 30 % and structure < moderate ; 3 = exactly one of (seq > 30 %, structure moderate) ;
                                 2 = seq > 70 % alone, or structure high, or (seq > 30 % and structure moderate) ;
                                 1 = seq > 70 % and structure >= moderate.
                                 structure: moderate = > 70 % of the sequence covered by a domain matching a known structure at TM >= 0.5,
                                            high = >= 70 % covered at TM >= 0.8.
  antibody scale (nanobody, scFv, Fab; CDRH3 + global similarity)
                                 1 = CDRH3 id >= 95 %, or (CDRH3 id >= 70 % and global >= 95 %) ; 2 = CDRH3 id 70-95 % and global < 95 % ;
                                 3 = CDRH3 id < 70 % and global >= 70 % ; 4 = CDRH3 id < 70 % and global < 70 %.

Usage (run with envs/analysis/bin/python; heavy searches must run inside Slurm, e.g. with --submit):
  novelty_estimate.py --input designs.csv --structures DIR --out OUTDIR --submit [--wait]     # writes OUTDIR/job.sbatch and submits it
  novelty_estimate.py --input designs.csv --structures DIR --out OUTDIR --threads 16          # run directly (inside an allocation)
  novelty_estimate.py --refresh-proteinbase                                                    # re-download the public Proteinbase design list
  novelty_estimate.py --selftest                                                               # unit tests of the level logic (no databases)
  designs.csv: name,sequence,molecule_class   (protein | nanobody | scfv | fab_kappa | fab_lambda ; Fab chains 'VH:VL')
  DIR/{name}.pdb: predicted single-chain structure of the binder.  Missing -> structure_missing (nothing is predicted here).

Outputs (OUTDIR): novelty_estimates.tsv, novelty_summary.txt, run_info.json, hits_seq.tsv, hits_struct.tsv, hits_cdrh3.tsv, work/.
Approximations are listed in reports/novelty_infrastructure.md and in novelty_summary.txt of every run.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict

# ---------------------------------------------------------------------------------------------------------------- paths / constants
ROOT = os.environ.get('TFR1', '/gpfs/gibbs/pi/gerstein/yj329/TfR1')
EGFR = '/gpfs/gibbs/pi/gerstein/yj329/EGFR'                       # READ-ONLY reference campaign
EGFR_NOV = f'{EGFR}/db/novelty'
MMSEQS = os.environ.get('MMSEQS', f'{EGFR}/tools/mmseqs_static/bin/mmseqs')
FOLDSEEK = os.environ.get('FOLDSEEK', f'{EGFR}/tools/foldseek_dist/bin/foldseek')
OWN_DB = f'{ROOT}/db/novelty'                                    # our own additions (Proteinbase refresh, CDRH3 table)
PRESCREEN_DBS = f'{ROOT}/db/prescreen-dbs'
PRESCREEN_PY = f'{ROOT}/envs/prescreen/bin/python'
PRESCREEN_REPO = f'{ROOT}/tools/binder-prescreen'
PROTEINBASE_API = 'https://proteinbase.com/api/proteins'          # same endpoint as scripts/build/fetch_proteinbase.py of binder-prescreen
SELF = os.path.abspath(__file__)

LABEL = 'ESTIMATE_NOT_ORGANIZER_ASSIGNED'
CLASSES = ('protein', 'nanobody', 'scfv', 'fab_kappa', 'fab_lambda')
# The challenge page says molecule_class is one of protein|nanobody|scfv|fab_kappa|fab_lambda, but the public submission template CSV
# (proteinbase.com/templates/competition-submission-template.csv, fetched 2026-10-21) uses 'single_chain' in its protein example row and writes the scFv
# example as 'VH:VL'. Both spellings are accepted here and reported as input; which one the organisers' parser wants is NOT resolved.
CLASS_ALIASES = {'single_chain': 'protein', 'single-chain': 'protein', 'singlechain': 'protein'}
ANTIBODY_CLASSES = ('nanobody', 'scfv', 'fab_kappa', 'fab_lambda')
NUMBERING_MOL = {'nanobody': 'nanobody', 'scfv': 'scfv', 'fab_kappa': 'fab', 'fab_lambda': 'fab'}
CANON = set('ACDEFGHIKLMNPQRSTVWY')

BLOG_SEQ_DBS = ['swissprot', 'pdb', 'plabdab', 'thpdb', 'patents']       # databases named in the blog (EGFR snapshot, required)
# binder-prescreen arms of OUR build (db/prescreen-dbs): 'therasabdab' = the blog's "therapeutic-antibody database", 'plabdab_nano' = single-domain part of
# the PLAbDab family (the paired PLAbDab dump has no VHH). Used when present; they can only raise similarity (conservative).
BLOG_OPTIONAL_DBS = ['plabdab_nano', 'therasabdab']
BLOG_ALL = BLOG_SEQ_DBS + BLOG_OPTIONAL_DBS
SEQ_DBS = BLOG_ALL + ['proteinbase', 'proteinbase_prev']          # proteinbase_prev = designs listed on 2026-10-01 but not today (conservative only)
TSEQ_DBS = ('plabdab', 'plabdab_nano')                            # searches that also return the hit sequence (for CDRH3 of the hits)
STRUCT_DBS = OrderedDict([('pdb', f'{EGFR_NOV}/fs_pdb/pdb'),            # PDB100 (Foldseek 'PDB', PDB_DATE 2025-01-01)
                         ('afsp', f'{EGFR_NOV}/fs_afsp/afsp'),          # AlphaFold DB Swiss-Prot v6 (2025_03)
                         ('cath50', f'{OWN_DB}/fs_cath50/cath50')])     # CATH50 v4.3.0 (downloaded into OUR db dir, see db/novelty/DOWNLOADS.log)
STRUCT_REQUIRED = ('pdb', 'afsp')                                       # cath50 is used when present
SEQ_FMT = 'query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits,qstart,qend,tstart,tend,theader'
FS_FMT = 'query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader'

# MMseqs2 profiles: standard / short are the two profiles of binder-prescreen (prescreen/refdb.py PROFILE_STANDARD / PROFILE_SHORT)
PROFILE_STANDARD = ['-s', '7.5', '-e', '1e-3', '--max-seqs', '1000']
PROFILE_SHORT = ['-s', '7.5', '-k', '6', '--spaced-kmer-mode', '0', '--mask', '0', '--min-ungapped-score', '5',
                 '--comp-bias-corr', '0', '-e', '1e4', '--max-seqs', '300']
SHORT_LEN = 50            # queries shorter than this use PROFILE_SHORT (as in binder-prescreen)
E_SIG = 1e-3              # a hit counts if E <= E_SIG ...
SHORT_COMPOSITE_MIN = 0.8  # ... or, for short-profile queries, if fident*qcov >= this
UNRELIABLE_SEQ_LEN = 25   # below this, sequence similarity is not trusted (binder-prescreen: no_reference_signal)

# thresholds of the blog
SEQ_MID, SEQ_HIGH = 0.30, 0.70
TM_MODERATE, TM_HIGH = 0.5, 0.8
STRUCT_COVERAGE = 0.70
CDR_DE_NOVO, CDR_KNOWN, GLOBAL_NOVEL, GLOBAL_KNOWN = 0.70, 0.95, 0.70, 0.95
# ProteinTyper (vendored in binder-prescreen, prescreen/_proteintyper/novelty_scales.py) uses 0.66 for the nanobody level-3/4 cut
VENDORED_GLOBAL_NOVEL = {'nanobody': 0.66, 'scfv': 0.70, 'fab_kappa': 0.70, 'fab_lambda': 0.70}
NEAR_MARGIN = 0.05        # 'near_threshold' note if a decisive number is within this of a cut point
AFDB50_RISK_LOW = 0.65    # best query-normalised TM in [0.65, 0.80): AFDB50 (not searched here) may hold a >= 0.8 neighbour; see the calibration in the report


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def log(msg: str) -> None:
    print(f'[{dt.datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


# ---------------------------------------------------------------------------------------------------------------- level logic (pure)
def structural_level(has_high: bool, has_moderate: bool) -> str:
    return 'high' if has_high else ('moderate' if has_moderate else 'low')


def general_level(seq_sim: float, struct_lvl: str) -> int:
    """Blog general scale. seq_sim: fraction 0..1 ; struct_lvl: low | moderate | high."""
    sl = {'low': 0, 'moderate': 1, 'high': 2}[struct_lvl]
    if seq_sim > SEQ_HIGH and sl >= 1:
        return 1
    if seq_sim > SEQ_HIGH or sl == 2 or (seq_sim > SEQ_MID and sl >= 1):
        return 2
    if seq_sim > SEQ_MID or sl == 1:
        return 3
    return 4


def antibody_level_blog(cdrh3_id: float, global_sim: float) -> int:
    """Blog antibody scale (fractions 0..1)."""
    if cdrh3_id >= CDR_KNOWN:
        return 1
    if cdrh3_id >= CDR_DE_NOVO:
        return 1 if global_sim >= GLOBAL_KNOWN else 2
    return 3 if global_sim >= GLOBAL_NOVEL else 4


def antibody_level_vendored(cdrh3_id: float, global_sim: float, cls: str) -> int:
    """ProteinTyper variant as vendored in binder-prescreen (cdr_novelty_score): whole sequence >= 95 % is prior art (level 1) whatever the
    paratope says; nanobody level-3/4 cut is 0.66."""
    if global_sim >= GLOBAL_KNOWN:
        return 1
    if cdrh3_id < CDR_DE_NOVO:
        return 3 if global_sim >= VENDORED_GLOBAL_NOVEL.get(cls, GLOBAL_NOVEL) else 4
    if cdrh3_id < CDR_KNOWN:
        return 2
    return 1


def seq_only_upper_bound(seq_sim: float) -> int:
    """Highest (most novel) level still possible when only the sequence axis is known (structure missing)."""
    if seq_sim > SEQ_HIGH:
        return 2
    if seq_sim > SEQ_MID:
        return 3
    return 4


# ---------------------------------------------------------------------------------------------------------------- edit distance
def levenshtein(a: str, b: str, max_dist: int | None = None) -> int:
    """Levenshtein distance (dynamic programming). With max_dist, returns max_dist+1 as soon as the distance must exceed it."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if not la:
        return lb
    if not lb:
        return la
    if max_dist is not None and abs(la - lb) > max_dist:
        return max_dist + 1
    if la < lb:
        a, b, la, lb = b, a, lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ca = a[i - 1]
        cur = [i] + [0] * lb
        rmin = i
        for j in range(1, lb + 1):
            v = prev[j - 1] + (ca != b[j - 1])
            w = prev[j] + 1
            if w < v:
                v = w
            w = cur[j - 1] + 1
            if w < v:
                v = w
            cur[j] = v
            if v < rmin:
                rmin = v
        if max_dist is not None and rmin > max_dist:
            return max_dist + 1
        prev = cur
    return prev[lb]


def lev_bitparallel(a: str, b: str) -> int:
    """Global Levenshtein distance, bit-parallel (Myers 1999 / Hyyro 2003) with Python big integers. Pattern = shorter string."""
    if a == b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    m = len(a)
    if m == 0:
        return len(b)
    peq: dict[str, int] = {}
    for i, c in enumerate(a):
        peq[c] = peq.get(c, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for c in b:
        eq = peq.get(c, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def cdr_identity(a: str, b: str) -> float:
    """Length-normalised edit-distance identity, as in prescreen/_proteintyper/cdr_novelty.py (1 - lev / max(len))."""
    if not a or not b:
        return 0.0
    return 1.0 - lev_bitparallel(a, b) / max(len(a), len(b))


# ---------------------------------------------------------------------------------------------------------------- small IO helpers
def read_fasta(path: str) -> OrderedDict:
    out: OrderedDict = OrderedDict()
    key = None
    with (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)) as fh:
        for line in fh:
            line = line.rstrip('\n')
            if line.startswith('>'):
                key = line[1:].split()[0]
                out[key] = []
            elif key is not None:
                out[key].append(line.strip())
    return OrderedDict((k, ''.join(v)) for k, v in out.items())


def write_fasta(path: str, records) -> None:
    with open(path, 'w') as fh:
        for k, s in records:
            fh.write(f'>{k}\n{s}\n')


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list, label: str, env_extra: dict | None = None, cwd: str | None = None, quiet: bool = False) -> None:
    env = dict(os.environ, KMP_AFFINITY='disabled')
    if env_extra:
        env.update(env_extra)
    if not quiet:
        log('+ ' + ' '.join(map(str, cmd)))
    p = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f'{label} failed (exit {p.returncode}):\n{(p.stderr or p.stdout)[-3000:]}')


def tool_version(binary: str) -> str:
    try:
        p = subprocess.run([binary, 'version'], capture_output=True, text=True, timeout=60)
        return (p.stdout or p.stderr).strip().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        return f'unavailable ({exc})'


# ---------------------------------------------------------------------------------------------------------------- PDB handling
THREE_TO_ONE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
                'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
                'MSE': 'M', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'CYX': 'C', 'CYM': 'C',
                'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}


def parse_pdb_chains(lines) -> OrderedDict:
    """First model only. chain -> {'resnames': [...], 'atoms': [[atom lines of residue], ...]}; ATOM records (and MSE) with altloc ' '/'A'/'1'."""
    chains: OrderedDict = OrderedDict()
    last_key: dict = {}
    seen_atom = False
    for line in lines:
        rec = line[:6]
        if rec.startswith('ENDMDL') and seen_atom:
            break
        if not (rec == 'ATOM  ' or (rec == 'HETATM' and line[17:20] == 'MSE')):
            continue
        if len(line) < 54 or line[16] not in ' A1':
            continue
        seen_atom = True
        ch = line[21]
        key = (line[22:26], line[26])
        c = chains.setdefault(ch, {'resnames': [], 'atoms': []})
        if last_key.get(ch) != key:
            c['resnames'].append(line[17:20])
            c['atoms'].append([])
            last_key[ch] = key
        c['atoms'][-1].append(line.rstrip('\n'))
    return chains


def chain_sequence(chain: dict) -> str:
    return ''.join(THREE_TO_ONE.get(r, 'X') for r in chain['resnames'])


def load_structure_lines(path: str) -> list:
    """Return PDB-format lines for .pdb/.pdb.gz, or convert .cif/.mmcif (needs gemmi)."""
    if path.endswith('.pdb'):
        with open(path, errors='replace') as fh:
            return fh.read().splitlines()
    if path.endswith('.pdb.gz'):
        with gzip.open(path, 'rt', errors='replace') as fh:
            return fh.read().splitlines()
    import gemmi  # noqa: PLC0415  (optional dependency, only for mmCIF input)
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    return st.make_pdb_string().splitlines()


_STRUCT_MAP: dict = {}


def load_structure_map(path: str) -> dict:
    """--structures may be a CSV/TSV mapping design name -> structure file (columns name|bb_id|cand_id|id and path|struct_path|structure|file)."""
    if path not in _STRUCT_MAP:
        delim = '\t' if path.endswith(('.tsv', '.tab')) else ','
        with open(path, newline='', encoding='utf-8-sig') as fh:
            rd = csv.DictReader(fh, delimiter=delim)
            cols = [c.strip() for c in (rd.fieldnames or [])]
            pcol = next((c for c in ('path', 'struct_path', 'structure', 'file') if c in cols), None)
            ncol = next((c for c in ('name', 'bb_id', 'cand_id', 'id') if c in cols), None)
            if not pcol or not ncol:
                raise SystemExit(f'structure map {path}: need a name column (name|bb_id|cand_id|id) and a path column (path|struct_path|structure|file); header is {cols}')
            _STRUCT_MAP[path] = {(r[ncol] or '').strip(): (r[pcol] or '').strip() for r in rd}
    return _STRUCT_MAP[path]


def find_structure(struct_dir: str | None, name: str) -> str | None:
    if not struct_dir:
        return None
    if os.path.isfile(struct_dir):
        p = load_structure_map(struct_dir).get(name)
        return p if p and os.path.isfile(p) else None
    safe = re.sub(r'[^A-Za-z0-9_.\-]', '_', name)
    for stem in dict.fromkeys([name, safe]):
        for ext in ('.pdb', '.pdb.gz', '.cif', '.mmcif'):
            p = os.path.join(struct_dir, stem + ext)
            if os.path.isfile(p):
                return p
    return None


def prepare_structure(path: str, want_seq: str, out_path: str) -> dict:
    """Pick the chain that best matches want_seq, write it as chain A (ATOM records only). Returns a status dict."""
    try:
        chains = parse_pdb_chains(load_structure_lines(path))
    except Exception as exc:  # noqa: BLE001
        return {'status': 'structure_unreadable', 'detail': f'{type(exc).__name__}: {exc}'}
    chains = OrderedDict((k, v) for k, v in chains.items() if len(v['resnames']) >= 5)
    if not chains:
        return {'status': 'structure_unreadable', 'detail': 'no chain with >= 5 residues'}
    best = None
    for ch, c in chains.items():
        s = chain_sequence(c)
        ratio = 1.0 if s == want_seq else difflib.SequenceMatcher(None, s, want_seq, autojunk=False).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, ch, s)
    ratio, ch, s = best
    if s == want_seq:
        match = 'identical'
    elif ratio >= 0.9:
        match = f'similar(ratio={ratio:.2f},len_struct={len(s)},len_seq={len(want_seq)})'
    else:
        match = f'MISMATCH(ratio={ratio:.2f},len_struct={len(s)},len_seq={len(want_seq)})'
    with open(out_path, 'w') as fh:
        for res_atoms in chains[ch]['atoms']:
            for a in res_atoms:
                fh.write(a[:21] + 'A' + a[22:] + '\n')
        fh.write('END\n')
    return {'status': 'ok', 'chain': ch, 'n_chains_in_file': len(chains), 'seq_match': match, 'n_res': len(s)}


# ---------------------------------------------------------------------------------------------------------------- input
def load_designs(path: str) -> list:
    designs, seen = [], set()
    with open(path, newline='', encoding='utf-8-sig') as fh:
        rd = csv.DictReader(fh)
        cols = [c.strip() for c in (rd.fieldnames or [])]
        missing = [c for c in ('name', 'sequence', 'molecule_class') if c not in cols]
        if missing:
            raise SystemExit(f'input CSV lacks columns {missing}; header is {cols}')
        for i, r in enumerate(rd, 1):
            r = {(k or '').strip(): (v or '').strip() for k, v in r.items()}
            mc_in = r['molecule_class'].lower()
            d = {'index': i, 'name': r['name'], 'molecule_class': CLASS_ALIASES.get(mc_in, mc_in), 'molecule_class_input': mc_in, 'notes': [], 'status': 'ok'}
            if d['molecule_class'] != mc_in:
                d['notes'].append(f'molecule_class_{mc_in}_treated_as_{d["molecule_class"]}')
            seq = re.sub(r'\s+', '', r['sequence']).upper()
            d['sequence'] = seq
            d['chains'] = seq.split(':') if seq else []
            if not r['name']:
                d['status'] = 'error:empty_name'
            elif r['name'] in seen:
                d['status'] = 'error:duplicate_name'
            seen.add(r['name'])
            if d['status'] == 'ok':
                if d['molecule_class'] not in CLASSES:
                    d['status'] = f'error:unknown_molecule_class({d["molecule_class"]})'
                elif not d['chains'] or any(not c for c in d['chains']):
                    d['status'] = 'error:empty_chain'
                elif any(set(c) - CANON for c in d['chains']):
                    bad = sorted(set(''.join(d['chains'])) - CANON)
                    d['status'] = f'error:non_canonical_residues({"".join(bad)})'
                elif len(d['chains']) > 1 and d['molecule_class'] in ('protein', 'nanobody'):
                    d['status'] = f'error:colon_in_{d["molecule_class"]}_sequence'
                elif d['molecule_class'] == 'scfv' and len(d['chains']) > 2:
                    d['status'] = 'error:scfv_with_more_than_two_chains'
                elif d['molecule_class'].startswith('fab') and len(d['chains']) != 2:
                    d['status'] = 'error:fab_needs_two_chains_VH:VL'
            if d['status'] == 'ok':
                if d['molecule_class'] == 'scfv' and len(d['chains']) == 2:
                    d['notes'].append('scfv_given_as_VH:VL(two_chains)')
                for c in d['chains']:
                    if not 10 <= len(c) <= 250:
                        d['notes'].append(f'chain_length_{len(c)}_outside_10-250')
            designs.append(d)
    return designs


# ---------------------------------------------------------------------------------------------------------------- antibody numbering backend
def _import_vendored():
    """Import the ProteinTyper CDR module vendored in binder-prescreen (needs antpack, loguru)."""
    import importlib
    return importlib.import_module('prescreen._proteintyper.cdr_novelty')


class Numbering:
    """IMGT numbering via antpack, using the ProteinTyper code vendored in binder-prescreen (prescreen._proteintyper.cdr_novelty).
    Direct import when possible, otherwise a subprocess under the prescreen venv (this file in helper mode)."""

    def __init__(self, python: str = PRESCREEN_PY):
        self.python = python
        self.direct = False
        try:
            _import_vendored()
            self.direct = True
        except Exception:  # noqa: BLE001
            self.direct = False
        self.available = self.direct or os.path.exists(python)

    def version(self) -> str:
        code = "import antpack,sys;print(getattr(antpack,'__version__','?'))"
        try:
            exe = sys.executable if self.direct else self.python
            p = subprocess.run([exe, '-c', "from importlib.metadata import version;print(version('antpack'))"], capture_output=True, text=True, timeout=60)
            return p.stdout.strip() or p.stderr.strip()[:200]
        except Exception as exc:  # noqa: BLE001
            return f'unavailable ({exc})'

    def task(self, task: str, items: list) -> list:
        """items: list of dicts (JSON-able); returns list of result dicts (same order)."""
        if not items:
            return []
        if self.direct:
            return helper_dispatch(task, items)
        if not os.path.exists(self.python):
            raise RuntimeError(f'antibody numbering unavailable: no antpack in this interpreter and {self.python} does not exist')
        with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as td:
            fin, fout = os.path.join(td, 'in.json'), os.path.join(td, 'out.json')
            json.dump(items, open(fin, 'w'))
            p = subprocess.run([self.python, '-I', SELF, '--_helper', task, '--_helper_in', fin, '--_helper_out', fout],
                               capture_output=True, text=True, env=dict(os.environ, PYTHONNOUSERSITE='1', KMP_AFFINITY='disabled'))
            if p.returncode != 0:
                raise RuntimeError(f'numbering helper failed: {(p.stderr or p.stdout)[-2000:]}')
            return json.load(open(fout))


def helper_dispatch(task: str, items: list) -> list:
    cn = _import_vendored()
    if task == 'query':       # items: {id, seq, mol}  -> CDRs of every numbered chain + V-domain spans
        out = []
        for it in items:
            res = {'id': it['id'], 'error': None, 'chains': {}, 'spans': {}, 'domains': None}
            try:
                res['chains'] = cn.extract_cdrs(it['seq'], it['mol'], 'imgt')
                try:
                    res['spans'] = {k: list(v) for k, v in cn.variable_domain_spans(it['seq'], it['mol'], 'imgt').items()}
                except Exception:  # noqa: BLE001
                    res['spans'] = {}
                if it['mol'] == 'scfv':
                    res['domains'] = cn.split_variable_domains(it['seq'], 'scfv', 'imgt')
            except Exception as exc:  # noqa: BLE001
                res['error'] = f'{type(exc).__name__}: {exc}'
            out.append(res)
        return out
    if task == 'heavy':       # items: {id, seq} -> CDR1-3 of a heavy-type domain, else null (bulk, used for PLAbDab hits)
        from antpack import SingleChainAnnotator
        ann = SingleChainAnnotator(chains=['H', 'K', 'L'], scheme='imgt')
        out = []
        for it in items:
            r = {'id': it['id'], 'chain': None, 'cdr1': None, 'cdr2': None, 'cdr3': None}
            try:
                numbering, pid, chain, _err = ann.analyze_seq(it['seq'])
                r['chain'] = chain
                if chain == 'H':
                    c = cn._cdrs_from_chain(it['seq'], numbering, 'H', pid, 'imgt', ann)  # noqa: SLF001 (vendored private helper)
                    if c:
                        r.update(cdr1=c['cdr1'], cdr2=c['cdr2'], cdr3=c['cdr3'])
            except Exception:  # noqa: BLE001
                pass
            out.append(r)
        return out
    raise ValueError(f'unknown helper task {task}')


def build_cdrh3_table(out_path: str, sources: list, log_fn=log) -> dict:
    """Number every sequence of the given FASTA sources (label, path) with the vendored code; keep heavy-type CDRH3. Run under an antpack interpreter."""
    cn = _import_vendored()
    from antpack import SingleChainAnnotator
    ann = SingleChainAnnotator(chains=['H', 'K', 'L'], scheme='imgt')
    table: dict = {}
    stats = {}
    for label, path in sources:
        n = nh = 0
        t0 = time.time()
        with open(path) as fh:
            sid, buf = None, []

            def flush():
                nonlocal n, nh
                if sid is None:
                    return
                seq = ''.join(buf)
                n += 1
                try:
                    numbering, pid, chain, _e = ann.analyze_seq(seq)
                    if chain != 'H':
                        return
                    c = cn._cdrs_from_chain(seq, numbering, 'H', pid, 'imgt', ann)  # noqa: SLF001
                except Exception:  # noqa: BLE001
                    return
                if not c or not c['cdr3']:
                    return
                nh += 1
                e = table.get(c['cdr3'])
                if e is None:
                    table[c['cdr3']] = [1, sid, label]
                else:
                    e[0] += 1

            for line in fh:
                if line.startswith('>'):
                    flush()
                    sid, buf = line[1:].split()[0], []
                else:
                    buf.append(line.strip())
            flush()
        stats[label] = {'path': path, 'n_sequences': n, 'n_heavy_cdrh3': nh, 'seconds': round(time.time() - t0, 1)}
        log_fn(f'cdrh3 table: {label}: {n} sequences, {nh} heavy-type with CDRH3 ({time.time() - t0:.0f}s)')
    tmp = out_path + '.tmp'
    with gzip.open(tmp, 'wt') as fh:
        fh.write('cdrh3\tn_sequences\tfirst_id\tfirst_source\n')
        for cdr, (cnt, sid, label) in table.items():
            fh.write(f'{cdr}\t{cnt}\t{sid}\t{label}\n')
    os.replace(tmp, out_path)
    info = {'built_utc': now_utc(), 'n_unique_cdrh3': len(table), 'sources': stats}
    json.dump(info, open(out_path.replace('.tsv.gz', '.json'), 'w'), indent=1)
    return info


def cdrh3_sources() -> list:
    """FASTA sources of the CDRH3 scan table: PLAbDab (EGFR snapshot), THPdb, plus - if built - PLAbDab-nano and Thera-SAbDab (prescreen arms)."""
    src = [('plabdab', f'{EGFR_NOV}/fasta/plabdab.fasta'), ('thpdb', f'{EGFR_NOV}/fasta/thpdb.fasta')]
    for arm in ('plabdab_nano', 'therasabdab'):
        p = f'{PRESCREEN_DBS}/{arm}/{arm}.fasta'
        if os.path.exists(p):
            src.append((arm, p))
    return [(l, p) for l, p in src if os.path.exists(p)]


def ensure_cdrh3_table(numbering: Numbering, force: bool = False) -> str:
    out = f'{OWN_DB}/cdrh3_table.tsv.gz'
    srcs = cdrh3_sources()
    info_path = out.replace('.tsv.gz', '.json')
    if not force and os.path.exists(out) and os.path.exists(info_path):
        have = set(json.load(open(info_path))['sources'])
        if have == {l for l, _ in srcs}:
            return out
        log(f'CDRH3 table sources changed ({sorted(have)} -> {[l for l, _ in srcs]}); rebuilding')
    os.makedirs(OWN_DB, exist_ok=True)
    log(f'building CDRH3 scan table from {[l for l, _ in srcs]}')
    if numbering.direct:
        build_cdrh3_table(out, srcs)
    else:
        p = subprocess.run([numbering.python, '-I', SELF, '--_helper', 'build_cdrh3_table', '--_helper_in', json.dumps(srcs), '--_helper_out', out],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONNOUSERSITE='1'))
        sys.stdout.write(p.stdout)
        if p.returncode != 0:
            raise RuntimeError(f'CDRH3 table build failed: {p.stderr[-2000:]}')
    return out


def load_cdrh3_table(path: str) -> dict:
    """length -> list of (cdr3, n_sequences, first_id, first_source)."""
    by_len: dict = defaultdict(list)
    with gzip.open(path, 'rt') as fh:
        next(fh)
        for line in fh:
            c, n, sid, lab = line.rstrip('\n').split('\t')
            by_len[len(c)].append((c, int(n), sid, lab))
    return by_len


def scan_cdrh3(query: str, by_len: dict, top: int = 5) -> list:
    """Best identity of `query` against every table CDRH3 (exact, with length-bound pruning). Returns [(identity, cdr3, n, id, source)], best first."""
    import heapq
    lq = len(query)
    best: list = []                                    # min-heap of (identity, tiebreak, record)
    thr = 0.0
    order = sorted(by_len, key=lambda l: -(min(l, lq) / max(l, lq)))
    tick = 0
    for l in order:
        ub = min(l, lq) / max(l, lq)
        if len(best) >= top and ub <= thr:
            break
        for rec in by_len[l]:
            cand = rec[0]
            m = max(lq, l)
            if len(best) >= top:
                limit = math.ceil((1.0 - thr) * m - 1e-9) - 1       # need identity > thr  <=>  d <= limit
                if limit < 0:
                    continue
                if abs(lq - l) > limit:
                    continue
            d = lev_bitparallel(query, cand)
            ident = 1.0 - d / m
            if len(best) < top:
                tick += 1
                heapq.heappush(best, (ident, tick, rec))
                if len(best) >= top:
                    thr = best[0][0]
            elif ident > thr:
                tick += 1
                heapq.heapreplace(best, (ident, tick, rec))
                thr = best[0][0]
    out = sorted(best, key=lambda x: -x[0])
    return [(i, r[0], r[1], r[2], r[3]) for i, _t, r in out]


# ---------------------------------------------------------------------------------------------------------------- Proteinbase refresh
def _fetch_json(url: str, retries: int = 5) -> dict:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'tfr1-novelty-estimate/1 (read-only public API client)'})
            with urllib.request.urlopen(req, timeout=120) as fh:
                return json.load(fh)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f'GET {url} failed after {retries} tries: {last}')


def refresh_proteinbase(out_dir: str = f'{OWN_DB}/proteinbase', base: str = PROTEINBASE_API, page_size: int = 100, pause: float = 0.25) -> dict:
    """Download the PUBLIC Proteinbase design list (read-only GET, no credentials) into OUR db dir and build an MMseqs2 DB.
    Endpoint and pagination (offset, limit<=100, `data`, `total`, visibility=='public') are the ones used by binder-prescreen's
    scripts/build/fetch_proteinbase.py for its proteinbase_public arm."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    by_id: OrderedDict = OrderedDict()
    offset, total, n_pages, n_dup_rows = 0, None, 0, 0
    # The API's DEFAULT order is 'kd asc' (ties are unordered), so a walk can repeat or miss rows across page boundaries
    # (observed 2026-10-21: repeated ids at offsets 1700/1800). sortField=id&sortOrder=asc (UUIDv7, unique) gives a stable total order.
    while True:
        q = urllib.parse.urlencode({'offset': offset, 'limit': min(page_size, 100), 'sortField': 'id', 'sortOrder': 'asc'})
        payload = _fetch_json(f'{base}?{q}')
        data = payload.get('data') or []
        if total is None:
            total = payload.get('total')
            log(f'proteinbase API reports total={total}; applied sort={payload.get("appliedSortOptions")}')
        if not data:
            break
        new = 0
        for r in data:
            if r.get('id') in by_id:
                n_dup_rows += 1
            else:
                by_id[r.get('id')] = r
                new += 1
        if new == 0:
            raise RuntimeError(f'pagination is not advancing at offset {offset} (page of {len(data)} rows, no new ids); aborting instead of looping')
        n_pages += 1
        offset += len(data)
        print(f'\r  {offset}/{total} rows walked, {len(by_id)} unique ids', end='', file=sys.stderr, flush=True)
        if total is not None and offset >= total:
            break
        time.sleep(pause)
    print(file=sys.stderr)
    rows = list(by_id.values())
    walk_consistent = (total is not None and offset == total and len(rows) + n_dup_rows == total)
    log(f'walked {offset} rows (API total {total}): {len(rows)} unique ids, {n_dup_rows} repeated rows dropped (the API repeats a few ids even with a stable sort)')
    if not walk_consistent:
        log(f'WARNING: walk not consistent with the API total (rows walked {offset}, total {total}, unique {len(rows)}, repeated {n_dup_rows})')
    skipped = defaultdict(int)
    uniq: OrderedDict = OrderedDict()
    meta_rows = []
    for r in rows:
        seq = re.sub(r'\s+', '', r.get('sequence') or '').upper()
        if r.get('visibility') != 'public':
            skipped['not_public'] += 1
            continue
        if not seq:
            skipped['empty_sequence'] += 1
            continue
        if set(seq) - set('ACDEFGHIKLMNPQRSTVWYXBZU'):
            skipped['invalid_residues'] += 1
            continue
        slug = r.get('slug') or r.get('id')
        author = ((r.get('author') or {}).get('handle')) or ''
        method = ((r.get('designMethod') or {}) or {}).get('name') or ''
        meta_rows.append((slug, r.get('id'), r.get('name') or '', author, method, r.get('createdAt') or '', r.get('updatedAt') or '', len(seq)))
        if seq in uniq:
            uniq[seq][1] += 1
        else:
            desc = re.sub(r'\s+', ' ', f"{r.get('name') or ''} | author={author} | method={method}").strip()[:160]
            uniq[seq] = [f'Proteinbase:{slug}', 1, desc]
    fasta = os.path.join(out_dir, 'proteinbase_public.fasta')
    with open(fasta + '.tmp', 'w') as fh:
        for seq, (sid, cnt, desc) in uniq.items():
            fh.write(f'>{sid} {desc}{" #n" + str(cnt) if cnt > 1 else ""}\n{seq}\n')
    os.replace(fasta + '.tmp', fasta)
    with open(os.path.join(out_dir, 'proteinbase_public.tsv'), 'w') as fh:
        fh.write('slug\tid\tname\tauthor\tdesign_method\tcreatedAt\tupdatedAt\tlength\n')
        for m in meta_rows:
            fh.write('\t'.join(str(x).replace('\t', ' ') for x in m) + '\n')
    for f in os.listdir(out_dir):                                    # drop older MMseqs2 DBs before re-creating them
        if f == 'proteinbase' or f.startswith(('proteinbase.', 'proteinbase_h', 'proteinbase_prev')):
            if f not in ('proteinbase_public.fasta', 'proteinbase_public.tsv'):
                os.remove(os.path.join(out_dir, f))
    run_cmd([MMSEQS, 'createdb', fasta, os.path.join(out_dir, 'proteinbase'), '--dbtype', '1', '-v', '1'], 'mmseqs createdb proteinbase')
    prev = {}
    old_fa = f'{EGFR_NOV}/fasta/proteinbase.fasta'
    if os.path.exists(old_fa):
        old_recs = read_fasta(old_fa)
        old_seqs = set(old_recs.values())
        new_seqs = set(uniq)
        prev = {'egfr_snapshot_2026-10-01': {'unique_sequences': len(old_seqs), 'also_in_new': len(old_seqs & new_seqs),
                                              'only_in_old': len(old_seqs - new_seqs), 'only_in_new': len(new_seqs - old_seqs)}}
        # sequences that were listed on 2026-10-01 (EGFR snapshot) but are NOT in today's public list: kept as a separate, small
        # 'formerly public' DB so that the conservative level can still see them (prior art that someone may have downloaded).
        prev_fa = os.path.join(out_dir, 'proteinbase_prev.fasta')
        n_prev = 0
        with open(prev_fa, 'w') as fh:
            for k, sq in old_recs.items():
                if sq not in new_seqs:
                    fh.write(f'>{k} formerly_public_in_2026-10-01_snapshot_not_in_current_list\n{sq}\n')
                    n_prev += 1
        run_cmd([MMSEQS, 'createdb', prev_fa, os.path.join(out_dir, 'proteinbase_prev'), '--dbtype', '1', '-v', '1'], 'mmseqs createdb proteinbase_prev')
        prev['proteinbase_prev_sequences'] = n_prev
    info = {'retrieved_utc': now_utc(), 'api': base, 'sort': 'id asc (stable)', 'api_total_reported': total, 'rows_fetched': len(rows), 'repeated_rows_dropped': n_dup_rows,
            'walk_consistent': walk_consistent, 'rows_skipped': dict(skipped),
            'unique_sequences': len(uniq), 'fasta_sha256': sha256_file(fasta), 'seconds': round(time.time() - t0, 1),
            'mmseqs': tool_version(MMSEQS), 'comparison_with_previous_snapshot': prev,
            'note': 'Public designs only (visibility == public); unpublished designs of other participants are invisible (prior-art blind spot).'}
    json.dump(info, open(os.path.join(out_dir, 'SNAPSHOT.json'), 'w'), indent=1)
    log(f'proteinbase snapshot: {len(rows)} rows fetched, {len(uniq)} unique sequences, skipped {dict(skipped)} -> {out_dir}')
    if prev:
        log(f'  vs EGFR snapshot of 2026-10-01: {prev}')
    return info


def proteinbase_db() -> tuple[str, dict]:
    """(path of MMseqs2 DB, snapshot info). Our own refreshed snapshot if present, else the EGFR one of 2026-10-01 (stale)."""
    own = f'{OWN_DB}/proteinbase/proteinbase'
    if os.path.exists(own + '.dbtype') and os.path.exists(f'{OWN_DB}/proteinbase/SNAPSHOT.json'):
        info = json.load(open(f'{OWN_DB}/proteinbase/SNAPSHOT.json'))
        return own, {'source': 'own_refresh', 'retrieved_utc': info['retrieved_utc'], 'unique_sequences': info['unique_sequences']}
    return f'{EGFR_NOV}/mmdb/proteinbase', {'source': 'egfr_snapshot', 'retrieved_utc': '2026-10-01T19:54:00Z (file name only; see EGFR/db/novelty/PROVENANCE.txt)',
                                              'unique_sequences': 5252, 'warning': 'STALE: run --refresh-proteinbase before the final run'}


# ---------------------------------------------------------------------------------------------------------------- sequence search
def seq_db_path(name: str) -> str:
    if name == 'proteinbase':
        return proteinbase_db()[0]
    if name == 'proteinbase_prev':
        return f'{OWN_DB}/proteinbase/proteinbase_prev'
    if name in BLOG_OPTIONAL_DBS:
        return f'{PRESCREEN_DBS}/{name}/{name}'
    return f'{EGFR_NOV}/mmdb/{name}'


def parse_tsv(path: str, cols: list):
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            p = line.rstrip('\n').split('\t')
            if len(p) < len(cols) - 1:
                continue
            p += [''] * (len(cols) - len(p))
            yield dict(zip(cols, p))


def run_seq_search(units: list, work: str, threads: int, mem: str, dbs: list, resume: bool, antibody_units: set) -> dict:
    """units: [(unit_id, sequence)]. Returns {db: {unit_id: [hit dict]}} where each hit has fident, qcov, tcov, evalue, composite, target, theader (+tseq for plabdab)."""
    os.makedirs(f'{work}/seq', exist_ok=True)
    groups = {'standard': [(u, s) for u, s in units if len(s) >= SHORT_LEN], 'short': [(u, s) for u, s in units if len(s) < SHORT_LEN]}
    hits_by_db: dict = {db: defaultdict(list) for db in dbs}
    for gname, gunits in groups.items():
        if not gunits:
            continue
        qfa = f'{work}/seq/queries_{gname}.fasta'
        write_fasta(qfa, gunits)
        qdb = f'{work}/seq/qdb_{gname}'
        run_cmd([MMSEQS, 'createdb', qfa, qdb, '--dbtype', '1', '-v', '1'], 'mmseqs createdb queries')
        params = PROFILE_SHORT if gname == 'short' else PROFILE_STANDARD
        for db in dbs:
            out = f'{work}/seq/{db}.{gname}.tsv'
            fmt = SEQ_FMT + (',tseq' if db in TSEQ_DBS else '')
            if not (resume and os.path.exists(out)):
                t0 = time.time()
                tmp = f'{work}/seq/tmp_{db}_{gname}'
                shutil.rmtree(tmp, ignore_errors=True)
                os.makedirs(tmp)
                res = f'{work}/seq/res_{db}_{gname}'
                tdb = seq_db_path(db)
                run_cmd([MMSEQS, 'search', qdb, tdb, res, tmp, *params, '--alignment-mode', '3', '--threads', str(threads),
                         '--split-memory-limit', mem, '-v', '1'], f'mmseqs search {db}')
                run_cmd([MMSEQS, 'convertalis', qdb, tdb, res, out, '--format-output', fmt, '--threads', str(threads), '-v', '1'], f'mmseqs convertalis {db}')
                shutil.rmtree(tmp, ignore_errors=True)
                for f in os.listdir(f'{work}/seq'):
                    if f.startswith(f'res_{db}_{gname}'):
                        os.remove(f'{work}/seq/{f}')
                log(f'  seq search {db} [{gname}] {len(gunits)} queries: {time.time() - t0:.0f}s')
            cols = fmt.split(',')
            for h in parse_tsv(out, cols):
                try:
                    for k in ('fident', 'qcov', 'tcov', 'evalue', 'bits'):
                        h[k] = float(h[k])
                    h['alnlen'] = int(h['alnlen'])
                except ValueError:
                    continue
                h['composite'] = h['fident'] * h['qcov']            # production 'db_check' similarity: fident * qcov
                if h['evalue'] <= E_SIG or (gname == 'short' and h['composite'] >= SHORT_COMPOSITE_MIN):
                    h['profile'] = gname
                    hits_by_db[db][h['query']].append(h)
    return hits_by_db


def best_hit(hits: list):
    return max(hits, key=lambda h: (h['composite'], -h['evalue'])) if hits else None


# ---------------------------------------------------------------------------------------------------------------- structure search
def run_struct_search(qdir: str, work: str, threads: int, exhaustive: bool, resume: bool, sdbs: list) -> dict:
    """foldseek easy-search, TM-align mode with exact TM-scores, vs each structure DB. Returns {sdb: {query_file_id: [hit dict]}}."""
    out_all: dict = {}
    os.makedirs(f'{work}/struct', exist_ok=True)
    for sdb in sdbs:
        out = f'{work}/struct/{sdb}.tsv'
        if not (resume and os.path.exists(out)):
            t0 = time.time()
            tmp = f'{work}/struct/tmp_{sdb}'
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            cmd = [FOLDSEEK, 'easy-search', qdir, STRUCT_DBS[sdb], out, tmp, '--alignment-type', '1', '-e', '10', '--max-seqs', '2000',
                   '--threads', str(threads), '--exact-tmscore', '1', '--format-output', FS_FMT, '-v', '1']
            if exhaustive:
                cmd += ['--exhaustive-search', '1']
            run_cmd(cmd, f'foldseek easy-search {sdb}')
            shutil.rmtree(tmp, ignore_errors=True)
            log(f'  struct search {sdb} ({"exhaustive" if exhaustive else "prefilter"}): {time.time() - t0:.0f}s')
        by = defaultdict(list)
        for h in parse_tsv(out, FS_FMT.split(',')):
            try:
                for k in ('qtmscore', 'ttmscore', 'alntmscore', 'qcov', 'tcov', 'fident', 'rmsd', 'evalue', 'bits'):
                    h[k] = float(h[k])
                for k in ('alnlen', 'qstart', 'qend', 'tstart', 'tend'):
                    h[k] = int(float(h[k]))
            except ValueError:
                continue
            m = re.match(r'(q\d+)', h['query'])
            if m:
                by[m.group(1)].append(h)
        out_all[sdb] = by
    return out_all


def summarize_struct(hits: list, qlen: int) -> dict:
    """Per-DB structural summary. Rule (whole chain = one domain): high/moderate if a hit has query-normalised TM >= 0.8/0.5 and covers >= 70 % of the query.
    Union diagnostics: query residues covered by the union of alignments (>= 40 aa) with alignment-normalised TM >= 0.5 / 0.8."""
    if not hits:
        return {'n_hits': 0, 'level': 'low', 'level_union': 'low', 'best': None}
    best = max(hits, key=lambda h: h['qtmscore'])
    has_high = any(h['qtmscore'] >= TM_HIGH and h['qcov'] >= STRUCT_COVERAGE for h in hits)
    has_mod = any(h['qtmscore'] >= TM_MODERATE and h['qcov'] >= STRUCT_COVERAGE for h in hits)

    def union_cov(thr):
        cov = set()
        for h in hits:
            if h['alntmscore'] >= thr and h['qend'] - h['qstart'] + 1 >= 40:
                cov.update(range(h['qstart'], h['qend'] + 1))
        return len(cov) / max(qlen, 1)

    u05, u08 = union_cov(TM_MODERATE), union_cov(TM_HIGH)
    return {'n_hits': len(hits), 'best': best, 'level': structural_level(has_high, has_mod),
            'level_union': structural_level(u08 >= STRUCT_COVERAGE, u05 >= STRUCT_COVERAGE), 'union05': u05, 'union08': u08,
            'best_qtm_nearest_to_cut': max((h['qtmscore'] for h in hits if h['qcov'] >= STRUCT_COVERAGE), default=0.0)}


# ---------------------------------------------------------------------------------------------------------------- main pipeline
def fmt(x, nd=3):
    if x is None:
        return 'NA'
    if isinstance(x, float):
        if math.isnan(x):
            return 'NA'
        return f'{x:.{nd}f}'
    return str(x)


def pct(x):
    return None if x is None else round(100.0 * x, 1)


def design_seq_summary(unit_ids: list, lens: dict, hits_db: dict) -> dict:
    """Length-weighted summary over the units (chains/domains) of one design for one database."""
    tot = sum(lens[u] for u in unit_ids)
    sc = idn = qc = 0.0
    hit_ids, evs, raw = [], [], []
    anyhit = False
    for u in unit_ids:
        b = best_hit(hits_db.get(u, []))
        w = lens[u] / tot
        if b:
            anyhit = True
            sc += w * b['composite']
            idn += w * b['fident']
            qc += w * b['qcov']
            hit_ids.append(b['target'])
            evs.append(b['evalue'])
            raw.append(max(h['fident'] for h in hits_db[u]))
        else:
            hit_ids.append('-')
            raw.append(0.0)
    return {'composite': sc, 'identity': idn, 'qcov': qc, 'hit': ';'.join(hit_ids), 'evalue': min(evs) if evs else None,
            'raw_identity': sum(r * lens[u] / tot for r, u in zip(raw, unit_ids)),
            'any': anyhit}


def run_pipeline(a) -> int:
    t_start = time.time()
    out = os.path.abspath(a.out)
    work = os.path.join(out, 'work')
    os.makedirs(work, exist_ok=True)
    designs = load_designs(a.input)
    n_total = len(designs)
    log(f'{n_total} designs read from {a.input} ({sum(d["status"] != "ok" for d in designs)} rejected at input)')
    numbering = Numbering(a.antpack_python)
    ok = [d for d in designs if d['status'] == 'ok']

    # ---- units (what is searched): chain, or V domain for scFv
    units, unit_of = [], {}                     # units: (uid, seq) ; unit_of: design index -> [uid]
    ab_numbered: dict = {}
    ab_designs = [d for d in ok if d['molecule_class'] in ANTIBODY_CLASSES]
    if ab_designs:
        if not numbering.available:
            for d in ab_designs:
                d['notes'].append('antibody_numbering_unavailable')
        else:
            items = [{'id': str(d['index']), 'seq': ''.join(d['chains']), 'mol': NUMBERING_MOL[d['molecule_class']]} for d in ab_designs]
            for d, r in zip(ab_designs, numbering.task('query', items)):
                ab_numbered[d['index']] = r
    for d in ok:
        uids = []
        if d['molecule_class'] == 'scfv' and len(d['chains']) == 1 and ab_numbered.get(d['index'], {}).get('domains'):
            parts = ab_numbered[d['index']]['domains']
            d['notes'].append(f'scfv_split_into_{len(parts)}_V_domains_for_search')
        else:
            parts = d['chains']
        for k, s in enumerate(parts, 1):
            uid = f'q{d["index"]:05d}u{k}'
            units.append((uid, s))
            uids.append(uid)
        unit_of[d['index']] = uids
    lens = {u: len(s) for u, s in units}
    d_by_uid = {u: d for d in ok for u in unit_of[d['index']]}
    ab_unit_set = {u for d in ok if d['molecule_class'] in ANTIBODY_CLASSES for u in unit_of[d['index']]}

    # ---- sequence searches
    seq_dbs = [db for db in SEQ_DBS if db not in a.skip_db]
    missing_dbs = [db for db in seq_dbs if not os.path.exists(seq_db_path(db) + '.dbtype')]
    if [db for db in missing_dbs if db in BLOG_SEQ_DBS + ['proteinbase']]:
        raise SystemExit(f'required sequence database(s) missing: {[(db, seq_db_path(db)) for db in missing_dbs if db in BLOG_SEQ_DBS + ["proteinbase"]]}')
    if missing_dbs:
        log(f'note: optional database(s) not present, skipped: {missing_dbs}')
    seq_dbs = [db for db in seq_dbs if db not in missing_dbs]
    a.skip_db = list(a.skip_db) + missing_dbs
    hits_by_db: dict = {db: {} for db in SEQ_DBS}
    if units and not a.skip_seq:
        log(f'sequence search: {len(units)} query units vs {seq_dbs}')
        hits_by_db.update(run_seq_search(units, work, a.threads, a.mem, seq_dbs, a.resume, ab_unit_set))
    pb_path, pb_info = proteinbase_db()

    # ---- structures
    struct_info, struct_hits = {}, {}
    qdir = f'{work}/struct_queries'
    shutil.rmtree(qdir, ignore_errors=True)
    os.makedirs(qdir)
    qfile_of = {}
    for d in ok:
        if len(d['chains']) != 1 and d['molecule_class'] != 'nanobody':
            struct_info[d['index']] = {'status': 'structure_not_used_multichain'}
            continue
        p = find_structure(a.structures, d['name'])
        if p is None:
            struct_info[d['index']] = {'status': 'structure_missing'}
            continue
        qid = f'q{d["index"]:05d}'
        si = prepare_structure(p, d['sequence'], f'{qdir}/{qid}.pdb')
        si['file'] = p
        if si['status'] == 'ok' and d['molecule_class'] in ANTIBODY_CLASSES and not a.struct_for_antibodies:
            si['status'] = 'structure_present_not_searched_antibody_scale'
            os.remove(f'{qdir}/{qid}.pdb')
        elif si['status'] == 'ok':
            qfile_of[qid] = d['index']
        struct_info[d['index']] = si
    sdbs = [s for s in STRUCT_DBS if s not in a.skip_struct_db]
    miss_s = [x for x in sdbs if not os.path.exists(STRUCT_DBS[x] + '.dbtype')]
    if [x for x in miss_s if x in STRUCT_REQUIRED] and qfile_of:
        raise SystemExit(f'required structure database(s) missing: {[(x, STRUCT_DBS[x]) for x in miss_s if x in STRUCT_REQUIRED]}')
    if miss_s:
        log(f'note: optional structure database(s) not present, skipped: {miss_s}')
        sdbs = [x for x in sdbs if x not in miss_s]
    if qfile_of and not a.skip_struct:
        log(f'structure search: {len(qfile_of)} structures vs {sdbs} ({"fast prefilter" if a.fast else "exhaustive"})')
        struct_hits = run_struct_search(qdir, work, a.threads, not a.fast, a.resume, sdbs)
    if a.skip_struct:                                     # --skip-struct / --seq-only: structures are not searched on purpose
        for si_ in struct_info.values():
            if si_['status'] == 'ok':
                si_['status'] = 'structure_search_skipped'

    # ---- CDRH3
    cdr_by_design: dict = {}
    scan_table = None
    ab_ok = [d for d in ab_designs if d['index'] in ab_numbered and not ab_numbered[d['index']]['error']]
    if ab_ok:
        # heavy chains of the PLAbDab hits (blog-faithful: CDRH3 of the whole-sequence hits)
        hit_items, seen_h = [], set()
        for d in ab_ok:
            for u in unit_of[d['index']]:
                for tdb in TSEQ_DBS:
                    for h in hits_by_db.get(tdb, {}).get(u, []):
                        if h.get('tseq') and h['target'] not in seen_h:
                            seen_h.add(h['target'])
                            hit_items.append({'id': h['target'], 'seq': h['tseq']})
        log(f'CDRH3: numbering {len(hit_items)} PLAbDab hit sequences')
        heavy_cdr = {r['id']: r for r in numbering.task('heavy', hit_items)}
        if not a.no_cdrh3_scan:
            tab = ensure_cdrh3_table(numbering)
            scan_table = load_cdrh3_table(tab)
        for d in ab_ok:
            r = ab_numbered[d['index']]
            hch = r['chains'].get('H')
            ent = {'status': 'ok', 'cdr1': None, 'cdr2': None, 'cdr3': None}
            if not hch or not hch.get('cdr3'):
                ent['status'] = 'no_valid_heavy_domain_numbered'
                cdr_by_design[d['index']] = ent
                continue
            ent.update(cdr1=hch['cdr1'], cdr2=hch['cdr2'], cdr3=hch['cdr3'], chain_pid=hch.get('percent_identity'))
            q3 = hch['cdr3']
            best = (0.0, None, None)
            top = []
            for u in unit_of[d['index']]:
                for tdb in TSEQ_DBS:
                    for h in hits_by_db.get(tdb, {}).get(u, []):
                        hc = heavy_cdr.get(h['target'])
                        if not hc or not hc.get('cdr3'):
                            continue
                        idn = cdr_identity(q3, hc['cdr3'])
                        top.append((idn, h['target'], hc['cdr3']))
                        if idn > best[0]:
                            best = (idn, h['target'], hc['cdr3'])
            top.sort(key=lambda x: -x[0])
            ent['hits_best'] = best
            ent['hits_top'] = top[:5]
            ent['n_hits_numbered'] = len(top)
            if scan_table is not None:
                sc = scan_cdrh3(q3, scan_table, top=5)
                ent['scan_top'] = sc
                ent['scan_best'] = (sc[0][0], f'{sc[0][4]}:{sc[0][3]}', sc[0][1]) if sc else (0.0, None, None)
            cdr_by_design[d['index']] = ent

    # ---- per design rows
    skipped_blog = [db for db in BLOG_SEQ_DBS if db in a.skip_db]
    partial = ''
    if a.skip_seq or skipped_blog or a.skip_struct_db:
        partial = 'skipped:' + ','.join((['sequence_search'] if a.skip_seq else []) + skipped_blog + [f'struct_db_{x}' for x in a.skip_struct_db]) + ';levels_are_NOT_valid_estimates'
    rows, hits_seq_rows, hits_struct_rows, hits_cdr_rows = [], [], [], []
    for d in designs:
        row = OrderedDict()
        row['name'] = d['name']
        row['molecule_class'] = d['molecule_class']
        row['molecule_class_input'] = d.get('molecule_class_input', d['molecule_class'])
        row['length'] = sum(len(c) for c in d['chains'])
        row['status'] = d['status']
        row['label'] = LABEL
        notes = list(d['notes'])
        if d['status'] != 'ok':
            for k in ('est_level', 'est_scale', 'est_level_conservative', 'est_level_general', 'est_level_antibody_blog', 'est_level_antibody_proteintyper_vendored'):
                row[k] = 'NA'
            row['est_notes'] = d['status']
            rows.append(row)
            continue
        uids = unit_of[d['index']]
        # sequence summaries
        sums = {}
        for db in SEQ_DBS:
            if db in a.skip_db or a.skip_seq:
                sums[db] = None
                continue
            sums[db] = design_seq_summary(uids, lens, hits_by_db.get(db, {}))
        def best_of(dbs):
            c = [(sums[db]['composite'], db) for db in dbs if sums[db]]
            if not c:
                return None, None
            b = max(c)
            return b if b[0] > 0 else (0.0, 'none')
        seq_blog, seq_blog_db = best_of(BLOG_ALL)
        seq_all, seq_all_db = best_of(SEQ_DBS)
        raw_blog = max((sums[db]['raw_identity'] for db in BLOG_ALL if sums[db]), default=None)
        raw_all = max((sums[db]['raw_identity'] for db in SEQ_DBS if sums[db]), default=None)
        row['seq_sim_blog_dbs_pct'] = pct(seq_blog)
        row['seq_sim_blog_db'] = seq_blog_db or 'NA'
        row['seq_sim_incl_proteinbase_pct'] = pct(seq_all)
        row['seq_sim_raw_identity_blog_dbs_pct'] = pct(raw_blog)
        for db in SEQ_DBS:
            s = sums[db]
            row[f'{db}_identity_pct'] = pct(s['identity']) if s and s['any'] else 'NA'      # NA = not searched or no hit (see {db}_hit)
            row[f'{db}_qcov_pct'] = pct(s['qcov']) if s and s['any'] else 'NA'
            row[f'{db}_score_pct'] = pct(s['composite']) if s else 'NA'                       # fident*qcov; 0.0 when searched and no hit
            row[f'{db}_evalue'] = (f'{s["evalue"]:.2g}' if s and s['evalue'] is not None else 'NA')
            row[f'{db}_hit'] = (s['hit'] if s and s['any'] else ('NA' if not s else 'none'))
            if s:
                for u in uids:
                    for h in sorted(hits_by_db.get(db, {}).get(u, []), key=lambda h: -h['composite'])[:5]:
                        hits_seq_rows.append((d['name'], u, db, h['target'], h['fident'], h['qcov'], h['tcov'], h['evalue'], h['composite'], h.get('theader', '')[:120]))
        for pbdb in ('proteinbase', 'proteinbase_prev'):
            if sums[pbdb] and sums[pbdb]['composite'] >= 0.95:
                notes.append(f'existing_design_in_{pbdb}({pct(sums[pbdb]["composite"])}%,{sums[pbdb]["hit"]})')
        if min(lens[u] for u in uids) < UNRELIABLE_SEQ_LEN:
            notes.append(f'short_chain<{UNRELIABLE_SEQ_LEN}aa:sequence_similarity_unreliable')
        # structure
        si = struct_info.get(d['index'], {'status': 'structure_missing'})
        qid = f'q{d["index"]:05d}'
        row['structure_status'] = si['status']
        row['structure_chain'] = si.get('chain', 'NA')
        row['structure_seq_match'] = si.get('seq_match', 'NA')
        if si.get('seq_match', '').startswith('MISMATCH'):
            notes.append('structure_sequence_MISMATCH')
        elif si.get('seq_match', '').startswith('similar'):
            notes.append('structure_sequence_differs_slightly')
        slev = slev_u = None
        qlen_struct = row['length']
        if si['status'] == 'ok' and struct_hits:
            levels, levels_u = [], []
            best_overall = None
            for sdb in sdbs:
                sm = summarize_struct(struct_hits[sdb].get(qid, []), qlen_struct)
                b = sm['best']
                row[f'fs_{sdb}_best_qtm'] = b['qtmscore'] if b else 0.0
                row[f'fs_{sdb}_best_ttm'] = b['ttmscore'] if b else 'NA'
                row[f'fs_{sdb}_qcov_pct'] = pct(b['qcov']) if b else 'NA'
                row[f'fs_{sdb}_hit'] = b['target'] if b else 'none'
                row[f'fs_{sdb}_alnlen'] = b['alnlen'] if b else 'NA'
                row[f'fs_{sdb}_fident'] = b['fident'] if b else 'NA'
                row[f'fs_{sdb}_rmsd'] = b['rmsd'] if b else 'NA'
                row[f'fs_{sdb}_level'] = sm['level']
                row[f'fs_{sdb}_level_union'] = sm['level_union']
                levels.append(sm['level'])
                levels_u.append(sm['level_union'])
                if b and (best_overall is None or b['qtmscore'] > best_overall[0]):
                    best_overall = (b['qtmscore'], sdb, b['target'])
                for h in sorted(struct_hits[sdb].get(qid, []), key=lambda h: -h['qtmscore'])[:5]:
                    hits_struct_rows.append((d['name'], sdb, h['target'], h['qtmscore'], h['ttmscore'], h['alntmscore'], h['qcov'], h['tcov'], h['alnlen'], h['fident'], h['rmsd'], h['theader'][:120]))
            rank = {'low': 0, 'moderate': 1, 'high': 2}
            slev = max(levels, key=lambda x: rank[x])
            slev_u = max(levels_u, key=lambda x: rank[x])
            row['struct_level'] = slev
            row['struct_best_qtm'] = best_overall[0] if best_overall else 0.0
            row['struct_best_db'] = best_overall[1] if best_overall else 'NA'
            row['struct_best_hit'] = best_overall[2] if best_overall else 'none'
            if row['length'] >= 150:
                notes.append('length>=150aa:no_domain_segmentation(multi-domain_proteins_may_look_less_similar_than_for_organisers)')
            if slev != slev_u:
                notes.append(f'struct_level_would_be_{slev_u}_with_union_of_domain_alignments')
            if slev != 'high' and AFDB50_RISK_LOW <= row['struct_best_qtm'] < TM_HIGH:
                # calibration on 60 public designs (reports/novelty_infrastructure.md): of the 30 whose organiser AFDB50 TM was >= 0.8, 25 had our best qTM >= 0.8 and 5 had 0.65-0.80 (none below 0.65); 5 of the 19 designs with our best qTM in 0.65-0.80 were organiser-high
                notes.append(f'afdb50_gap_risk(best_qTM={row["struct_best_qtm"]:.2f}:a_neighbour_in_AFDB50_could_make_it_high)')
        else:
            row['struct_level'] = si['status']
        # general level
        gen = gen_cons = None
        if seq_blog is not None and slev is not None:
            gen = general_level(seq_blog, slev)
            cands = [gen, general_level(seq_all, slev), general_level(seq_all, slev_u)]
            if raw_all is not None:
                cands.append(general_level(max(raw_all, seq_all), slev_u))
            gen_cons = min(cands)
        nostruct = si['status'] in ('structure_missing', 'structure_search_skipped')
        row['est_level_general'] = gen if gen is not None else (si['status'] if slev is None and nostruct else 'NA')
        if slev is None and seq_blog is not None:
            row['seq_only_upper_bound_level'] = seq_only_upper_bound(seq_blog)
            row['seq_only_upper_bound_level_incl_proteinbase'] = seq_only_upper_bound(seq_all if seq_all is not None else seq_blog)
        # antibody level
        ab_blog = ab_vend = ab_cons = None
        row['cdrh3_status'] = 'not_antibody_class' if d['molecule_class'] not in ANTIBODY_CLASSES else None
        if d['molecule_class'] in ANTIBODY_CLASSES:
            ent = cdr_by_design.get(d['index'])
            if d['index'] not in ab_numbered:
                row['cdrh3_status'] = 'antibody_numbering_unavailable'
            elif ab_numbered[d['index']]['error']:
                row['cdrh3_status'] = 'numbering_error:' + ab_numbered[d['index']]['error'][:80]
            elif ent is None or ent['status'] != 'ok':
                row['cdrh3_status'] = (ent or {}).get('status', 'no_valid_heavy_domain_numbered')
                notes.append('antibody_scale_not_applicable:' + row['cdrh3_status'])
            else:
                row['cdrh3_status'] = 'ok'
                row['cdrh1'], row['cdrh2'], row['cdrh3'] = ent['cdr1'], ent['cdr2'], ent['cdr3']
                row['cdrh3_len'] = len(ent['cdr3'])
                hb = ent['hits_best']
                n_num = ent['n_hits_numbered']
                hits_id = hb[0] if n_num else None                 # None: no PLAbDab hit could be numbered -> hit-based CDRH3 undetermined
                row['cdrh3_best_id_plabdab_hits_pct'] = pct(hits_id) if hits_id is not None else 'NA'
                row['cdrh3_best_hit'] = (hb[1] or 'none') if n_num else 'NA'
                row['cdrh3_best_hit_cdr'] = (hb[2] or 'NA') if n_num else 'NA'
                row['n_plabdab_hits_numbered'] = n_num
                sb = ent.get('scan_best')
                row['cdrh3_best_id_scan_pct'] = pct(sb[0]) if sb else 'NA'
                row['cdrh3_best_scan_hit'] = sb[1] if sb and sb[1] else ('NA' if not sb else 'none')
                row['cdrh3_best_scan_cdr'] = sb[2] if sb and sb[2] else 'NA'
                for idn, tid, c3 in ent['hits_top']:
                    hits_cdr_rows.append((d['name'], 'plabdab_mmseqs_hits', tid, ent['cdr3'], c3, idn))
                for idn, c3, n, tid, lab in ent.get('scan_top', []):
                    hits_cdr_rows.append((d['name'], 'cdrh3_table_scan', f'{lab}:{tid}(n={n})', ent['cdr3'], c3, idn))
                gsim = seq_blog if seq_blog is not None else None
                row['ab_global_sim_pct'] = pct(gsim)
                id_head = hits_id if hits_id is not None else (sb[0] if sb else None)
                if hits_id is None and id_head is not None:
                    notes.append('cdrh3_headline_from_table_scan_only(no_plabdab_mmseqs_hit_could_be_numbered)')
                if gsim is None:
                    row['cdrh3_status'] = 'ok_but_sequence_search_skipped'
                elif id_head is None:
                    row['cdrh3_status'] = 'ok_but_no_cdrh3_comparison_possible'
                else:
                    ab_blog = antibody_level_blog(id_head, gsim)
                    ab_vend = antibody_level_vendored(id_head, gsim, d['molecule_class'])
                    id_c = max(hits_id or 0.0, sb[0] if sb else 0.0)
                    gs_c = max(gsim, seq_all if seq_all is not None else 0.0)
                    ab_cons = min(antibody_level_blog(id_c, gs_c), antibody_level_vendored(id_c, gs_c, d['molecule_class']), ab_blog, ab_vend)
                    if sb and hits_id is not None and sb[0] - hits_id > 0.05:
                        notes.append(f'cdrh3_scan_finds_closer_match_than_mmseqs_hits({pct(sb[0])}%_vs_{pct(hits_id)}%)')
                    if ab_vend != ab_blog:
                        notes.append(f'blog_vs_vendored_ProteinTyper_rule_differ({ab_blog}_vs_{ab_vend})')
                    for nm, val, cut in (('cdrh3_id', id_head, CDR_DE_NOVO), ('cdrh3_id', id_head, CDR_KNOWN), ('global_sim', gsim, GLOBAL_NOVEL), ('global_sim', gsim, GLOBAL_KNOWN)):
                        if abs(val - cut) <= NEAR_MARGIN:
                            notes.append(f'near_threshold:{nm}={pct(val)}%_vs_{int(cut * 100)}%')
        row['est_level_antibody_blog'] = ab_blog if ab_blog is not None else 'NA'
        row['est_level_antibody_proteintyper_vendored'] = ab_vend if ab_vend is not None else 'NA'
        # headline
        if d['molecule_class'] in ANTIBODY_CLASSES and ab_blog is not None:
            row['est_level'], row['est_scale'] = ab_blog, 'antibody_cdrh3'
            cons = ab_cons
        elif gen is not None:
            row['est_level'], row['est_scale'] = gen, 'general'
            cons = gen_cons
            if d['molecule_class'] in ANTIBODY_CLASSES:
                notes.append('antibody_scale_unavailable_fell_back_to_general_scale')
        else:
            row['est_level'] = si['status'] if (d['molecule_class'] not in ANTIBODY_CLASSES and nostruct) else 'NA'
            row['est_scale'] = 'general' if d['molecule_class'] not in ANTIBODY_CLASSES else 'antibody_cdrh3'
            cons = None
        row['est_level_conservative'] = cons if cons is not None else row['est_level'] if row['est_level'] in ('structure_missing', 'structure_search_skipped', 'NA') else 'NA'
        # near-threshold flags for the general scale
        if row['est_scale'] == 'general' and seq_blog is not None:
            for cut in (SEQ_MID, SEQ_HIGH):
                if abs(seq_blog - cut) <= NEAR_MARGIN:
                    notes.append(f'near_threshold:seq_sim={pct(seq_blog)}%_vs_{int(cut * 100)}%')
        if slev is not None:
            q = max((row.get(f'fs_{s}_best_qtm', 0.0) for s in sdbs if isinstance(row.get(f'fs_{s}_best_qtm', 0.0), float)), default=0.0)
            for cut in (TM_MODERATE, TM_HIGH):
                if abs(q - cut) <= NEAR_MARGIN:
                    notes.append(f'near_threshold:best_qTM={q:.2f}_vs_{cut}')
        if partial:
            notes.insert(0, 'PARTIAL_RUN(' + partial + ')')
        row['est_notes'] = ';'.join(notes) if notes else ''
        rows.append(row)

    # ---- write
    ordered = ['name', 'molecule_class', 'molecule_class_input', 'length', 'status', 'label', 'est_level', 'est_scale', 'est_level_conservative', 'est_level_general',
               'est_level_antibody_blog', 'est_level_antibody_proteintyper_vendored', 'seq_only_upper_bound_level', 'est_notes']
    allcols = list(ordered)
    for r in rows:
        for k in r:
            if k not in allcols:
                allcols.append(k)
    tsv = os.path.join(out, 'novelty_estimates.tsv')
    with open(tsv, 'w', newline='') as fh:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow(allcols)
        for r in rows:
            w.writerow([fmt(r.get(c, 'NA')) if not isinstance(r.get(c), str) else r.get(c) for c in allcols])
    with open(os.path.join(out, 'hits_seq.tsv'), 'w') as fh:
        fh.write('design\tunit\tdb\ttarget\tfident\tqcov\ttcov\tevalue\tcomposite\ttarget_header\n')
        for t in hits_seq_rows:
            fh.write('\t'.join((f'{x:.3g}' if k == 7 else fmt(x, 4)) if isinstance(x, float) else str(x) for k, x in enumerate(t)) + '\n')   # column 7 = evalue
    with open(os.path.join(out, 'hits_struct.tsv'), 'w') as fh:
        fh.write('design\tstruct_db\ttarget\tqtm\tttm\talntm\tqcov\ttcov\talnlen\tfident\trmsd\ttarget_header\n')
        for t in hits_struct_rows:
            fh.write('\t'.join(fmt(x, 4) if isinstance(x, float) else str(x) for x in t) + '\n')
    with open(os.path.join(out, 'hits_cdrh3.tsv'), 'w') as fh:
        fh.write('design\tsource\ttarget\tquery_cdrh3\ttarget_cdrh3\tidentity\n')
        for t in hits_cdr_rows:
            fh.write('\t'.join(fmt(x, 4) if isinstance(x, float) else str(x) for x in t) + '\n')

    info = {
        'label': LABEL, 'finished_utc': now_utc(), 'seconds': round(time.time() - t_start, 1), 'command': sys.argv, 'cwd': os.getcwd(), 'script': SELF, 'script_sha256': sha256_file(SELF),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename, 'python': sys.version.split()[0],
        'input': os.path.abspath(a.input), 'input_sha256': sha256_file(a.input), 'structures_dir': a.structures, 'n_designs': n_total,
        'tools': {'mmseqs': tool_version(MMSEQS), 'foldseek': tool_version(FOLDSEEK), 'antpack': numbering.version() if numbering.available else 'unavailable',
                  'numbering_mode': 'direct' if numbering.direct else 'subprocess:' + a.antpack_python,
                  'binder_prescreen_commit': subprocess.run(['git', '-C', PRESCREEN_REPO, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()},
        'databases': {'sequence_dir': f'{EGFR_NOV}/mmdb', 'sequence_dbs': {db: seq_db_path(db) for db in SEQ_DBS}, 'sequence_dbs_used': [db for db in SEQ_DBS if db not in a.skip_db and not a.skip_seq], 'proteinbase': pb_info,
                      'structure_dbs': {k: {'path': STRUCT_DBS[k], 'present': os.path.exists(STRUCT_DBS[k] + '.dbtype'),
                                            'version_file': (open(STRUCT_DBS[k] + '.version').read().strip() if os.path.exists(STRUCT_DBS[k] + '.version') else None)}
                                        for k in STRUCT_DBS},
                      'egfr_provenance_txt': open(f'{EGFR_NOV}/PROVENANCE.txt').read() if os.path.exists(f'{EGFR_NOV}/PROVENANCE.txt') else None,
                      'cdrh3_table': json.load(open(f'{OWN_DB}/cdrh3_table.json')) if os.path.exists(f'{OWN_DB}/cdrh3_table.json') else None},
        'parameters': {'seq_profile_standard': PROFILE_STANDARD, 'seq_profile_short': PROFILE_SHORT, 'e_sig': E_SIG, 'struct_mode': 'prefilter' if a.fast else 'exhaustive',
                       'threads': a.threads, 'mem': a.mem, 'thresholds': {'seq_mid': SEQ_MID, 'seq_high': SEQ_HIGH, 'tm_moderate': TM_MODERATE, 'tm_high': TM_HIGH,
                                                                           'struct_coverage': STRUCT_COVERAGE, 'cdr_de_novo': CDR_DE_NOVO, 'cdr_known': CDR_KNOWN,
                                                                           'global_novel': GLOBAL_NOVEL, 'global_known': GLOBAL_KNOWN}},
    }
    json.dump(info, open(os.path.join(out, 'run_info.json'), 'w'), indent=1, default=str)
    write_summary(out, rows, info, pb_info)
    if not a.keep_work:
        for sub in ('seq', 'struct'):
            for f in os.listdir(f'{work}/{sub}') if os.path.isdir(f'{work}/{sub}') else []:
                if f.startswith(('qdb_', 'tmp_', 'res_')):
                    p = f'{work}/{sub}/{f}'
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
        shutil.rmtree(qdir, ignore_errors=True)
    log(f'done in {time.time() - t_start:.0f}s -> {tsv}')
    return 0


LIMITS = [
    'ESTIMATE ONLY. Not the organiser-assigned level; Proteinbase will compute its own ProteinTyper value.',
    'Structure axis: whole chain treated as ONE domain (no TED-style 3-predictor domain segmentation); "union" diagnostic columns approximate multi-domain cases.',
    'Structure databases are PDB100 (Foldseek, PDB_DATE 2025-01-01: structures released after that are missing), AFDB-Swiss-Prot v6 and CATH50 v4.3.0; NOT AFDB50 (122 GB download) / TED. '
    'The organisers\' older ProteinTyper metrics used PDB100 + AFDB50 + CATH50. Missing databases can only UNDER-state structural similarity, i.e. OVER-state novelty (optimistic).',
    'Structures are supplied by the user (predicted binder structures); the organisers use ESMFold2-Fast (not available here) - small differences in TM are expected.',
    'Sequence similarity = best fident*qcov of an MMseqs2 hit (E<=1e-3) per database (the "db_check" composite of binder-prescreen); the organisers\' exact formula/settings/database versions are not published.',
    'The blog databases are used for the level: SwissProt, PDB, PLAbDab (EGFR snapshot, paired+unpaired), THPdb v1, EBI patents, plus - when present - PLAbDab-nano and Thera-SAbDab from our prescreen build '
    '(the blog says "the therapeutic-antibody database"; we cannot tell whether that is Thera-SAbDab or THPdb, so both are searched). Proteinbase designs are reported separately and enter only the conservative level.',
    'Patent database = EBI patent FASTA (USPTO/EPO/JPO/KIPO) snapshot of 2026-08/09; not the USPTO-only set of binder-prescreen.',
    'CDRH3: IMGT numbering by antpack through the ProteinTyper code vendored in binder-prescreen; hit set = MMseqs2 hits in PLAbDab (blog) + an exhaustive scan of a CDRH3 table (PLAbDab, THPdb, PLAbDab-nano, Thera-SAbDab) as a conservative extension.',
    'Unpublished designs of other participants cannot be seen (Proteinbase snapshot lists public designs only).',
]


def write_summary(out: str, rows: list, info: dict, pb_info: dict) -> None:
    lines = [f'NOVELTY ESTIMATE  ({LABEL})', f'finished {info["finished_utc"]}  job={info["slurm_job_id"]}  host={info["host"]}',
             f'input {info["input"]}  designs={info["n_designs"]}',
             f'mmseqs {info["tools"]["mmseqs"]} | foldseek {info["tools"]["foldseek"]} | antpack {info["tools"]["antpack"]} | binder-prescreen {info["tools"]["binder_prescreen_commit"][:10]}',
             f'proteinbase snapshot: {pb_info.get("source")} retrieved {pb_info.get("retrieved_utc")} ({pb_info.get("unique_sequences")} unique sequences)'
             + (f'  WARNING: {pb_info["warning"]}' if pb_info.get('warning') else ''), '']
    hdr = ['name', 'class', 'len', 'est_level', 'scale', 'conservative', 'general', 'ab_blog', 'ab_vend', 'seq%', 'struct', 'cdrh3%', 'notes']
    lines.append('\t'.join(hdr))
    for r in rows:
        lines.append('\t'.join(('NA' if x is None else str(x)) for x in [r.get('name'), r.get('molecule_class'), r.get('length'), r.get('est_level'), r.get('est_scale'),
                                                  r.get('est_level_conservative'), r.get('est_level_general'), r.get('est_level_antibody_blog'),
                                                  r.get('est_level_antibody_proteintyper_vendored'), r.get('seq_sim_blog_dbs_pct', 'NA'),
                                                  r.get('struct_level', 'NA'), r.get('cdrh3_best_id_plabdab_hits_pct', 'NA'), r.get('est_notes', '')]))
    lines += ['', 'HOW TO READ: est_level = level of the scale that applies (antibody CDRH3 scale for nanobody/scFv/Fab, general scale otherwise); est_level_conservative = lowest level over the variants '
              '(Proteinbase designs included, raw identity, union-of-domains structure, exhaustive CDRH3 table scan, ProteinTyper-vendored cut points); structure_missing = no structure file supplied '
              '(nothing is predicted here; seq_only_upper_bound_level is the best level still possible). Notes starting with near_threshold / afdb50_gap_risk mark designs whose level could flip.']
    lines += ['', 'LIMITS / APPROXIMATIONS:'] + [f'- {x}' for x in LIMITS]
    open(os.path.join(out, 'novelty_summary.txt'), 'w').write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------------------------------------------- submit / selftest / cli
def submit(a) -> int:
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    py = os.environ.get('TFR1_PY', f'{ROOT}/envs/analysis/bin/python')
    passthru = [f'--input {os.path.abspath(a.input)}', f'--out {out}', '--threads $SLURM_CPUS_PER_TASK', f'--mem {int(a.mem_gb * 0.6)}G']
    if a.structures:
        passthru.append(f'--structures {os.path.abspath(a.structures)}')
    for flag in ('fast', 'struct_for_antibodies', 'no_cdrh3_scan', 'resume', 'keep_work', 'skip_seq', 'skip_struct'):
        if getattr(a, flag):
            passthru.append('--' + flag.replace('_', '-'))
    if a.skip_db:
        passthru.append('--skip-db ' + ' '.join(a.skip_db))
    if a.skip_struct_db:
        passthru.append('--skip-struct-db ' + ' '.join(a.skip_struct_db))
    if a.refresh_proteinbase:
        passthru.append('--refresh-proteinbase')
    script = f"""#!/bin/bash
#SBATCH -A gerstein
#SBATCH -p day
#SBATCH -c {a.cpus}
#SBATCH --mem={a.mem_gb}G
#SBATCH -t {a.time}
#SBATCH -J tfr1_novelty
#SBATCH -o {out}/slurm_%j.log
set -uo pipefail
source {ROOT}/envs/tfr1_env.sh
export KMP_AFFINITY=disabled
echo "JOB_START $(date -u +%FT%TZ) job=$SLURM_JOB_ID host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
{py} {SELF} {' '.join(passthru)}
rc=$?
echo "JOB_END $(date -u +%FT%TZ) exit=$rc"
exit $rc
"""
    path = os.path.join(out, 'job.sbatch')
    open(path, 'w').write(script)
    p = subprocess.run(['sbatch', '--parsable', path], capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr)
        return 1
    jid = p.stdout.strip().split(';')[0]
    json.dump({'job_id': jid, 'script': path, 'submitted_utc': now_utc()}, open(os.path.join(out, 'submitted.json'), 'w'))
    print(f'submitted batch job {jid} ({path})')
    if a.wait:
        while True:
            time.sleep(30)
            s = subprocess.run(['sacct', '-j', jid, '-n', '-P', '-o', 'State', '-X'], capture_output=True, text=True).stdout.strip().split('\n')[0]
            if s and s.split()[0] not in ('PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'REQUEUED', 'SUSPENDED', ''):
                print(f'job {jid} finished: {s}')
                return 0 if s.startswith('COMPLETED') else 1
    return 0


def in_batch_job() -> bool:
    """True inside an sbatch job (scontrol BatchFlag=1); False for login shells and for interactive allocations (srun/salloc), which also carry $SLURM_JOB_ID."""
    jid = os.environ.get('SLURM_JOB_ID')
    if not jid:
        return False
    try:
        out = subprocess.run(['scontrol', 'show', 'job', '-o', jid], capture_output=True, text=True, timeout=30).stdout
        return 'BatchFlag=1' in out
    except Exception:  # noqa: BLE001
        return False


def selftest() -> int:
    import random
    fails = []

    def chk(cond, msg):
        if not cond:
            fails.append(msg)

    # general scale: exhaustive table over the blog rules
    cases = [(0.0, 'low', 4), (0.30, 'low', 4), (0.31, 'low', 3), (0.0, 'moderate', 3), (0.30, 'moderate', 3), (0.31, 'moderate', 2), (0.70, 'moderate', 2),
             (0.71, 'moderate', 1), (0.71, 'low', 2), (0.70, 'low', 3), (0.0, 'high', 2), (0.5, 'high', 2), (0.71, 'high', 1), (1.0, 'high', 1), (1.0, 'low', 2)]
    for s, st, exp in cases:
        chk(general_level(s, st) == exp, f'general_level({s},{st}) != {exp}')
    # antibody scale (blog table)
    abc = [(0.96, 0.5, 1), (0.95, 0.5, 1), (0.80, 0.96, 1), (0.70, 0.95, 1), (0.80, 0.90, 2), (0.70, 0.5, 2), (0.949, 0.949, 2), (0.69, 0.70, 3),
           (0.69, 0.99, 3), (0.69, 0.69, 4), (0.0, 0.0, 4), (0.3, 0.699, 4)]
    for c, g, exp in abc:
        chk(antibody_level_blog(c, g) == exp, f'antibody_level_blog({c},{g}) != {exp}')
    chk(antibody_level_vendored(0.5, 0.96, 'nanobody') == 1, 'vendored prior-art short circuit')
    chk(antibody_level_vendored(0.5, 0.67, 'nanobody') == 3 and antibody_level_vendored(0.5, 0.67, 'scfv') == 4, 'vendored per-class 3/4 cut')
    # edit distance: DP vs bit-parallel vs known values
    chk(levenshtein('kitten', 'sitting') == 3 and lev_bitparallel('kitten', 'sitting') == 3, 'kitten/sitting')
    chk(lev_bitparallel('', 'abc') == 3 and lev_bitparallel('abc', '') == 3 and lev_bitparallel('abc', 'abc') == 0, 'edge cases')
    rng = random.Random(5)
    aa = 'ACDEFGHIKLMNPQRSTVWY'
    for _ in range(3000):
        la, lb = rng.randint(1, 30), rng.randint(1, 30)
        a_ = ''.join(rng.choice(aa[:rng.randint(2, 20)]) for _ in range(la))
        b_ = ''.join(rng.choice(aa[:rng.randint(2, 20)]) for _ in range(lb))
        d1, d2 = levenshtein(a_, b_), lev_bitparallel(a_, b_)
        if d1 != d2:
            fails.append(f'lev mismatch {a_} {b_}: dp={d1} bp={d2}')
            break
        md = rng.randint(0, 8)
        dm = levenshtein(a_, b_, md)
        chk((dm == d1) if d1 <= md else (dm == md + 1), f'bounded lev wrong for {a_} {b_} md={md}: {dm} vs {d1}')
    chk(abs(cdr_identity('AAAA', 'AAAB') - 0.75) < 1e-9 and cdr_identity('', 'A') == 0.0, 'cdr_identity')
    # scan vs brute force
    cdrs = [''.join(rng.choice(aa) for _ in range(rng.randint(6, 22))) for _ in range(400)]
    tab: dict = defaultdict(list)
    for i, c in enumerate(cdrs):
        tab[len(c)].append((c, 1, f'id{i}', 'test'))
    for _ in range(15):
        q = ''.join(rng.choice(aa) for _ in range(rng.randint(6, 22)))
        if rng.random() < 0.5:
            q = cdrs[rng.randrange(len(cdrs))][:-1] + 'A'
        bf = max(cdr_identity(q, c) for c in cdrs)
        sc = scan_cdrh3(q, tab, top=5)
        chk(abs(sc[0][0] - bf) < 1e-9, f'scan best {sc[0][0]} != brute force {bf}')
    # PDB parsing / chain choice
    pdb = ['ATOM      1  N   ALA A   1      11.104  13.207   2.100  1.00  0.00           N',
           'ATOM      2  CA  ALA A   1      12.560  13.200   2.100  1.00  0.00           C',
           'ATOM      3  N   GLY A   2      13.000  14.000   3.000  1.00  0.00           N',
           'ATOM      4  CA  GLY A   2      14.000  14.500   3.000  1.00  0.00           C',
           'ATOM      5  CA  SER B   1      20.000  14.500   3.000  1.00  0.00           C',
           'HETATM    6  O   HOH A 101      30.000  14.500   3.000  1.00  0.00           O',
           'ENDMDL', 'ATOM      7  CA  TRP A   9      1.0 1.0 1.0']
    ch = parse_pdb_chains(pdb)
    chk(chain_sequence(ch['A']) == 'AG' and chain_sequence(ch['B']) == 'S' and len(ch) == 2, 'parse_pdb_chains')
    if fails:
        print('SELFTEST FAILED:\n  ' + '\n  '.join(fails))
        return 1
    print('SELFTEST OK: level tables (general + antibody blog + vendored), bit-parallel Levenshtein vs DP (3000 random pairs), bounded DP, CDRH3 scan vs brute force, PDB parsing')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', help='CSV: name,sequence,molecule_class')
    ap.add_argument('--structures', help='directory with {name}.pdb / .pdb.gz / .cif (predicted structure of the binder; a complex is fine, the chain matching the sequence is used), or a CSV/TSV mapping name -> path')
    ap.add_argument('--out', help='output directory')
    ap.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--mem', default='24G', help='mmseqs --split-memory-limit')
    ap.add_argument('--submit', action='store_true', help='write OUT/job.sbatch and sbatch it (partition day, account gerstein)')
    ap.add_argument('--wait', action='store_true', help='with --submit: poll until the job ends')
    ap.add_argument('--cpus', type=int, default=16)
    ap.add_argument('--mem-gb', type=int, default=48)
    ap.add_argument('--time', default='06:00:00')
    ap.add_argument('--refresh-proteinbase', action='store_true', help='re-download the PUBLIC Proteinbase design list into db/novelty/proteinbase and rebuild its MMseqs2 DB')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--fast', action='store_true', help='Foldseek prefilter search instead of exhaustive (much faster, may miss weak folds)')
    ap.add_argument('--struct-for-antibodies', action='store_true', help='also search structures of nanobody/scFv/Fab (not used by the antibody scale)')
    ap.add_argument('--no-cdrh3-scan', action='store_true', help='skip the exhaustive CDRH3 table scan (blog-faithful hit-based CDRH3 only)')
    ap.add_argument('--resume', action='store_true', help='reuse existing search outputs in OUT/work')
    ap.add_argument('--keep-work', action='store_true')
    ap.add_argument('--skip-seq', action='store_true')
    ap.add_argument('--skip-struct', '--seq-only', dest='skip_struct', action='store_true', help='do not search structures (sequence axis and the antibody CDRH3 scale only; protein levels show structure_search_skipped)')
    ap.add_argument('--skip-db', nargs='*', default=[], choices=SEQ_DBS, help='skip sequence databases (e.g. patents for a quick test)')
    ap.add_argument('--skip-struct-db', nargs='*', default=[], choices=list(STRUCT_DBS))
    ap.add_argument('--antpack-python', default=PRESCREEN_PY, help='interpreter with antpack + binder-prescreen (used if the current one has none)')
    ap.add_argument('--_helper', help=argparse.SUPPRESS)
    ap.add_argument('--_helper_in', help=argparse.SUPPRESS)
    ap.add_argument('--_helper_out', help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a._helper:                                                    # subprocess mode, runs under an interpreter with antpack
        if a._helper == 'build_cdrh3_table':
            build_cdrh3_table(a._helper_out, json.loads(a._helper_in))
        else:
            items = json.load(open(a._helper_in))
            json.dump(helper_dispatch(a._helper, items), open(a._helper_out, 'w'))
        return 0
    if a.selftest:
        return selftest()
    if a.refresh_proteinbase and not (a.submit and a.input):
        refresh_proteinbase()
        if not a.input:
            return 0
    if not (a.input and a.out):
        ap.error('--input and --out are required (unless --refresh-proteinbase or --selftest alone)')
    if a.submit:
        return submit(a)
    if not in_batch_job() and not os.environ.get('NOVELTY_ALLOW_LOCAL'):
        print('refusing to run the heavy searches outside an sbatch job (data contract 2; an interactive allocation also has $SLURM_JOB_ID but only ~2 cpus). '
              'Use --submit, or export NOVELTY_ALLOW_LOCAL=1 for tiny tests.', file=sys.stderr)
        return 2
    return run_pipeline(a)


if __name__ == '__main__':
    sys.exit(main())
