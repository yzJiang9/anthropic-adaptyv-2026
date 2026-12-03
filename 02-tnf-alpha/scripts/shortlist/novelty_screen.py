#!/usr/bin/env python3
"""novelty_screen.py -- SHORTLIST-TRACK COPY of scripts/novelty/novelty_screen.py (sha256 c83d5dff3cbaac8d2d22991c2ba97a6660758268075c87bfe6775f7b3fa17634 at copy time, 2026-10-08).
The original is untouched.  Changes made in this copy (each marked 'SHORTLIST FIX'):
  S1  cmd_seq/merge : the original runs only the k-mer prefilter + gapped alignment.  For targets with < SMALL_DB_MAX sequences (thpdb, tnf_known, proteinbase) the code now ALSO
                  runs --exhaustive-search 1 (every pair aligned; written to seq/<db>.exh.tsv) and the merge step takes the UNION of both hit lists (per query-target pair the lower
                  e-value).  Reason (measured, 3 designs vs tnf_known): the prefilter returned 1 hit, exhaustive alignment 5, one of them significant at e = 7e-4.  Neither mode is a superset
                  of the other with the default composition-bias correction / masking: the prefilter found tnf_8cd6d473d515 vs Proteinbase:ivory-moth-willow (e = 8.5e-14) that the exhaustive
                  mode missed, the exhaustive mode found tnf_dfa60fc4a6d8 vs Proteinbase:dark-bat-orchid (e = 2.7e-11) that the prefilter missed (exhaustive mode with
                  --comp-bias-corr 0 --mask 0 gives 256 instead of 42 hits for the first design: the helical-bundle sequences are strongly composition-biased).  A union never hides a hit.
                  `seq --mode exhaustive --dbs ...` runs the exhaustive mode alone for any database (used for a sensitivity check on swissprot / pdb / plabdab).
  S2  merge     : Foldseek's 'rmsd' column is NOT in Angstrom in --alignment-type 1 mode (same pair: Foldseek 0.103, US-align 0.98 A over 92 residues, identical TM-scores);
                  the column is kept but renamed rmsd_foldseek_raw so that nobody reads it as A.  It is not used for any decision.
  S3  merge     : all result files are written to <name>.tmp and renamed (atomic), so concurrent readers never see a truncated file.
  S4  cmd_esm   : uses scripts/shortlist/esmfold_monomer.py (adds pTM / per-residue pLDDT; device from $ESM_DEVICE, default cpu) instead of esmfold_predict.py.
  S5  scope.json: records tool versions (mmseqs, foldseek, diamond).
Original description follows.

novelty_screen.py -- Adaptyv/Proteinbase-style novelty screen for designed binders (TNF-alpha campaign port).

Port of EGFR/scripts/r3_novelty.py (same scoring logic, same 4-level scale).  It re-implements, as far as publicly
documented (blog 'What does de novo actually mean? Protein novelty in Proteinbase', snapshot
rules/snapshots/20261006T022746Z/raw/adaptyv_blog_novelty.html), the organisers' novelty assessment:

  sequence : MMseqs2 (-s 7.5, -e 1, --max-seqs 1000, exact identities via --alignment-mode 3) against SwissProt, PDB seqres,
             PLAbDab, THPdb, Proteinbase (all earlier submissions), EBI patent protein sequences (USPTO/EPO/JPO/KIPO) and the
             TNF-specific 'tnf_known' DB; DIAMOND --sensitive against UniRef90 as an extra (not named in the blog).
  structure: structure of the binder (chain of the Boltz-2 refolded complex = src 'cplx'; optionally ESMFold of the sequence
             = src 'esm') -> domain segmentation (only chains >= 150 aa; heuristic, NOT the TED consensus of the organisers)
             -> Foldseek exhaustive TM-align with exact TM-score (qtmscore, normalised by query length) against PDB(100) and
             AFDB Swiss-Prot.
  levels   : blog thresholds (stricter on the sequence axis than the submit-form text):
               sequence similarity : moderate > 30 %, high > 70 %   (max identity over significant hits, e <= 1e-3)
               structure           : high = >= 70 % of residues in domains matching at TM >= 0.8
                                     moderate = > 70 % of residues in domains matching at TM >= 0.5
               level 1 = seq > 70 % and structure >= moderate
               level 2 = seq > 70 % alone, or structure high, or (seq > 30 % and structure >= moderate)
               level 3 = seq > 30 % or structure moderate (only one of the two)
               level 4 = seq <= 30 % and structure < moderate
             The submit-form text differs (seq moderate 50 %, structure 'high' = >= 50 % of residues at TM >= 0.8; level 1
             wording 'highly similar in both').  The form variant is reported as 'novelty_level_formtext' (an interpretation of
             UI text: unverified), the stricter of the two as 'novelty_level_strictest'; all raw numbers are in the output.

Input table (TSV or CSV): design_id, sequence, complex_cif, binder_chain (default A); aliases name/seq/pdb/chain are accepted.
complex_cif may be mmCIF or PDB; only the binder chain is used.  Rows without a readable structure are screened by sequence only.

Steps (all share one work dir):  prep | seq | uniref90 | esm | struct --src cplx|esm --shard i/n [--sdbs pdb afsp] | merge | selftest
Normally driven by scripts/novelty/run_novelty.sh <designs.tsv> <outdir>, which submits everything to Slurm and waits.
Run with the analysis venv ($TNF_PY: gemmi needed for prep only).  All EGFR paths are used READ-ONLY.
"""
import argparse, csv, glob, json, math, os, re, subprocess, sys, time
from collections import OrderedDict, defaultdict

# ---------------------------------------------------------------------------------------------- configuration
HERE = os.path.dirname(os.path.abspath(__file__))
TNF = os.environ.get('TNF_ROOT') or os.path.abspath(os.path.join(HERE, '..', '..'))
EGFR = os.environ.get('EGFR_ROOT', '/gpfs/gibbs/pi/gerstein/yj329/EGFR')      # READ-ONLY: tools and large databases
EGFR_NOV = f'{EGFR}/db/novelty'
NOV_DB = os.environ.get('TNF_NOVELTY_DB', f'{TNF}/novelty/db')                 # DBs built for this campaign
MMSEQS = os.environ.get('MMSEQS', f'{EGFR}/tools/mmseqs_static/bin/mmseqs')
FOLDSEEK = os.environ.get('FOLDSEEK', f'{EGFR}/tools/foldseek_dist/bin/foldseek')
UNIREF90 = os.environ.get('UNIREF90_DB', f'{EGFR}/db/uniref90')                # DIAMOND db prefix (uniref90.dmnd)
SEQ_DB_PATH = OrderedDict([
    ('swissprot', f'{EGFR_NOV}/mmdb/swissprot'),
    ('pdb', f'{EGFR_NOV}/mmdb/pdb'),
    ('plabdab', f'{EGFR_NOV}/mmdb/plabdab'),
    ('thpdb', f'{EGFR_NOV}/mmdb/thpdb'),
    ('proteinbase', f'{NOV_DB}/mmdb/proteinbase'),    # rebuilt from the newest Proteinbase export (build_db.py)
    ('tnf_known', f'{NOV_DB}/mmdb/tnf_known'),        # TNF-specific known binders / designs (build_db.py)
    ('patents', f'{EGFR_NOV}/mmdb/patents'),
])
SEQ_DBS = list(SEQ_DB_PATH)                             # + 'uniref90' (DIAMOND, separate step)
ALL_SEQ_DBS = SEQ_DBS + ['uniref90']
STRUCT_DBS = OrderedDict([('pdb', f'{EGFR_NOV}/fs_pdb/pdb'), ('afsp', f'{EGFR_NOV}/fs_afsp/afsp')])
SMALL_DB_MAX = 20000     # SHORTLIST FIX S1: target DBs with fewer sequences than this are searched with the k-mer prefilter AND (additionally) exhaustively; the hit lists are merged (union)


def db_nseq(db):
    """number of sequences of a local MMseqs2 DB (lines of its .index file)"""
    with open(SEQ_DB_PATH[db] + '.index') as f:
        return sum(1 for _ in f)
SEQ_FMT = 'query,target,pident,alnlen,qcov,tcov,evalue,bits,qstart,qend,tstart,tend,theader'
FS_FMT = 'query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader'
E_SIG = 1e-3             # 'any hit' threshold (as EGFR)
MIN_DOMAIN_CHAIN = 150   # domain segmentation only for chains at least this long
MIN_SEG = 50
BINDER_LABELS = {'binder_structure', 'binder_exp'}   # tnf_known labels that count as 'known TNF binder'
# blog thresholds (primary) and submit-form text thresholds (alternative)
THR = dict(blog=dict(seq_mod=0.30, seq_high=0.70, struct_high_cov=0.70, struct_mod_cov=0.70, tm_mod=0.5, tm_high=0.8),
           form=dict(seq_mod=0.50, seq_high=0.70, struct_high_cov=0.50, struct_mod_cov=0.70, tm_mod=0.5, tm_high=0.8))

THREE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
         'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
         'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'HSD': 'H', 'HSE': 'H', 'HSP': 'H',
         'CYX': 'C', 'CYM': 'C', 'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}


def effective_config():
    return dict(TNF=TNF, EGFR_readonly=EGFR, NOV_DB=NOV_DB, MMSEQS=MMSEQS, FOLDSEEK=FOLDSEEK, UNIREF90=UNIREF90,
                SEQ_DB_PATH=SEQ_DB_PATH, STRUCT_DBS=STRUCT_DBS, E_SIG=E_SIG, MIN_DOMAIN_CHAIN=MIN_DOMAIN_CHAIN, THRESHOLDS=THR,
                BINDER_LABELS=sorted(BINDER_LABELS), SMALL_DB_MAX=SMALL_DB_MAX)


def safe(name):
    return re.sub(r'[^A-Za-z0-9_\-]', '_', name)


def log_time(work, step, n, t0):
    with open(f'{work}/timing.tsv', 'a') as f:
        f.write(f'{step}\t{n}\t{time.time() - t0:.1f}\n')


def run(cmd, **kw):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.check_call(cmd, **kw)


class atomic_open:
    """SHORTLIST FIX S3: write to <path>.tmp<pid> and rename on success (readers never see a truncated file)."""

    def __init__(self, path, mode='w', **kw):
        self.path, self.tmp, self.mode, self.kw = path, f'{path}.tmp{os.getpid()}', mode, kw

    def __enter__(self):
        self.f = open(self.tmp, self.mode, **self.kw)
        return self.f

    def __exit__(self, et, ev, tb):
        self.f.close()
        if et is None:
            os.replace(self.tmp, self.path)
        elif os.path.exists(self.tmp):
            os.remove(self.tmp)
        return False


def tool_versions():
    """SHORTLIST FIX S5: versions of the search tools (best effort; DIAMOND is only on PATH after `module load`)."""
    v = {}
    for k, cmd in (('mmseqs', [MMSEQS, 'version']), ('foldseek', [FOLDSEEK, 'version']), ('diamond', ['diamond', 'version'])):
        try:
            v[k] = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        except Exception:
            v[k] = 'not available in this environment (DIAMOND 2.1.24 via module DIAMOND/2.1.24-GCC-13.3.0 in the uniref90 job)' if k == 'diamond' else 'unknown'
    return v


# ---------------------------------------------------------------------------------------------- structure helpers
def read_chain(pdb, chain):
    """-> (seq, list of ATOM lines of that chain, first model only).  PDB-format text parser (as EGFR)."""
    seq, lines, seen = [], [], set()
    for l in open(pdb):
        if l.startswith('ENDMDL'):
            break
        if not (l.startswith('ATOM') or (l.startswith('HETATM') and l[17:20] == 'MSE')):
            continue
        if l[21] != chain or l[16] not in ' A':
            continue
        key = (l[22:27])
        if key not in seen:
            seen.add(key)
            seq.append(THREE.get(l[17:20], 'X'))
        lines.append(l)
    return ''.join(seq), lines


def ca_coords(lines):
    xyz = {}
    for l in lines:
        if l[12:16] == ' CA ':
            xyz[l[22:27]] = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
    return list(xyz.values())


def segment_domains(xyz, min_seg=MIN_SEG, ratio_cut=0.25):
    """Very simple contiguous domain parser on the C-alpha contact map (heuristic, only used for chains
    >= MIN_DOMAIN_CHAIN aa). Recursively splits at the point where inter-segment contact density is
    < ratio_cut of intra-segment density. Returns list of (start, end) 0-based half-open."""
    n = len(xyz)
    cont = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 4, n):
            d2 = sum((a - b) ** 2 for a, b in zip(xyz[i], xyz[j]))
            if d2 < 64.0:
                cont[i][j] = cont[j][i] = 1

    def dens(a0, a1, b0, b1):
        c = sum(cont[i][j] for i in range(a0, a1) for j in range(b0, b1))
        return c / max(1, (a1 - a0) * (b1 - b0))

    def split(lo, hi):
        best = None
        for k in range(lo + min_seg, hi - min_seg + 1):
            inter = dens(lo, k, k, hi)
            intra = (dens(lo, k, lo, k) * (k - lo) + dens(k, hi, k, hi) * (hi - k)) / (hi - lo)
            r = inter / max(intra, 1e-9)
            if best is None or r < best[0]:
                best = (r, k)
        if best and best[0] < ratio_cut:
            return split(lo, best[1]) + split(best[1], hi)
        return [(lo, hi)]

    return split(0, n) if n >= MIN_DOMAIN_CHAIN else [(0, n)]


def extract_chain_pdb(src, chain, dst):
    """Read mmCIF/PDB with gemmi, keep ONLY the binder chain (first model, first altloc, no hydrogens/waters/ligands),
    rename it to 'A' and write a single-chain PDB for Foldseek.  Returns number of residues written (0 if chain missing)."""
    import gemmi
    st = gemmi.read_structure(src)
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    ch = next((c for c in model if c.name == chain), None)
    if ch is None:
        return 0
    new = gemmi.Structure()
    m = gemmi.Model('1')
    nc = gemmi.Chain('A')
    for res in ch:
        if res.is_water() or (res.het_flag == 'H' and res.name != 'MSE'):
            continue
        nc.add_residue(res)
    if len(nc) == 0:
        return 0
    m.add_chain(nc)
    new.add_model(m)
    new.write_pdb(dst)
    return len(nc)


# ---------------------------------------------------------------------------------------------- input / prep
ALIASES = OrderedDict([('design_id', ('design_id', 'name', 'id')), ('sequence', ('sequence', 'seq')),
                       ('complex_cif', ('complex_cif', 'pdb', 'structure', 'complex')), ('binder_chain', ('binder_chain', 'chain'))])


def load_input(path):
    delim = '\t' if path.endswith(('.tsv', '.txt')) else ','
    with open(path, encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh, delimiter=delim))
    out = []
    for r in rows:
        r = {k.strip(): (v or '').strip() for k, v in r.items() if k}
        o = dict(r)
        for key, al in ALIASES.items():
            o[key] = next((r[a] for a in al if r.get(a)), '')
        if not o['design_id']:
            sys.exit('input row without design_id')
        o['binder_chain'] = o['binder_chain'] or 'A'
        o['sequence_raw'] = o['sequence']
        o['sequence'] = re.sub(r'[^A-Z]', '', o['sequence'].upper())
        out.append(o)
    names = [r['design_id'] for r in out]
    if len(set(names)) != len(names):
        sys.exit('duplicate design_id in input')
    if len({safe(n) for n in names}) != len(names):
        sys.exit('design_ids collide after sanitising (allowed characters: A-Za-z0-9_-)')
    return out


def check_dbs(dbs):
    missing = [f'{d}: {SEQ_DB_PATH[d]}' for d in dbs if not os.path.exists(SEQ_DB_PATH[d] + '.dbtype')]
    if missing:
        sys.exit('missing MMseqs2 DB(s):\n  ' + '\n  '.join(missing))


def cmd_prep(a):
    t0 = time.time()
    os.makedirs(f'{a.work}/struct_in', exist_ok=True)
    rows = load_input(a.inp)
    nonstd = []
    with open(f'{a.work}/queries.fasta', 'w') as fa, open(f'{a.work}/prep.csv', 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['name', 'safe', 'length', 'pdb', 'chain', 'pdb_ok', 'pdb_seq_match', 'pdb_note', 'struct_pdb'])
        for r in rows:
            s = safe(r['design_id'])
            seq = r['sequence']
            fa.write(f'>{s}\n{seq}\n')
            if re.search('[^ACDEFGHIKLMNPQRSTVWY]', seq):
                nonstd.append(r['design_id'])
            pdb_ok, match, note, spdb = 0, '', '', ''
            if r['complex_cif'] and os.path.exists(r['complex_cif']):
                spdb = f'{a.work}/struct_in/{s}.pdb'
                try:
                    n = extract_chain_pdb(r['complex_cif'], r['binder_chain'], spdb)
                except Exception as e:   # unreadable structure -> sequence-only screening, loudly
                    n, note = 0, f'structure unreadable: {type(e).__name__}: {e}'
                if n == 0:
                    note = note or f'chain {r["binder_chain"]} not found'
                    spdb = ''
                else:
                    pdb_ok = 1
                    pseq, _ = read_chain(spdb, 'A')
                    if pseq == seq:
                        match = 'identical'
                    else:
                        same = sum(x == y for x, y in zip(pseq, seq))
                        match = f'DIFF len {len(pseq)} vs {len(seq)} id {same}'
                        note = 'structure chain sequence differs from sequence column'
            elif r['complex_cif']:
                note = 'structure file missing'
            w.writerow([r['design_id'], s, len(seq), r['complex_cif'], r['binder_chain'], pdb_ok, match, note, spdb])
    n_bad = sum(1 for r in csv.DictReader(open(f'{a.work}/prep.csv')) if r['pdb_ok'] == '0' or r['pdb_seq_match'] != 'identical')
    print(f'prep: {len(rows)} queries, {n_bad} without identical structure chain (see prep.csv)')
    if nonstd:
        print(f'WARNING: non-standard residue letters in: {nonstd}')
    json.dump(effective_config(), open(f'{a.work}/config_effective.json', 'w'), indent=1)
    log_time(a.work, 'prep', len(rows), t0)


# ---------------------------------------------------------------------------------------------- sequence search
def cmd_seq(a):
    t0 = time.time()
    w = a.work
    dbs = a.dbs or SEQ_DBS
    check_dbs(dbs)
    os.makedirs(f'{w}/seq', exist_ok=True)
    tmp = f'{w}/seq/tmp'
    os.makedirs(tmp, exist_ok=True)
    nq = sum(1 for l in open(f'{w}/queries.fasta') if l[0] == '>')
    qdb = f'{w}/seq/qdb'
    run([MMSEQS, 'createdb', f'{w}/queries.fasta', qdb, '--dbtype', '1', '-v', '1'])
    for db in dbs:
        small = db_nseq(db) < SMALL_DB_MAX
        modes = (['prefilter'] if a.mode in ('auto', 'prefilter') else []) + (['exhaustive'] if (a.mode == 'exhaustive' or (a.mode == 'auto' and small)) else [])
        print(f'# {db}: {db_nseq(db)} sequences -> modes {modes}', flush=True)
        for mode in modes:                                                       # SHORTLIST FIX S1
            t1 = time.time()
            res, out = f'{w}/seq/res_{db}_{mode}', (f'{w}/seq/{db}.tsv' if mode == 'prefilter' else f'{w}/seq/{db}.exh.tsv')
            exh = ['--exhaustive-search', '1'] if mode == 'exhaustive' else []
            run([MMSEQS, 'search', qdb, SEQ_DB_PATH[db], res, tmp, '-s', str(a.sens), '-e', '1', '--max-seqs', '1000',
                 '--alignment-mode', '3', '--threads', str(a.threads), '--split-memory-limit', a.mem, '-v', '1'] + exh)
            run([MMSEQS, 'convertalis', qdb, SEQ_DB_PATH[db], res, out + '.part', '--format-output', SEQ_FMT,
                 '--threads', str(a.threads), '-v', '1'])
            os.replace(out + '.part', out)
            subprocess.call(['rm', '-rf', tmp])
            os.makedirs(tmp, exist_ok=True)
            for f in glob.glob(res + '*'):
                os.remove(f)
            log_time(w, f'seq_{db}' + ('' if mode == 'prefilter' else '_exhaustive'), nq, t1)
    log_time(w, 'seq_total', nq, t0)


def cmd_uniref90(a):
    """DIAMOND --sensitive vs UniRef90 (read-only EGFR/db/uniref90.dmnd). Needs `module load DIAMOND/2.1.24-GCC-13.3.0`."""
    t0 = time.time()
    os.makedirs(f'{a.work}/seq', exist_ok=True)
    tmpd = f'{a.work}/seq/tmp_diamond'
    os.makedirs(tmpd, exist_ok=True)
    out = f'{a.work}/seq/uniref90.tsv'
    nq = sum(1 for l in open(f'{a.work}/queries.fasta') if l[0] == '>')
    run(['diamond', 'blastp', '-q', f'{a.work}/queries.fasta', '-d', UNIREF90, '-o', out + '.raw',
         '--outfmt', '6', 'qseqid', 'sseqid', 'pident', 'length', 'qcovhsp', 'scovhsp', 'evalue', 'bitscore',
         'qstart', 'qend', 'sstart', 'send', 'stitle', '--evalue', '1', '--max-target-seqs', '100', '--sensitive',
         '--threads', str(a.threads), '-b', str(a.diamond_block), '-c', '1', '--tmpdir', tmpd])
    with open(out + '.raw') as fi, open(out + '.tmpconv', 'w') as fo:  # same column order as SEQ_FMT, qcov/tcov as fractions
        for l in fi:
            p = l.rstrip('\n').split('\t')
            q, t, pid, aln, qc, tc, ev, bits, qs, qe, ts, te = p[:12]
            fo.write('\t'.join([q, t, pid, aln, str(float(qc) / 100), str(float(tc) / 100), ev, bits, qs, qe, ts, te,
                                p[12] if len(p) > 12 else '']) + '\n')
    os.replace(out + '.tmpconv', out)     # the final file appears only after a complete run (merge checks for it)
    os.remove(out + '.raw')
    subprocess.call(['rm', '-rf', tmpd])
    log_time(a.work, 'uniref90', nq, t0)


# ---------------------------------------------------------------------------------------------- structure search
def cmd_esm(a):
    """Optional: ESMFold (CPU) of every query sequence -> <work>/esm/<safe>.pdb (chain A).  Uses the EGFR esm_venv read-only."""
    t0 = time.time()
    os.makedirs(f'{a.work}/esm', exist_ok=True)
    py = os.environ.get('ESM_PY', f'{EGFR}/tools/esm_venv/bin/python')
    script = os.path.join(HERE, 'esmfold_monomer.py')                    # SHORTLIST FIX S4 (adds pTM and per-residue pLDDT; folds ALL queries in one process)
    nq = sum(1 for l in open(f'{a.work}/queries.fasta') if l[0] == '>')
    run([py, script, f'{a.work}/queries.fasta', f'{a.work}/esm', os.environ.get('ESM_DEVICE', 'cpu')])
    log_time(a.work, f'esm_shard{a.shard.split("/")[0]}', nq, t0)


def struct_inputs(work, src):
    """safe name -> (single-chain pdb path, chain) for the given structure source."""
    d = {}
    for r in csv.DictReader(open(f'{work}/prep.csv')):
        if src == 'cplx':
            if r['pdb_ok'] == '1' and r['struct_pdb']:
                d[r['safe']] = (r['struct_pdb'], 'A')
        else:
            p = f'{work}/esm/{r["safe"]}.pdb'
            if os.path.exists(p):
                d[r['safe']] = (p, 'A')
    return d


def cmd_struct(a):
    t0 = time.time()
    w = a.work
    i, n = map(int, a.shard.split('/'))
    items = sorted(struct_inputs(w, a.src).items())[i::n]
    dbs = a.sdbs or list(STRUCT_DBS)
    ind = f'{w}/struct/in_{a.src}_{i}_{"+".join(dbs)}'      # per (shard, DB): the PDB and AFDB tasks of a shard run concurrently
    os.makedirs(ind, exist_ok=True)
    units = []
    for s, (pdb, chain) in items:
        seq, lines = read_chain(pdb, chain)
        doms = segment_domains(ca_coords(lines)) if len(seq) >= MIN_DOMAIN_CHAIN else [(0, len(seq))]
        order = []
        for l in lines:
            key = l[22:27]
            if not order or order[-1] != key:
                order.append(key)
        pos = {key: j for j, key in enumerate(order)}
        for d, (s0, s1) in enumerate(doms, 1):
            uid = s if len(doms) == 1 else f'{s}__dom{d}'
            with open(f'{ind}/{uid}.pdb', 'w') as f:
                for l in lines:
                    if s0 <= pos[l[22:27]] < s1:
                        f.write(l)
                f.write('END\n')
            units.append((uid, s, s0, s1, s1 - s0))
        if len(doms) > 1:
            print(f'{s}: {len(doms)} domains {doms}', flush=True)
    up = f'{w}/struct/units_{a.src}.{i}.csv'
    with open(up + f'.tmp{os.getpid()}', 'w') as f:        # identical content from both tasks; atomic replace avoids partial reads
        f.write('unit,safe,start,end,len\n')
        for u in units:
            f.write(','.join(map(str, u)) + '\n')
    os.replace(up + f'.tmp{os.getpid()}', up)
    if not units:
        return
    for dbn in dbs:
        t1 = time.time()
        out = f'{w}/struct/{a.src}__{dbn}.{i}.tsv'
        tmp = f'{w}/struct/tmp_{a.src}_{i}_{dbn}'
        os.makedirs(tmp, exist_ok=True)
        cmd = [FOLDSEEK, 'easy-search', ind, STRUCT_DBS[dbn], out + '.part', tmp, '--alignment-type', '1', '-e', '10',
               '--max-seqs', '2000', '--threads', str(a.threads), '--exact-tmscore', '1', '--format-output', FS_FMT,
               '-v', '1']
        if not a.fast:
            cmd += ['--exhaustive-search', '1']
        run(cmd)
        os.replace(out + '.part', out)        # appears only after a complete run
        subprocess.call(['rm', '-rf', tmp])
        log_time(w, f'struct_{a.src}_{dbn}_shard{i}', len(units), t1)
    log_time(w, f'struct_{a.src}_total_shard{i}', len(units), t0)


# ---------------------------------------------------------------------------------------------- merge: scoring
def fnum(x):
    try:
        return float(x)
    except ValueError:
        return float('nan')


def read_hits(path, cols):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for l in f:
            p = l.rstrip('\n').split('\t')
            if len(p) < len(cols) - 1:
                continue
            p += [''] * (len(cols) - len(p))
            yield dict(zip(cols, p))


SEQ_COLS = SEQ_FMT.split(',')
FS_COLS = FS_FMT.split(',')
LV = {'low': 0, 'moderate': 1, 'high': 2}
LVN = {v: k for k, v in LV.items()}


def seq_summary(hits):
    """hits: list of dict(float-converted). Returns dict of per-DB fields (best hit = lowest e-value)."""
    o = {}
    if hits:
        b = min(hits, key=lambda h: (h['evalue'], -h['bits']))
        o.update(id=b['target'], pident=round(b['pident'], 1), alnlen=int(b['alnlen']), qcov=round(b['qcov'], 2),
                 tcov=round(b['tcov'], 2), evalue=f"{b['evalue']:.2g}", desc=b['theader'][:90])
    else:
        o.update(id='', pident='', alnlen='', qcov='', tcov='', evalue='', desc='')
    sig = [h for h in hits if h['evalue'] <= E_SIG]
    o['any_hit'] = int(bool(sig))
    o['any_hit_e1'] = int(bool(hits))
    o['ident_ge30'] = int(any(h['pident'] >= 30 for h in sig))
    o['maxid'] = round(max((h['pident'] for h in sig), default=0), 1) if sig else ''
    o['nsig'] = len(sig)
    return o


def struct_level(dom05, dom08, rule='blog'):
    """'high' / 'moderate' / 'low' from the fractions of residues in domains matching at TM >= 0.5 / >= 0.8."""
    t = THR[rule]
    if dom08 >= t['struct_high_cov']:
        return 'high'
    if dom05 > t['struct_mod_cov']:
        return 'moderate'
    return 'low'


def novelty_level(seq_id, slevel):
    """Adaptyv scale for non-antibody proteins, BLOG thresholds. seq_id as a fraction (max identity of significant hits)."""
    sl = LV[slevel]
    if seq_id > 0.70 and sl >= 1:
        return 1
    if seq_id > 0.70 or sl == 2 or (seq_id > 0.30 and sl >= 1):
        return 2
    if seq_id > 0.30 or sl == 1:
        return 3
    return 4


def novelty_level_formtext(seq_id, slevel_form):
    """Levels as worded in the submit-form UI text (INTERPRETATION of text, unverified): seq moderate 50-70 %, high > 70 %;
    structure high = >= 50 % of residues at TM >= 0.8, moderate = > 70 % at TM >= 0.5;
    4 none; 3 moderate on one axis; 2 strong on one axis or moderate on both; 1 highly similar in BOTH (seq > 70 % and structure high)."""
    sl = LV[slevel_form]
    seq_high, seq_mod = seq_id > 0.70, 0.50 < seq_id <= 0.70
    if seq_high and sl == 2:
        return 1
    if seq_high or sl == 2 or (seq_mod and sl >= 1):
        return 2
    if seq_mod or sl == 1:
        return 3
    return 4


def selftest(_a=None):
    """Truth table of the scale (blog) and a few spot checks; prints PASS/FAIL lines and returns 0 on success."""
    bad = 0

    def chk(name, got, exp):
        nonlocal bad
        ok = got == exp
        bad += (not ok)
        print(('PASS ' if ok else 'FAIL ') + f'{name}: got {got} expected {exp}')

    # blog scale: (seq_id, structural level) -> level
    cases = [(0.10, 'low', 4), (0.30, 'low', 4), (0.31, 'low', 3), (0.10, 'moderate', 3), (0.31, 'moderate', 2), (0.10, 'high', 2),
             (0.71, 'low', 2), (0.71, 'moderate', 1), (0.71, 'high', 1), (0.50, 'high', 2), (0.50, 'moderate', 2), (0.30, 'moderate', 3)]
    for s, l, e in cases:
        chk(f'blog level seq={s} struct={l}', novelty_level(s, l), e)
    # structure level: blog needs >= 70 % at TM >= 0.8 for 'high'; form needs >= 50 %
    chk('struct blog dom05=1 dom08=0.69', struct_level(1.0, 0.69, 'blog'), 'moderate')
    chk('struct blog dom05=1 dom08=0.70', struct_level(1.0, 0.70, 'blog'), 'high')
    chk('struct form dom05=1 dom08=0.50', struct_level(1.0, 0.50, 'form'), 'high')
    chk('struct blog dom05=0.70 (not > 0.70)', struct_level(0.70, 0.0, 'blog'), 'low')
    chk('struct blog dom05=0.71', struct_level(0.71, 0.0, 'blog'), 'moderate')
    # form text interpretation
    for s, l, e in [(0.40, 'low', 4), (0.55, 'low', 3), (0.40, 'moderate', 3), (0.55, 'moderate', 2), (0.40, 'high', 2), (0.75, 'low', 2),
                    (0.75, 'moderate', 2), (0.75, 'high', 1)]:
        chk(f'form level seq={s} struct={l}', novelty_level_formtext(s, l), e)
    print('selftest:', 'ALL PASS' if not bad else f'{bad} FAILED')
    return bad


def parse_hdr(h):
    m = re.search(r'class=([^ |]+)', h)
    n = re.search(r'label=([^ |]+)', h)
    return (m.group(1) if m else ''), (n.group(1) if n else '')


_TK = None


def tnf_known_records():
    """[(id, header, seq)] of the tnf_known FASTA (built by build_db.py)."""
    global _TK
    if _TK is None:
        _TK, path = [], f'{NOV_DB}/fasta/tnf_known.fasta'
        if os.path.exists(path):
            name = hdr = None
            seq = []
            for l in open(path):
                l = l.rstrip('\n')
                if l.startswith('>'):
                    if name:
                        _TK.append((name, hdr, ''.join(seq)))
                    hdr = l[1:]
                    name = hdr.split()[0]
                    seq = []
                else:
                    seq.append(l)
            if name:
                _TK.append((name, hdr, ''.join(seq)))
    return _TK


def sw_closest(seq, labels=None):
    """Closest tnf_known entry by EXHAUSTIVE local alignment (Biopython PairwiseAligner, BLOSUM62, gap open 11 / extend 1, i.e. the
    MMseqs2 defaults) over ALL entries (optionally only those with a label in `labels`).  The MMseqs2 prefilter is useless for such a
    tiny DB (it returns almost no pairs), so the 'closest' entry is always defined here; whether it is a detectable homolog is judged
    from the MMseqs2 e-value (cross-reference done by the caller).  bits = (0.267*S - ln 0.041)/ln 2 (NCBI BLOSUM62 11/1 constants)."""
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner()
    al.mode = 'local'
    al.substitution_matrix = substitution_matrices.load('BLOSUM62')
    al.open_gap_score, al.extend_gap_score = -11, -1
    best = None
    for rid, hdr, tseq in tnf_known_records():
        cls, lab = parse_hdr(hdr)
        if labels is not None and lab not in labels:
            continue
        sc = al.score(seq, tseq)
        if best is None or sc > best[0]:
            best = (sc, rid, hdr, tseq, cls, lab)
    if best is None:
        return None
    sc, rid, hdr, tseq, cls, lab = best
    aln = al.align(seq, tseq)[0]
    cnt = aln.counts()
    (qs, qe), (ts, te) = (aln.aligned[0][0][0], aln.aligned[0][-1][1]), (aln.aligned[1][0][0], aln.aligned[1][-1][1])
    n_al = cnt.identities + cnt.mismatches
    return dict(id=rid, cls=cls, label=lab, score=sc, bits=round((0.267 * sc - math.log(0.041)) / math.log(2), 1),
                pident=round(100.0 * cnt.identities / max(1, n_al), 1), n_aligned=int(n_al), qcov=round((qe - qs) / len(seq), 2),
                tcov=round((te - ts) / len(tseq), 2), desc=hdr[:140])


def fmt_closest(c, hits, what):
    """Text for the closest_* columns; cross-references the MMseqs2 result (`hits` = standard tnf_known hits, e<=1)."""
    if c is None:
        return f'none ({what}: database empty or not built)'
    mm = [h for h in hits if h['target'] == c['id']]
    if mm:
        e = min(h['evalue'] for h in mm)
        det = f"MMseqs2 e={e:.2g} ({'significant' if e <= E_SIG else 'NOT significant'})"
        c['mm_e'], c['sig'] = f'{e:.2g}', int(e <= E_SIG)
    else:
        det = 'MMseqs2: no hit at e<=1 (NOT a detectable homolog)'
        c['mm_e'], c['sig'] = '', 0
    return (f"{c['id']} [{c['cls']}; {c['label']}]: {c['pident']}% identity over {c['n_aligned']} aligned residues "
            f"(query cov {c['qcov']}, target cov {c['tcov']}), local-alignment bits {c['bits']}; {det}")


def cmd_merge(a):
    t0 = time.time()
    w = a.work
    rows = load_input(a.inp)
    prep = {r['name']: r for r in csv.DictReader(open(f'{w}/prep.csv'))}
    skipped = [r['design_id'] for r in rows if r['design_id'] not in prep]
    if skipped:
        print(f'WARNING: {len(skipped)} input rows were not in prep and are skipped: {skipped[:5]} ...', flush=True)
        rows = [r for r in rows if r['design_id'] in prep]
    keep = [c for c in (a.keep or '').split(',') if c and c in rows[0]]
    cfg = json.load(open(f'{w}/run_config.json')) if os.path.exists(f'{w}/run_config.json') else {}
    exp_seq = cfg.get('expected_seq_dbs', SEQ_DBS)
    exp_struct = cfg.get('expected_struct', ['cplx'])
    nshards = int(cfg.get('shards', 1))
    # ---- completeness of what was requested (never silently drop a database)
    missing = [f'seq:{d}' for d in exp_seq if not os.path.exists(f'{w}/seq/{d}.tsv')]
    missing += [f'seq:{d}.exh' for d in exp_seq if d in SEQ_DB_PATH and db_nseq(d) < SMALL_DB_MAX and not os.path.exists(f'{w}/seq/{d}.exh.tsv')]
    has_struct_in = {s: bool(struct_inputs(w, s)) for s in exp_struct}
    for s in exp_struct:
        if not has_struct_in[s]:
            continue     # no query of this source has a structure: nothing to search
        for dbn in STRUCT_DBS:
            for i in range(nshards):
                if os.path.exists(f'{w}/struct/units_{s}.{i}.csv') and os.path.getsize(f'{w}/struct/units_{s}.{i}.csv') > 40 \
                        and not os.path.exists(f'{w}/struct/{s}__{dbn}.{i}.tsv'):
                    missing.append(f'struct:{s}__{dbn}.{i}')
                elif not os.path.exists(f'{w}/struct/units_{s}.{i}.csv') and struct_inputs(w, s):
                    missing.append(f'struct:{s}__units.{i}')
    if 'esm' in exp_struct:
        n_esm = len(struct_inputs(w, 'esm'))
        if n_esm < len(prep):
            missing.append(f'esm:{len(prep) - n_esm}_of_{len(prep)}_structures_missing')
    complete = int(not missing)
    if missing:
        print(f'WARNING: INCOMPLETE SCREEN, missing result files: {missing}', flush=True)
    seq_dbs = [d for d in ALL_SEQ_DBS if os.path.exists(f'{w}/seq/{d}.tsv')]
    # ---- sequence hits
    S = {}
    for d in seq_dbs:
        by = defaultdict(dict)                                  # query -> target -> best hit (SHORTLIST FIX S1: union of the prefilter and the exhaustive hit list)
        for path, mode in ((f'{w}/seq/{d}.tsv', 'prefilter'), (f'{w}/seq/{d}.exh.tsv', 'exhaustive')):
            for h in read_hits(path, SEQ_COLS):
                if a.drop_self and d in ('proteinbase', 'tnf_known') and \
                        h['target'] in (f"Proteinbase:{h['query']}", f"HF_{h['query']}", f"PB_{h['query']}"):
                    continue
                for k in ('pident', 'alnlen', 'qcov', 'tcov', 'evalue', 'bits'):
                    h[k] = fnum(h[k])
                h['mode'] = mode
                cur = by[h['query']].get(h['target'])
                if cur is None or h['evalue'] < cur['evalue']:
                    by[h['query']][h['target']] = h
        S[d] = {q: list(t.values()) for q, t in by.items()}
    # ---- structure hits
    srcs = [s for s in ('cplx', 'esm') if glob.glob(f'{w}/struct/{s}__*.tsv')]
    units = {}
    for s in srcs:
        for fpath in glob.glob(f'{w}/struct/units_{s}.*.csv'):
            for r in csv.DictReader(open(fpath)):
                units[(s, r['unit'])] = r
    F = {}  # (src, sdb) -> unit -> hits
    for s in srcs:
        for dbn in STRUCT_DBS:
            by = defaultdict(list)
            for fpath in glob.glob(f'{w}/struct/{s}__{dbn}.*.tsv'):
                for h in read_hits(fpath, FS_COLS):
                    for k in ('qtmscore', 'ttmscore', 'alntmscore', 'qcov', 'tcov', 'alnlen', 'fident', 'rmsd', 'evalue',
                              'bits', 'qstart', 'qend'):
                        h[k] = fnum(h[k])
                    by[h['query']].append(h)
            F[(s, dbn)] = by
    out_rows, long_seq, long_st = [], [], []
    for r in rows:
        nm = r['design_id']
        sf = safe(nm)
        L = len(r['sequence'])
        o = OrderedDict()
        for c in keep:
            o[c] = r[c]
        o['name'] = nm
        o['length'] = L
        o['pdb_seq_match'] = prep[nm]['pdb_seq_match'] or ('no structure' if prep[nm]['pdb_ok'] == '0' else '')
        # sequence
        gl = []
        for d in seq_dbs:
            hits = S[d].get(sf, [])
            sm = seq_summary(hits)
            for k, v in sm.items():
                o[f'{d}_{k}'] = v
            for h in sorted(hits, key=lambda h: h['evalue'])[:5]:
                if h['evalue'] <= E_SIG:
                    long_seq.append((nm, d, h['target'], h['pident'], h['alnlen'], h['qcov'], h['tcov'], h['evalue'], h['bits'], h['theader'][:120], h.get('mode', 'prefilter')))
            gl += [(d, h) for h in hits]
        sig = [(d, h) for d, h in gl if h['evalue'] <= E_SIG]
        o['seq_any_hit'] = int(bool(sig))
        o['seq_any_hit_e1'] = int(bool(gl))
        o['seq_ident_ge30'] = int(any(h['pident'] >= 30 for d, h in sig))
        o['seq_hit_dbs'] = ';'.join(d for d in seq_dbs if o[f'{d}_any_hit'])
        o['seq_ident_ge30_dbs'] = ';'.join(d for d in seq_dbs if o[f'{d}_ident_ge30'])
        if sig:
            d, h = max(sig, key=lambda x: (x[1]['pident'], x[1]['qcov']))
            o.update(seq_max_pident=round(h['pident'], 1), seq_max_pident_db=d, seq_max_pident_target=h['target'],
                     seq_max_pident_qcov=round(h['qcov'], 2), seq_max_pident_tcov=round(h['tcov'], 2), seq_max_pident_alnlen=int(h['alnlen']),
                     seq_max_pident_evalue=f"{h['evalue']:.2g}")
            d, h = min(sig, key=lambda x: (x[1]['evalue'], -x[1]['bits']))
            o.update(seq_best_db=d, seq_best_target=h['target'], seq_best_pident=round(h['pident'], 1),
                     seq_best_qcov=round(h['qcov'], 2), seq_best_evalue=f"{h['evalue']:.2g}", seq_best_desc=h['theader'][:100])
        else:
            o.update(seq_max_pident=0, seq_max_pident_db='', seq_max_pident_target='', seq_max_pident_qcov='', seq_max_pident_tcov='',
                     seq_max_pident_alnlen='', seq_max_pident_evalue='', seq_best_db='', seq_best_target='',
                     seq_best_pident='', seq_best_qcov='', seq_best_evalue='', seq_best_desc='')
        seq_id = (o['seq_max_pident'] or 0) / 100.0
        o['seq_cat'] = '>70' if seq_id > 0.7 else ('>30' if seq_id > 0.3 else '<=30')
        o['seq_cat_form'] = '>70' if seq_id > 0.7 else ('>50' if seq_id > 0.5 else '<=50')
        # same without Proteinbase (the organisers' stored 'seqidentity' appeared not to include Proteinbase neighbours in EGFR checks)
        sig_np = [(d, h) for d, h in sig if d != 'proteinbase']
        o['seq_nopb_any_hit'] = int(bool(sig_np))
        o['seq_nopb_ident_ge30'] = int(any(h['pident'] >= 30 for d, h in sig_np))
        if sig_np:
            d, h = max(sig_np, key=lambda x: (x[1]['pident'], x[1]['qcov']))
            o.update(seq_nopb_max_pident=round(h['pident'], 1), seq_nopb_max_pident_db=d, seq_nopb_max_pident_target=h['target'],
                     seq_nopb_max_pident_qcov=round(h['qcov'], 2))
        else:
            o.update(seq_nopb_max_pident=0, seq_nopb_max_pident_db='', seq_nopb_max_pident_target='', seq_nopb_max_pident_qcov='')
        seq_id_np = (o['seq_nopb_max_pident'] or 0) / 100.0
        # closest known TNF binder (binder-labelled entries) / closest tnf_known entry of any label: exhaustive local alignment
        tk = S.get('tnf_known', {}).get(sf, [])
        if os.path.exists(f'{NOV_DB}/fasta/tnf_known.fasta'):
            cb, ca = sw_closest(r['sequence'], BINDER_LABELS), sw_closest(r['sequence'], None)
            o['closest_known_TNF_binder'] = fmt_closest(cb, tk, 'known-TNF-binder')
            o['closest_tnf_known_any'] = fmt_closest(ca, tk, 'tnf_known')
        else:
            cb = ca = None
            o['closest_known_TNF_binder'] = o['closest_tnf_known_any'] = 'not available (tnf_known FASTA missing)'
        for pre, c in (('closest_tnf_binder_', cb), ('closest_tnf_any_', ca)):
            for k in ('id', 'cls', 'label', 'bits', 'pident', 'n_aligned', 'qcov', 'tcov', 'mm_e', 'sig'):
                o[pre + k] = c.get(k, '') if c else ''
        # structure
        best_overall = None
        mbest = None
        src_levels, src_levels_m, src_levels_f = {}, {}, {}
        for s in srcs:
            my_units = [u for (ss, u), ur in units.items() if ss == s and ur['safe'] == sf]
            if not my_units:
                continue
            lvl_s = lvl_m = lvl_f = 'low'
            for dbn in STRUCT_DBS:
                by = F[(s, dbn)]
                allh = []
                dom05 = dom08 = dom05m = dom08m = 0
                for u in my_units:
                    ur = units[(s, u)]
                    ulen, off = int(ur['len']), int(ur['start'])
                    hs = by.get(u, [])
                    bu = max((h['qtmscore'] for h in hs), default=0)
                    bm = max((min(h['qtmscore'], h['ttmscore']) for h in hs), default=0)  # TM normalised by BOTH lengths
                    dom05 += ulen * (bu >= 0.5)
                    dom08 += ulen * (bu >= 0.8)
                    dom05m += ulen * (bm >= 0.5)
                    dom08m += ulen * (bm >= 0.8)
                    for h in hs:
                        h['_off'] = off
                    allh += hs
                dom05 /= L
                dom08 /= L
                dom05m /= L
                dom08m /= L
                pre = f'{s}_{dbn}'
                if allh:
                    b = max(allh, key=lambda h: h['qtmscore'])
                    o.update({f'{pre}_target': b['target'], f'{pre}_qtm': round(b['qtmscore'], 3), f'{pre}_ttm': round(b['ttmscore'], 3),
                              f'{pre}_alntm': round(b['alntmscore'], 3), f'{pre}_qcov': round(b['qcov'], 2), f'{pre}_tcov': round(b['tcov'], 2),
                              f'{pre}_alnlen': int(b['alnlen']), f'{pre}_fident': round(b['fident'], 3), f'{pre}_rmsd_foldseek_raw': round(b['rmsd'], 3),
                              f'{pre}_desc': b['theader'][:90]})
                    for thr, tag in ((0.5, '05'), (0.8, '08')):
                        cov = set()
                        for h in allh:
                            if h['qtmscore'] >= thr:
                                cov.update(range(int(h['qstart']) + h['_off'], int(h['qend']) + h['_off'] + 1))
                        o[f'{pre}_span{tag}'] = round(len(cov) / L, 2)
                    for h in sorted(allh, key=lambda h: -h['qtmscore'])[:3]:
                        long_st.append((nm, s, dbn, h['query'], h['target'], h['qtmscore'], h['ttmscore'], h['alntmscore'], h['qcov'], h['tcov'], h['alnlen'], h['fident'], h['rmsd'], h['theader'][:120]))
                    if best_overall is None or b['qtmscore'] > best_overall[0]:
                        best_overall = (b['qtmscore'], s, dbn, b)
                else:
                    o.update({f'{pre}_target': '', f'{pre}_qtm': 0, f'{pre}_qcov': '', f'{pre}_span05': 0, f'{pre}_span08': 0})
                o[f'{pre}_dom05'] = round(dom05, 2)
                o[f'{pre}_dom08'] = round(dom08, 2)
                lv = struct_level(dom05, dom08, 'blog')
                o[f'{pre}_level'] = lv
                lvf = struct_level(dom05, dom08, 'form')
                o[f'{pre}_level_formtext'] = lvf
                if LV[lv] > LV[lvl_s]:
                    lvl_s = lv
                if LV[lvf] > LV[lvl_f]:
                    lvl_f = lvf
                if allh:
                    bmh = max(allh, key=lambda h: min(h['qtmscore'], h['ttmscore']))
                    o[f'{pre}_mtm'] = round(min(bmh['qtmscore'], bmh['ttmscore']), 3)
                    o[f'{pre}_mtm_target'] = bmh['target']
                    if mbest is None or o[f'{pre}_mtm'] > mbest[0]:
                        mbest = (o[f'{pre}_mtm'], s, dbn, bmh['target'], bmh['tcov'])
                else:
                    o[f'{pre}_mtm'] = 0
                lvm = struct_level(dom05m, dom08m, 'blog')
                o[f'{pre}_level_mutual'] = lvm
                if LV[lvm] > LV[lvl_m]:
                    lvl_m = lvm
            src_levels[s] = lvl_s
            src_levels_m[s] = lvl_m
            src_levels_f[s] = lvl_f
            o[f'structural_level_{s}'] = lvl_s
        if src_levels:
            sl = LVN[max(LV[v] for v in src_levels.values())]
            o['structural_level'] = sl
            o['structural_level_formtext'] = LVN[max(LV[v] for v in src_levels_f.values())]
            o['structural_level_mutual'] = LVN[max(LV[v] for v in src_levels_m.values())]
            if mbest:
                o.update(struct_best_mtm=mbest[0], struct_best_mtm_src=mbest[1], struct_best_mtm_db=mbest[2],
                         struct_best_mtm_target=mbest[3], struct_best_mtm_tcov=round(mbest[4], 2))
            if best_overall is not None:
                q, s, dbn, b = best_overall
                o.update(struct_best_tm=round(q, 3), struct_best_src=s, struct_best_db=dbn, struct_best_target=b['target'],
                         struct_best_qcov=round(b['qcov'], 2), struct_best_desc=b['theader'][:100])
            else:   # structure searched but not a single hit (e <= 10) in any structure DB
                o.update(struct_best_tm=0, struct_best_src='', struct_best_db='', struct_best_target='', struct_best_qcov='',
                         struct_best_desc='no Foldseek hit')
        else:
            sl = ''
            o['structural_level'] = 'NA'
        # overall level
        if sl:
            lvl = novelty_level(seq_id, sl)
            o['novelty_level'] = lvl
            o['novelty_level_mutual'] = novelty_level(seq_id, o['structural_level_mutual'])
            o['novelty_level_nopb'] = novelty_level(seq_id_np, sl)
            o['novelty_level_nopb_mutual'] = novelty_level(seq_id_np, o['structural_level_mutual'])
            o['novelty_level_formtext'] = novelty_level_formtext(seq_id, o['structural_level_formtext'])
            o['novelty_level_strictest'] = min(lvl, o['novelty_level_formtext'])
            reasons = []
            if seq_id > 0.3:
                reasons.append(f"seq {o['seq_max_pident']}% to {o['seq_max_pident_db']}:{o['seq_max_pident_target']} (qcov {o['seq_max_pident_qcov']})")
            if o['seq_any_hit']:
                reasons.append(f"homolog hit(s) in {o['seq_hit_dbs']}")
            if sl != 'low':
                reasons.append(f"structure {sl} (TM {o['struct_best_tm']} to {o['struct_best_db']}:{o['struct_best_target']}, cov {o['struct_best_qcov']}; "
                               f"residues at TM>=0.5: {max(o.get(f'{s_}_{d_}_dom05', 0) for s_ in srcs for d_ in STRUCT_DBS):.2f}, "
                               f"at TM>=0.8: {max(o.get(f'{s_}_{d_}_dom08', 0) for s_ in srcs for d_ in STRUCT_DBS):.2f})")
            o['novelty_reason'] = '; '.join(reasons) if reasons else 'seq<=30% and structure < moderate'
            o['denovo_strict'] = int(not o['seq_any_hit'] and sl == 'low')  # no sequence hit at all (e<=1e-3) and structure < moderate
        else:
            o['novelty_level'] = ''
            o['novelty_level_nopb'] = ''
            o['novelty_level_formtext'] = ''
            o['novelty_level_strictest'] = ''
            o['novelty_level_mutual'] = ''
            o['novelty_reason'] = 'no structure available (sequence-only result in seq_* columns)'
            o['denovo_strict'] = ''
        o['screen_complete'] = complete if complete else f'0 (missing: {";".join(missing)[:200]})'
        o['structure_source'] = '+'.join(s for s in srcs if s in src_levels) or 'none'   # per design (sequence-only rows: none)
        out_rows.append(o)
    # ---- write outputs
    outdir = a.outdir
    os.makedirs(outdir, exist_ok=True)
    cols = []
    for o in out_rows:
        for k in o:
            if k not in cols:
                cols.append(k)
    first = keep + ['name', 'length', 'pdb_seq_match', 'structure_source', 'screen_complete', 'novelty_level', 'novelty_level_formtext',
                    'novelty_level_strictest', 'novelty_level_mutual', 'novelty_level_nopb', 'novelty_level_nopb_mutual', 'denovo_strict',
                    'novelty_reason', 'closest_known_TNF_binder', 'closest_tnf_known_any']
    cols = [c for c in first if c in cols] + [c for c in cols if c not in first]
    with atomic_open(f'{outdir}/novelty_full.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, restval='')
        wr.writeheader()
        for o in out_rows:
            wr.writerow(o)
    with atomic_open(f'{outdir}/hits_seq.tsv') as f:
        f.write('name\tdb\ttarget\tpident\talnlen\tqcov\ttcov\tevalue\tbits\tdesc\tsearch_mode\n')
        for t in long_seq:
            f.write('\t'.join(map(str, t)) + '\n')
    with atomic_open(f'{outdir}/hits_struct.tsv') as f:
        f.write('name\tsrc\tdb\tunit\ttarget\tqtm\tttm\talntm\tqcov\ttcov\talnlen\tfident\trmsd_foldseek_raw\tdesc\n')
        for t in long_st:
            f.write('\t'.join(map(str, t)) + '\n')
    write_summary(a, out_rows, seq_dbs, srcs, complete, missing)
    log_time(w, 'merge', len(rows), t0)
    print(f'wrote {outdir}/novelty_full.csv ({len(out_rows)} rows, {len(cols)} columns) and novelty_summary.tsv; complete={complete}')


def scope_text(seq_dbs, srcs):
    ver = {}
    vp = f'{NOV_DB}/db_versions.tsv'
    if os.path.exists(vp):
        for r in csv.DictReader(open(vp), delimiter='\t'):
            ver[r['db']] = r['version']
    s_seq = '+'.join(f"{d}({ver[d]})" if d in ver else d for d in seq_dbs)
    s_st = '+'.join(f"foldseek_{d}({ver.get('fs_' + d, '?')})" for d in STRUCT_DBS) if srcs else 'none'
    return (f"seq: {s_seq}; struct[{'+'.join(srcs) or 'none'}]: {s_st}; NOT searched: AFDB50/full AFDB, ESM Atlas, UniProt TrEMBL "
            f"(UniRef90 is the broadest sequence DB), non-public sponsor data, official server-side check unavailable")


def write_summary(a, out_rows, seq_dbs, srcs, complete, missing):
    cols = ['design_id', 'length', 'structure_source', 'pdb_seq_match', 'novelty_level', 'novelty_reason', 'novelty_level_formtext',
            'novelty_level_strictest', 'novelty_level_mutualTM', 'structural_level', 'structural_level_formtext', 'screen_complete',
            'seq_max_pident', 'seq_max_pident_db', 'seq_max_pident_target', 'seq_max_pident_qcov', 'seq_max_pident_evalue',
            'seq_sig_hit_dbs']
    for d in ALL_SEQ_DBS:
        cols += [f'seq_{d}_id', f'seq_{d}_pident', f'seq_{d}_qcov', f'seq_{d}_tcov', f'seq_{d}_evalue']
    cols += ['closest_known_TNF_binder', 'closest_tnf_binder_id', 'closest_tnf_binder_class', 'closest_tnf_binder_label',
             'closest_tnf_binder_pident', 'closest_tnf_binder_n_aligned', 'closest_tnf_binder_qcov', 'closest_tnf_binder_bits',
             'closest_tnf_binder_mmseqs_evalue', 'closest_tnf_binder_mmseqs_significant',
             'closest_tnf_known_any', 'struct_best_tm', 'struct_best_db', 'struct_best_target', 'struct_best_qcov', 'struct_best_desc']
    for d in STRUCT_DBS:
        cols += [f'struct_{d}_target', f'struct_{d}_qtm', f'struct_{d}_qcov', f'struct_{d}_dom05', f'struct_{d}_dom08', f'struct_{d}_level']
    cols += ['screen_scope']
    scope = scope_text(seq_dbs, srcs)
    with atomic_open(f'{a.outdir}/novelty_summary.tsv', 'w', newline='') as f:
        wr = csv.writer(f, delimiter='\t')
        wr.writerow(cols)
        for o in out_rows:
            m = {'design_id': o['name'], 'length': o['length'], 'structure_source': o.get('structure_source', ''),
                 'pdb_seq_match': o.get('pdb_seq_match', ''), 'novelty_level': o.get('novelty_level', ''),
                 'novelty_reason': o.get('novelty_reason', ''), 'novelty_level_formtext': o.get('novelty_level_formtext', ''),
                 'novelty_level_strictest': o.get('novelty_level_strictest', ''), 'novelty_level_mutualTM': o.get('novelty_level_mutual', ''),
                 'structural_level': o.get('structural_level', ''), 'structural_level_formtext': o.get('structural_level_formtext', ''),
                 'screen_complete': o.get('screen_complete', ''), 'seq_max_pident': o.get('seq_max_pident', ''),
                 'seq_max_pident_db': o.get('seq_max_pident_db', ''), 'seq_max_pident_target': o.get('seq_max_pident_target', ''),
                 'seq_max_pident_qcov': o.get('seq_max_pident_qcov', ''), 'seq_max_pident_evalue': o.get('seq_max_pident_evalue', ''),
                 'seq_sig_hit_dbs': o.get('seq_hit_dbs', ''),
                 'closest_known_TNF_binder': o.get('closest_known_TNF_binder', ''),
                 'closest_tnf_binder_id': o.get('closest_tnf_binder_id', ''), 'closest_tnf_binder_class': o.get('closest_tnf_binder_cls', ''),
                 'closest_tnf_binder_label': o.get('closest_tnf_binder_label', ''), 'closest_tnf_binder_pident': o.get('closest_tnf_binder_pident', ''),
                 'closest_tnf_binder_n_aligned': o.get('closest_tnf_binder_n_aligned', ''), 'closest_tnf_binder_qcov': o.get('closest_tnf_binder_qcov', ''),
                 'closest_tnf_binder_bits': o.get('closest_tnf_binder_bits', ''), 'closest_tnf_binder_mmseqs_evalue': o.get('closest_tnf_binder_mm_e', ''),
                 'closest_tnf_binder_mmseqs_significant': o.get('closest_tnf_binder_sig', ''), 'closest_tnf_known_any': o.get('closest_tnf_known_any', ''),
                 'struct_best_tm': o.get('struct_best_tm', ''), 'struct_best_db': o.get('struct_best_db', ''),
                 'struct_best_target': o.get('struct_best_target', ''), 'struct_best_qcov': o.get('struct_best_qcov', ''),
                 'struct_best_desc': o.get('struct_best_desc', ''), 'screen_scope': scope}
            for d in ALL_SEQ_DBS:
                if d in seq_dbs:
                    for k in ('id', 'pident', 'qcov', 'tcov', 'evalue'):
                        m[f'seq_{d}_{k}'] = o.get(f'{d}_{k}', '')
                else:
                    m[f'seq_{d}_id'] = 'NOT_SEARCHED'
            for d in STRUCT_DBS:
                src = 'cplx' if 'cplx' in srcs else (srcs[0] if srcs else '')
                if src:
                    m[f'struct_{d}_target'] = o.get(f'{src}_{d}_target', '')
                    m[f'struct_{d}_qtm'] = o.get(f'{src}_{d}_qtm', '')
                    m[f'struct_{d}_qcov'] = o.get(f'{src}_{d}_qcov', '')
                    m[f'struct_{d}_dom05'] = o.get(f'{src}_{d}_dom05', '')
                    m[f'struct_{d}_dom08'] = o.get(f'{src}_{d}_dom08', '')
                    m[f'struct_{d}_level'] = o.get(f'{src}_{d}_level', '')
            wr.writerow([m.get(c, '') for c in cols])
    with atomic_open(f'{a.outdir}/scope.json') as fj:
        json.dump(dict(scope=scope, seq_dbs_present=seq_dbs, struct_sources=srcs, screen_complete=bool(complete), missing=missing,
                       thresholds=THR, e_sig=E_SIG, binder_labels=sorted(BINDER_LABELS), config=effective_config(), tool_versions=tool_versions(),
                       merged_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
                  fj, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['prep', 'seq', 'uniref90', 'esm', 'struct', 'merge', 'selftest', 'config'])
    ap.add_argument('--in', dest='inp')
    ap.add_argument('--outdir', help='merge: output directory (novelty_summary.tsv, novelty_full.csv, hits_*.tsv, scope.json)')
    ap.add_argument('--work')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--mem', default='40G', help='mmseqs --split-memory-limit')
    ap.add_argument('--sens', type=float, default=7.5)
    ap.add_argument('--diamond-block', type=float, default=2.0, help='DIAMOND -b (EGFR used 2; memory ~3x block in GB)')
    ap.add_argument('--dbs', nargs='*', help='sequence DB subset')
    ap.add_argument('--mode', default='auto', choices=['auto', 'prefilter', 'exhaustive'],
                    help='seq: auto = k-mer prefilter for every DB plus an exhaustive (no-prefilter) search for DBs with < SMALL_DB_MAX sequences; exhaustive = exhaustive search only')
    ap.add_argument('--sdbs', nargs='*', help='structure DB subset (pdb afsp)')
    ap.add_argument('--src', default='cplx', choices=['cplx', 'esm'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--fast', action='store_true', help='foldseek prefilter instead of exhaustive search')
    ap.add_argument('--drop-self', action='store_true', help='merge: ignore hits to the query itself (Proteinbase:<id>, HF_<id>, PB_<id>)')
    ap.add_argument('--keep', default='', help='merge: comma-separated extra input columns copied to the output')
    a = ap.parse_args()
    if a.step == 'selftest':
        sys.exit(1 if selftest() else 0)
    if a.step == 'config':
        print(json.dumps(effective_config(), indent=1))
        return
    if not a.work:
        ap.error('--work is required')
    a.work = os.path.abspath(a.work)
    os.makedirs(a.work, exist_ok=True)
    if a.inp:
        a.inp = os.path.abspath(a.inp)
    if a.step == 'merge':
        a.outdir = os.path.abspath(a.outdir or os.path.dirname(a.work))
    {'prep': cmd_prep, 'seq': cmd_seq, 'uniref90': cmd_uniref90, 'esm': cmd_esm, 'struct': cmd_struct,
     'merge': cmd_merge}[a.step](a)


if __name__ == '__main__':
    main()
