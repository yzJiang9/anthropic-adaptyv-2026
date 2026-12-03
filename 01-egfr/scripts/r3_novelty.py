#!/usr/bin/env python3
"""r3_novelty.py -- Adaptyv/Proteinbase-style novelty screen for designed binders.

Re-implements (as closely as is publicly documented, https://www.adaptyvbio.com/blog/novelty) the
organisers' novelty assessment:

  sequence : MMseqs2 (sensitive, -s 7.5, e<=1, max-seqs 1000, exact identities via --alignment-mode 3) against SwissProt, PDB seqres, PLAbDab,
             THPdb, Proteinbase (all earlier submissions) and EBI patent protein sequences
             (USPTO/EPO/JPO/KIPO); optionally DIAMOND vs UniRef90 (--uniref90).
  structure: predicted structure of the binder (chain of the relaxed complex = 'cplx', and/or ESMFold = 'esm')
             -> (domain segmentation, only for chains >=150 aa) -> Foldseek exhaustive search with TM-align
             alignments and *exact* TM-score (qtmscore, normalised by query length) vs PDB and AFDB Swiss-Prot.
  levels   : the 4-level scale of the blog (4 = seq<=30% and structural similarity < moderate).

Input CSV: columns  name,seq,pdb  (+ optional chain, default B).  A CSV with columns backbone,variant,seq
(e.g. round2/audit/audit_table.csv) is also accepted: name=<backbone>__<variant>,
pdb=round2/relaxed_v2/<name>_m1_relaxed.pdb, chain B.  Rows without a readable pdb are searched by sequence only.

Steps (all share a work dir):  prep | seq | uniref90 | esm-prep | struct --src cplx|esm --shard i/n | merge
Normally driven by round2/novelty/run.sh <in.csv> <out.csv>, which submits everything to Slurm and waits.
"""
import argparse, csv, glob, math, os, re, subprocess, sys, time
from collections import defaultdict

ROOT = '/gpfs/gibbs/pi/gerstein/yj329/EGFR'
NOV = f'{ROOT}/db/novelty'
MMSEQS = f'{ROOT}/tools/mmseqs_static/bin/mmseqs'
FOLDSEEK = f'{ROOT}/tools/foldseek_dist/bin/foldseek'
SEQ_DBS = ['swissprot', 'pdb', 'plabdab', 'thpdb', 'proteinbase', 'patents']  # + uniref90 (diamond)
STRUCT_DBS = {'pdb': f'{NOV}/fs_pdb/pdb', 'afsp': f'{NOV}/fs_afsp/afsp'}
SEQ_FMT = 'query,target,pident,alnlen,qcov,tcov,evalue,bits,qstart,qend,tstart,tend,theader'
FS_FMT = 'query,target,qtmscore,ttmscore,alntmscore,qcov,tcov,alnlen,fident,rmsd,evalue,bits,qstart,qend,tstart,tend,theader'
E_SIG = 1e-3          # 'any hit' threshold
MIN_DOMAIN_CHAIN = 150  # domain segmentation only for chains at least this long
MIN_SEG = 50

THREE = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
         'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
         'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'HSD': 'H', 'HSE': 'H', 'HSP': 'H',
         'CYX': 'C', 'CYM': 'C', 'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}


def safe(name):
    return re.sub(r'[^A-Za-z0-9_\-]', '_', name)


def log_time(work, step, n, t0):
    with open(f'{work}/timing.tsv', 'a') as f:
        f.write(f'{step}\t{n}\t{time.time() - t0:.1f}\n')


def run(cmd, **kw):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.check_call(cmd, **kw)


# ---------------------------------------------------------------------------------------------- PDB helpers
def read_chain(pdb, chain):
    """-> (seq, list of ATOM lines of that chain, first model only)."""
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


# ---------------------------------------------------------------------------------------------- prep
def load_input(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    out = []
    for r in rows:
        r = {k.strip(): (v or '').strip() for k, v in r.items() if k}
        if 'name' not in r or not r['name']:
            r['name'] = f"{r['backbone']}__{r['variant']}"
        if not r.get('pdb') and 'backbone' in r:
            r['pdb'] = f"{ROOT}/round2/relaxed_v2/{r['name']}_m1_relaxed.pdb"
        r.setdefault('chain', '')
        r['chain'] = r['chain'] or 'B'
        r['seq'] = re.sub(r'[^A-Z]', '', r['seq'].upper())
        out.append(r)
    names = [r['name'] for r in out]
    if len(set(names)) != len(names):
        sys.exit('duplicate names in input')
    return out


def cmd_prep(a):
    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    rows = load_input(a.inp)
    with open(f'{a.work}/queries.fasta', 'w') as fa, open(f'{a.work}/prep.csv', 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['name', 'safe', 'length', 'pdb', 'chain', 'pdb_ok', 'pdb_seq_match', 'pdb_note'])
        for r in rows:
            s = safe(r['name'])
            fa.write(f'>{s}\n{r["seq"]}\n')
            pdb_ok, match, note = 0, '', ''
            if r.get('pdb') and os.path.exists(r['pdb']):
                pseq, lines = read_chain(r['pdb'], r['chain'])
                if not lines:
                    note = f'chain {r["chain"]} not found'
                else:
                    pdb_ok = 1
                    if pseq == r['seq']:
                        match = 'identical'
                    else:
                        same = sum(x == y for x, y in zip(pseq, r['seq']))
                        match = f'DIFF len {len(pseq)} vs {len(r["seq"])} id {same}'
                        note = 'pdb chain sequence differs from seq column'
            elif r.get('pdb'):
                note = 'pdb file missing'
            w.writerow([r['name'], s, len(r['seq']), r.get('pdb', ''), r['chain'], pdb_ok, match, note])
    n_bad = sum(1 for r in csv.DictReader(open(f'{a.work}/prep.csv')) if r['pdb_ok'] == '0' or r['pdb_seq_match'] != 'identical')
    print(f'prep: {len(rows)} queries, {n_bad} without identical pdb chain (see prep.csv)')
    log_time(a.work, 'prep', len(rows), t0)


# ---------------------------------------------------------------------------------------------- seq search
def cmd_seq(a):
    t0 = time.time()
    w = a.work
    os.makedirs(f'{w}/seq', exist_ok=True)
    tmp = f'{w}/seq/tmp'
    os.makedirs(tmp, exist_ok=True)
    nq = sum(1 for l in open(f'{w}/queries.fasta') if l[0] == '>')
    qdb = f'{w}/seq/qdb'
    run([MMSEQS, 'createdb', f'{w}/queries.fasta', qdb, '--dbtype', '1', '-v', '1'])
    for db in a.dbs or SEQ_DBS:
        t1 = time.time()
        res, out = f'{w}/seq/res_{db}', f'{w}/seq/{db}.tsv'
        run([MMSEQS, 'search', qdb, f'{NOV}/mmdb/{db}', res, tmp, '-s', str(a.sens), '-e', '1', '--max-seqs', '1000',
             '--alignment-mode', '3', '--threads', str(a.threads), '--split-memory-limit', a.mem, '-v', '1'])
        run([MMSEQS, 'convertalis', qdb, f'{NOV}/mmdb/{db}', res, out, '--format-output', SEQ_FMT,
             '--threads', str(a.threads), '-v', '1'])
        subprocess.call(['rm', '-rf', tmp])
        os.makedirs(tmp, exist_ok=True)
        for f in glob.glob(res + '*'):
            os.remove(f)
        log_time(w, f'seq_{db}', nq, t1)
    log_time(w, 'seq_total', nq, t0)


def cmd_uniref90(a):
    """Optional: DIAMOND --sensitive vs UniRef90 (db/uniref90.dmnd). Needs `module load DIAMOND`."""
    t0 = time.time()
    os.makedirs(f'{a.work}/seq', exist_ok=True)
    out = f'{a.work}/seq/uniref90.tsv'
    run(['diamond', 'blastp', '-q', f'{a.work}/queries.fasta', '-d', f'{ROOT}/db/uniref90', '-o', out + '.raw',
         '--outfmt', '6', 'qseqid', 'sseqid', 'pident', 'length', 'qcovhsp', 'scovhsp', 'evalue', 'bitscore',
         'qstart', 'qend', 'sstart', 'send', 'stitle', '--evalue', '1', '--max-target-seqs', '100', '--sensitive',
         '--threads', str(a.threads), '-b', '2', '-c', '1', '--tmpdir', f'{ROOT}/tools/tmp'])
    with open(out + '.raw') as fi, open(out, 'w') as fo:  # same column order as SEQ_FMT, qcov/tcov as fractions
        for l in fi:
            p = l.rstrip('\n').split('\t')
            q, t, pid, aln, qc, tc, ev, bits, qs, qe, ts, te = p[:12]
            fo.write('\t'.join([q, t, pid, aln, str(float(qc) / 100), str(float(tc) / 100), ev, bits, qs, qe, ts, te,
                                p[12] if len(p) > 12 else '']) + '\n')
    os.remove(out + '.raw')
    log_time(a.work, 'uniref90', 0, t0)


# ---------------------------------------------------------------------------------------------- structure search
def cmd_esm_prep(a):
    """Nothing to compute here; ESMFold itself is run by scripts/r3_novelty_esmfold.py (separate venv)."""
    os.makedirs(f'{a.work}/esm', exist_ok=True)


def struct_inputs(work, src):
    """name -> pdb path for the given structure source."""
    prep = list(csv.DictReader(open(f'{work}/prep.csv')))
    d = {}
    for r in prep:
        if src == 'cplx':
            if r['pdb_ok'] == '1':
                d[r['safe']] = (r['pdb'], r['chain'])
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
    ind = f'{w}/struct/in_{a.src}_{i}'
    os.makedirs(ind, exist_ok=True)
    tmpbase = f'{w}/struct/tmp_{a.src}_{i}'
    os.makedirs(tmpbase, exist_ok=True)
    units = []
    for s, (pdb, chain) in items:
        seq, lines = read_chain(pdb, chain)
        doms = segment_domains(ca_coords(lines)) if len(seq) >= MIN_DOMAIN_CHAIN else [(0, len(seq))]
        # residue index -> keep lines of residues in range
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
    with open(f'{w}/struct/units_{a.src}.{i}.csv', 'w') as f:
        f.write('unit,safe,start,end,len\n')
        for u in units:
            f.write(','.join(map(str, u)) + '\n')
    if not units:
        return
    for dbn in a.sdbs or STRUCT_DBS:
        t1 = time.time()
        out = f'{w}/struct/{a.src}__{dbn}.{i}.tsv'
        tmp = f'{tmpbase}/{dbn}'
        os.makedirs(tmp, exist_ok=True)
        cmd = [FOLDSEEK, 'easy-search', ind, STRUCT_DBS[dbn], out, tmp, '--alignment-type', '1', '-e', '10',
               '--max-seqs', '2000', '--threads', str(a.threads), '--exact-tmscore', '1', '--format-output', FS_FMT,
               '-v', '1']
        if not a.fast:
            cmd += ['--exhaustive-search', '1']
        run(cmd)
        subprocess.call(['rm', '-rf', tmp])
        log_time(w, f'struct_{a.src}_{dbn}_shard{i}', len(units), t1)
    subprocess.call(['rm', '-rf', tmpbase])
    log_time(w, f'struct_{a.src}_total_shard{i}', len(units), t0)


# ---------------------------------------------------------------------------------------------- merge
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
    """hits: list of dict(float-converted). Returns dict of per-DB fields."""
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


def struct_level(dom05, dom08):
    if dom08 >= 0.70:
        return 'high'
    if dom05 > 0.70:
        return 'moderate'
    return 'low'


def novelty_level(seq_id, slevel):
    """Adaptyv scale for non-antibody proteins. seq_id as a fraction (max identity of significant hits)."""
    sl = LV[slevel]
    if seq_id > 0.70 and sl >= 1:
        return 1
    if seq_id > 0.70 or sl == 2 or (seq_id > 0.30 and sl >= 1):
        return 2
    if seq_id > 0.30 or sl == 1:
        return 3
    return 4


def cmd_merge(a):
    t0 = time.time()
    w = a.work
    rows = load_input(a.inp)
    prep = {r['name']: r for r in csv.DictReader(open(f'{w}/prep.csv'))}
    skipped = [r['name'] for r in rows if r['name'] not in prep]
    if skipped:  # input changed after prep (e.g. audit table regenerated): only rows that were searched
        print(f'WARNING: {len(skipped)} input rows were not in prep and are skipped: {skipped[:5]} ...', flush=True)
        rows = [r for r in rows if r['name'] in prep]
    keep = [c for c in a.keep.split(',') if c and c in rows[0]]
    seq_dbs = [d for d in SEQ_DBS + ['uniref90'] if os.path.exists(f'{w}/seq/{d}.tsv')]
    # ---- sequence hits
    S = {}
    for d in seq_dbs:
        by = defaultdict(list)
        for h in read_hits(f'{w}/seq/{d}.tsv', SEQ_COLS):
            if a.drop_self and d == 'proteinbase' and h['target'] == 'Proteinbase:' + h['query']:
                continue
            for k in ('pident', 'alnlen', 'qcov', 'tcov', 'evalue', 'bits'):
                h[k] = fnum(h[k])
            by[h['query']].append(h)
        S[d] = by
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
        nm = r['name']
        sf = safe(nm)
        L = len(r['seq'])
        o = {c: r[c] for c in keep}
        o['name'] = nm
        o['length'] = L
        o['pdb_seq_match'] = prep[nm]['pdb_seq_match'] or ('no pdb' if prep[nm]['pdb_ok'] == '0' else '')
        # sequence
        gl = []
        for d in seq_dbs:
            hits = S[d].get(sf, [])
            sm = seq_summary(hits)
            for k, v in sm.items():
                o[f'{d}_{k}'] = v
            for h in sorted(hits, key=lambda h: h['evalue'])[:5]:
                if h['evalue'] <= E_SIG:
                    long_seq.append((nm, d, h['target'], h['pident'], h['alnlen'], h['qcov'], h['tcov'], h['evalue'], h['bits'], h['theader'][:120]))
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
                     seq_max_pident_qcov=round(h['qcov'], 2), seq_max_pident_alnlen=int(h['alnlen']), seq_max_pident_evalue=f"{h['evalue']:.2g}")
            d, h = min(sig, key=lambda x: (x[1]['evalue'], -x[1]['bits']))
            o.update(seq_best_db=d, seq_best_target=h['target'], seq_best_pident=round(h['pident'], 1),
                     seq_best_qcov=round(h['qcov'], 2), seq_best_evalue=f"{h['evalue']:.2g}", seq_best_desc=h['theader'][:100])
        else:
            o.update(seq_max_pident=0, seq_max_pident_db='', seq_max_pident_target='', seq_max_pident_qcov='',
                     seq_max_pident_alnlen='', seq_max_pident_evalue='', seq_best_db='', seq_best_target='',
                     seq_best_pident='', seq_best_qcov='', seq_best_evalue='', seq_best_desc='')
        seq_id = (o['seq_max_pident'] or 0) / 100.0
        o['seq_cat'] = '>70' if seq_id > 0.7 else ('>30' if seq_id > 0.3 else '<=30')
        # same without Proteinbase: the organisers' stored per-design 'seqidentity' (ref/proteinbase_all.csv) is 0 even for designs
        # with >90% identical Proteinbase neighbours, i.e. Proteinbase neighbours seem not to enter their similarity value.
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
        # structure
        best_overall = None
        mbest = None
        src_levels = {}
        src_levels_m = {}
        for s in srcs:
            my_units = [u for (ss, u), ur in units.items() if ss == s and ur['safe'] == sf]
            if not my_units:
                continue
            lvl_s = lvl_m = 'low'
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
                              f'{pre}_alnlen': int(b['alnlen']), f'{pre}_fident': round(b['fident'], 3), f'{pre}_rmsd': round(b['rmsd'], 2),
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
                    o.update({f'{pre}_target': '', f'{pre}_qtm': 0, f'{pre}_span05': 0, f'{pre}_span08': 0})
                o[f'{pre}_dom05'] = round(dom05, 2)
                o[f'{pre}_dom08'] = round(dom08, 2)
                lv = struct_level(dom05, dom08)
                o[f'{pre}_level'] = lv
                if LV[lv] > LV[lvl_s]:
                    lvl_s = lv
                if allh:
                    bmh = max(allh, key=lambda h: min(h['qtmscore'], h['ttmscore']))
                    o[f'{pre}_mtm'] = round(min(bmh['qtmscore'], bmh['ttmscore']), 3)
                    o[f'{pre}_mtm_target'] = bmh['target']
                    if mbest is None or o[f'{pre}_mtm'] > mbest[0]:
                        mbest = (o[f'{pre}_mtm'], s, dbn, bmh['target'], bmh['tcov'])
                else:
                    o[f'{pre}_mtm'] = 0
                lvm = struct_level(dom05m, dom08m)
                o[f'{pre}_level_mutual'] = lvm
                if LV[lvm] > LV[lvl_m]:
                    lvl_m = lvm
            src_levels[s] = lvl_s
            src_levels_m[s] = lvl_m
            o[f'structural_level_{s}'] = lvl_s
        if src_levels:
            sl = LVN[max(LV[v] for v in src_levels.values())]
            o['structural_level'] = sl
            q, s, dbn, b = best_overall
            slm = LVN[max(LV[v] for v in src_levels_m.values())]
            o['structural_level_mutual'] = slm
            if mbest:
                o.update(struct_best_mtm=mbest[0], struct_best_mtm_src=mbest[1], struct_best_mtm_db=mbest[2],
                         struct_best_mtm_target=mbest[3], struct_best_mtm_tcov=round(mbest[4], 2))
            o.update(struct_best_tm=round(q, 3), struct_best_src=s, struct_best_db=dbn, struct_best_target=b['target'],
                     struct_best_qcov=round(b['qcov'], 2), struct_best_desc=b['theader'][:100])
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
            reasons = []
            if seq_id > 0.3:
                reasons.append(f"seq {o['seq_max_pident']}% to {o['seq_max_pident_db']}:{o['seq_max_pident_target']} (qcov {o['seq_max_pident_qcov']})")
            if o['seq_any_hit']:
                reasons.append(f"homolog hit(s) in {o['seq_hit_dbs']}")
            if sl != 'low':
                reasons.append(f"structure {sl} (TM {o['struct_best_tm']} to {o['struct_best_db']}:{o['struct_best_target']}, cov {o['struct_best_qcov']})")
            o['novelty_reason'] = '; '.join(reasons) if lvl < 4 or reasons else 'seq<=30% and structure < moderate'
            o['denovo_strict'] = int(not o['seq_any_hit'] and sl == 'low')  # no sequence hit at all (e<=1e-3) and structure < moderate
        else:
            o['novelty_level'] = ''
            o['novelty_level_nopb'] = ''
            o['novelty_reason'] = 'no structure available'
            o['denovo_strict'] = ''
        out_rows.append(o)
    cols = []
    for o in out_rows:
        for k in o:
            if k not in cols:
                cols.append(k)
    # put key/summary columns first
    first = keep + ['name', 'length', 'pdb_seq_match', 'novelty_level', 'novelty_level_nopb', 'novelty_level_mutual', 'novelty_level_nopb_mutual', 'denovo_strict', 'novelty_reason',
                    'seq_nopb_any_hit', 'seq_nopb_ident_ge30', 'seq_nopb_max_pident', 'seq_nopb_max_pident_db', 'seq_nopb_max_pident_target', 'seq_any_hit',
                    'seq_any_hit_e1', 'seq_ident_ge30', 'seq_hit_dbs', 'seq_ident_ge30_dbs', 'seq_cat', 'seq_max_pident',
                    'seq_max_pident_db', 'seq_max_pident_target', 'seq_max_pident_qcov', 'seq_best_db', 'seq_best_target',
                    'seq_best_pident', 'seq_best_qcov', 'seq_best_evalue', 'seq_best_desc', 'structural_level',
                    'structural_level_cplx', 'structural_level_esm', 'structural_level_mutual',
                    'struct_best_mtm', 'struct_best_mtm_src', 'struct_best_mtm_db', 'struct_best_mtm_target', 'struct_best_mtm_tcov', 'struct_best_tm', 'struct_best_src', 'struct_best_db',
                    'struct_best_target', 'struct_best_qcov', 'struct_best_desc']
    cols = [c for c in first if c in cols] + [c for c in cols if c not in first]
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for o in out_rows:
            wr.writerow(o)
    base = a.out[:-4] if a.out.endswith('.csv') else a.out
    with open(base + '.hits_seq.tsv', 'w') as f:
        f.write('name\tdb\ttarget\tpident\talnlen\tqcov\ttcov\tevalue\tbits\tdesc\n')
        for t in long_seq:
            f.write('\t'.join(map(str, t)) + '\n')
    with open(base + '.hits_struct.tsv', 'w') as f:
        f.write('name\tsrc\tdb\tunit\ttarget\tqtm\tttm\talntm\tqcov\ttcov\talnlen\tfident\trmsd\tdesc\n')
        for t in long_st:
            f.write('\t'.join(map(str, t)) + '\n')
    log_time(w, 'merge', len(rows), t0)
    print(f'wrote {a.out} ({len(out_rows)} rows, {len(cols)} columns)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['prep', 'seq', 'uniref90', 'esm-prep', 'struct', 'merge'])
    ap.add_argument('--in', dest='inp')
    ap.add_argument('--out')
    ap.add_argument('--work', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--mem', default='24G', help='mmseqs --split-memory-limit')
    ap.add_argument('--sens', type=float, default=7.5)
    ap.add_argument('--dbs', nargs='*', help='sequence DB subset')
    ap.add_argument('--sdbs', nargs='*', help='structure DB subset (pdb afsp)')
    ap.add_argument('--src', default='cplx', choices=['cplx', 'esm'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--fast', action='store_true', help='foldseek prefilter instead of exhaustive search')
    ap.add_argument('--drop-self', action='store_true', help='merge: ignore Proteinbase hit Proteinbase:<name> (queries taken from Proteinbase)')
    ap.add_argument('--keep', default='backbone,variant,status,origin,family,method', help='input columns copied to the output')
    a = ap.parse_args()
    a.work = os.path.abspath(a.work)
    if a.inp:
        a.inp = os.path.abspath(a.inp)
    {'prep': cmd_prep, 'seq': cmd_seq, 'uniref90': cmd_uniref90, 'esm-prep': cmd_esm_prep, 'struct': cmd_struct,
     'merge': cmd_merge}[a.step](a)


if __name__ == '__main__':
    main()
