#!/usr/bin/env python3
"""Build the FASTA files (then MMseqs2 DBs) for the Adaptyv-style novelty screen.

Raw downloads live in db/novelty/raw (see db/novelty/download.sh); output FASTA in
db/novelty/fasta/<db>.fasta and MMseqs2 DBs in db/novelty/mmdb/<db>.

Usage:  r3_novelty_build_db.py [db ...]     (default: all)
  dbs: swissprot pdb plabdab thpdb proteinbase patents

Exact-duplicate sequences are collapsed (first id kept, '#nN' appended to the
description) because PDB / patent / PLAbDab files are massively redundant.
The header is  >ID description ; MMseqs2 reports ID as 'target' and the whole
header as 'theader'.
"""
import csv, gzip, hashlib, os, re, subprocess, sys, time

ROOT = '/gpfs/gibbs/pi/gerstein/yj329/EGFR'
NOV = f'{ROOT}/db/novelty'
RAW = f'{NOV}/raw'
FA = f'{NOV}/fasta'
MM = f'{NOV}/mmdb'
MMSEQS = f'{ROOT}/tools/mmseqs_static/bin/mmseqs'
MINLEN = 8
os.makedirs(FA, exist_ok=True)
os.makedirs(MM, exist_ok=True)
csv.field_size_limit(10 ** 9)


def clean(s):
    return re.sub(r'[^A-Z]', '', s.upper())


class Writer:
    """FASTA writer collapsing exact duplicate sequences."""

    def __init__(self, path):
        self.f = open(path, 'w')
        self.seen = {}
        self.n_in = 0
        self.n_out = 0

    def add(self, sid, desc, seq):
        seq = clean(seq)
        if len(seq) < MINLEN:
            return
        self.n_in += 1
        h = hashlib.md5(seq.encode()).digest()
        if h in self.seen:
            self.seen[h] += 1
            return
        self.seen[h] = 1
        self.n_out += 1
        desc = re.sub(r'\s+', ' ', desc).strip()[:160]
        self.f.write(f'>{sid} {desc}\n{seq}\n')

    def close(self):
        self.f.close()
        print(f'  {self.f.name}: {self.n_in} seqs in, {self.n_out} unique written', flush=True)


def fasta_iter(path, opener=gzip.open):
    with opener(path, 'rt', errors='replace') as fh:
        head, buf = None, []
        for line in fh:
            if line.startswith('>'):
                if head is not None:
                    yield head, ''.join(buf)
                head, buf = line[1:].rstrip('\n'), []
            else:
                buf.append(line.strip())
        if head is not None:
            yield head, ''.join(buf)


def build_swissprot():
    w = Writer(f'{FA}/swissprot.fasta')
    for h, s in fasta_iter(f'{RAW}/uniprot_sprot.fasta.gz'):
        sid, _, desc = h.partition(' ')
        w.add(sid, desc, s)
    w.close()


def build_pdb():
    w = Writer(f'{FA}/pdb.fasta')
    for h, s in fasta_iter(f'{RAW}/pdb_seqres.txt.gz'):
        p = h.split()
        if len(p) < 3 or p[1] != 'mol:protein':
            continue
        w.add(p[0], ' '.join(p[3:]), s)
    w.close()


def build_plabdab():
    w = Writer(f'{FA}/plabdab.fasta')
    with gzip.open(f'{RAW}/plabdab_paired.csv.gz', 'rt', errors='replace') as fh:
        for r in csv.DictReader(fh):
            for ch in ('heavy', 'light'):
                s = r.get(f'{ch}_sequence', '')
                if s:
                    w.add('PLAbDab:' + (r.get(f'{ch}_ID') or r['ID'] + '_' + ch[0].upper()),
                          f"paired {ch} {r.get(f'{ch}_definition', '')} | {r.get('reference_title', '')}", s)
    with gzip.open(f'{RAW}/plabdab_unpaired.csv.gz', 'rt', errors='replace') as fh:
        for r in csv.DictReader(fh):
            s = r.get('GBSeq_sequence', '')
            if s and s != 'None':
                w.add(f"PLAbDabU:{r['GBSeq_locus']}_{r['chain']}",
                      f"unpaired {r['chain']} {r.get('GBSeq_definition', '')}", s)
    w.close()


def build_thpdb():
    """THPdb v1 (webs.iiitd.edu.in/raghava/thpdb): sequences from sequences/allseq (full length; the CSV
    cells are truncated), names from thpdb.csv. 239 distinct therapeutics (THPdb2 is not downloadable)."""
    w = Writer(f'{FA}/thpdb.fasta')
    names = {}
    with open(f'{RAW}/thpdb_v1.csv', encoding='utf-8', errors='replace') as fh:
        rows = list(csv.reader(fh))
    for r in rows[1:]:
        if len(r) > 2:
            names[r[1]] = r[2]
    for rec in open(f'{RAW}/thpdb_allseq.txt').read().split('>')[1:]:
        tid, _, s = rec.partition('\n')
        tid = tid.strip()
        s = re.sub(r'[A-Z][a-z][^:\n]*:', '|', s.strip())  # strip 'Heavy chain:' style labels
        for k, part in enumerate(p for p in re.split(r'[^A-Z]+', s) if p):
            w.add(f'THPdb:{tid}_{k + 1}', names.get(tid, ''), part)
    w.close()


def build_proteinbase():
    w = Writer(f'{FA}/proteinbase.fasta')
    with open(f'{ROOT}/ref/proteinbase_all.csv', encoding='utf-8-sig') as fh:
        for r in csv.DictReader(fh):
            w.add(f"Proteinbase:{r['id']}",
                  f"{r['name']} | author={r['author']} | method={r['designMethod']}", r['sequence'])
    w.close()


def build_patents():
    w = Writer(f'{FA}/patents.fasta')
    for office in ('kipo', 'epo', 'jpo', 'uspto'):
        t = time.time()
        for h, s in fasta_iter(f'{RAW}/patent_{office}.fasta.gz'):
            sid, _, desc = h.partition(' ')
            w.add(sid, desc, s)
        print(f'  {office} done in {time.time() - t:.0f}s, total unique {w.n_out}', flush=True)
    w.close()


def mmdb(name):
    out = f'{MM}/{name}'
    subprocess.check_call([MMSEQS, 'createdb', f'{FA}/{name}.fasta', out, '--dbtype', '1', '-v', '1'])
    print(f'  mmseqs db {out} built', flush=True)


BUILD = dict(swissprot=build_swissprot, pdb=build_pdb, plabdab=build_plabdab, thpdb=build_thpdb,
             proteinbase=build_proteinbase, patents=build_patents)

if __name__ == '__main__':
    names = sys.argv[1:] or list(BUILD)
    for n in names:
        t = time.time()
        print(f'== {n}', flush=True)
        BUILD[n]()
        mmdb(n)
        print(f'== {n} done in {time.time() - t:.0f}s', flush=True)
