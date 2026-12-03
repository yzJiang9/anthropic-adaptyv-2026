#!/usr/bin/env python3
"""build_db.py -- build the novelty-screen databases of the TNF-alpha campaign that are NOT reused from EGFR.

  proteinbase : MMseqs2 DB of the newest Proteinbase CSV export (novelty/db/raw/proteinbase_all_data_*.csv).
                Same logic and header format as EGFR/scripts/r3_novelty_build_db.py (exact duplicates collapsed,
                minimum length 8 aa, header '>Proteinbase:<id> <name> | author=<author> | method=<designMethod>').
  tnf_known   : small TNF-specific "known binder / known design" database:
                (a) protein binder chains of the TNF-alpha complexes in references/complexes/tnf_complex_inventory.tsv
                    (antibody heavy/light, nanobody/VHH/VNAR, receptor ECDs TNFR1/TNFR2, other protein/peptide binders),
                    sequences from the saved raw mmCIF files (_entity_poly canonical SEQRES); entries without a saved
                    raw file fall back to references/complexes/rcsb_rich_metadata.json (same field, RCSB GraphQL);
                    both sources are cross-checked where both exist;
                (b) every TNF-alpha design of the Anthropic HF dataset table (binders AND non-binders),
                (c) the TNF entries of Proteinbase (references/hf_dataset/derived/proteinbase_tnfa.tsv).
                Header: '>ID class=<class> | label=<label> | src=<source> | ...' so that class/label can be parsed
                from the MMseqs2 'theader' column.  TNF-alpha chains themselves (the target) are not included.

Usage:  build_db.py [proteinbase] [tnf_known] [verify]      (default: proteinbase tnf_known)
        --root DIR   project root (default: derived from this file)
Outputs: novelty/db/fasta/<db>.fasta, novelty/db/mmdb/<db>*, novelty/db/tnf_known_manifest.tsv,
         novelty/db/build_db.summary.json (counts, hashes, versions; consumed by the provenance report).
Run with the project analysis venv ($TNF_PY: needs gemmi, pandas); MMseqs2 is taken from EGFR/tools (read-only).
"""
import argparse, csv, hashlib, json, os, re, subprocess, sys, time
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
EGFR = os.environ.get('EGFR_ROOT', '/gpfs/gibbs/pi/gerstein/yj329/EGFR')   # READ-ONLY reference (tools, big DBs)
MMSEQS = os.environ.get('MMSEQS', f'{EGFR}/tools/mmseqs_static/bin/mmseqs')
MINLEN = 8
csv.field_size_limit(10 ** 9)

TNF_UNIPROT = {'P01375', 'P06804', 'P51742'}   # not used for filtering (entity ids from the inventory decide); kept for documentation


def clean(s):
    return re.sub(r'[^A-Z]', '', s.upper())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s):
    return hashlib.sha256(s.encode()).hexdigest()


def utcnow():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def mmseqs_createdb(fasta, db):
    os.makedirs(os.path.dirname(db), exist_ok=True)
    subprocess.check_call([MMSEQS, 'createdb', fasta, db, '--dbtype', '1', '-v', '1'])


def mmseqs_version():
    return subprocess.run([MMSEQS, 'version'], capture_output=True, text=True).stdout.strip()


class Writer:
    """FASTA writer collapsing exact duplicate sequences (first id kept) -- identical to the EGFR implementation."""

    def __init__(self, path):
        self.f = open(path, 'w')
        self.seen = {}
        self.n_in = self.n_out = 0
        self.path = path

    def add(self, sid, desc, seq):
        seq = clean(seq)
        if len(seq) < MINLEN:
            return False
        self.n_in += 1
        h = hashlib.md5(seq.encode()).digest()
        if h in self.seen:
            self.seen[h] += 1
            return False
        self.seen[h] = 1
        self.n_out += 1
        desc = re.sub(r'\s+', ' ', desc).strip()[:160]
        self.f.write(f'>{sid} {desc}\n{seq}\n')
        return True

    def close(self):
        self.f.close()
        print(f'  {self.path}: {self.n_in} seqs in, {self.n_out} unique written', flush=True)


# ------------------------------------------------------------------------------------------------ proteinbase
def build_proteinbase(root, csv_path, summary):
    nov = f'{root}/novelty/db'
    os.makedirs(f'{nov}/fasta', exist_ok=True)
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8-sig')))
    w = Writer(f'{nov}/fasta/proteinbase.fasta')
    for r in rows:
        w.add(f"Proteinbase:{r['id']}", f"{r['name']} | author={r['author']} | method={r['designMethod']}", r['sequence'])
    w.close()
    mmseqs_createdb(f'{nov}/fasta/proteinbase.fasta', f'{nov}/mmdb/proteinbase')
    short = [r['id'] for r in rows if len(clean(r['sequence'])) < MINLEN]
    summary['proteinbase'] = dict(
        csv=os.path.relpath(csv_path, root), csv_sha256=sha256_file(csv_path), csv_bytes=os.path.getsize(csv_path),
        rows=len(rows), unique_ids=len({r['id'] for r in rows}), seqs_written=w.n_out,
        dropped_shorter_than_min=short, min_len=MINLEN,
        fasta_sha256=sha256_file(f'{nov}/fasta/proteinbase.fasta'), built_utc=utcnow())


# ------------------------------------------------------------------------------------------------ tnf_known
BINDER_ENTRY_CLASSES = {'antibody', 'nanobody', 'receptor_TNFR1', 'receptor_TNFR2', 'other_binder', 'family_reference'}
RECEPTOR_BY_UNIPROT = {'P19438': 'receptor_TNFR1', 'P20333': 'receptor_TNFR2'}
# (pdb_id, entity_id) -> (class, label, include, note).  Everything else is classified by rule in classify_entity();
# an entity that no rule covers raises an error so that nothing is silently dropped or mislabelled.
OVERRIDES = {
    ('1TNR', '2'): ('receptor_TNFR1', 'binder_structure', True, 'TNFR1 (P19438) ECD; in this entry bound to lymphotoxin-alpha (TNF-beta); TNFR1 also binds TNF-alpha'),
    ('4MXV', '2'): ('antibody_light', 'family_nonTNFa', True, 'anti-lymphotoxin-alpha Fab light chain; NOT a TNF-alpha binder (TNF-family reference)'),
    ('4MXV', '3'): ('antibody_heavy', 'family_nonTNFa', True, 'anti-lymphotoxin-alpha Fab heavy chain; NOT a TNF-alpha binder (TNF-family reference)'),
    ('4MXW', '4'): ('antibody_heavy', 'family_nonTNFa', True, 'anti-lymphotoxin-alpha Fab heavy chain; NOT a TNF-alpha binder (TNF-family reference)'),
    ('4MXW', '5'): ('antibody_light', 'family_nonTNFa', True, 'anti-lymphotoxin-alpha Fab light chain; NOT a TNF-alpha binder (TNF-family reference)'),
    ('4MXW', '1'): ('', '', False, 'lymphotoxin-beta receptor (TNFRSF3, P36941): not a TNF-alpha binder'),
    ('4MXW', '3'): ('', '', False, 'lymphotoxin-beta (Q06643): TNF-family ligand, not a TNF-alpha binder'),
    ('21TV', '3'): ('', '', False, 'human serum albumin (P02768): carrier partner of ozoralizumab, not a TNF binder'),
    ('3L9J', '1'): ('other_protein_binder', 'binder_structure', True, 'tetranectin-derived CTLD TNF antagonist (PDB entity text "TNFalpha"; UniProt P05452 = tetranectin)'),
    ('3IT8', '2'): ('other_protein_binder', 'binder_structure', True, 'Yaba-like disease virus 2L protein (viral TNF decoy)'),
    ('4TWT', '2'): ('peptide_binder', 'binder_structure', True, 'bicyclic peptide M21 (TMB-cyclised; canonical sequence only); binds a TNF dimer'),
    ('7TA3', '1'): ('peptide_binder', 'binder_structure', True, 'alpha-peptide-3 foldamer (canonical sequence contains X = non-standard residue)'),
    ('7TA6', '2'): ('peptide_binder', 'binder_structure', True, 'alpha/beta-peptide-1 foldamer (canonical sequence contains X = non-standard residues)'),
}


def classify_entity(pdb_id, eid, desc, uniprot, entry_class):
    """-> (class, label, include, note) for a non-TNF polymer entity of an inventory entry that has a binder."""
    if (pdb_id, eid) in OVERRIDES:
        return OVERRIDES[(pdb_id, eid)]
    d = desc.lower()
    if uniprot in RECEPTOR_BY_UNIPROT:
        return (RECEPTOR_BY_UNIPROT[uniprot], 'binder_structure', True, f'{desc} ({uniprot}) receptor ECD')
    if entry_class == 'antibody' or 'fab' in d or 'chain' in d:
        if 'heavy' in d or re.search(r'\bh$', d):
            return ('antibody_heavy', 'binder_structure', True, desc)
        if 'light' in d or re.search(r'\bl$', d):
            return ('antibody_light', 'binder_structure', True, desc)
    if entry_class == 'nanobody':
        return ('nanobody', 'binder_structure', True, desc)
    raise SystemExit(f'unclassified binder entity {pdb_id} entity {eid} {desc!r} (inventory class {entry_class}): add a rule/override')


def read_cif_polymer_entities(path):
    import gemmi
    block = gemmi.cif.read(path).sole_block()
    out = OrderedDict()
    ep = block.find('_entity_poly.', ['entity_id', 'type', 'pdbx_strand_id', 'pdbx_seq_one_letter_code_can'])
    for row in ep:
        eid = gemmi.cif.as_string(row[0])
        out[eid] = dict(type=gemmi.cif.as_string(row[1]), strands=gemmi.cif.as_string(row[2]).replace(' ', ''),
                        seq=re.sub(r'\s+', '', gemmi.cif.as_string(row[3])))
    return out


def tnf_known_records(root, summary):
    """-> list of dict records (before sequence collapsing) + audit info."""
    import pandas as pd
    cx = f'{root}/references/complexes'
    inv = pd.read_csv(f'{cx}/tnf_complex_inventory.tsv', sep='\t', dtype=str, keep_default_na=False).set_index('pdb_id')
    rich = {e['rcsb_id']: e for e in json.load(open(f'{cx}/rcsb_rich_metadata.json'))['entries']}
    recs, audit = [], dict(cif_vs_rich_mismatch=[], entries_from_cif=[], entries_from_rich=[], excluded=[])
    for pid, row in inv.iterrows():
        if row['binder_class'] not in BINDER_ENTRY_CLASSES:
            continue
        tnf_ids = {x.strip() for x in row['tnf_entity_ids'].split(',') if x.strip()}
        raw = f'{cx}/raw/{pid}.cif'
        cif_ents = read_cif_polymer_entities(raw) if os.path.exists(raw) else None
        (audit['entries_from_cif'] if cif_ents is not None else audit['entries_from_rich']).append(pid)
        for pe in rich[pid]['polymer_entities']:
            ids = pe['rcsb_polymer_entity_container_identifiers']
            eid = ids['entity_id']
            if eid in tnf_ids:
                continue
            refs = ids.get('reference_sequence_identifiers') or []
            uni = next((r['database_accession'] for r in refs if r.get('database_name') == 'UniProt'), '')
            desc = pe['rcsb_polymer_entity']['pdbx_description']
            rich_seq = clean(pe['entity_poly']['pdbx_seq_one_letter_code_can'])
            chains = ','.join(ids.get('auth_asym_ids') or [])
            org = ';'.join(o.get('ncbi_scientific_name', '') for o in (pe.get('rcsb_entity_source_organism') or [])) or 'NA'
            cls, label, include, note = classify_entity(pid, eid, desc, uni, row['binder_class'])
            if cif_ents is not None and eid in cif_ents:
                seq, seq_src = clean(cif_ents[eid]['seq']), 'raw_cif'
                if seq != rich_seq:
                    audit['cif_vs_rich_mismatch'].append(f'{pid}:{eid}')
                chains = cif_ents[eid]['strands'] or chains
            else:
                seq, seq_src = rich_seq, 'rcsb_rich_metadata.json'
            rec = dict(source='PDB', source_id=pid, entity_id=eid, chains=chains, cls=cls, label=label, species=org,
                       name=desc, uniprot=uni, seq=seq, seq_source=seq_src, note=note, include=include,
                       tnf_species_in_entry=row['inventory_scope'])
            if not include:
                audit['excluded'].append(f'{pid}:{eid} ({note})')
            recs.append(rec)
    # (b) HF dataset TNF designs
    hf = pd.read_csv(f'{root}/references/hf_dataset/derived/tnfa_designs_master.tsv', sep='\t', dtype=str, keep_default_na=False)
    lab = {'non_binder_expressed': 'nonbinder_exp', 'binder_experimental': 'binder_exp', 'not_expressed': 'not_expressed',
           'ambiguous_discordant': 'ambiguous_exp'}
    for _, r in hf.iterrows():
        kd = r.get('kd_nM_final', '')
        try:
            kd = f'{float(kd):.3g}'
        except ValueError:
            kd = ''
        recs.append(dict(source='HF', source_id=r['full_name'], entity_id='', chains='A', cls='hf_design',
                         label=lab.get(r['label_type'], 'unknown_' + r['label_type']), species='synthetic', name=r['full_name'],
                         uniprot='', seq=clean(r['sequence']), seq_source='tnfa_designs_master.tsv', include=True,
                         note=f"uuid={r['uuid']};model={r['design_model']};campaign={r['campaign']};generator={r['generator']};kd_nM={kd};mouse={r.get('mouse_binding_final', '')}",
                         tnf_species_in_entry='human'))
    # (c) Proteinbase TNF entries
    pb = pd.read_csv(f'{root}/references/hf_dataset/derived/proteinbase_tnfa.tsv', sep='\t', dtype=str, keep_default_na=False)
    for _, r in pb.iterrows():
        binds = [x.strip() for x in r['binding'].split(';')]
        recs.append(dict(source='PB', source_id=r['id'], entity_id='', chains='A', cls='pb_design',
                         label='binder_pb' if any(b == 'True' for b in binds) else 'nonbinder_pb', species='synthetic',
                         name=r['name'], uniprot='', seq=clean(r['sequence']), seq_source='proteinbase_tnfa.tsv', include=True,
                         note=f"author={r['author']};method={r['designMethod']};design_class={r['design_class']};binding={r['binding']};expressed={r['expressed']}",
                         tnf_species_in_entry='human'))
    return recs, audit


def build_tnf_known(root, summary):
    nov = f'{root}/novelty/db'
    os.makedirs(f'{nov}/fasta', exist_ok=True)
    recs, audit = tnf_known_records(root, summary)
    # collapse identical sequences; representative = first record (PDB binders first, then HF, then Proteinbase)
    groups = OrderedDict()
    for r in recs:
        r['seq_sha256'] = sha256_str(r['seq'])
        r['n_X'] = r['seq'].count('X')
        if not r['include']:
            r['db_id'] = ''
            r['status'] = 'excluded'
            continue
        if len(r['seq']) < MINLEN:
            r['db_id'] = ''
            r['status'] = f'excluded: shorter than {MINLEN} aa'
            continue
        groups.setdefault(r['seq'], []).append(r)

    def rec_id(r):
        if r['source'] == 'PDB':
            first = r['chains'].split(',')[0] if r['chains'] else r['entity_id']
            return f"PDB_{r['source_id']}_{first}"
        return f"{r['source']}_{r['source_id']}"

    with open(f'{nov}/fasta/tnf_known.fasta', 'w') as fa:
        n_out = 0
        for seq, g in groups.items():
            rep = g[0]
            rid = rec_id(rep)
            # a duplicated sequence keeps the representative's class/label; all members are listed in 'also'
            also = ';'.join(rec_id(x) + f"[{x['cls']}/{x['label']}]" for x in g[1:])
            parts = [f"class={rep['cls']}", f"label={rep['label']}", f"src={rep['source']}:{rep['source_id']}"
                     + (f" chains={rep['chains']}" if rep['source'] == 'PDB' else ''),
                     f"species={rep['species']}", f"name={re.sub(r'[|]', '/', rep['name'])[:60]}"]
            if rep['source'] != 'PDB':
                parts.append(rep['note'][:80])
            if also:
                parts.append(f'also={also}')
            hdr = f"{rid} " + ' | '.join(parts)
            fa.write(f'>{re.sub(chr(10), " ", hdr)}\n{seq}\n')
            n_out += 1
            for x in g:
                x['db_id'] = rid
                x['status'] = 'in_db' if x is rep else f'collapsed_into:{rid}'
    mmseqs_createdb(f'{nov}/fasta/tnf_known.fasta', f'{nov}/mmdb/tnf_known')
    cols = ['db_id', 'status', 'source', 'source_id', 'entity_id', 'chains', 'class', 'label', 'species', 'name', 'uniprot',
            'length', 'n_X', 'seq_source', 'seq_sha256', 'note', 'tnf_species_in_entry']
    with open(f'{nov}/tnf_known_manifest.tsv', 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(cols)
        for r in recs:
            w.writerow([r['db_id'], r['status'], r['source'], r['source_id'], r['entity_id'], r['chains'], r['cls'], r['label'],
                        r['species'], r['name'], r['uniprot'], len(r['seq']), r['n_X'], r['seq_source'], r['seq_sha256'],
                        r['note'], r['tnf_species_in_entry']])
    inc = [r for r in recs if r.get('status', '').startswith(('in_db', 'collapsed'))]
    summary['tnf_known'] = dict(
        records_total=len(recs), records_included=len(inc), unique_sequences_in_db=n_out,
        by_source=dict(Counter(r['source'] for r in inc)),
        by_class=dict(Counter(r['cls'] for r in inc)),
        by_label=dict(Counter(r['label'] for r in inc)),
        pdb_entries_from_raw_cif=audit['entries_from_cif'], pdb_entries_from_rich_metadata=audit['entries_from_rich'],
        cif_vs_rich_sequence_mismatches=audit['cif_vs_rich_mismatch'], excluded=audit['excluded'],
        fasta_sha256=sha256_file(f'{nov}/fasta/tnf_known.fasta'),
        manifest_sha256=sha256_file(f'{nov}/tnf_known_manifest.tsv'),
        inputs={p: sha256_file(f'{root}/{p}') for p in (
            'references/complexes/tnf_complex_inventory.tsv', 'references/complexes/rcsb_rich_metadata.json',
            'references/hf_dataset/derived/tnfa_designs_master.tsv', 'references/hf_dataset/derived/proteinbase_tnfa.tsv')},
        built_utc=utcnow())
    print(json.dumps({k: summary['tnf_known'][k] for k in ('records_total', 'records_included', 'unique_sequences_in_db', 'by_source', 'by_class', 'by_label')}, indent=1))


# ------------------------------------------------------------------------------------------------ verify reused DBs
def verify_reused(root, summary):
    """Light, read-only integrity check of the EGFR databases that are reused by path: entry counts from the .index files
    (one line per sequence) compared with db/novelty/PROVENANCE.txt, plus file sizes.  No searching."""
    nov = f'{EGFR}/db/novelty'
    exp = {'swissprot': 487277, 'pdb': 185253, 'plabdab': 372631, 'thpdb': 199, 'patents': 9929931}   # from EGFR PROVENANCE.txt
    out = {}
    for name, n_exp in exp.items():
        idx = f'{nov}/mmdb/{name}.index'
        n = sum(1 for _ in open(idx, 'rb'))
        out[name] = dict(index_entries=n, expected_from_provenance=n_exp, match=(n == n_exp),
                         bytes=os.path.getsize(f'{nov}/mmdb/{name}'), dbtype=open(f'{nov}/mmdb/{name}.dbtype', 'rb').read().hex())
    for name, p in (('fs_pdb', f'{nov}/fs_pdb/pdb.index'), ('fs_afsp', f'{nov}/fs_afsp/afsp.index')):
        out[name] = dict(index_entries=sum(1 for _ in open(p, 'rb')))
    out['fs_pdb']['expected_from_provenance'] = 324204
    out['fs_afsp']['expected_from_provenance'] = 590183
    out['fs_afsp']['version_file'] = open(f'{nov}/fs_afsp/afsp.version').read().strip()
    out['egfr_PROVENANCE_sha256'] = sha256_file(f'{nov}/PROVENANCE.txt')
    out['uniref90_dmnd_bytes'] = os.path.getsize(f'{EGFR}/db/uniref90.dmnd')
    out['mmseqs_version'] = mmseqs_version()
    out['checked_utc'] = utcnow()
    summary['verify_reused_egfr_dbs'] = out
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', nargs='*', default=['proteinbase', 'tnf_known'], choices=['proteinbase', 'tnf_known', 'verify'])
    ap.add_argument('--root', default=DEFAULT_ROOT)
    ap.add_argument('--proteinbase-csv', default=None, help='default: newest novelty/db/raw/proteinbase_all_data_*.csv')
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    sj = f'{root}/novelty/db/build_db.summary.json'
    summary = json.load(open(sj)) if os.path.exists(sj) else {}
    summary['mmseqs_version'] = mmseqs_version()
    for what in a.what:
        t = time.time()
        print(f'== {what}', flush=True)
        if what == 'proteinbase':
            p = a.proteinbase_csv
            if not p:
                import glob
                cands = sorted(glob.glob(f'{root}/novelty/db/raw/proteinbase_all_data_*.csv'))
                if not cands:
                    sys.exit('no Proteinbase CSV in novelty/db/raw')
                p = cands[-1]
            build_proteinbase(root, p, summary)
        elif what == 'tnf_known':
            build_tnf_known(root, summary)
        else:
            verify_reused(root, summary)
        print(f'== {what} done in {time.time() - t:.1f}s', flush=True)
        json.dump(summary, open(sj, 'w'), indent=1)


if __name__ == '__main__':
    main()
