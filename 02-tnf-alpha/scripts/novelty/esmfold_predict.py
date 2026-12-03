#!/usr/bin/env python3
"""esmfold_predict.py -- ESMFold (HF transformers EsmForProteinFolding, facebook/esmfold_v1) for the novelty screen (OPTIONAL step).

Port of EGFR/scripts/r3_novelty_esmfold.py.  The blog says the organisers fold the query SEQUENCE with ESMFold (ESMFold2-Fast for
new proteins); this script provides that sequence-only structure as an extra structure source ('esm') next to the Boltz-2 refolded
binder chain ('cplx').  Weights and venv are the EGFR ones, used READ-ONLY and OFFLINE; all caches/temp files go under the TNF project.

Run with the EGFR esm venv:
  EGFR/tools/esm_venv/bin/python scripts/novelty/esmfold_predict.py <queries.fasta> <outdir> [cuda|cpu] [shard i/n]
Writes <outdir>/<name>.pdb (chain A, pLDDT 0-100 in the B-factor column) and <outdir>/esm_plddt.<shard>.tsv (name, len, mean pLDDT, sec).
Existing output files are skipped.
"""
import os, sys, time

TNF = os.environ.get('TNF_ROOT') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
EGFR = os.environ.get('EGFR_ROOT', '/gpfs/gibbs/pi/gerstein/yj329/EGFR')
# The weights live in the EGFR HF cache (read-only).  These variables are FORCED (not setdefault): the project's env.sh exports its own
# (empty) HF_HOME / HUGGINGFACE_HUB_CACHE, which made the first ESM attempt fail with 'Cannot find the requested files in the disk cache'.
_hf = os.environ.get('ESM_HF_HOME', f'{EGFR}/tools/hf_cache')
os.environ['HF_HOME'] = _hf
os.environ['HUGGINGFACE_HUB_CACHE'] = f'{_hf}/hub'
os.environ.pop('HF_HUB_CACHE', None)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')                 # do not drop .pyc files into the EGFR venv
os.environ.setdefault('XDG_CACHE_HOME', f'{TNF}/environment/cache/xdg')
os.environ.setdefault('TMPDIR', f'{TNF}/environment/cache/tmp')
os.makedirs(os.environ['XDG_CACHE_HOME'], exist_ok=True)
os.makedirs(os.environ['TMPDIR'], exist_ok=True)

import torch
from transformers import EsmForProteinFolding

fasta, outdir = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else ('cuda' if torch.cuda.is_available() else 'cpu')
si, sn = map(int, (sys.argv[4] if len(sys.argv) > 4 else '0/1').split('/'))
os.makedirs(outdir, exist_ok=True)
seqs, name = {}, None
for l in open(fasta):
    l = l.strip()
    if l.startswith('>'):
        name = l[1:].split()[0]
        seqs[name] = ''
    elif name:
        seqs[name] += l
seqs = dict(list(seqs.items())[si::sn])
if dev == 'cpu':
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
t0 = time.time()
model = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', low_cpu_mem_usage=True).eval()
if dev == 'cuda':
    model.esm = model.esm.half()
model = model.to(dev)
model.trunk.set_chunk_size(64)
print(f'model loaded on {dev} in {time.time() - t0:.0f}s; torch {torch.__version__}', flush=True)
tsv = open(os.path.join(outdir, f'esm_plddt.{si}.tsv'), 'a')
for n, (name, s) in enumerate(seqs.items(), 1):
    p = os.path.join(outdir, name + '.pdb')
    if os.path.exists(p):
        continue
    t1 = time.time()
    with torch.no_grad():
        pdb = model.infer_pdb(s)
    bf = [float(l[60:66]) for l in pdb.splitlines() if l.startswith('ATOM') and l[12:16] == ' CA ']
    mean = sum(bf) / len(bf)
    if mean <= 1.0:  # HF writes 0-1 pLDDT; convert to 0-100 for convention
        pdb = '\n'.join(l[:60] + f'{float(l[60:66]) * 100:6.2f}' + l[66:] if l.startswith('ATOM') else l for l in pdb.splitlines()) + '\n'
        mean *= 100
    open(p + '.tmp', 'w').write(pdb)
    os.replace(p + '.tmp', p)
    tsv.write(f'{name}\t{len(s)}\t{mean:.1f}\t{time.time() - t1:.1f}\n')
    tsv.flush()
    if n % 20 == 0:
        print(f'{n}/{len(seqs)} done, {time.time() - t0:.0f}s', flush=True)
print(f'done {len(seqs)} in {time.time() - t0:.0f}s')
