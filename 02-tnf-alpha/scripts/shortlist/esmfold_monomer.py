#!/usr/bin/env python
"""esmfold_monomer.py -- ESMFold (HF transformers EsmForProteinFolding, facebook/esmfold_v1) monomer predictions WITH confidence metrics.

Replaces scripts/novelty/esmfold_predict.py for the shortlist track (that script keeps only the mean pLDDT and never reports pTM).
Same offline set-up as the original (EGFR esm_venv and HF cache used READ-ONLY, all caches under the TNF project).

Run with the EGFR esm venv:
  EGFR/tools/esm_venv/bin/python scripts/shortlist/esmfold_monomer.py <queries.fasta> <outdir> [cuda|cpu]
Writes
  <outdir>/<name>.pdb                  chain A, B-factor = per-residue pLDDT on a 0-100 scale
  <outdir>/esm_monomer_metrics.tsv     name, length, mean/median/min pLDDT, fraction of residues with pLDDT < 70, pTM, mean predicted aligned error (A), seconds
  <outdir>/esm_plddt_per_residue.tsv   name, resi, aa, plddt
  <outdir>/esm_run_info.json           versions, device, sequence checksums
Existing <name>.pdb files are not recomputed (restart-safe), but their metrics rows are then missing: delete the outdir to redo.
"""
import hashlib
import json
import os
import sys
import time

TNF = os.environ.get('TNF_ROOT') or '/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha'
EGFR = os.environ.get('EGFR_ROOT', '/gpfs/gibbs/pi/gerstein/yj329/EGFR')
_hf = os.environ.get('ESM_HF_HOME', f'{EGFR}/tools/hf_cache')
os.environ['HF_HOME'] = _hf                                  # forced (the project env.sh exports an empty HF cache)
os.environ['HUGGINGFACE_HUB_CACHE'] = f'{_hf}/hub'
os.environ.pop('HF_HUB_CACHE', None)
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('XDG_CACHE_HOME', f'{TNF}/environment/cache/xdg')
os.environ.setdefault('TMPDIR', f'{TNF}/environment/cache/tmp')
os.makedirs(os.environ['XDG_CACHE_HOME'], exist_ok=True)
os.makedirs(os.environ['TMPDIR'], exist_ok=True)

import numpy as np
import torch
import transformers
from transformers import EsmForProteinFolding

fasta, outdir = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else ('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(outdir, exist_ok=True)
seqs, name = {}, None
for l in open(fasta):
    l = l.strip()
    if l.startswith('>'):
        name = l[1:].split()[0]
        seqs[name] = ''
    elif name:
        seqs[name] += l
if dev == 'cpu':
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
t0 = time.time()
model = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', low_cpu_mem_usage=True).eval()
if dev == 'cuda':
    model.esm = model.esm.half()
model = model.to(dev)
model.trunk.set_chunk_size(64)
print(f'model loaded on {dev} in {time.time() - t0:.0f}s; torch {torch.__version__} transformers {transformers.__version__}', flush=True)
info = dict(device=dev, torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__,
            gpu=(torch.cuda.get_device_name(0) if dev == 'cuda' else None), model='facebook/esmfold_v1',
            model_load_seconds=round(time.time() - t0, 1), esm_lm_half_precision=(dev == 'cuda'), chunk_size=64,
            sequences={n: hashlib.sha256(s.encode()).hexdigest()[:16] for n, s in seqs.items()})
rows, per_res = [], []
for n, (name, s) in enumerate(seqs.items(), 1):
    p = os.path.join(outdir, name + '.pdb')
    if os.path.exists(p):
        print(f'skip existing {name}', flush=True)
        continue
    t1 = time.time()
    with torch.no_grad():
        out = model.infer(s)
        pdb = model.output_to_pdb(out)[0]
    pl = out['plddt'][0].float().cpu().numpy()                       # [L, 37] (per-atom copies of the per-residue value)
    res = pl[:, 1] if pl.ndim == 2 else pl                           # atom37 index 1 = CA
    scale = 100.0 if float(res.max()) <= 1.0 + 1e-6 else 1.0          # HF versions differ in the pLDDT scale (0-1 or 0-100)
    res = res * scale
    ptm = float(out['ptm'].float().cpu().numpy().reshape(-1)[0])
    pae = out['aligned_error'][0].float().cpu().numpy() if 'aligned_error' in out else None
    # rewrite the B-factor column with the per-residue pLDDT on a 0-100 scale (one value per residue)
    new = []
    for l in pdb.splitlines():
        if l.startswith('ATOM'):
            i = int(l[22:26]) - 1
            l = l[:60] + f'{res[i]:6.2f}' + l[66:]
        new.append(l)
    tmp = p + '.tmp'
    open(tmp, 'w').write('\n'.join(new) + '\n')
    os.replace(tmp, p)
    sec = time.time() - t1
    rows.append(dict(name=name, length=len(s), mean_plddt=round(float(res.mean()), 2), median_plddt=round(float(np.median(res)), 2),
                     min_plddt=round(float(res.min()), 2), frac_plddt_lt70=round(float((res < 70).mean()), 3), ptm=round(ptm, 4),
                     mean_pae_A=(round(float(pae.mean()), 2) if pae is not None else ''), plddt_scale_applied=scale, seconds=round(sec, 2)))
    for i, (aa, v) in enumerate(zip(s, res), 1):
        per_res.append((name, i, aa, round(float(v), 2)))
    print(f'{n}/{len(seqs)} {name} L={len(s)} mean pLDDT {res.mean():.1f} pTM {ptm:.3f} {sec:.1f}s', flush=True)
cols = ['name', 'length', 'mean_plddt', 'median_plddt', 'min_plddt', 'frac_plddt_lt70', 'ptm', 'mean_pae_A', 'plddt_scale_applied', 'seconds']
mp = os.path.join(outdir, 'esm_monomer_metrics.tsv')
new_file = not os.path.exists(mp)
with open(mp, 'a') as f:
    if new_file:
        f.write('\t'.join(cols) + '\n')
    for r in rows:
        f.write('\t'.join(str(r[c]) for c in cols) + '\n')
with open(os.path.join(outdir, 'esm_plddt_per_residue.tsv'), 'a') as f:
    if new_file:
        f.write('name\tresi\taa\tplddt\n')
    for t in per_res:
        f.write('\t'.join(map(str, t)) + '\n')
info['total_seconds'] = round(time.time() - t0, 1)
json.dump(info, open(os.path.join(outdir, 'esm_run_info.json'), 'w'), indent=1)
print(f'done {len(rows)} predictions in {time.time() - t0:.0f}s')
