#!/usr/bin/env python
"""Writes environment/tool_versions.tsv (agent 'tools', 2026-10-06). Every row was filled from a command or file that was
actually opened; the evidence file under environment/audit/ is named in column verified_by_command.
Columns: tool, version, path, licence, weights_path, weights_sha256_or_NA, offline_ok, verified_by_command"""
import csv

E = "/gpfs/gibbs/pi/gerstein/yj329/EGFR"
T = "/gpfs/gibbs/pi/gerstein/yj329/TNF-alpha"
A = "audit/"
BGM = f"{E}/tools/cache_boltzgen/models/models--boltzgen--boltzgen-1/snapshots/c1be29e1f82ffcc72264f64b993c43fb4e0d17f0"

import re as _re, os as _os
def parse_sha(audit_file, must_contain=""):
    out = []
    for line in open(f"{T}/environment/audit/{audit_file}", errors="replace"):
        m = _re.match(r"^([0-9a-f]{64}) [ *](\S+)$", line.strip())
        if m and must_contain in m.group(2):
            out.append((_os.path.basename(m.group(2)) if "weights_soluble" not in m.group(2) else "soluble/" + _os.path.basename(m.group(2)), m.group(1)))
    return out
rows = []
def add(*r):
    assert len(r) == 8, r
    rows.append(r)

# ------------------------------------------------------------------ BoltzGen
add("boltzgen", "0.3.2 (PyPI+GitHub latest release, 2026-05-01; main branch is 72 unreleased commits ahead on 2026-10-06)",
    f"{E}/tools/boltzgen_venv/bin/boltzgen", "MIT (GitHub LICENSE at v0.3.2, sha256 1d3aafee1429a716ca9afbe1760adf3a461cf61e750e92756dee510bdc0b7911; HF card license: mit)",
    "NA", "NA", "yes: EGFR jobs ran on compute nodes with HF_HUB_OFFLINE=1 and --cache; 'boltzgen check' ran offline here",
    f"boltzgen --version; boltzgen run --help; boltzgen check (CPU) | {A}01,02,03,04,07,38,39")
for name, role, sha in [
    ("boltzgen1_diverse.ckpt", "design model (diverse)", "360af8bd6e59527ff6ec25dd81253967f3bd3567d200053b10680634751f8e3c"),
    ("boltzgen1_adherence.ckpt", "design model (adherence)", "ac7078b3dc13064c68e0c3fd542e5bc538c33558bf6607f65e499eb336ca5e5d"),
    ("boltzgen1_ifold.ckpt", "inverse-folding model", "dd4cf108c94471bdc3a326b7b180fa3854dc019110fae780208c30b50bd56578"),
    ("boltz2_conf_final.ckpt", "Boltz-2 refolding model used by BoltzGen", "525a51ef306da7282a54d23a4a5b91212fc60d0ff6b23b56dd6351de3b387530"),
    ("boltz2_aff.ckpt", "Boltz-2 affinity (small molecules only; unused by protein-anything)", "6dc13d488015666d3c3fdffd29fab54d72e4f2597b654f996cdcf5937feab090")]:
    add(f"boltzgen_weight:{name}", f"HF boltzgen/boltzgen-1@c1be29e1f82ffcc72264f64b993c43fb4e0d17f0 ({role})", f"{BGM}/{name}",
        "MIT (HF model card license: mit; base_model boltz-community/boltz-2)", f"{BGM}/{name}", sha, "yes",
        f"sha256sum -b (file) equals HF LFS sha256 from HF API | {A}15,16")
add("boltzgen_weight:mols.zip", "HF dataset boltzgen/inference-data@c3d36fd276e9caf098c75d4113c6d5eb320b1a4c (CCD molecule library)",
    f"{E}/tools/cache_boltzgen/models/datasets--boltzgen--inference-data/snapshots/c3d36fd276e9caf098c75d4113c6d5eb320b1a4c/mols.zip",
    "MIT (HF dataset card license: mit)", f"{E}/tools/cache_boltzgen/models/datasets--boltzgen--inference-data/snapshots/c3d36fd276e9caf098c75d4113c6d5eb320b1a4c/mols.zip",
    "3d4f56ac4262e745bb3d09cfaa19099b1d01be208122d501667b952e45521e53", "yes", f"sha256sum -b equals HF LFS sha256 | {A}15,16")
add("boltzgen_venv_stack", "python 3.12.3; torch 2.11.0+cu128; cuequivariance 0.12.0; numpy 2.0.2; gemmi 0.7.5; biotite 1.7.1; rdkit 2026.3.6",
    f"{E}/tools/boltzgen_venv", "various (see package metadata)", "NA", "NA", "yes (read-only use; PYTHONDONTWRITEBYTECODE=1)",
    f"pip freeze | grep ... ; {E}/boltzgen/pip_freeze.txt | {A}01")

# ------------------------------------------------------------------ Boltz-2
add("boltz (Boltz-2)", "2.2.1 (PyPI latest, 2025-09-08)", f"{E}/tools/boltz_venv/bin/boltz", "MIT (GitHub LICENSE; HF card license: mit)",
    f"{E}/tools/boltz_cache", "see rows below", "yes with --cache and single-sequence input ('msa: empty'); 66/66 predictions of 680-778 tokens ran on RTX 3090 in EGFR; CPU pre-processing of a 556-token trimer+binder YAML with forced template passed here",
    f"boltz predict --help; pip freeze; time-boxed CPU preprocessing test | {A}11,12,37,54,55")
for name, sha in [("boltz2_conf.ckpt", "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"),
                  ("boltz2_aff.ckpt", "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e"),
                  ("mols.tar", "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7")]:
    add(f"boltz2_weight:{name}", "HF boltz-community/boltz-2", f"{E}/tools/boltz_cache/{name}", "MIT (HF card license: mit)",
        f"{E}/tools/boltz_cache/{name}", sha, "yes", f"sha256sum -b equals HF LFS sha256 | {A}37")

# ------------------------------------------------------------------ BindCraft v1 + ProteinMPNN + AF2
add("BindCraft v1 (cluster module)", "1.5.3 (BindCraft/1.5.3-foss-2024a-CUDA-12.8.0; ColabDesign 1.1.3; jax 0.7.0 CUDA 12.8)",
    "/vast/palmer/apps/avx2/software/BindCraft/1.5.3-foss-2024a-CUDA-12.8.0", "MIT (LICENSE file); its PyRosetta dependency is non-commercial (see PyRosetta row)",
    "/gpfs/gibbs/data/alphafold-2.3/params (AF2) ; MPNN weights inside colabdesign", "see AF2/MPNN rows", "yes (EGFR jobs on compute nodes)",
    f"module help/show BindCraft/1.5.3-foss-2024a-CUDA-12.8.0; README.md read | {A}14")
af2 = parse_sha("24_af2_params_sha256.txt")
assert len(af2) == 7, af2
add("AlphaFold2 parameters (cluster shared copy)", "alphafold-2.3 data (params 2021-07 monomer/ptm, 2022-11 multimer_v3); module hint path /apps/data/alphafold-2.3 does not exist on this node",
    "/gpfs/gibbs/data/alphafold-2.3/params", "CC BY 4.0 (LICENSE file header 'Attribution 4.0 International')", "/gpfs/gibbs/data/alphafold-2.3/params",
    "; ".join(f"{n}:{h}" for n, h in af2), "yes",
    f"sha256sum of the 7 files BindCraft2 needs; all 7 equal the values BindCraft2 recorded in EGFR campaign_metadata.json | {A}24")
cd_sol = parse_sha("50_small_weights_sha256.txt", "weights_soluble")
assert len(cd_sol) == 4, cd_sol
add("ProteinMPNN via ColabDesign (soluble weights)", "ColabDesign 1.1.3 mk_mpnn_model(weights='soluble'); v_48_002/010/020/030",
    "/vast/palmer/apps/avx2/software/BindCraft/1.5.3-foss-2024a-CUDA-12.8.0/lib/python3.12/site-packages/colabdesign/mpnn", "ProteinMPNN: MIT (GitHub API); ColabDesign: licence NOASSERTION on GitHub API, Apache-2.0 per BindCraft2 licensing note (unverified)",
    "/vast/palmer/apps/avx2/software/BindCraft/1.5.3-foss-2024a-CUDA-12.8.0/lib/python3.12/site-packages/colabdesign/mpnn/weights_soluble",
    "; ".join(f"{n}:{h}" for n, h in cd_sol), "yes",
    f"ls/sha256sum; EGFR scripts/r3d_mpnn.py uses colabdesign.mpnn.mk_mpnn_model | {A}50")

# ------------------------------------------------------------------ BindCraft2
add("BindCraft2", "1.0.1 (git a8d0f2002df373842b86a3c20c5a060c5cfdf980, 2026-09-29, local tree marked dirty in EGFR campaign metadata); python 3.14.7; jax 0.11.2 (cuda12 plugin)",
    f"{E}/tools/BindCraft2/.venv/bin/bindcraft", "BindCraft2 Source-Available License (Hosting-Restricted): free use incl. commercial; no hosted/SaaS offering without licence (LICENSE + README_licensing_section.md read)",
    "AF2 params via BINDCRAFT_AF2_PARAMS=/gpfs/gibbs/data/alphafold-2.3/params (see AF2 row); ProteinMPNN npz inside package: /gpfs/gibbs/pi/gerstein/yj329/EGFR/tools/BindCraft2/bindcraft/weights/proteinmpnn", "ProteinMPNN neg v_48_020 b166276f80a45cb3de24bceb3b47b2f47a60ff654660f09837cd775846411ad1 (all 12 in audit/50)",
    "yes (EGFR runs on compute nodes); AF2 params default to ~/.cache/bindcraft - override with BINDCRAFT_AF2_PARAMS",
    f"pip list; README/docs read; campaign_metadata.json read | {A}50 (docs excerpts in report)")

# ------------------------------------------------------------------ independent predictors / others
add("ESMFold v1 (HF facebook/esmfold_v1)", "transformers 5.18.0, torch 2.11.0+cu128 (esm_venv, python 3.11.13)", f"{E}/tools/esm_venv", "MIT (HF card license: mit)",
    f"{E}/tools/hf_cache/hub/models--facebook--esmfold_v1/snapshots/75a3841ee059df2bf4d56688166c8fb459ddd97a/pytorch_model.bin",
    "2ee07356b125d1e3e57503c204111fd7323347fc4735d41d3caac57c2a78e116", "yes (HF_HUB_OFFLINE=1, HF_HOME=EGFR/tools/hf_cache)", f"sha256sum equals HF LFS sha256 | {A}51")
add("AlphaFold 2.3.2 module", "AlphaFold/2.3.2-foss-2022b-CUDA-12.1.1 (full pipeline; databases in /gpfs/gibbs/data/alphafold-2.3)", "module (cluster)", "Apache-2.0 code (GitHub API); params CC BY 4.0",
    "/gpfs/gibbs/data/alphafold-2.3/params", "see AF2 params row", "not tested (module info only)", f"module help | {A}26")
add("AlphaFold 3 module", "AlphaFold/3.0.1 and 3.0.0-20241220 (modules exist; databases in /gpfs/gibbs/data/alphafold-3)", "/vast/palmer/apps/avx2/software/AlphaFold/3.0.1",
    "code Apache-2.0 (GitHub API); weights: DeepMind AF3 Model Parameters Terms of Use = non-commercial only (WEIGHTS_TERMS_OF_USE.md read)",
    "/gpfs/gibbs/data/alphafold-3/models (mode drwxrwx---, owner ms725 group support)", "NA", "NO: weights directory not readable by the current cluster user (Permission denied); treat AF3 as unavailable",
    f"ls -ld/ls on the models dir; module show; terms downloaded | {A}27,28,29")
add("PyRosetta", "4.release-387 (module PyRosetta/4.release-387-gompi-2024a; pyrosetta-2024.39+release.59628fb)", "/vast/palmer/apps/avx2/software/PyRosetta/4.release-387-gompi-2024a",
    "PyRosetta Software Non-Commercial License Agreement (University of Washington; LICENSE.PyRosetta.md sha256 de25db8b65876dd24024abb3be3871bacaab2202d59c1224d79e28dd5808478f); module help itself has no licence statement; applicability to the competition is for the user to judge",
    "NA", "NA", "yes (no network needed); NOT RUN in this audit", f"module help; LICENSE file read | {A}25")
add("Rosetta (module)", "Rosetta/3.12", "module (cluster)", "unverified (module help gives none; licence file not opened)", "NA", "NA", "not tested", f"module help | {A}26")
add("propka", "3.5.1 (PyPI latest, 2024-01-02)", f"{T}/environment/venv_analysis/bin/propka3", "LGPL-2.1 (pip metadata; GitHub API)", "NA", "NA", "yes",
    f"propka3 --version/--help; run on 1TNF trimer at -o 7.4 and -o 6.0 (outputs byte-identical) | {A}30,32")
add("pdb2pqr", "NOT installed (PyPI latest 3.7.1, 2024-12-28)", "NA", "BSD-style text in PyPI metadata (3.7.1)", "NA", "NA", "NA", f"search venvs/PATH/modules; PyPI JSON | {A}33")
add("APBS (module)", "APBS/3.4.1.Linux (also 1.4.2.1-1-linux64)", "module (cluster)", "unverified (not opened)", "NA", "NA", "not tested (module info only; pdb2pqr absent)", f"module help | {A}26")
add("MMseqs2 (static avx2)", "git 564f40d8857f4eca4e1dfe100c67c155b1933e70", f"{E}/tools/mmseqs_static/bin/mmseqs", "MIT (LICENSE.md in distribution; GitHub API MIT)", "NA", "binary sha256 98cc37a85e51a891733d9e40dc2ae3d02fa7e02cbddaabb192c8f8e6fba8ad32", "yes",
    f"mmseqs version | {A}35")
add("Foldseek (static avx2)", "git 463739e0014a1549a527de589102cde98f802f37", f"{E}/tools/foldseek_dist/bin/foldseek", "GPL-3.0 (GitHub API; not stated in the distribution README)", "NA", "binary sha256 56ec365f98227b07b7de4eba97aa1ae5f3cbf70fd9819311fab98eec42ada6ae", "yes",
    f"foldseek version | {A}35,36")
add("US-align", "20260527", f"{E}/tools/USalign", "permissive 'use, copy, modify, distribute for any purpose' disclaimer in source header (GitHub API NOASSERTION)", "NA", "binary sha256 eb8ee35e106a2fbfae81a1db8de63530ef7cd2aa7a31bdee9f71bb14259d5f0b", "yes",
    f"USalign (usage banner) | {A}35")
add("DIAMOND", "2.1.24 (module DIAMOND/2.1.24-GCC-13.3.0)", "module (cluster)", "GPL-3.0 (GitHub API)", f"{E}/db/uniref90.dmnd (153,742,194 seqs) ; {E}/db/pdbseqres.dmnd (729,834 seqs)", "NA", "yes",
    f"diamond dbinfo | {A}40")
add("novelty DB: MMseqs2 swissprot/pdb/plabdab/thpdb/proteinbase/patents", "built 2026-10-01/02 (see PROVENANCE.txt); proteinbase snapshot 2026-10-01 19:54 EDT (5,252 seqs)", f"{E}/db/novelty/mmdb", "unverified for UniProt/PDB/PLAbDab/THPdb/EBI patents (not opened); Proteinbase: ODC-BY per EGFR METHODS_FINAL_en.md citation line (not independently verified)", f"{E}/db/novelty/mmdb", "NA", "yes (local files)",
    f"PROVENANCE.txt, build_small.log, download*.sh read | see report section 6")
add("novelty DB: Foldseek PDB100 + AFDB Swiss-Prot v6", "PDB100 PDB_DATE 250101 (324,204 chains, old); AFDB Swiss-Prot v6 2025_03 (590,183 entries)", f"{E}/db/novelty/fs_pdb ; {E}/db/novelty/fs_afsp", "unverified (not opened)", f"{E}/db/novelty", "NA", "yes (local files)", "PROVENANCE.txt; afsp.version | see report section 6")
add("proteinbase_all.csv", "mtime 2026-10-01 19:54 EDT; 5,253 rows; columns id,name,sequence,author,designMethod,evaluations; sha256 51c467edb1ec4cab647fd7739d760521f811e0d2310577f9565ce8749446d8ef",
    f"{E}/ref/proteinbase_all.csv", "ODC-BY per EGFR methods text (unverified here); how it was obtained is NOT documented in any EGFR script/log found", "NA", "NA", "yes (local file)",
    f"python csv read; TNF subset summary: 35 'human-tnfa' entries, all method boltzgen, author mit, binding=False | {A}34")
add("Proton-PottsMPNN", "git 09682abfa7d20e0abcdeea0490b7a4b1c190aee3 (2026-09-30), upstream github.com/christian-creator/ProtonPottsMPNN; venv python 3.12.3, torch 2.11.0+cu128, atomworks 2.2.1, FLAML 2.7.0",
    f"{E}/tools/ProtonPottsMPNN ; venv {E}/tools/pottsmpnn_venv", "MIT (authored code) + BSD-3-Clause (bundled foundry copy) (LICENSE read)", f"{E}/tools/ProtonPottsMPNN/checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt",
    "a39872250c0b8eb4c0b4cb6472a6edad0d6f6134a50c28b611386e83c592fe7b", "yes for design (RF3 weights ~3 GB are NOT present; HBPLUS needed only for labelling/scoring)", f"README/LICENSE read; sha256sum; grep for pH inputs | {A}50")
add("HBPLUS", "v 3.2 (binary banner and source header; EGFR METHODS says 3.06 - inconsistent)", f"{E}/tools/hbplus_real (built from {E}/tools/HBPLUS/hbplus.tar.gz, mirror github.com/RomanLas/HBPLUS)",
    "academic-use licence in source header ('Copies are free to Academic Users ... signed confidentiality agreement'); EGFR usage record says the researcher approved the HBPLUS terms; whether the agreement was sent is unverified",
    "NA", "binary sha256 be202dec643a5750f429a9222c2daeff65de9708c810ba4d78722f22909cda5b", "yes; WARNING: the binary writes hbdebug.dat into the CURRENT directory - never run it inside EGFR", "file; banner; source header read")
add("slurm", "24.11.7", "NA", "NA", "NA", "NA", "NA", f"scontrol show node/partition; sacctmgr; sbatch --test-only | {A}20,21,22,43,46")
add("TNF analysis venv", "python 3.12.3; numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, biopython 1.88, gemmi 0.7.5, biotite 1.7.1, propka 3.5.1 (see environment/venv_analysis.freeze.txt)", f"{T}/environment/venv_analysis", "various", "NA", "NA", "yes", "pip freeze (coordinator file)")

with open(f"{T}/environment/tool_versions.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(["tool", "version", "path", "licence", "weights_path", "weights_sha256_or_NA", "offline_ok", "verified_by_command"])
    w.writerows(rows)
print(len(rows), "rows written")
