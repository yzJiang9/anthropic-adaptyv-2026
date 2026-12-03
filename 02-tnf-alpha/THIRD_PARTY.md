# Third-party tools

Used on the cluster and **not** vendored in this repo. Versions are taken from
`environment/tool_versions.tsv` (recorded during the project); not every listed tool is used by every script.

| Tool | Version / commit | Source |
|---|---|---|
| BoltzGen | 0.3.2; weights HF `boltzgen/boltzgen-1` @ `c1be29e` | PyPI `boltzgen`, https://huggingface.co/boltzgen/boltzgen-1 |
| Boltz-2 | 2.2.1; weights HF `boltz-community/boltz-2` | PyPI `boltz`, https://huggingface.co/boltz-community/boltz-2 |
| BindCraft v1 | 1.5.3 (cluster module; ColabDesign 1.1.3, JAX 0.7.0) | https://github.com/martinpacesa/BindCraft |
| BindCraft2 | 1.0.1, git `a8d0f20` | https://github.com/PacesaLab/BindCraft2 |
| ProteinMPNN (ColabDesign, soluble weights) | ColabDesign 1.1.3 | https://github.com/sokrypton/ColabDesign |
| AlphaFold 2 | 2.3.2 module; parameters alphafold-2.3 (monomer/ptm 2021-07, multimer_v3 2022-11) | cluster install |
| ESMFold v1 | HF `facebook/esmfold_v1`, transformers 5.18.0 | https://huggingface.co/facebook/esmfold_v1 |
| Proton-PottsMPNN | git `09682ab` | https://github.com/christian-creator/ProtonPottsMPNN |
| PyRosetta | 4.release-387 (needs your own licence) | cluster module |
| PROPKA | 3.5.1 | PyPI `propka` |
| MMseqs2 (static avx2) | git `564f40d` | https://github.com/soedinglab/MMseqs2 |
| Foldseek (static avx2) | git `463739e` | https://github.com/steineggerlab/foldseek |
| US-align | 20260527 | https://github.com/pylelab/USalign |
| DIAMOND | 2.1.24 | cluster module |
| HBPLUS | v3.2 | https://github.com/RomanLas/HBPLUS |
| Slurm | 24.11.7 | cluster |

The TNF-α analysis virtual environment is recorded in `environment/venv_analysis.freeze.txt`
(Python 3.12.3; numpy, pandas, scipy, biopython, gemmi, biotite, propka).
