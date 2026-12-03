# Third-party tools

Installed on the cluster and **not** vendored in this repo. Versions are those recorded in `envs/gpu_env.sh`, `configs/backends.yaml` and the
requirements files.

| Tool | Version / commit | Notes |
|---|---|---|
| BoltzGen | 0.3.2 | generation backend; https://github.com/HannesStark/boltzgen |
| Boltz-2 | 2.2.1 | structure prediction; https://github.com/jwohlwend/boltz |
| AlphaFold2 / AF2-Multimer v3 | cluster copy `alphafold-2.3` parameters | independent predictor for finalists |
| BindCraft | module `BindCraft/1.5.3` | needs PyRosetta (non-commercial licence); recorded as not used for submission design |
| BindCraft2 | v1.0.1, commit `a8d0f20` (clone read from the sibling EGFR project) | https://github.com/PacesaLab/BindCraft2; source-available licence, no PyRosetta |
| ESMFold v1 | — | monomer sanity checks |
| MMseqs2, Foldseek, US-align | static builds on the cluster | novelty search and structural comparison |
| DIAMOND | module `DIAMOND/2.1.24-GCC-13.3.0` | sequence search |
| OpenMM | — | relaxation checks |
| Foundry (RFD3 / RF3) | pins in `envs/foundry.requirements.txt` | exploratory only; no stated licence for the weights |
| numpy, scipy, pandas, pyarrow, gemmi, biotite, biopython, scikit-learn, networkx, … | pinned in `envs/analysis.requirements.txt` | CPU analysis environment |

PyRosetta, Rosetta and AlphaFold3 were not used. Only BindCraft2 was a git clone with a readable commit; the other tools run from
virtual environments or cluster modules.

Data: UniProt and PDB entries (public); the novelty screening used Proteinbase data by Adaptyv Bio under the ODC-BY licence.
`gpu_env.sh` reuses the toolchain of the sibling EGFR project (`../EGFR/tools`); those paths are cluster-specific.
