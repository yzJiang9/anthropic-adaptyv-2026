# Third-party tools

Installed on the cluster and **not** vendored here. Commits below were read from the local clones
or the environment files.

| Tool | Version / commit | Source |
|---|---|---|
| binder-prescreen | `1443ea1` | https://github.com/adaptyvbio/binder-prescreen |
| MCCE4-Alpha (pH screening) | `aacfadb` | https://github.com/GunnerLab/MCCE4-Alpha |
| RFantibody | `3e5a5bb` | https://github.com/RosettaCommons/RFantibody |
| RFD4-Proteina | `aaccdd2` | https://github.com/RosettaCommons/RFD4-Proteina |
| GROMACS constant-pH | `28807b1` (shallow clone) | https://gitlab.com/gromacs-constantph/constantph |
| ipSAE (`ipsae.py`, version 4, R. Dunbrack) | not a git clone | https://github.com/DunbrackLab/IPSAE |
| Foundry (RFdiffusion3, RF3, ProteinMPNN) | rc-foundry 0.2.0.post22, commit `c97ad24` | https://github.com/RosettaCommons/foundry |
| Boltz-2 | 2.2.1 | https://github.com/jwohlwend/boltz |
| BoltzGen | 0.3.2 | https://github.com/HannesStark/boltzgen |
| BindCraft2 | v1.0.1 | https://github.com/PacesaLab/BindCraft2 (seen in a sibling project's clone) |
| pyPKa | 2.10.0 | PyPI `pypka` (from `envs/pypka.freeze.txt`) |
| PROPKA | 3.5.1 | from `envs/ph.freeze.txt` |
| ESMFold v1, MMseqs2, Foldseek, APBS, AntPack 0.3.8.6.2 / 0.4, biotite 1.2.0 / 1.7.1 | see `envs/*.freeze.txt` | each project |

Local changes to the clones:

- `tools/gromacs-constantph`: one tracked file differs from `28807b1`; the CUDA 12 patch used is included as
  `tools/gromacs-constantph/patches/0001-cuda12-rename-atomicAdd-float4.patch`.
- `tools/mcce4_phscreen_filtered`: the only tracked changes are rebuilt binaries (`bin/mcce`, `lib/mcce.a`); no source changes.
- `tools/rfd4_proteina`: `licenses_installed.tsv` and `pip_freeze.txt` (environment record) are included.

Rosetta/PyRosetta, if used, need your own licence.
