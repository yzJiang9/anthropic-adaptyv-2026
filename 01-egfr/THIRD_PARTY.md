# Third-party tools

Cloned/installed on the cluster and **not** vendored in this repo. Pinned to the versions used.

| Tool | Version / commit | Source |
|---|---|---|
| BindCraft | v1.5.3 | https://github.com/martinpacesa/BindCraft |
| BindCraft2 | `a8d0f20` (v1.0.1) | https://github.com/PacesaLab/BindCraft2 |
| BoltzGen | 0.3.2 | https://github.com/HannesStark/boltzgen |
| Boltz-2 | — | https://github.com/jwohlwend/boltz |
| Proton-PottsMPNN | `09682ab` | https://github.com/christian-creator/ProtonPottsMPNN |
| HBPLUS (used by Proton-PottsMPNN) | `0bd4df6` | https://github.com/RomanLas/HBPLUS |
| AlphaFold2 (ColabDesign) | cluster install, AF 2.3 weights | — |
| ProteinMPNN, PyRosetta, PROPKA 3, MMseqs2, Foldseek, US-align | — | see each project (PyRosetta and Rosetta need your own licence) |

`tools/hbplus_shim/hbplus` is a small wrapper script written for this project.
`tools/install_potts.sh` and `tools/setup_esm.sh` are the install helpers used.
