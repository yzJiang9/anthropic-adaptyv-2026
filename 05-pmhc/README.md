# Challenge 05 · KRAS G12D pMHC

The challenge evaluates recognition of HLA-A*11:01 presenting a KRAS G12D peptide. Wild-type peptide complexes and peptide-free HLA serve as controls.

The submission window ran from 2026-10-26 through 2026-11-08 (23:59 AoE). The organizers describe the assay, eligibility rules and selection criteria on the [challenge page](https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/pmhc).

## Project files

| Path | Contents |
| --- | --- |
| [scripts](scripts) | Data preparation and analysis. |
| [configs](configs) | Project configuration files. |
| [slurm](slurm) | Batch jobs. |
| [data](data) | Target and provenance records. |
| [envs](envs) | Cluster environment configuration. |
| [submission](submission) | Candidate package, evidence tables and checksums. |

## Interpretation and dependencies

The candidate tables record computational predictions. Experimental results and official submission records are maintained by Adaptyv on Proteinbase. Scripts reference the original cluster layout, Slurm resources and external software. The full runtime environments, model weights and intermediate outputs are maintained separately.

See [third-party software and data](THIRD_PARTY.md) for attribution and versions.
