# Challenge 03 · GLP1R

The challenge evaluates binding to human GLP1R and receptor activation. A functional assay is needed to establish agonism.

The submission window ran from 2026-10-12 through 2026-10-25 (23:59 AoE). The organizers describe the assay, eligibility rules and selection criteria on the [challenge page](https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/glp1r).

## Project files

| Path | Contents |
| --- | --- |
| [src/glp1r_design](src/glp1r_design) | Python package and command-line interface. |
| [scripts](scripts) | Analysis scripts and tool adapters. |
| [slurm](slurm) | Batch jobs. |
| [configs](configs) | Configuration and data-source metadata. |
| [envs](envs) | Environment files. |
| [references](references) | Reference sequence and structure metadata. |
| [docs/data_contracts.md](docs/data_contracts.md) | Tables and field definitions used across modules. |
| [pyproject.toml](pyproject.toml) | Package metadata. |
| [submission](submission) | Final candidate package with evidence and checksums. |
| [reports](reports) | Candidate inventory and selection records. |

## Interpretation and dependencies

The candidate tables record computational predictions. Experimental results and official submission records are maintained by Adaptyv on Proteinbase. Scripts reference the original cluster layout, Slurm resources and external software. The full runtime environments, model weights and intermediate outputs are maintained separately.

See [third-party software and data](THIRD_PARTY.md) for attribution and versions.
