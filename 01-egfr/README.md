# Challenge 01 · EGFR

Conditional binding to human EGFR in acidic conditions, with cross-reactivity to mouse EGFR.

The submission window ran from 2026-09-28 through 2026-10-07 (23:59 AoE). The organizers describe the assay, eligibility rules and selection criteria on the [challenge page](https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/egfr).

## Project files

| Path | Contents |
| --- | --- |
| [scripts](scripts) | Analysis and candidate selection. |
| [bindcraft](bindcraft) | BindCraft configuration and launch scripts. |
| [boltzgen](boltzgen) | BoltzGen inputs and candidate records. |
| [bc2](bc2) | BindCraft2 candidate records. |
| [round2](round2) | Campaign scripts and intermediate registries. |
| [data](data) | Reference inputs. |
| [ref](ref) | Reference structures and previously tested sequences. |
| [db](db) | Database setup scripts. |
| [tools](tools) | Environment and tool wrappers. |
| [submission](submission) | Candidate packages and ranking tables. |

## Interpretation and dependencies

The candidate tables record computational predictions. Experimental results and official submission records are maintained by Adaptyv on Proteinbase. Scripts reference the original cluster layout, Slurm resources and external software. The full runtime environments, model weights and intermediate outputs are maintained separately.

See [third-party software and data](THIRD_PARTY.md) for attribution and versions.
