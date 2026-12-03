# Challenge 04 · TfR1

The challenge compared binding to human transferrin receptor 1 at neutral and acidic pH and assessed cross-reactivity to mouse TfR1. Adaptyv describes the assays and selection criteria on the [challenge page](https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/tfr1).

## Candidate rankings

| Local candidate list | Candidates | Archived fields |
| --- | ---: | --- |
| [Initial selection](final/package/candidate_rankings.csv) | 20 | Rank, candidate ID, design method, molecule class and length |
| [Round 5 selection](final/r5/package/candidate_rankings.csv) | 11 | Rank, candidate ID, design method, molecule class and length |

The two tables record separate computational selections. Each rank applies within its own table. Candidate IDs match the original project records. Proteinbase maintains the official submission and measurement records.

## Code and environment

The [registry module](src/tfr1/registry.py) assigns stable candidate IDs. The [workflow utilities](workflow) cover submission formatting, novelty estimates, log parsing and proton-linkage calculations. The [environment records](envs) list software versions used on the cluster. See [third-party tools](THIRD_PARTY.md) for source and license information.
