# Challenge 02 · TNF-α

Conditional binding to human TNF-α at neutral pH, release at acidic pH and cross-reactivity to mouse TNF-α.

The submission window ran from 2026-10-05 through 2026-10-18 (23:59 AoE). The organizers describe the assay, eligibility rules and selection criteria on the [challenge page](https://proteinbase.com/competitions/anthropic-adaptyv-2026/challenges/tnf-alpha).

## Project files

| Path | Contents |
| --- | --- |
| [campaign.yaml](campaign.yaml) | Campaign settings and historical run metadata. |
| [scripts](scripts) | Campaign and analysis code. |
| [configs](configs) | Project configuration. |
| [jobs](jobs) | Slurm batch files. |
| [targets](targets) | Reference constructs and sequence mappings. |
| [references](references) | Public reference data and metadata. |
| [environment](environment) | Environment setup and software versions. |
| [reports](reports) | Candidate packages and accompanying metadata. |
| [tables](tables) | Design registries and selection tables. |
| [designs](designs) | Individual candidate records. |

## Interpretation and dependencies

The candidate tables record computational predictions. Experimental results and official submission records are maintained by Adaptyv on Proteinbase. Scripts reference the original cluster layout, Slurm resources and external software. The full runtime environments, model weights and intermediate outputs are maintained separately.

The public source includes the numerical analysis. Selected internal narrative report templates are maintained with the original campaign archive.

See [third-party software and data](THIRD_PARTY.md) for attribution and versions.
