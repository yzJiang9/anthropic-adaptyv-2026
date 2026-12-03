# Data contracts (binding for all modules/agents)

Shared interfaces for the project modules. Each module records deviations from these conventions in its run report.

## 1. Identifiers and vocabularies
| Item | Format | Notes |
|---|---|---|
| `model_id` (receptor model) | `<PDB>_<state>` e.g. `6X18_active`; add `_<variant>` for derived variants | one entry per prepared receptor representation; registry: `data/processed/structures/registry.json` |
| `state` | `active` / `inactive` / `unknown` | never pooled across states |
| `family` | `A_ext_peptide_25_39`, `A_ext_peptide_40_50`, `B_compact_50_90`, or `X_<short_name>` for exploratory | recorded in the recipe; length bins are starting settings, changes logged in `reports/campaign_decisions.jsonl` |
| `family_code` | `PEP1`, `PEP2`, `CMP`, `EXP` | used in ids |
| `cand_id` | `G1R-<family_code>-<seq_hash12>` where `seq_hash12 = glp1r_design.common.seq_hash(sequence)` | identity of a *sequence*; duplicate sequences share one cand_id (cannot occupy two submission slots) |
| `lineage_id` | `<run_id>/<task_id>/d<design_index>` | one independent backbone/trajectory; sequence variants of one backbone share it; counts of independent lineages use this field |
| `parent_cand_id` | cand_id or null | non-null only for within-campaign optimisation of a chain generated from scratch; list steps in `optimization_steps` |
| `run_id` | `<yyyymmdd>_<stage>_<nnn>`; stage in `controls|smoke|pilot|prod|final` | `runs/<run_id>/` |
| `task_id` | `<recipe_id>_s<seed>_<k>` | one isolated dir `runs/<run_id>/tasks/<task_id>/` with `manifest.json`, `DONE.json` (or `FAILED.json`) |
| `prediction_id` | `<cand_id>__<predictor>__<model_id>__<terminal_scenario>__<template_mode>__s<seed>` | one row per structure prediction |
| `terminal_scenario` | `mature` (designed sequence, free N- and C-termini), `met_extended` (Met + sequence), `tag_<name>` | production format unresolved => scenarios reported separately, never merged |
| `template_mode` | `receptor_template_only` (no binder coordinates; independent of design pose), `design_initial_guess` (assisted), `none` | assisted and independent evaluations never merged |
| `terminus_compatibility` | `confirmed` / `plausible` / `unresolved` / `incompatible` | "confirmed" = documented tested-format compatibility, never confirmed agonism |
| `origin_compliance` | `pass_documented_de_novo` / `review_required` / `hard_fail` | provenance-based; hard_fail for known-binder derivatives/grafts/identical sequences |
| `seq_search_status`, `struct_search_status` | `complete_no_significant_match` / `complete_informational_matches` / `complete_review` / `complete_hard_match` / `incomplete` | `incomplete` (missing DB, unsupported length, failed command) can never be a pass |
| `eligibility_review` | `rejected` / `review_required` / `computational_review_cleared` | internal assessment, not organiser approval |

## 2. Numbering
* Canonical numbering = UniProt P43220-1 (463 aa; signal peptide 1-23); the challenge segment is 24-432 inclusive (409 aa).
* A structure's own numbering is never assumed: `auth_asym_id`/`auth_seq_id`/`pdbx_PDB_ins_code`, `label_asym_id`/`label_seq_id`, and UniProt
  position are linked only through the per-model residue map (`data/processed/structures/<model_id>/residue_map.tsv`,
  columns: `uniprot_pos, uniprot_aa, model_aa, auth_asym_id, auth_seq_id, auth_ins_code, label_asym_id, label_seq_id,
  has_coords, is_engineered_substitution, note, boltzgen_label_seq_id, boltz2_index`; missing residues stay as rows with
  `has_coords=false`; never silently renumber).
* BoltzGen specs address the chain by **label_asym_id**; the residue indices of `binding`/`not_binding`/`res_index` are the 1-based POSITION in the file's `_entity_poly_seq` order, which equals `label_seq_id` only for files with contiguous numbering from 1. The prepared `design_crop.cif`/`receptor_only.cif` number residues 38..405 with gaps, so `residue_map.tsv: boltzgen_label_seq_id` is NOT a valid spec index for them; use `generate.Receptor.positions()` (verified 2026-10-13 by independent science review: 165 `boltzgen check` outputs and 173 design npz `binding_type` tokens flag exactly the intended residues, see reports/generation_smoke.md finding 1). Boltz-2 uses the chain id and
  1-based position in the input sequence. Pipeline code must use the map, not arithmetic offsets.
* Machine-readable region definitions use UniProt positions and carry an `evidence` tag per residue:
  `measured_function` (mutagenesis/function), `observed_contact` (structural contact only), `geometric_hypothesis`.

## 3. Directory layout
```
references/                      untouched originals + <file>.meta.json {source_url, retrieved_utc, sha256, http_status, note}
references/structures/           original mmCIF/PDB downloads (never edited)
data/processed/structures/       registry.json + <model_id>/{receptor_only.cif, full_context.cif, design_crop.cif, residue_map.tsv, regions.json, membrane.json}
data/processed/controls/         controls.json, controls.fasta, fixtures/
data/processed/novelty/          reference sets for novelty searches
runs/<run_id>/                   run_config.yaml, tasks/<task_id>/..., candidates/, structures/, metrics/
ledger/                          merged tables (rebuilt idempotently by the collector, one writer)
reports/                         *.md reports, campaign_decisions.jsonl, campaign_status.md, control_benchmark.md
submission/                      candidates_ranked.csv, candidates_for_review.csv, readiness.json, reserve.csv, metadata/, structures/, review_sheets/, methods.md
logs/                            Slurm stdout/stderr: logs/<jobname>_<jobid>.out
```

## 4. Merged-ledger column prefixes (one wide row per cand_id; per-prediction rows live in their own table keyed by prediction_id)
`id_` identity/provenance, `gen_` generation settings (backend, version, checkpoint, seed, recipe, hotspots, crop, receptor `model_id`),
`seq_` sequence properties, `pred_` predictor confidence metrics (predictor name in column or table key), `geom_` geometry/mechanism
measurements (state-, scenario- and template_mode-stratified), `dev_` developability, `fmt_` molecular-format decision, `nov_` novelty,
`clu_` clusters, `rank_` ranking, `rev_` review status, `res_` resource accounting. Units: distances Å, angles degrees, time s, cost GPU-h.
Missing = empty string in TSV / JSON null / NaN in parquet; never 0.

## 5. Evidence records
* Every fetched source: `<file>.meta.json` as above. Every database/tool/model used: name, version/commit, path, sha256 where practical.
* Decision ledger `reports/campaign_decisions.jsonl` (one JSON per line): `{utc, stage, decision, rationale, evidence_paths, counts, author}`;
  single writer = main coordinator (agents propose decisions in their reports).
* Backend failures: record exit code + reason in `FAILED.json`; never create empty "successful" outputs.

## 6. Screening conventions (not facts)
Contact cutoff 4.5 Å heavy-atom (configurable); severe-clash overlap and all pocket-occupancy/orientation thresholds are *screening
conventions* derived/validated on the control benchmark (reports/control_benchmark.md) and published with sensitivity ranges; they
are never retrofitted to admit preferred candidates and never described as universal.

Novelty policy `glp1r_faq8_2026_10_13`: informational structural matches retain measured evidence and do not veto eligibility. `nov_policy_id` and `nov_policy_source` identify the interpretation and official source. See `reports/novelty_policy.md`; approximate blog scores are not competition thresholds.
