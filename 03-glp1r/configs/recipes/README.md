# Campaign recipes (`configs/recipes/*.yaml`)

A **recipe** tells the campaign controller (`glp1r campaign tick|loop`, hosted by `slurm/campaign_controller.sbatch`) what kind of
task to run, how many, with which resources and when it may run. The controller creates isolated task directories
`runs/<run_id>/tasks/<task_id>/`, submits them through `slurm/gpu_task.sbatch` / `cpu_task.sbatch`, and keeps `max_in_flight`
tasks queued or running until `n_tasks_target` tasks exist (null = unbounded: there is no generation ceiling).

**No scientific parameter is defined by the controller.** Everything scientific (backend arguments, hotspots, lengths, receptor
`model_id`, ...) lives under `params:` / in the command and is opaque to the controller: it is hashed into the task signature (a
changed recipe, parameter or *input file content* starts a new run; results of the old run are never mixed in) and passed to the
command through `{{ params.<key> }}`. Recipes are written by the generation/prediction/evaluation modules, not by the controller.

Files whose name starts with `_` or `.` (for example `_template.yaml`) are documentation: they are skipped by the loader but can be
checked explicitly: `glp1r campaign validate-recipes configs/recipes/_template.yaml`. Validate all: `glp1r campaign validate-recipes`.
A recipe with errors is reported and never run; the other recipes are unaffected. Unknown top-level keys are errors (typos such as
`desings_per_task` must not silently change a batch); put free-form values under `params:`; extension keys start with `x_`.

## Keys

| key | required | meaning |
|---|---|---|
| `recipe_id` | yes | `[A-Za-z0-9][A-Za-z0-9_-]{0,62}`; should equal the file stem. Part of every task id (`<recipe_id>_s<seed>_<k>`) and therefore of the Slurm **job name, which equals the task id exactly** |
| `stage` | yes | `controls`, `smoke`, `pilot`, `prod`, `final` (order and gates: `configs/slurm.yaml: stages`) |
| `role` | no | `generation` (default for smoke/pilot/prod) \| `evaluation` \| `analysis` \| `infrastructure` (default otherwise). Only `generation` recipes stop at the generation freeze |
| `family` | generation: yes | `A_ext_peptide_25_39`, `A_ext_peptide_40_50`, `B_compact_50_90` or `X_<name>` (data contract section 1) |
| `backend` | yes | lower-case token, e.g. `boltzgen`, `boltz2`, `af2`, `analysis` |
| `n_tasks_target` | no | integer >= 1, or `null`/absent = unbounded. Counts tasks created for the current run |
| `designs_per_task` | no | integer >= 1 or null; available to the command as `{{ designs_per_task }}` / `$TASK_DESIGNS` |
| `seeds` | no | `{policy: sequential, base: N}` (seed = base + k, default), `{policy: hash, base: N}` (sha256 of recipe/base/k, unique per slot) or `{policy: list, values: [..]}` (values[k]; a list cannot be outgrown) |
| `resources` | yes | `job_class` (see `configs/slurm.yaml: job_classes`) plus optional `option` (name or index in the preference list), `time`, `mem` (quoted strings: YAML reads `4:00:00` as a number), `cpus`, `gpus`, `constraint`, `exclude_nodes`, `requeue`, `min_gpu_mem_gib`. Requests the scheduler would reject (wall over the partition limit, GPU job in a CPU partition, under-requested memory for a class) are rejected at validation, not at submission |
| `command` | yes | task command template, run by the wrapper **inside the task directory** (`run_task.sh`). Placeholders `{{ run_id }} {{ task_id }} {{ recipe_id }} {{ family }} {{ backend }} {{ stage }} {{ seed }} {{ k }} {{ task_dir }} {{ designs_per_task }} {{ root }} {{ params.<key> }} {{ inputs.<name> }}`; every substituted value is shell-quoted (`{{ x \| raw }}` inserts unquoted text). `${VAR}` and JSON braces are left alone. Environment also exported: `TASK_ID RUN_ID RECIPE_ID TASK_SEED TASK_DESIGNS TASK_SIGNATURE TASK_FAMILY` + `env:` |
| `prepare_command` | no | light per-task preparation run on the controller host before the first submission (for example sampling hotspots with the task seed); a failure writes `FAILED.json` (input_error) and the task is never submitted until an operator retry |
| `env` | no | scalar environment variables for the command; the prefixes `SLURM_ SBATCH_ TASK_ GLP1R_` are reserved |
| `inputs` | no | `name: path` (project-relative or absolute). Each must exist; the **content hash** is part of the task signature, so editing an input starts a new run and the wrapper refuses to run a task whose inputs changed after creation |
| `expected_outputs` | no | relative glob patterns that must exist and be non-empty for the wrapper to write `DONE.json` (exit 0 without them is a failure, never an empty success) |
| `params` | no | opaque JSON-serialisable mapping (see above) |
| `collector` | no | `package.module:function` or a name registered with `campaign.register_collector`. Called once per finished task as `fn(task_dir=Path, spec=dict, recipe=Recipe)`; `COLLECTED.json` is written only after it returned, so a failing collector is retried and never counted |
| `scheduling` | no | `max_in_flight` (default `controller.default_max_in_flight`), `active` (false pauses the recipe), `submit_mode` (`single` default: one job per task, **job name == task id**; `array`: one job array per batch for very short tasks, identified by job id + comment, not by name), `array_concurrency` (the `%N` of `--array`, only for scheduler/I-O fair-share, never a GPU cap) |
| `description hypothesis measurement notes` | no | free text, never interpreted |

## Result contract of a task
The wrapper owns `manifest.json`, `DONE.json` / `FAILED.json`, `resource.json` of the task directory. A command may write
`result_summary.json` (`{"n_candidates_completed": <int>, ...}`; omit the key when unknown - missing is never 0). Failures are classified
(`execution_error timeout oom preempted bad_gpu node_fail cancelled input_error`); bad_gpu/preempted/node_fail retry the same task, timeout
retries with a longer wall, oom with more memory (or a larger GPU for a CUDA out-of-memory), `execution_error`/`input_error` are marked
`needs_diagnosis` and **never retried blindly**; `glp1r campaign retry <task_id>` re-arms a task after the cause was repaired. A failed task is a
failure, never a biological non-binder: it is excluded from every scientific denominator.

## Gates and decisions (no approval flag)
`pilot` recipes run after a recorded decision `advance` at stage `smoke`; `prod` recipes after `advance` at stage `pilot`
(`glp1r campaign decide --stage pilot --decision advance --rationale "..." --counts '{...}'`, scoped with `--family` / `--recipe-id` when
only one branch should advance). `hold`, `retire` (a recipe or family) and `resume` are also read from `reports/campaign_decisions.jsonl`.
`configs/campaign.yaml` limits that are `null` mean *no limit*; `require_approval_to_scale` is honoured only if somebody sets it to true.

## Duplicate protection (why the names and files look the way they do)
A task is never submitted if the ledger has an open job or intent for it, if a **fresh** `squeue` shows a job whose name equals the task id
exactly (no substring matching), or if it was submitted less than `controller.resubmit_cooldown_s` ago; an unreadable queue stops submission.
The job script itself takes a per-task lock (`.task.lock`) so a duplicate that slips through exits 73 without touching the directory.
