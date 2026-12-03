"""Terminal-scenario extension of the control benchmark (`controls_terminal_ext/v1`): do the literature controls keep their known pose in the Met-extended
and the Adaptyv-tag scenarios, for BOTH predictors? Preregistered in reports/controls_terminal_ext_prereg.md (written BEFORE any prediction of this extension
existed; this module implements exactly that document, the registered block is `EXTENSION` below and hashes to `EXTENSION_HASH`).

    python -m glp1r_design.controls_terminal_ext plan      [--json] [--no-verify]    enumerate + verify the 27 registered GPU jobs (no side effect)
    python -m glp1r_design.controls_terminal_ext preflight [--all]                   binder tables / dry-run of boltz2_predict.py (writes only under tmp/ctrlx_preflight)
    python -m glp1r_design.controls_terminal_ext run       [--dry-run] [--only KEY..] create runs/tasks (idempotent) + submit ONE array per predictor (pinned placement)
    python -m glp1r_design.controls_terminal_ext finalize  [--dry-run] [--now]       submit ONE CPU job (collect) after the arrays ended (dependency afterany)
    python -m glp1r_design.controls_terminal_ext status    [--json]                  task / job state of the extension
    python -m glp1r_design.controls_terminal_ext collect                             gather + SAME geometry code path as candidates + gates (no statistics)
    python -m glp1r_design.controls_terminal_ext verify-frozen                       sha256 of every frozen file / run table of the preregistration (section 2)

Design rules:
  * a SEPARATE experiment on top of `controls.py`: `controls.EXPERIMENT`, its hash, the frozen run directories and `plan_jobs()` are never touched. This module
    never calls `controls.plan_jobs()` / `controls.receptor_setup()` (they rewrite runs/20261013_controls_templates/6LN2_inactive_contiguous.* as a side
    effect); the four active models of the extension go through `controls._receptor_setup_deposited` (read-only).
  * the same code paths as the frozen benchmark: binder tables (`control_binders`, `decoy_binders`), arguments (`boltz2_args`, `af2_args`), task creation
    (`campaign.create_run/create_task`), `evaluate.run_geometry` through `controls_collect.run_prediction_geometry`.
  * TRAP 1 of the preregistration (verified in the code): `boltz2_predict.py` leaves `tag_*` sequences unchanged and `af2_predict.py` has no scenario logic;
    the tag / Met sequences are therefore COMPOSED here (`rules.compose_scenario_sequence`, the function of the candidate pipeline) into binders.tsv for every
    tag job and every AF2 job; only the Boltz-2 `met_extended` jobs get the raw table (the script adds the Met itself, as in the frozen met_extended jobs).
  * TRAP 2: the frozen `controls_collect.gather` knows only two offsets and checks only the span of the control: this module has its own whole-chain gate (G1)
    and mask gate (G2) and takes the design range from `design_span_1based`.
  * cluster rules: <= 25 sbatch calls in total (counted from the intents of ledger/jobs.jsonl of recipes `ctrlx_*`), one array per predictor, pinned option
    (no placement probes, no --test-only), no retry loops: a rejected / throttled call ends the attempt. Nothing of the controller or autopilot is touched.
  * a failed prediction is a failure record, never a result; controls and decoys never become candidates or exports (stage `controls`, ids CTRL-/DECOY-).
No statistic is computed here (stage `analyze` does that from the tables written by `collect`)."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import campaign, controls as C, controls_collect as CC, evaluate as EV, paths, rules, slurm
from .common import atomic_write_json, atomic_write_text, get_logger, json_hash, read_json, sha256_file, sha256_text, utc_now_iso

log = get_logger("glp1r.controls_terminal_ext")

EXT_VERSION = "controls_terminal_ext/v1"
EXTENSION_HASH = "d3ae26dfc6d06b7299bc7d507066bf28de6684ad0b24363d29285f49a335ffa5"       # registered 2026-10-15 (prereg section 12)
FROZEN_EXPERIMENT_HASH = "d3dbd10076c49d447d78244d5bf4c31578e8d2d8b502868acfef74ba67b47c82"
STAGE = C.STAGE                                                                          # "controls": never exportable (schemas.NEVER_EXPORTABLE_STAGES)
RECIPES = {"boltz2": "ctrlx_boltz2", "af2": "ctrlx_af2"}
COLLECT_RECIPE = "ctrlx_collect"
PINNED_OPTION = "lab_rtx3090"                      # prereg 4.2: not preemptible, the frozen primary placement; no probes
SBATCH_HARD_CAP = 25                               # prereg 4.2 (planned 3, planned maximum 7)
ARRAY_CONCURRENCY = {"boltz2": 6, "af2": 4}        # operational only (leaves lab GPUs for the autopilot's prediction jobs); not part of the registered block
PREREG = "reports/controls_terminal_ext_prereg.md"
MODELS = ["6X18_active", "7KI0_active", "7S1M_active", "7RGP_active"]
SCENARIOS = ["met_extended", "tag_adaptyv_cterm", "tag_adaptyv_cterm_met"]
GATE_G2_FAIL = "mask_gate_failed"
MIN_POSITIVE_COMPLETENESS = 0.80                   # prereg G4
TEMPLATE_FOLLOW_MAX_RMSD_A = 3.0                   # prereg G3 (frozen rule)

# ------------------------------------------------------------------------------------------------------------------------ the registered block
# Copy of tmp/ctrlx_design/EXTENSION.json (sha256 prefix 9d249a5f15c423b8, produced by tmp/ctrlx_design/ctrlx_plan_preview.py before any prediction existed).
# A literal, NOT recomputed from today's configs: its hash must never move with the configuration (the geometry comparability guard below checks the
# live configuration against the values recorded in the block).
_EXTENSION_JSON = r"""{
 "af2": {
  "cpus": 4,
  "dropout": false,
  "mem": "24G",
  "models": [
   "model_1_multimer_v3",
   "model_2_multimer_v3",
   "model_3_multimer_v3",
   "model_4_multimer_v3",
   "model_5_multimer_v3"
  ],
  "option": "lab_rtx3090",
  "recycles": 3,
  "scenarios_composed_in_tsv": "all three (af2_predict.py has no scenario logic)",
  "seed": [
   0
  ],
  "time": "01:00:00"
 },
 "binders_tsv_sha256": {
  "ext1|af2|6X18_active|met_extended|plain": "3e25fe097995fbb9ec7bb535d4709bb7d072e7334187fd657a8db8e142368be4",
  "ext1|af2|6X18_active|tag_adaptyv_cterm_met|plain": "e4ec490df0875c38f06ae51c403a25a67e9dafac2c7695213231e0b5f4f62a49",
  "ext1|af2|6X18_active|tag_adaptyv_cterm|plain": "d2a86022e6cc60450f1524d1c9975bf75f41a692abb4f7da71c6f92dfc67e3ef",
  "ext1|af2|7KI0_active|met_extended|plain": "5bf5d9a777c805a140196dd9c3eda1e651ba643ac97d44170e4d356a5ae59001",
  "ext1|af2|7KI0_active|tag_adaptyv_cterm_met|plain": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|af2|7KI0_active|tag_adaptyv_cterm|plain": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20",
  "ext1|af2|7RGP_active|met_extended|plain": "5bf5d9a777c805a140196dd9c3eda1e651ba643ac97d44170e4d356a5ae59001",
  "ext1|af2|7RGP_active|tag_adaptyv_cterm_met|plain": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|af2|7RGP_active|tag_adaptyv_cterm|plain": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20",
  "ext1|af2|7S1M_active|met_extended|plain": "5bf5d9a777c805a140196dd9c3eda1e651ba643ac97d44170e4d356a5ae59001",
  "ext1|af2|7S1M_active|tag_adaptyv_cterm_met|plain": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|af2|7S1M_active|tag_adaptyv_cterm|plain": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20",
  "ext1|boltz2|6X18_active|met_extended|free|decoys": "c3ef3ddc9304793e9d885d28c61953a15e37763cb017751018d24b0cd35b7158",
  "ext1|boltz2|6X18_active|tag_adaptyv_cterm_met|free": "e4ec490df0875c38f06ae51c403a25a67e9dafac2c7695213231e0b5f4f62a49",
  "ext1|boltz2|6X18_active|tag_adaptyv_cterm|free": "d2a86022e6cc60450f1524d1c9975bf75f41a692abb4f7da71c6f92dfc67e3ef",
  "ext1|boltz2|7KI0_active|met_extended|amide": "6edc770bed66ca839903f563e0237a1c2b876674b0514f4becc81126de84e4d0",
  "ext1|boltz2|7KI0_active|met_extended|free": "daded90a4e221fc53bff3bc6fef8fb9340f1becbfb869fa727874b5598e8a1b8",
  "ext1|boltz2|7KI0_active|tag_adaptyv_cterm_met|free": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|boltz2|7KI0_active|tag_adaptyv_cterm|free": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20",
  "ext1|boltz2|7RGP_active|met_extended|amide": "6edc770bed66ca839903f563e0237a1c2b876674b0514f4becc81126de84e4d0",
  "ext1|boltz2|7RGP_active|met_extended|free": "daded90a4e221fc53bff3bc6fef8fb9340f1becbfb869fa727874b5598e8a1b8",
  "ext1|boltz2|7RGP_active|tag_adaptyv_cterm_met|free": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|boltz2|7RGP_active|tag_adaptyv_cterm|free": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20",
  "ext1|boltz2|7S1M_active|met_extended|amide": "6edc770bed66ca839903f563e0237a1c2b876674b0514f4becc81126de84e4d0",
  "ext1|boltz2|7S1M_active|met_extended|free": "daded90a4e221fc53bff3bc6fef8fb9340f1becbfb869fa727874b5598e8a1b8",
  "ext1|boltz2|7S1M_active|tag_adaptyv_cterm_met|free": "08a217bb1c9ec318f502ff9602aa23961a08e818caba75b7d65f52b85d54537e",
  "ext1|boltz2|7S1M_active|tag_adaptyv_cterm|free": "5ed7a3fea463b5fd1a28b7d8d371aac3d23833a612bc2b49f1757122e0540e20"
 },
 "boltz2": {
  "cpus": 4,
  "diffusion_samples": 5,
  "mem": "24G",
  "met_extended": "binders.tsv raw (boltz2_predict.py adds the Met); models 7KI0_active, 7S1M_active, 7RGP_active with the frozen chemistry groups amide and free; 6X18_active controls REUSED from the frozen run, decoys run here",
  "option": "lab_rtx3090",
  "recycling_steps": 3,
  "sampling_steps": 200,
  "seeds": [
   101,
   102,
   103,
   104,
   105
  ],
  "tag_scenarios": "binders.tsv composed by rules.compose_scenario_sequence (boltz2_predict.py leaves tag_* sequences unchanged); one job per (model, scenario) with --binder-cterm free for every control",
  "template": {
   "force": true,
   "mode": "receptor_template_only",
   "threshold_A": 2.0
  },
  "time": "03:00:00"
 },
 "decoys": {
  "models": [
   "6X18_active"
  ],
  "per_source": 2,
  "rng_seed": 20261013,
  "sources": [
   "CTRL-GLP1-7-36NH2",
   "CTRL-EXENDIN4"
  ]
 },
 "extends": {
  "experiment_hash": "d3dbd10076c49d447d78244d5bf4c31578e8d2d8b502868acfef74ba67b47c82",
  "experiment_version": "controls_benchmark/v1",
  "frozen": "controls.EXPERIMENT and its runs are never modified; this block is a separate experiment"
 },
 "job_keys": [
  "ext1|boltz2|6X18_active|met_extended|free|decoys",
  "ext1|boltz2|7KI0_active|met_extended|amide",
  "ext1|boltz2|7KI0_active|met_extended|free",
  "ext1|boltz2|7S1M_active|met_extended|amide",
  "ext1|boltz2|7S1M_active|met_extended|free",
  "ext1|boltz2|7RGP_active|met_extended|amide",
  "ext1|boltz2|7RGP_active|met_extended|free",
  "ext1|boltz2|6X18_active|tag_adaptyv_cterm|free",
  "ext1|boltz2|7KI0_active|tag_adaptyv_cterm|free",
  "ext1|boltz2|7S1M_active|tag_adaptyv_cterm|free",
  "ext1|boltz2|7RGP_active|tag_adaptyv_cterm|free",
  "ext1|boltz2|6X18_active|tag_adaptyv_cterm_met|free",
  "ext1|boltz2|7KI0_active|tag_adaptyv_cterm_met|free",
  "ext1|boltz2|7S1M_active|tag_adaptyv_cterm_met|free",
  "ext1|boltz2|7RGP_active|tag_adaptyv_cterm_met|free",
  "ext1|af2|6X18_active|met_extended|plain",
  "ext1|af2|7KI0_active|met_extended|plain",
  "ext1|af2|7S1M_active|met_extended|plain",
  "ext1|af2|7RGP_active|met_extended|plain",
  "ext1|af2|6X18_active|tag_adaptyv_cterm|plain",
  "ext1|af2|7KI0_active|tag_adaptyv_cterm|plain",
  "ext1|af2|7S1M_active|tag_adaptyv_cterm|plain",
  "ext1|af2|7RGP_active|tag_adaptyv_cterm|plain",
  "ext1|af2|6X18_active|tag_adaptyv_cterm_met|plain",
  "ext1|af2|7KI0_active|tag_adaptyv_cterm_met|plain",
  "ext1|af2|7S1M_active|tag_adaptyv_cterm_met|plain",
  "ext1|af2|7RGP_active|tag_adaptyv_cterm_met|plain"
 ],
 "receptor_models": {
  "6X18_active": "primary_active",
  "7KI0_active": "secondary_active",
  "7RGP_active": "secondary_active_other_construct",
  "7S1M_active": "secondary_active"
 },
 "scenario_composition": "glp1r_design.rules.compose_scenario_sequence (the function of the candidate pipeline); design range: met_extended and tag_adaptyv_cterm_met residues 2..L+1, tag_adaptyv_cterm residues 1..L",
 "scenarios": {
  "met_extended": {
   "c_add_len": 0,
   "n_add": "M"
  },
  "tag_adaptyv_cterm": {
   "c_add_len": 64,
   "c_add_sha256": "dfe7fef93ccdaa4e5fbec6c143f2acaae290da006c53700622e125afc321ebfd",
   "n_add": ""
  },
  "tag_adaptyv_cterm_met": {
   "c_add_len": 64,
   "c_add_sha256": "dfe7fef93ccdaa4e5fbec6c143f2acaae290da006c53700622e125afc321ebfd",
   "n_add": "M"
  }
 },
 "slurm": {
  "arrays": true,
  "max_sbatch_calls_total": 25,
  "placement": "pinned option lab_rtx3090, no placement probes, no --test-only",
  "planned_sbatch_calls": 3,
  "retry_loops": false
 },
 "statistics": {
  "boltz2_keep_shared_limit_min_pass_fraction": 0.7,
  "bootstrap_resamples": 2000,
  "bootstrap_rng_seed": 20261015,
  "criteria": [
   "T_DUAL",
   "T_FORWARD",
   "T_NO_EXTERIOR",
   "T_NO_SEVERE_OVERLAP",
   "T_TIP_CONTACT_FRACTION",
   "T_TIP_CONTAINMENT"
  ],
  "criteria_values_from_geometry_yaml": {
   "max_exterior_atoms": 0,
   "max_severe_overlaps": 2,
   "min_tip_contact_fraction": 0.66,
   "min_tip_containment": 0.94,
   "require_contact_class": "dual"
  },
  "domain_min_fraction": 0.5,
  "geometry_params_digest": "7b5655c494a6ce50",
  "min_sequences": 3,
  "min_structures": 10,
  "percentile": 90.0,
  "percentile_method": "numpy.percentile linear interpolation, limit = floor",
  "pose_matched": [
   "T_DUAL",
   "T_FORWARD",
   "T_NO_EXTERIOR",
   "T_TIP_CONTACT_FRACTION",
   "T_TIP_CONTAINMENT"
  ],
  "pose_retention_margin": 0.2,
  "pose_retention_margin_sensitivity": [
   0.1,
   0.3
  ],
  "positive_class": "functional_class == full_agonist (CTRL-GLP1-7-36NH2, CTRL-GLP1-7-37, CTRL-EXENDIN4), irrespective of label_inherited",
  "sampling": "all structures of every control (Boltz-2 25 per control and condition, AF2 5)",
  "wilson_z": 1.959964
 },
 "version": "controls_terminal_ext/v1"
}"""
EXTENSION: dict[str, Any] = json.loads(_EXTENSION_JSON)

# sha256 of the NUL-joined argument list of controls.boltz2_args / af2_args per job (plan_preview.json, sha256 prefix 6f6986304752d15d; absolute project paths included)
REGISTERED_ARGS_SHA256: dict[str, str] = {
    "ext1|boltz2|6X18_active|met_extended|free|decoys": "4d0ded53f8b5e623615d689906a944a764fa27cb40127b089a723f8d6f32e4d3",
    "ext1|boltz2|7KI0_active|met_extended|amide": "bd0ba452ea86036e112a2cc9e8df3f03d1accae83fa40e335ce3fa51b1f83637",
    "ext1|boltz2|7KI0_active|met_extended|free": "30e9039679968f3cef930de7d9a679f6df39a4270c42bf6ec2cd82d8f19b4d42",
    "ext1|boltz2|7S1M_active|met_extended|amide": "352d37f97da076270e13556b85a65e41a7ba2f93e748da7a8acb36e60ee59dca",
    "ext1|boltz2|7S1M_active|met_extended|free": "67538c9ff10b73be36f6754b1a56b965dd2f9351636bba242766821d39818b6a",
    "ext1|boltz2|7RGP_active|met_extended|amide": "2f8e04bfda29715a699150e9479dfd006f5bff4b7431007264bef20ae36d67f8",
    "ext1|boltz2|7RGP_active|met_extended|free": "2dc9b34a7ded85d5a0a55c2d3aeb18eadf8d1056b9b36c984887496ab46f2c26",
    "ext1|boltz2|6X18_active|tag_adaptyv_cterm|free": "50554d184956a3e99518da4bd967f41d0cd2bce31c0e824a8c62a1bef329cf53",
    "ext1|boltz2|7KI0_active|tag_adaptyv_cterm|free": "dadb958003b164e828f8bfcd6e0e9d6ad5596b0ce17d481a4477337266cf1fa6",
    "ext1|boltz2|7S1M_active|tag_adaptyv_cterm|free": "4e4387b478bca2b43deef88be84d88c8d92ed94e21083788bf7cdb858dbb0df9",
    "ext1|boltz2|7RGP_active|tag_adaptyv_cterm|free": "54c86dcc719a0ddb004d828e24929b9408a2c094c4f85ecc8ed7c83a57ebf3a4",
    "ext1|boltz2|6X18_active|tag_adaptyv_cterm_met|free": "d5356ede775fe65c10292445c13069b87f43b9c28edcce39278d21c084454d1a",
    "ext1|boltz2|7KI0_active|tag_adaptyv_cterm_met|free": "02463370615a21d49dc3ff525af5460eb2b72305c19e02b22b127b9617943480",
    "ext1|boltz2|7S1M_active|tag_adaptyv_cterm_met|free": "3c2ed0518729691dd69ff89648d4346588620394ac1512275378f2ded387092f",
    "ext1|boltz2|7RGP_active|tag_adaptyv_cterm_met|free": "7533e53f6afb0844aca24599376a536f3f2778ee6df7ce900b5f806d2affb455",
    "ext1|af2|6X18_active|met_extended|plain": "1def0ccbf4805c9bdfcaa235c7459b4b009501f4f9ba3faf24593ef54e65e5ee",
    "ext1|af2|7KI0_active|met_extended|plain": "5d01b91d9c3d1ecb1abda380637b390c35a9747b5e902737dfa43c2cc43f999a",
    "ext1|af2|7S1M_active|met_extended|plain": "3b08071ffdd4d76a4a7d56551a082c1f0ffc0ccbf9b72c01e746d6a08a561140",
    "ext1|af2|7RGP_active|met_extended|plain": "54c8c0433428c303bf8157d6ed89acb671bf245d701bd3896ee89698f8f02536",
    "ext1|af2|6X18_active|tag_adaptyv_cterm|plain": "32dbccdd3a7a3da978cf9b2a3e1d8eb0866ea992974e72c4bf90823482396690",
    "ext1|af2|7KI0_active|tag_adaptyv_cterm|plain": "795aca394f3173332ea2c3356ec5963a9b05f3219ce3477438f789963c53652d",
    "ext1|af2|7S1M_active|tag_adaptyv_cterm|plain": "92c2ba766a94f3964467be985fd80cf0f14d44f4d77925bbf9d1b94f05f89e98",
    "ext1|af2|7RGP_active|tag_adaptyv_cterm|plain": "55e4e3e676934eb9be0b23128ba755cf1ceb3ce3e377ed1f3c2d2f6756e8a892",
    "ext1|af2|6X18_active|tag_adaptyv_cterm_met|plain": "b92b3332a4da44983dc188b1a12829a2eee58352693ea2a8f82ce48058060b96",
    "ext1|af2|7KI0_active|tag_adaptyv_cterm_met|plain": "5a6dfec31a29500caa9e78c146bdc497721a4e774de4f292ff92e6cabc7fea4c",
    "ext1|af2|7S1M_active|tag_adaptyv_cterm_met|plain": "2e1783936172bc953ffd27a0c3fb7e7f6b108ad890b0b1b740f2b6d9eaf5a1cc",
    "ext1|af2|7RGP_active|tag_adaptyv_cterm_met|plain": "3982e12c1c02322e2019872c863c100d87c639c3289d25a9786d428d84623a80"
}

# timing basis of the registered GPU-hour estimate (prereg 4.1; RTX 3090 rows of reports/prediction_throughput.tsv); not part of the block hash
B2_SEC = {"met_extended": 72.57, "tag_adaptyv_cterm": 85.5, "tag_adaptyv_cterm_met": 85.5}        # seconds per binder per seed (5 samples)
AF2_SEC = {"met_extended": 9.4, "tag_adaptyv_cterm": 11.7, "tag_adaptyv_cterm_met": 11.7}         # seconds per structure
AF2_OVERHEAD_S = 110.0

# geometry comparability guard (prereg section 2): the frozen comparator rows stay valid iff these three values are unchanged since the frozen run
GEOMETRY_GUARD = {"src/glp1r_design/geometry.py": "f298eb945c9485a1", "src/glp1r_design/evaluate.py": "3dca39bb4ce091ec",
                  "params_digest_without_criteria": "d7acc513792c09e1"}
# frozen files of prereg section 2 (first 16 hex of sha256): EXPERIMENT files must never change; CONTEXT files may legitimately change (coordinator) and are only reported
FROZEN_EXPERIMENT_FILES = {
    "src/glp1r_design/controls.py": "da6916c4c1943810", "src/glp1r_design/controls_collect.py": "e465c862a9a20287", "src/glp1r_design/controls_analysis.py": "948e9bf29e22d62f",
    "src/glp1r_design/controls_registry.py": "19efc86763a2afd7", "src/glp1r_design/geometry.py": "f298eb945c9485a1", "src/glp1r_design/evaluate.py": "3dca39bb4ce091ec",
    "scripts/boltz2_predict.py": "0399168bb34bda56", "scripts/af2_predict.py": "3b223cdc168cb637", "configs/backends.yaml": "2a0b8ddba8af3406",
    "src/glp1r_design/rules.py": "6a4c57a0f02f57fe", "src/glp1r_design/predict.py": "2aca9e125cd00d2d", "data/processed/controls/controls.json": "62262da237637e47",
    "data/processed/controls/fixtures.json": "e4950a8f3942abbf", "configs/geometry.yaml": "77816003163deb46", "configs/thresholds_proposal.yaml": "dcc8292597158e94",
    "runs/20261013_controls_001/controls/results_structures.tsv": "da4b0ebc97aeb818", "reports/control_benchmark.md": "c39d1e970999a292",
    "reports/control_benchmark_preregistration.md": "6bf0a2f4b73fe407", "reports/af2_calibration.md": "185b731279fbda16", "reports/prediction_throughput.tsv": "3d1219bf995d7a3b",
    "runs/20261013_controls_001/controls/plan.json": "5927d9a5e3580472", "runs/20261013_controls_002/controls/plan.json": "ed04737816bde70e"}
FROZEN_CONTEXT_FILES = {"configs/predictor_criteria.yaml": "44b89e999e2b719d", "configs/ranking.yaml": "2d4c35617de4319b"}
FROZEN_RESULTS = "runs/20261013_controls_001/controls/results_structures.tsv"


# ------------------------------------------------------------------------------------------------------------------------ small helpers


def extension_hash() -> str:
    return json_hash(EXTENSION)


def _sha12(text: str) -> str:
    return sha256_text(text)[:12]


def _file16(rel: str) -> str | None:
    p = paths.ROOT / rel
    try:
        return sha256_file(p)[:16]
    except OSError:
        return None


def _setup(model: str) -> C.ReceptorSetup:
    """Deposited-CIF route of the frozen benchmark (read-only). The repaired 6LN2 route (build_contiguous_template) is NOT used: it rewrites a frozen file."""
    if model in C.REPAIRS:
        raise ValueError(f"{model} needs the contiguous-template repair, which is not part of this extension")
    return C._receptor_setup_deposited(model)


def check_extension_consistency() -> list[str]:
    """The registered block must agree with the frozen experiment it extends (same sampling, models, template, decoys, scenarios). [] = consistent."""
    E, X, bad = C.EXPERIMENT, EXTENSION, []
    if extension_hash() != EXTENSION_HASH:
        bad.append(f"EXTENSION hash {extension_hash()[:12]} != registered {EXTENSION_HASH[:12]}")
    if C.experiment_hash() != FROZEN_EXPERIMENT_HASH or X["extends"]["experiment_hash"] != FROZEN_EXPERIMENT_HASH:
        bad.append(f"frozen controls.EXPERIMENT hash {C.experiment_hash()[:12]} != {FROZEN_EXPERIMENT_HASH[:12]}")
    if X["version"] != EXT_VERSION:
        bad.append("EXTENSION version")
    for k in ("seeds", "diffusion_samples", "recycling_steps", "sampling_steps", "template"):
        if X["boltz2"][k] != E["boltz2"][k]:
            bad.append(f"boltz2.{k} differs from the frozen mature jobs")
    for k in ("models", "recycles", "seed", "dropout"):
        if X["af2"][k] != E["af2"][k]:
            bad.append(f"af2.{k} differs from the frozen mature jobs")
    if X["decoys"] != E["decoys"]:
        bad.append("decoy definition differs from the frozen experiment")
    for m, role in X["receptor_models"].items():
        if E["receptor_models"].get(m) != role:
            bad.append(f"receptor model {m} role differs")
    tail = rules.ADAPTYV_C_TERMINAL_TAIL
    for s, spec in X["scenarios"].items():
        r = rules.SCENARIOS[s]
        if r["n_add"] != spec["n_add"] or len(r["c_add"]) != spec["c_add_len"] or (spec["c_add_len"] and (r["c_add"] != tail or sha256_text(r["c_add"]) != spec["c_add_sha256"])):
            bad.append(f"scenario {s}: composition differs from rules.SCENARIOS")
    return bad


# ------------------------------------------------------------------------------------------------------------------------ the plan


def _enrich(binder: Mapping[str, Any], scenario: str) -> dict:
    comp = rules.compose_scenario_sequence(binder["sequence"], scenario)
    if comp["warnings"]:
        raise ValueError(f"{binder['binder_id']}: {comp['warnings']} (a control starting with Met is not part of the preregistered design)")
    first, last = comp["design_span_1based"]
    return {**binder, "modelled_sequence": comp["sequence"], "design_first_residue": int(first), "design_last_residue": int(last),
            "n_added_expected": len(comp["n_term_added"]) + len(comp["c_term_added"])}


def binders_tsv_text(job: Mapping[str, Any]) -> str:
    comp = bool(job["tsv_composed"])
    return "name\tsequence\n" + "".join(f"{b['binder_id']}\t{b['modelled_sequence'] if comp else b['sequence']}\n" for b in job["binders"])


def plan_ext(setups: Mapping[str, C.ReceptorSetup] | None = None) -> dict:
    """The registered job list (pure function of EXTENSION, controls.json, registry.json; no side effect). 15 Boltz-2 + 12 AF2 jobs in the registered order."""
    E = C.EXPERIMENT
    b2, miss_b2 = C.control_binders("boltz2")
    af, miss_af = C.control_binders("af2_multimer_colabdesign")
    decoys = C.decoy_binders()
    setups = dict(setups) if setups is not None else {m: _setup(m) for m in MODELS}
    jobs: list[dict] = []

    def add(pred, model, scenario, group, binders, seeds, tag, tsv_composed, note=""):
        key = f"ext1|{pred}|{model}|{scenario}|{group}" + (f"|{tag}" if tag else "")
        jobs.append({"job_key": key, "predictor": pred, "receptor_model_id": model, "terminal_scenario": scenario, "chemistry_group": group, "seeds": list(seeds),
                     "binders": [_enrich(b, scenario) for b in binders], "tsv_composed": tsv_composed, "note": note})

    dec_models = E["decoys"]["models"]
    for scenario in SCENARIOS:                                                                    # ---- Boltz-2
        for model in MODELS:
            if scenario == "met_extended":
                if model == "6X18_active":               # the frozen jobs of 6X18 hold the controls and are NOT re-run; their decoys never existed
                    add("boltz2", model, scenario, "free", decoys, E["boltz2"]["seeds"], "decoys", False, "decoys only; the frozen 6X18 met_extended controls are the comparator")
                    continue
                for group in ("amide", "free"):
                    add("boltz2", model, scenario, group, [b for b in b2 if b["chemistry_group"] == group], E["boltz2"]["seeds"], "", False)
            else:
                add("boltz2", model, scenario, "free", list(b2) + (list(decoys) if model in dec_models else []), E["boltz2"]["seeds"], "", True,
                    "all controls with a free chain C-terminus (the tag ends the chain; an amide cannot exist in a fusion)")
    for scenario in SCENARIOS:                                                                    # ---- AF2 (no scenario logic in the script: always composed)
        for model in MODELS:
            add("af2", model, scenario, "plain", list(af) + (list(decoys) if model in dec_models else []), E["af2"]["seed"], "", True)
    out: list[dict] = []
    for pred in ("boltz2", "af2"):
        for slot, j in enumerate([x for x in jobs if x["predictor"] == pred]):
            setup = setups[j["receptor_model_id"]]
            n = len(j["binders"])
            if pred == "boltz2":
                n_struct = n * len(j["seeds"]) * E["boltz2"]["diffusion_samples"]
                wall = n * len(j["seeds"]) * B2_SEC[j["terminal_scenario"]]
                args = C.boltz2_args(j, setup)
            else:
                n_struct = n * len(E["af2"]["models"])
                wall = n_struct * AF2_SEC[j["terminal_scenario"]] + AF2_OVERHEAD_S
                args = C.af2_args(j, setup)
            text = binders_tsv_text(j)
            lens = sorted({len(b["modelled_sequence"]) for b in j["binders"]})
            out.append({**j, "slot": slot, "task_id": f"ctrlx_{pred}_s{j['seeds'][0]}_{slot}", "n_binders": n, "n_structures": n_struct, "est_wall_s": round(wall, 1),
                        "binders_tsv": text, "binders_tsv_sha256": sha256_text(text), "command_args": args, "command_args_sha256": sha256_text("\x00".join(args)),
                        "modelled_chain_length_range": [lens[0], lens[-1]]})
    return {"extension": EXTENSION, "extension_hash": extension_hash(), "frozen_experiment_hash": C.experiment_hash(), "jobs": out,
            "receptor_setups": {m: dataclasses.asdict(s) for m, s in setups.items()}, "missing_comparisons": {"boltz2": miss_b2, "af2": miss_af},
            "decoys": decoys, "summary": plan_summary(out)}


def plan_summary(jobs: Sequence[Mapping[str, Any]]) -> dict:
    b2 = [j for j in jobs if j["predictor"] == "boltz2"]
    af = [j for j in jobs if j["predictor"] == "af2"]
    s_b2, s_af = sum(j["est_wall_s"] for j in b2), sum(j["est_wall_s"] for j in af)
    return {"n_boltz2_jobs": len(b2), "n_af2_jobs": len(af), "n_boltz2_structures": sum(j["n_structures"] for j in b2), "n_af2_structures": sum(j["n_structures"] for j in af),
            "boltz2_gpu_hours": round(s_b2 / 3600, 2), "af2_gpu_hours": round(s_af / 3600, 2), "total_gpu_hours": round((s_b2 + s_af) / 3600, 2),
            "total_gpu_hours_x1p5": round(1.5 * (s_b2 + s_af) / 3600, 2), "total_gpu_hours_scavenge_plus39pct": round(1.39 * (s_b2 + s_af) / 3600, 2),
            "longest_element_min": round(max(j["est_wall_s"] for j in jobs) / 60, 1) if jobs else None}


def verify_plan(plan: Mapping[str, Any]) -> list[str]:
    """Problems (empty = the plan reproduces the registered block): job keys and order, binder-table hashes, command-argument hashes, composition, design spans."""
    bad = list(check_extension_consistency())
    jobs = plan["jobs"]
    keys = [j["job_key"] for j in jobs]
    if keys != EXTENSION["job_keys"]:
        bad.append(f"job keys differ from the registered list: {sorted(set(keys) ^ set(EXTENSION['job_keys']))[:6]}")
    for j in jobs:
        k = j["job_key"]
        if EXTENSION["binders_tsv_sha256"].get(k) != j["binders_tsv_sha256"]:
            bad.append(f"{k}: binders.tsv hash {j['binders_tsv_sha256'][:12]} != registered {str(EXTENSION['binders_tsv_sha256'].get(k))[:12]}")
        if REGISTERED_ARGS_SHA256.get(k) != j["command_args_sha256"]:
            bad.append(f"{k}: command-argument hash {j['command_args_sha256'][:12]} != registered {str(REGISTERED_ARGS_SHA256.get(k))[:12]}")
        sc = j["terminal_scenario"]
        for b in j["binders"]:
            mod, raw = b["modelled_sequence"], b["sequence"]
            tail = rules.ADAPTYV_C_TERMINAL_TAIL
            want = ("M" if sc in ("met_extended", "tag_adaptyv_cterm_met") else "") + raw + (tail if sc.startswith("tag_") else "")
            if mod != want:
                bad.append(f"{k}/{b['binder_id']}: modelled sequence is not the composed scenario sequence")
            if (b["design_first_residue"], b["design_last_residue"]) != ((2, len(raw) + 1) if sc != "tag_adaptyv_cterm" else (1, len(raw))):
                bad.append(f"{k}/{b['binder_id']}: design span")
        tsv = [ln.split("\t") for ln in j["binders_tsv"].splitlines()[1:]]
        for (name, seq), b in zip(tsv, j["binders"]):
            raw_ok = j["predictor"] == "boltz2" and sc == "met_extended"
            if name != b["binder_id"] or seq != (b["sequence"] if raw_ok else b["modelled_sequence"]):
                bad.append(f"{k}/{name}: binders.tsv does not hold the {'raw' if raw_ok else 'composed'} sequence")
        args = j["command_args"]
        if args[args.index("--terminal-scenario") + 1] != sc:
            bad.append(f"{k}: --terminal-scenario")
        if j["predictor"] == "boltz2" and args[args.index("--binder-cterm") + 1] != ("amide" if j["chemistry_group"] == "amide" else "free"):
            bad.append(f"{k}: --binder-cterm")
        if sc.startswith("tag_") and j["predictor"] == "boltz2" and j["chemistry_group"] != "free":
            bad.append(f"{k}: tag jobs carry a free chain C-terminus only")
    return bad


# ------------------------------------------------------------------------------------------------------------------------ preflight (no GPU, no sbatch)


def check_binder_tsv(job: Mapping[str, Any], text: str) -> list[str]:
    """Parse a binders.tsv exactly as the two scripts do (names, canonical residues) and compare it with the registered content."""
    bad: list[str] = []
    rows = [ln.split("\t") for ln in text.splitlines()]
    if rows[0] != ["name", "sequence"]:
        return ["header is not 'name<TAB>sequence'"]
    names = [r[0] for r in rows[1:]]
    if len(set(names)) != len(names):
        bad.append("duplicate binder names")
    for n, s in (r[:2] for r in rows[1:]):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}", n):
            bad.append(f"bad binder name {n!r}")
        if not s or set(s) - set("ACDEFGHIKLMNPQRSTVWY"):
            bad.append(f"{n}: empty or non-canonical sequence")
    if sha256_text(text) != job["binders_tsv_sha256"]:
        bad.append("content differs from the registered binders.tsv")
    return bad


def preflight_boltz2(job: Mapping[str, Any], out_root: Path, *, timeout_s: int = 180) -> dict:
    """`boltz2_predict.py ... --dry-run` through subprocess with an EXPLICIT argument list (frozen mechanical error 3: a mis-built dry run once started a real
    prediction on the host) into a private directory; then read the written Boltz-2 input of every binder and compare chain B with the composed sequence
    (+ the NH2 cap token of the amide group). No Boltz-2 model is loaded and no GPU is used (CUDA_VISIBLE_DEVICES empty, --accelerator cpu is not needed)."""
    import os

    import yaml

    d = out_root / job["task_id"]
    d.mkdir(parents=True, exist_ok=True)
    tsv = d / "binders.tsv"
    atomic_write_text(tsv, job["binders_tsv"])
    args = list(job["command_args"])
    args[args.index("--binder-tsv") + 1] = str(tsv)
    args[args.index("--out-dir") + 1] = str(d / "boltz2")
    argv = [str(paths.ROOT / "envs/analysis/bin/python"), str(paths.ROOT / "scripts" / "boltz2_predict.py")] + args + ["--dry-run"]
    assert argv.count("--dry-run") == 1 and argv[-1] == "--dry-run" and isinstance(argv, list)
    env = dict(os.environ, PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cp = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, env=env, cwd=str(d))
    res: dict[str, Any] = {"task_id": job["task_id"], "job_key": job["job_key"], "rc": cp.returncode, "dry_run_printed": "DRY_RUN" in cp.stdout, "problems": []}
    if cp.returncode != 0 or "DRY_RUN" not in cp.stdout:
        res["problems"].append(f"dry run failed rc={cp.returncode}: {(cp.stderr or cp.stdout)[-300:]}")
        return res
    if any((d / "boltz2" / f"seed_{sd}" / "boltz").exists() and any((d / "boltz2" / f"seed_{sd}" / "boltz").iterdir()) for sd in job["seeds"]):
        res["problems"].append("a prediction directory has content: the dry run was not a dry run")
    cap = job["chemistry_group"] == "amide"
    for sd in job["seeds"][:1]:
        for b in job["binders"]:
            yf = d / "boltz2" / f"seed_{sd}" / "inputs" / f"{b['binder_id']}.yaml"
            if not yf.is_file():
                res["problems"].append(f"missing Boltz-2 input {yf.name}")
                continue
            doc = yaml.safe_load(yf.read_text())
            chains = {list(s.values())[0]["id"]: list(s.values())[0] for s in doc["sequences"]}
            got = chains["B"]["sequence"]
            want = b["modelled_sequence"] + ("X" if cap else "")
            if got != want:
                res["problems"].append(f"{b['binder_id']}: chain B of the Boltz-2 input reads {got[:40]!r}..., expected {want[:40]!r}... (len {len(got)} vs {len(want)})")
            if cap and chains["B"].get("modifications") != [{"position": len(want), "ccd": "NH2"}]:
                res["problems"].append(f"{b['binder_id']}: NH2 cap modification missing")
            if not cap and chains["B"].get("modifications"):
                res["problems"].append(f"{b['binder_id']}: unexpected chain modification")
            tpl = (doc.get("templates") or [{}])[0]
            if not tpl.get("force") or float(tpl.get("threshold", -1)) != float(EXTENSION["boltz2"]["template"]["threshold_A"]) or tpl.get("chain_id") != "A":
                res["problems"].append(f"{b['binder_id']}: forced receptor-only template (threshold {EXTENSION['boltz2']['template']['threshold_A']} A) missing")
    res["n_inputs_checked"] = len(job["binders"])
    return res


def preflight_af2_tsv(job: Mapping[str, Any]) -> list[str]:
    """Run the REAL `read_binders` of scripts/af2_predict.py on the registered table (names, canonical residues, duplicates) without touching a GPU."""
    spec = importlib.util.spec_from_file_location("_af2_predict_preflight", paths.ROOT / "scripts" / "af2_predict.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import tempfile

    with tempfile.TemporaryDirectory(dir=str(paths.ROOT / "tmp")) as td:
        f = Path(td) / "binders.tsv"
        f.write_text(job["binders_tsv"])
        try:
            got = mod.read_binders(argparse.Namespace(binder_tsv=str(f), binder_seq=None, binder_name=None))
        except SystemExit as e:
            return [f"af2_predict.read_binders refused the table: {e}"]
    want = [(b["binder_id"], b["modelled_sequence"]) for b in job["binders"]]
    return [] if got == want else ["af2_predict.read_binders returned a different (name, sequence) list than the composed scenario sequences"]


def preflight(plan: Mapping[str, Any], *, all_boltz2: bool = False, now: float | None = None) -> dict:
    out_root = paths.ROOT / "tmp" / "ctrlx_preflight"
    res: dict[str, Any] = {"utc": utc_now_iso(), "tsv_problems": {}, "boltz2_dry_runs": [], "af2_read_binders": {}}
    for j in plan["jobs"]:
        p = check_binder_tsv(j, j["binders_tsv"])
        if p:
            res["tsv_problems"][j["job_key"]] = p
        if j["predictor"] == "af2":
            q = preflight_af2_tsv(j)
            res["af2_read_binders"][j["job_key"]] = q or "ok"
    b2 = [j for j in plan["jobs"] if j["predictor"] == "boltz2"]
    pick = b2 if all_boltz2 else [next(j for j in b2 if j["terminal_scenario"] == "tag_adaptyv_cterm_met" and j["receptor_model_id"] == "6X18_active"),
                                  next(j for j in b2 if j["terminal_scenario"] == "tag_adaptyv_cterm"), next(j for j in b2 if j["terminal_scenario"] == "met_extended" and j["chemistry_group"] == "amide"),
                                  next(j for j in b2 if j["terminal_scenario"] == "met_extended" and j["chemistry_group"] == "free" and "decoys" not in j["job_key"])]
    for j in pick:
        res["boltz2_dry_runs"].append(preflight_boltz2(j, out_root))
    res["ok"] = not res["tsv_problems"] and all(v == "ok" for v in res["af2_read_binders"].values()) and all(not r["problems"] for r in res["boltz2_dry_runs"])
    return res


# ------------------------------------------------------------------------------------------------------------------------ runs / tasks / submission


def _recipe_for(predictor: str, jobs: Sequence[Mapping[str, Any]]) -> campaign.Recipe:
    e = EXTENSION["boltz2" if predictor == "boltz2" else "af2"]
    raw = {"recipe_id": RECIPES[predictor], "stage": STAGE, "role": "evaluation", "backend": predictor,
           "resources": {"job_class": "gpu_standard", "option": PINNED_OPTION, "time": e["time"], "mem": e["mem"], "cpus": e["cpus"]},
           "command": f"echo base recipe of the {predictor} terminal-scenario control extension; per-task commands are derived\n", "expected_outputs": [],
           "params": {"extension_version": EXT_VERSION, "extension_hash": extension_hash(), "predictor": predictor, "job_keys": sorted(j["job_key"] for j in jobs)},
           "scheduling": {"max_in_flight": 12, "active": False},
           "description": f"controls_terminal_ext ({PREREG}); tasks are created and submitted by `python -m glp1r_design.controls_terminal_ext run`, never by the controller "
                          "(active: false, no file in configs/recipes)"}
    r, errs, _ = campaign.validate_recipe(raw, source="<controls_terminal_ext>")
    if r is None:
        raise ValueError("; ".join(errs))
    return r


def _task_recipe(base: campaign.Recipe, job: Mapping[str, Any], setup: C.ReceptorSetup) -> campaign.Recipe:
    cmd = C._shell_command("boltz2_predict.py" if job["predictor"] == "boltz2" else "af2_predict.py", job["command_args"])
    outs = ["boltz2/summary.json"] if job["predictor"] == "boltz2" else ["af2/predict_summary.json"]
    params = {"job_key": job["job_key"], "extension_hash": extension_hash(), "receptor_model_id": job["receptor_model_id"], "terminal_scenario": job["terminal_scenario"],
              "chemistry_group": job["chemistry_group"], "seeds": job["seeds"], "binders_tsv_sha256": job["binders_tsv_sha256"], "tsv_composed": job["tsv_composed"],
              "binders": {b["binder_id"]: json_hash(b["modelled_sequence"])[:16] for b in job["binders"]}, "receptor_setup": dataclasses.asdict(setup)}
    return dataclasses.replace(base, command=cmd, expected_outputs=outs, params=params, inputs={"receptor_cif": setup.cif})


def ext_runs() -> dict[str, campaign.RunInfo]:
    return {r.recipe_id: r for r in campaign.list_runs() if r.stage == STAGE and r.recipe_id in RECIPES.values()}


def sbatch_calls_so_far() -> int:
    """sbatch calls of the extension recorded in ledger/jobs.jsonl: one `intent` event is written before EVERY real sbatch call (a failed call counts too)."""
    n = 0
    for ev in slurm.read_events():
        if ev.get("event") == "intent" and any(str(t.get("recipe_id", "")).startswith("ctrlx_") for t in ev.get("tasks", [])):
            n += 1
    return n


def _write_task_files(tdir: Path, job: Mapping[str, Any], setup: C.ReceptorSetup) -> None:
    atomic_write_text(tdir / "binders.tsv", job["binders_tsv"])
    meta = {k: v for k, v in job.items() if k not in ("binders_tsv", "command_args")}
    atomic_write_json(tdir / "job.json", {**meta, "receptor_setup": dataclasses.asdict(setup), "extension_hash": extension_hash(), "extension_version": EXT_VERSION})


def run(*, dry_run: bool = False, only: Sequence[str] = (), predictors: Sequence[str] = ("boltz2", "af2"), now: float | None = None,
        array_concurrency: Mapping[str, int] | None = None) -> dict:
    """Create the extension runs/tasks (idempotent) and submit the tasks that are not done / not queued: ONE array per predictor (pinned placement, no probes).
    A second call after a successful submission submits nothing (the duplicate guard of slurm.submit skips open tasks). A rejected or throttled sbatch ends the
    whole call (no retry loop)."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    plan = plan_ext()
    problems = verify_plan(plan)
    report: dict[str, Any] = {"utc": utc_now_iso(), "dry_run": dry_run, "problems": problems, "tasks": [], "runs": {}, "arrays": [], "summary": plan["summary"]}
    if problems:
        report["state"] = "refused: the plan does not reproduce the registered block"
        return report
    prior = sbatch_calls_so_far()
    report["sbatch_calls_before"] = prior
    if not dry_run:
        try:                                       # close ledger entries of finished jobs first, so that a repair is judged on current facts
            report["sync_ok"] = bool(slurm.sync(now=now, cfg=cfg).ok)
        except Exception as ex:                    # noqa: BLE001  (the submit guard fails closed on an unreadable queue anyway)
            report["sync_ok"] = False
            report["sync_error"] = f"{type(ex).__name__}: {ex}"[:300]
    conc = dict(ARRAY_CONCURRENCY, **(array_concurrency or {}))
    stop = False
    for pred in predictors:
        if stop:
            break
        all_jobs = [j for j in plan["jobs"] if j["predictor"] == pred]
        jobs = [j for j in all_jobs if not only or any(o in j["job_key"] for o in only)]
        base = _recipe_for(pred, all_jobs)
        rhash = campaign.recipe_task_hash(base)
        run_info = C._find_run(base.recipe_id, rhash)
        if run_info is None and not dry_run:
            run_info = campaign.create_run(base, rhash, now)
            ctl = run_info.dir / "controls"
            ctl.mkdir(exist_ok=True)
            atomic_write_json(ctl / "plan.json", {**{k: v for k, v in plan.items() if k != "jobs"}, "jobs": [{k: v for k, v in j.items() if k != "command_args"} for j in all_jobs],
                                                  "predictor": pred, "run_id": run_info.run_id, "created_utc": utc_now_iso(), "preregistration": PREREG,
                                                  "experiment_version": EXT_VERSION})
        report["runs"][pred] = run_info.run_id if run_info else "(would be created)"
        existing = campaign.list_tasks(run_info) if run_info else {}
        by_key = {t.spec.get("params", {}).get("job_key"): t for t in existing.values()}
        to_submit: list[dict] = []
        for job in jobs:
            setup = C.ReceptorSetup(**plan["receptor_setups"][job["receptor_model_id"]])
            t = by_key.get(job["job_key"])
            entry: dict[str, Any] = {"predictor": pred, "job_key": job["job_key"], "n_binders": job["n_binders"], "task_id": job["task_id"]}
            if t is None and not dry_run:
                t = campaign.create_task(_task_recipe(base, job, setup), run_info, job["slot"], now=now, seed=job["seeds"][0])
                _write_task_files(t.dir, job, setup)
            if t is None:
                entry["state"] = "would_create"
                report["tasks"].append(entry)
                to_submit.append({"task_id": job["task_id"], "task_dir": str(paths.RUNS / "(would be created)" / job["task_id"]), "run_id": report["runs"][pred], "recipe_id": base.recipe_id,
                                  "stage": STAGE, "family": None, "backend": pred, "role": "evaluation", "attempt": 1})
                continue
            entry.update({"task_id": t.task_id, "task_dir": str(t.dir)})
            if t.task_id != job["task_id"]:
                entry["state"] = "task_id_mismatch"
                report["tasks"].append(entry)
                report["state"] = "refused: an existing task has a different id than the registered slot"
                stop = True
                continue
            if (t.dir / "binders.tsv").is_file() and sha256_file(t.dir / "binders.tsv") != job["binders_tsv_sha256"]:
                entry["state"] = "binders_tsv_changed"
                report["tasks"].append(entry)
                report["state"] = "refused: binders.tsv of an existing task differs from the registered table"
                stop = True
                continue
            if campaign.done_valid(t.dir, t.spec["signature"]):
                entry["state"] = "done"
            else:
                entry["state"] = "to_submit"
                to_submit.append({"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": base.recipe_id, "stage": STAGE, "family": None,
                                  "backend": pred, "role": "evaluation", "attempt": 1})
            report["tasks"].append(entry)
        if stop or not to_submit:
            continue
        if prior + len(report["arrays"]) + 1 > SBATCH_HARD_CAP:
            report["state"] = f"refused: the hard cap of {SBATCH_HARD_CAP} sbatch calls would be exceeded"
            break
        e = EXTENSION["boltz2" if pred == "boltz2" else "af2"]
        res = slurm.resolve_resources("gpu_standard", option=PINNED_OPTION, overrides={"time": e["time"], "mem": e["mem"], "cpus": e["cpus"]}, cfg=cfg)
        multi = len(to_submit) > 1
        try:
            sr = slurm.submit(res, tasks=to_submit, as_array=multi, array_concurrency=conc.get(pred) if multi else None, dry_run=dry_run, now=now, cfg=cfg)
        except slurm.SubmitError as ex:
            report["arrays"].append({"predictor": pred, "state": "submit_error", "error": str(ex)[:400]})
            report["state"] = "submit_error: no retry (a rejected call counts against the budget)"
            stop = True
            continue
        report["arrays"].append({"predictor": pred, "state": "dry_run" if dry_run else ("submitted" if sr.job_id else "skipped"), "job_id": sr.job_id, "array": sr.array,
                                 "n_tasks": len(sr.task_ids), "skipped": sr.skipped, "job_name": sr.job_name, "option": res.option, "partitions": list(res.partitions),
                                 "time": slurm.format_time(res.time_s), "mem_mb": res.mem_mb, "cpus": res.cpus, "sbatch_args": sr.args if dry_run else None})
        for t_ in report["tasks"]:
            if t_["task_id"] in sr.skipped:
                t_["state"] = "skipped: " + sr.skipped[t_["task_id"]]
            elif t_["task_id"] in sr.task_ids and t_["state"] in ("to_submit", "would_create"):
                t_["state"] = "dry_run" if dry_run else "submitted"
                t_["job_id"] = sr.job_id
    report["sbatch_calls_after"] = sbatch_calls_so_far()
    report.setdefault("state", "ok")
    return report


COLLECT_COMMAND = ("export PYTHONNOUSERSITE=1\nPY={py}\n\"$PY\" -m glp1r_design.controls_terminal_ext collect && echo '{{\"ok\": true}}' > collect_ok.json\n")


def _open_job_ids(task_ids: Sequence[str]) -> tuple[list[str], list[str]]:
    """(ledger job ids that are not finished, task ids without a finished result and without an open job)"""
    table = slurm.load_table()
    open_ids: list[str] = []
    idle: list[str] = []
    for tid in task_ids:
        es = table.entries_for_task(tid)
        o = [str(e.job_id) for e in es if not e.done]
        open_ids += o
        if not o:
            idle.append(tid)
    return sorted(set(open_ids)), idle


def finalize(*, dry_run: bool = False, wait_for_jobs: bool = True, now: float | None = None) -> dict:
    """Submit ONE CPU task (`collect`) after the array jobs ended (dependency afterany: a failed GPU task still lets the collect run and show the failure)."""
    now = time.time() if now is None else now
    cfg = slurm.load_config()
    runs = ext_runs()
    out: dict[str, Any] = {"dry_run": dry_run, "runs": {k: v.run_id for k, v in runs.items()}}
    if len(runs) < 2 and wait_for_jobs:
        out["state"] = "refused: the extension runs do not exist yet (run `run` first)"
        return out
    task_ids, undone = [], []
    for run_info in runs.values():
        for t in campaign.list_tasks(run_info).values():
            task_ids.append(t.task_id)
            if not campaign.done_valid(t.dir, t.spec["signature"]):
                undone.append(t.task_id)
    open_ids, idle = _open_job_ids(task_ids)
    never_submitted = [t for t in undone if t in idle]
    out.update({"n_tasks": len(task_ids), "n_open_jobs": len(open_ids), "open_job_ids": open_ids, "undone_without_open_job": never_submitted})
    if wait_for_jobs and never_submitted and not open_ids:
        out["state"] = "refused: tasks are neither done nor queued (submit/repair them first, or pass --now to collect what exists)"
        return out
    dep = ("afterany:" + ":".join(open_ids)) if (open_ids and wait_for_jobs) else None
    out["dependency"] = dep
    raw = {"recipe_id": COLLECT_RECIPE, "stage": STAGE, "role": "analysis", "backend": "analysis",
           "resources": {"job_class": "cpu_standard", "time": "06:00:00", "mem": "32G", "cpus": 8},
           "command": COLLECT_COMMAND.format(py=C._q(str(paths.ROOT / "envs/analysis/bin/python"))), "expected_outputs": ["collect_ok.json"],
           "params": {"extension_hash": extension_hash()}, "scheduling": {"max_in_flight": 1, "active": False},
           "description": "collect of controls_terminal_ext (CPU; geometry + gates, no statistics); never run by the controller"}
    r, errs, _ = campaign.validate_recipe(raw, source="<controls_terminal_ext-collect>")
    if r is None:
        raise ValueError("; ".join(errs))
    if dry_run:
        out["state"] = "dry_run"
        return out
    if sbatch_calls_so_far() + 1 > SBATCH_HARD_CAP:
        out["state"] = f"refused: the hard cap of {SBATCH_HARD_CAP} sbatch calls would be exceeded"
        return out
    rhash = campaign.recipe_task_hash(r)
    run_info = C._find_run(r.recipe_id, rhash) or campaign.create_run(r, rhash, now)
    k = len(campaign.list_tasks(run_info))
    t = campaign.create_task(r, run_info, k, now=now, seed=k)
    res = slurm.resolve_resources("cpu_standard", overrides={"time": "06:00:00", "mem": "32G", "cpus": 8}, cfg=cfg)
    try:
        sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run_info.run_id, "recipe_id": r.recipe_id, "stage": STAGE, "family": None,
                                       "backend": "analysis", "role": "analysis", "attempt": 1}], dependency=dep, now=now, cfg=cfg)
    except slurm.SubmitError as ex:
        out.update({"state": "submit_error: no retry", "error": str(ex)[:400], "task_id": t.task_id})
        return out
    out.update({"state": "submitted" if sr.job_id else "skipped", "task_id": t.task_id, "run_id": run_info.run_id, "job_id": sr.job_id, "skipped": sr.skipped})
    return out


def status() -> list[dict]:
    table = slurm.load_table()
    rows = []
    for rid, run_info in sorted(ext_runs().items()):
        for t in campaign.list_tasks(run_info).values():
            st = "done" if campaign.done_valid(t.dir, t.spec["signature"]) else ("failed" if (t.dir / "FAILED.json").exists() else "not_done")
            es = table.entries_for_task(t.task_id)
            last = es[-1] if es else None
            rows.append({"run_id": run_info.run_id, "task_id": t.task_id, "job_key": t.spec.get("params", {}).get("job_key"), "state": st,
                         "slurm_job": last.job_key if last else None, "slurm_open": (not last.done) if last else None})
    return rows


# ------------------------------------------------------------------------------------------------------------------------ geometry comparability + frozen guard


def geometry_guard() -> dict:
    """Are the frozen comparator rows still valid (same measurement code and parameters as the frozen run)? Prereg section 2."""
    from . import geometry as G

    p = G.load_params().to_dict()
    now = {"src/glp1r_design/geometry.py": _file16("src/glp1r_design/geometry.py"), "src/glp1r_design/evaluate.py": _file16("src/glp1r_design/evaluate.py"),
           "params_digest_without_criteria": json_hash({k: v for k, v in p.items() if k != "criteria"})[:16]}
    diff = {k: {"registered": GEOMETRY_GUARD[k], "now": now[k]} for k in GEOMETRY_GUARD if now[k] != GEOMETRY_GUARD[k]}
    return {"registered": GEOMETRY_GUARD, "now": now, "changed": diff, "comparators_valid": not diff,
            "criteria_now": p.get("criteria"), "criteria_registered": EXTENSION["statistics"]["criteria_values_from_geometry_yaml"],
            "params_digest_now": G.load_params().digest(), "params_digest_registered": EXTENSION["statistics"]["geometry_params_digest"]}


def verify_frozen() -> dict:
    exp = {k: {"registered": v, "now": _file16(k), "ok": _file16(k) == v} for k, v in FROZEN_EXPERIMENT_FILES.items()}
    ctx = {k: {"registered": v, "now": _file16(k), "ok": _file16(k) == v} for k, v in FROZEN_CONTEXT_FILES.items()}
    return {"experiment_hash_ok": C.experiment_hash() == FROZEN_EXPERIMENT_HASH, "experiment_hash": C.experiment_hash(), "extension_hash_ok": extension_hash() == EXTENSION_HASH,
            "frozen_files": exp, "context_files": ctx, "all_frozen_ok": all(v["ok"] for v in exp.values()) and C.experiment_hash() == FROZEN_EXPERIMENT_HASH,
            "mismatches": sorted(k for k, v in {**exp, **ctx}.items() if not v["ok"])}


def comparator_rows() -> list[dict]:
    """Frozen structures that serve as `mature` / `met_extended` comparators (1425: Boltz-2 mature of the four active models incl. the 6X18 decoys, Boltz-2 6X18
    met_extended, AF2 mature of the four active models); read from the frozen results table (read-only)."""
    import pandas as pd

    d = pd.read_csv(paths.ROOT / FROZEN_RESULTS, sep="\t", low_memory=False, dtype=str, keep_default_na=False)
    keep = d[d.receptor_model_id.isin(MODELS) & (((d.predictor == "boltz2") & d.terminal_scenario.isin(["mature", "met_extended"])) | ((d.predictor == "af2") & (d.terminal_scenario == "mature")))]
    keep = keep[~((keep.predictor == "boltz2") & (keep.terminal_scenario == "met_extended") & (keep.receptor_model_id != "6X18_active"))]
    return keep.to_dict("records")


# ------------------------------------------------------------------------------------------------------------------------ collect (gather + gates + geometry)

_AA3 = CC._AA3


def chain_gate(path: str | Path, receptor_chain: str, binder_chain: str, expected: str, receptor_len: int, *, cap: bool) -> str | None:
    """G1 (prereg section 5): the designed chain reads EXACTLY the composed scenario sequence over its WHOLE length (one trailing NH2 cap token is allowed for the
    Boltz-2 amide group and required there), and the receptor chain has the expected length. The frozen gate compared only the first L residues."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    ch = {c.name: c for c in st[0]}
    if receptor_chain not in ch or binder_chain not in ch:
        return f"chains {sorted(ch)} do not contain receptor {receptor_chain!r} / binder {binder_chain!r}"
    resn = [r.name for r in ch[binder_chain]]
    seq = "".join(_AA3.get(n, "X") for n in resn)
    if cap:
        if not (len(resn) == len(expected) + 1 and resn[-1] == "NH2" and seq[:-1] == expected):
            return f"chain {binder_chain} reads {seq[:30]!r}..{seq[-8:]!r} (len {len(seq)}), expected the composed {expected[:20]!r}..{expected[-8:]!r} (len {len(expected)}) + one NH2 cap token"
    elif seq != expected:
        return f"chain {binder_chain} reads {seq[:30]!r}..{seq[-8:]!r} (len {len(seq)}), expected the composed {expected[:20]!r}..{expected[-8:]!r} (len {len(expected)})"
    if len(ch[receptor_chain]) != receptor_len:
        return f"receptor chain {receptor_chain} has {len(ch[receptor_chain])} residues, expected {receptor_len}"
    return None


def _receptor_len(setup: C.ReceptorSetup) -> int:
    if setup.explicit_seq:
        return len(setup.explicit_seq)
    a, b = setup.label_range.split("-")
    return int(b) - int(a) + 1


def _ext_idcols(run, t, job, setup, b, predictor: str) -> dict:
    row = CC._idcols(run, t, job, setup, setup.state, job["terminal_scenario"], b, predictor)
    row.update({"job_key": job["job_key"], "modelled_sequence": b["modelled_sequence"], "modelled_length": len(b["modelled_sequence"]), "n_added_expected": b["n_added_expected"],
                "has_cap_token": bool(predictor == "boltz2" and job["chemistry_group"] == "amide"), "extension_version": EXT_VERSION})
    return row


def _boltz_row_ext(run, t, job, setup, b, sd, m, rj, rec_len, fails) -> dict | None:
    sp = (m.get("files") or {}).get("structure")
    base = {"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd}
    if not sp or not Path(sp).is_file() or Path(sp).stat().st_size == 0:
        fails.append({**base, "reason": "structure_missing_or_empty", "detail": str(sp)})
        return None
    cap = job["chemistry_group"] == "amide"
    err = chain_gate(sp, "A", "B", b["modelled_sequence"], rec_len, cap=cap)
    if err:
        fails.append({**base, "reason": "chain_mapping_error", "detail": err})
        return None
    rank = int(m.get("rank", 0))
    scen = job["terminal_scenario"]
    pid = f"{b['binder_id']}__boltz2__{job['receptor_model_id']}__{scen}__receptor_template_only__s{sd}__m{rank}"
    rm = m.get("receptor_ca_rmsd_to_template") or {}
    valid_rmsd = setup.explicit_seq is None
    g, n = CC._get, CC._num
    return {**_ext_idcols(run, t, job, setup, b, "boltz2"), "prediction_id": pid, "replicate": f"s{sd}", "seed": sd, "sample": rank, "rank": rank, "structure_path": sp,
            "design_first_residue": b["design_first_residue"], "design_last_residue": b["design_last_residue"], "receptor_chain": "A", "designed_chain": "B",
            "pred_iptm": n(m.get("iptm")), "pred_protein_iptm": n(m.get("protein_iptm")), "pred_ptm": n(m.get("ptm")), "pred_complex_plddt": n(m.get("complex_plddt")),
            "pred_complex_iplddt": n(m.get("complex_iplddt")), "pred_confidence_score": n(m.get("confidence_score")), "pred_ipsae_min": n(g(m, "interface", "ipsae_min")),
            "pred_ipsae_b2r": n(g(m, "interface", "ipsae_binder_to_receptor")), "pred_ipsae_r2b": n(g(m, "interface", "ipsae_receptor_to_binder")),
            "pred_ipae_b2r_mean": n(g(m, "interface", "binder_to_receptor", "mean")), "pred_ipae_b2r_min": n(g(m, "interface", "binder_to_receptor", "min")),
            "pred_ipae_r2b_mean": n(g(m, "interface", "receptor_to_binder", "mean")), "pred_ipae_r2b_min": n(g(m, "interface", "receptor_to_binder", "min")),
            "pred_contact_pae_mean": CC._mean([n(g(m, "interface", "contact_pae", "mean_src_to_tgt")), n(g(m, "interface", "contact_pae", "mean_tgt_to_src"))]),
            "pred_plddt_binder": n(g(m, "per_chain_plddt_mean", "B")), "pred_plddt_receptor": n(g(m, "per_chain_plddt_mean", "A")),
            "pred_receptor_rmsd_template_A": n(rm.get("rmsd_A")) if valid_rmsd else None, "pred_receptor_rmsd_valid": valid_rmsd}


def _af2_row_ext(run, t, job, setup, b, rj, rec_len, fails) -> dict | None:
    scen = job["terminal_scenario"]
    tag = f"{b['binder_id']}__{rj['model']}__s{rj.get('seed', 0)}"
    sp = Path(t.dir / "af2" / "raw" / f"{tag}.cif")
    base = {"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "model": rj.get("model")}
    if not sp.is_file() or sp.stat().st_size == 0:
        fails.append({**base, "reason": "structure_missing_or_empty", "detail": str(sp)})
        return None
    err = chain_gate(sp, "A", "B", b["modelled_sequence"], rec_len, cap=False)
    if err:
        fails.append({**base, "reason": "chain_mapping_error", "detail": err})
        return None
    mdl = rj["model"]
    pid = f"{b['binder_id']}__af2_multimer_v3__{job['receptor_model_id']}__{scen}__receptor_template_only__{mdl}__s{rj.get('seed', 0)}"
    g, n = CC._get, CC._num
    return {**_ext_idcols(run, t, job, setup, b, "af2"), "prediction_id": pid, "replicate": mdl, "seed": rj.get("seed", 0), "sample": 0, "rank": 0, "structure_path": str(sp),
            "design_first_residue": b["design_first_residue"], "design_last_residue": b["design_last_residue"], "receptor_chain": "A", "designed_chain": "B",
            "pred_iptm": n(rj.get("iptm")), "pred_ptm": n(rj.get("ptm")), "pred_ipsae_min": n(rj.get("ipsae_min")), "pred_ipsae_b2r": n(rj.get("ipsae_binder_to_receptor")),
            "pred_ipsae_r2b": n(rj.get("ipsae_receptor_to_binder")), "pred_ipae_b2r_mean": n(g(rj, "interface_pae_binder_to_receptor", "mean")),
            "pred_ipae_b2r_min": n(g(rj, "interface_pae_binder_to_receptor", "min")), "pred_ipae_r2b_mean": n(g(rj, "interface_pae_receptor_to_binder", "mean")),
            "pred_ipae_r2b_min": n(g(rj, "interface_pae_receptor_to_binder", "min")), "pred_plddt_binder": n(rj.get("plddt_mean_binder")),
            "pred_plddt_receptor": n(rj.get("plddt_mean_receptor")), "pred_receptor_rmsd_template_A": n(rj.get("receptor_ca_rmsd_to_template")), "pred_receptor_rmsd_valid": True}


def gather_ext(run: campaign.RunInfo, predictor: str) -> tuple[list[dict], list[dict]]:
    """(rows, failures) of all tasks of one extension run. Rows exist only for parsed, existing, non-empty structures that pass the whole-chain gate G1."""
    rows: list[dict] = []
    fails: list[dict] = []
    for t in campaign.list_tasks(run).values():
        jf = t.dir / "job.json"
        if not jf.exists():
            fails.append({"run_id": run.run_id, "task_id": t.task_id, "reason": "job.json missing", "detail": ""})
            continue
        job = read_json(jf)
        setup = C.ReceptorSetup(**job["receptor_setup"])
        rec_len = _receptor_len(setup)
        done = campaign.done_valid(t.dir, t.spec["signature"])
        if not done:
            ff = t.dir / "FAILED.json"
            fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "reason": "task_failed" if ff.exists() else "task_not_done",
                          "detail": (json.dumps({k: read_json(ff).get(k) for k in ("exit_code", "fail_class", "reason")}) if ff.exists() else "no DONE.json")[:400]})
        for b in job["binders"]:
            if predictor == "boltz2":
                items = []
                for sd in job["seeds"]:
                    rf = t.dir / "boltz2" / f"seed_{sd}" / "results" / f"{b['binder_id']}.json"
                    if not (rf.exists() and (t.dir / "boltz2" / f"seed_{sd}" / "DONE.json").exists()):
                        if done:
                            fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd, "reason": "result_missing", "detail": str(rf)})
                        continue
                    rj = read_json(rf)
                    if rj.get("status") != "ok":
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd, "reason": "prediction_failed",
                                      "detail": str(rj.get("reason") or rj.get("status"))[:300]})
                        continue
                    if rj.get("binder_sequence_modelled") not in (None, b["modelled_sequence"]):     # what the script says it modelled (cap token excluded) must be the composed chain
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd, "reason": "chain_mapping_error",
                                      "detail": f"result json binder_sequence_modelled (len {len(rj['binder_sequence_modelled'])}) is not the composed scenario sequence (len {len(b['modelled_sequence'])})"})
                        continue
                    nexp = C.EXPERIMENT["boltz2"]["diffusion_samples"]
                    if len(rj["models"]) != nexp:      # samples that exist are used; the gap is recorded (frozen mechanical entry 10)
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "seed": sd, "reason": "incomplete_samples",
                                      "detail": f"{len(rj['models'])} of {nexp} diffusion samples present (rows kept)"})
                    items += [(sd, m, rj) for m in rj["models"]]
                for sd, m, rj in items:
                    r = _boltz_row_ext(run, t, job, setup, b, sd, m, rj, rec_len, fails)
                    if r:
                        rows.append(r)
            else:
                resdir = t.dir / "af2" / "results"
                files = sorted(resdir.glob(f"{b['binder_id']}__model_*__s*.json")) if resdir.is_dir() else []
                for rf in files:
                    rj = read_json(rf)
                    if rj.get("status") != "ok":
                        fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "model": rj.get("model"),
                                      "reason": "prediction_failed", "detail": str(rj.get("reason") or rj.get("status"))[:300]})
                        continue
                    r = _af2_row_ext(run, t, job, setup, b, rj, rec_len, fails)
                    if r:
                        rows.append(r)
                if done and not files:
                    fails.append({"run_id": run.run_id, "task_id": t.task_id, "job_key": job["job_key"], "binder_id": b["binder_id"], "reason": "result_missing", "detail": "no AF2 result json"})
    return rows, fails


EXT_ID_COLS = CC.ID_COLS + ["job_key", "modelled_sequence", "modelled_length", "n_added_expected", "has_cap_token", "extension_version"]


def apply_gates(merged):
    """Add the gate columns to the merged per-structure table (prereg section 5). G1 (chain) already holds for every row. G2 = mask gate: the number of added
    residues measured by the geometry code equals what the scenario adds (+1 NH2 cap token of the Boltz-2 amide group), the number of designed residues equals
    the control length, AND the design span handed to the geometry code is the registered one (residues 2..L+1 with a leading Met, 1..L otherwise): counts alone
    cannot see a span shifted by the Met offset. A numbering identity < 0.90 only flags (G3). Returns (table, list of failure rows for G2)."""
    import numpy as np
    import pandas as pd

    d = merged.copy()
    nan = pd.Series(np.nan, index=d.index)
    exp_tag = d["n_added_expected"].astype(float) + d["has_cap_token"].astype(bool).astype(float)
    tag = d["geom_n_tag_residues"].astype(float) if "geom_n_tag_residues" in d else nan
    des = d["geom_n_design_residues"].astype(float) if "geom_n_design_residues" in d else nan
    has_geom = tag.notna() & des.notna()
    d["gate_g1_chain"] = True
    met = d["terminal_scenario"].isin(["met_extended", "tag_adaptyv_cterm_met"])
    exp_first = met.astype(int) + 1
    span_ok = (d["design_first_residue"].astype(float) == exp_first) & (d["design_last_residue"].astype(float) == exp_first + d["binder_length"].astype(float) - 1)
    d["gate_g2_mask"] = ((tag == exp_tag) & (des == d["binder_length"].astype(float)) & span_ok & has_geom).fillna(False).astype(bool)
    ident = d["geom_numbering_identity"].astype(float) if "geom_numbering_identity" in d else nan
    d["flag_numbering_identity_low"] = (ident < 0.90).fillna(True).astype(bool)
    d["gate_pass"] = (d["gate_g1_chain"] & d["gate_g2_mask"]).astype(bool)
    fails = [{"run_id": r.run_id, "task_id": r.task_id, "job_key": r.job_key, "binder_id": r.binder_id, "prediction_id": r.prediction_id, "reason": GATE_G2_FAIL,
              "detail": f"geom_n_tag_residues={r.geom_n_tag_residues} (expected {int(r.n_added_expected) + int(bool(r.has_cap_token))}), geom_n_design_residues={r.geom_n_design_residues} "
                        f"(expected {r.binder_length}), design span {r.design_first_residue}-{r.design_last_residue} (scenario {r.terminal_scenario})"} for r in d[has_geom & ~d["gate_g2_mask"]].itertuples()]       # rows without any geometry are listed by the geometry failures instead
    return d, fails


def condition_qc(plan_jobs: Sequence[Mapping[str, Any]], table, gather_fails: Sequence[Mapping[str, Any]]):
    """One row per condition (predictor, receptor model, scenario): planned vs obtained structures, positives, completeness (G4), template-following (G3)."""
    import numpy as np
    import pandas as pd

    samples = C.EXPERIMENT["boltz2"]["diffusion_samples"]
    rows = []
    cond: dict[tuple, dict] = {}
    for j in plan_jobs:
        k = (j["predictor"], j["receptor_model_id"], j["terminal_scenario"])
        c = cond.setdefault(k, {"planned": 0, "planned_pos": 0, "decoy_only": True})
        per = len(j["seeds"]) * samples if j["predictor"] == "boltz2" else len(C.EXPERIMENT["af2"]["models"])
        c["planned"] += len(j["binders"]) * per
        c["planned_pos"] += sum(1 for b in j["binders"] if b.get("functional_class") == "full_agonist") * per
        c["decoy_only"] = c["decoy_only"] and all(b["kind"] == "decoy" for b in j["binders"])
    for (pred, model, scen), c in sorted(cond.items()):
        sub = table[(table.predictor == pred) & (table.receptor_model_id == model) & (table.terminal_scenario == scen)] if len(table) else table
        ok = sub[sub["gate_pass"]] if len(sub) else sub
        pos = ok[ok.functional_class == "full_agonist"] if len(ok) else ok
        med = float(np.nanmedian(ok["geom_align_rmsd_A"].astype(float))) if len(ok) else None
        comp = (len(pos) / c["planned_pos"]) if c["planned_pos"] else None
        rows.append({"predictor": pred, "receptor_model_id": model, "terminal_scenario": scen, "n_planned_structures": c["planned"], "n_planned_positive_structures": c["planned_pos"],
                     "n_structures": int(len(sub)), "n_gate_pass": int(len(ok)), "n_positive_gate_pass": int(len(pos)),
                     "positive_completeness": (round(comp, 4) if comp is not None else None), "incomplete": (comp is not None and comp < MIN_POSITIVE_COMPLETENESS),
                     "median_align_rmsd_A": med, "template_followed": (med is not None and med <= TEMPLATE_FOLLOW_MAX_RMSD_A),
                     "n_numbering_identity_low": int(ok["flag_numbering_identity_low"].sum()) if len(ok) else 0,
                     "note": ("decoys only; the frozen controls of this condition (Boltz-2 6X18 met_extended) are the comparator and are not re-run" if c["decoy_only"] and c["planned_pos"] == 0 else "")})
    return pd.DataFrame(rows)


def collect(*, remeasure: bool | None = None) -> dict:
    """Gather the extension predictions, run the shared geometry code path, apply the gates. Writes ONLY under runs/<extension Boltz-2 run>/controls/."""
    import pandas as pd

    runs = ext_runs()
    if "ctrlx_boltz2" not in runs:
        raise SystemExit("no extension runs found: run `python -m glp1r_design.controls_terminal_ext run` first")
    out = CC.controls_dir(runs["ctrlx_boltz2"])
    plan_jobs: list[dict] = []
    rows: list[dict] = []
    fails: list[dict] = []
    for rid, run_info in sorted(runs.items()):
        plan_jobs += read_json(run_info.dir / "controls" / "plan.json")["jobs"]
        r_, f_ = gather_ext(run_info, "boltz2" if rid == "ctrlx_boltz2" else "af2")
        rows += r_
        fails += f_
    cols = EXT_ID_COLS + ["receptor_chain", "designed_chain", "design_first_residue", "design_last_residue"] + CC.PRED_COLS
    CC.write_tsv(out / "predictions_index.tsv", rows, cols)
    geom_dirs = CC.run_prediction_geometry(rows, out) if rows else {}
    merged, _g = CC.merge_structures(rows, geom_dirs)
    g2: list[dict] = []
    if len(merged):
        merged, g2 = apply_gates(merged)
        merged.to_csv(out / "results_structures.tsv", sep="\t", index=False)
    gf = CC.geometry_failures(geom_dirs)
    qc = condition_qc(plan_jobs, merged if len(merged) else pd.DataFrame(), fails)
    qc.to_csv(out / "conditions_qc.tsv", sep="\t", index=False)
    guard = geometry_guard()
    do_re = (not guard["comparators_valid"]) if remeasure is None else remeasure
    re_info: dict[str, Any] = {"performed": False}
    if do_re:
        crow = comparator_rows()
        re_out = out / "comparator_remeasured"
        re_out.mkdir(exist_ok=True)
        cdirs = CC.run_prediction_geometry(crow, re_out) if crow else {}
        cm, _ = CC.merge_structures(crow, cdirs)
        if len(cm):
            cm.to_csv(re_out / "comparator_results_structures.tsv", sep="\t", index=False)
        re_info = {"performed": True, "n_rows": len(crow), "strata": sorted(cdirs), "reason": ("geometry guard changed: " + ", ".join(guard["changed"])) if guard["changed"] else "forced"}
    n_nogeom = int(merged["geom_reference_model_id"].isna().sum()) if len(merged) and "geom_reference_model_id" in merged else 0
    all_fail = fails + g2 + [{"stage": "geometry", **x} for x in gf]
    CC.write_tsv(out / "failures.tsv", all_fail, sorted({k for r in all_fail for k in r} | {"reason"}))
    summary = {"utc": utc_now_iso(), "extension_version": EXT_VERSION, "extension_hash": extension_hash(), "frozen_experiment_hash": C.experiment_hash(),
               "run_ids": {k: v.run_id for k, v in runs.items()}, "n_structures": len(rows), "n_gate_pass": int(merged["gate_pass"].sum()) if len(merged) else 0,
               "n_failures_gather": len(fails), "n_failures_mask_gate": len(g2), "n_failures_geometry": len(gf), "n_without_geometry": n_nogeom,
               "geometry_strata": sorted(geom_dirs), "geometry_guard": guard, "comparator_remeasure": re_info, "n_conditions_incomplete": int(qc["incomplete"].sum()) if len(qc) else 0,
               "module_sha256": sha256_file(Path(__file__)), "preregistration": PREREG,
               "note": "no statistic is computed here; gate columns gate_pass/gate_g2_mask/flag_numbering_identity_low and conditions_qc.tsv are inputs of the analysis stage"}
    atomic_write_json(out / "collect_summary.json", summary)
    return summary


# ------------------------------------------------------------------------------------------------------------------------ CLI


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=1, default=str))


def _cmd_plan(a: argparse.Namespace) -> int:
    plan = plan_ext()
    problems = [] if a.no_verify else verify_plan(plan)
    if a.json:
        _print({**{k: v for k, v in plan.items() if k not in ("jobs", "decoys")}, "problems": problems,
                "jobs": [{k: v for k, v in j.items() if k not in ("binders", "binders_tsv", "command_args")} for j in plan["jobs"]]})
        return 1 if problems else 0
    print(f"{EXT_VERSION} {plan['extension_hash'][:12]} extends controls_benchmark/v1 {plan['frozen_experiment_hash'][:12]}: {len(plan['jobs'])} GPU tasks")
    print(f"{'slot':>4} {'task_id':<22} {'job_key':<56} {'bind':>4} {'struct':>6} {'min':>5} {'chain_len':>9} {'tsv12':<13} args12")
    for j in plan["jobs"]:
        print(f"{j['slot']:>4} {j['task_id']:<22} {j['job_key']:<56} {j['n_binders']:>4} {j['n_structures']:>6} {j['est_wall_s'] / 60:>5.0f} "
              f"{j['modelled_chain_length_range'][0]}-{j['modelled_chain_length_range'][1]:<5} {j['binders_tsv_sha256'][:12]:<13} {j['command_args_sha256'][:12]}")
    print(json.dumps(plan["summary"]))
    print("VERIFIED against the registered block (job keys, binders.tsv hashes, command hashes, composition, spans)" if not problems and not a.no_verify else
          ("NOT verified" if a.no_verify else "PROBLEMS:\n  " + "\n  ".join(problems)))
    return 1 if problems else 0


def _cmd_preflight(a: argparse.Namespace) -> int:
    plan = plan_ext()
    res = preflight(plan, all_boltz2=a.all)
    _print(res)
    return 0 if res["ok"] else 1


def _cmd_run(a: argparse.Namespace) -> int:
    rep = run(dry_run=a.dry_run, only=a.only or ())
    _print(rep)
    bad = any(x.get("state") == "submit_error" for x in rep["arrays"]) or rep["state"] not in ("ok",)
    return 1 if bad else 0


def _cmd_finalize(a: argparse.Namespace) -> int:
    rep = finalize(dry_run=a.dry_run, wait_for_jobs=not a.now)
    _print(rep)
    return 0 if str(rep.get("state", "")).startswith(("submitted", "dry_run")) else 1


def _cmd_status(a: argparse.Namespace) -> int:
    rows = status()
    if a.json:
        _print(rows)
    else:
        for r in rows:
            print("\t".join(str(r[k]) for k in ("run_id", "task_id", "state", "slurm_job", "slurm_open", "job_key")))
    return 0


def _cmd_collect(a: argparse.Namespace) -> int:
    _print(collect(remeasure=True if a.remeasure_comparators else None))
    return 0


def _cmd_verify_frozen(a: argparse.Namespace) -> int:
    rep = verify_frozen()
    _print(rep)
    return 0 if rep["all_frozen_ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.controls_terminal_ext", description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("plan")
    q.add_argument("--json", action="store_true")
    q.add_argument("--no-verify", action="store_true")
    q.set_defaults(func=_cmd_plan)
    q = sp.add_parser("preflight")
    q.add_argument("--all", action="store_true", help="dry-run all 15 Boltz-2 jobs (default: one tag job per scenario + one met_extended job per chemistry group)")
    q.set_defaults(func=_cmd_preflight)
    q = sp.add_parser("run")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--only", nargs="*", help="substring(s) of job keys (repairs)")
    q.set_defaults(func=_cmd_run)
    q = sp.add_parser("finalize")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--now", action="store_true", help="do not wait for open jobs")
    q.set_defaults(func=_cmd_finalize)
    q = sp.add_parser("status")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=_cmd_status)
    q = sp.add_parser("collect")
    q.add_argument("--remeasure-comparators", action="store_true", help="re-measure the 1425 frozen comparator structures even if the geometry guard holds")
    q.set_defaults(func=_cmd_collect)
    q = sp.add_parser("verify-frozen")
    q.set_defaults(func=_cmd_verify_frozen)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
