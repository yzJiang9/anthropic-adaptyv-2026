"""`glp1r campaign ...` -- resumable, single-writer controller for the GLP1R campaign.

Everything the controller needs lives on disk (recipes in configs/recipes, runs/<run_id>/tasks/<task_id>, ledger/jobs.jsonl,
reports/campaign_decisions.jsonl), so the controller can die and be restarted (it is meant to run as a Slurm job:
slurm/campaign_controller.sbatch) without losing or duplicating work.

  tick        one idempotent, lock-protected pass: sync jobs -> derive every task's state -> run collectors for finished tasks ->
              create new tasks and (re)submit according to the retry policy, stage gates, freeze and limit semantics -> write status
  loop        tick repeatedly
  status      reports/campaign_status.md
  decide      append a decision record to reports/campaign_decisions.jsonl (the only writer of that ledger)
  freeze-check  generation-freeze time, time to the deadline, exit status 10 = frozen, 11 = past the deadline

State transitions:
  * campaign limits that are null/absent/"disabled" mean NO LIMIT; null is never coerced to zero; an unreadable accounting source
    never turns an uncapped setting into a zero budget and never stops the campaign;
  * a recorded successful pilot decision (stage pilot, decision advance) unlocks production -- no approval flag is needed
    (configs/campaign.yaml require_approval_to_scale is honoured only if somebody sets it true);
  * a failed job is a failure, never a biological non-binder; input_error / execution_error are never retried blindly.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import importlib
import json
import math
import os
import re
import shlex
import signal as _signal
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import paths, slurm
from .common import (append_jsonl, atomic_write_json, atomic_write_text, code_fingerprint, get_logger, is_done, json_hash, load_yaml,
                     path_hash, read_json, read_jsonl, sha256_file, utc_now_iso)

log = get_logger("glp1r.campaign")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_LOCKED = 3
EXIT_FROZEN = 10
EXIT_PAST_DEADLINE = 11

ROLES = ("generation", "evaluation", "analysis", "infrastructure")
SEED_POLICIES = ("sequential", "hash", "list")
SUBMIT_MODES = ("array", "single")
DOC_KEYS = {"description", "hypothesis", "measurement", "notes"}
RECIPE_KEYS = {"recipe_id", "family", "backend", "stage", "role", "n_tasks_target", "designs_per_task", "seeds", "resources", "env", "command",
               "prepare_command", "inputs", "expected_outputs", "params", "collector", "scheduling"} | DOC_KEYS
RESERVED_ENV_PREFIXES = ("SLURM_", "SBATCH_", "TASK_", "GLP1R_")
ALLOWED_PLACEHOLDERS = ("run_id", "task_id", "recipe_id", "family", "backend", "stage", "seed", "k", "task_dir", "designs_per_task", "root",
                        "params", "inputs")
RECIPE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")
DECISIONS_FILE = "campaign_decisions.jsonl"
STATE_FILE = "campaign_state.json"

# ======================================================================================================== campaign.yaml semantics


def campaign_config_path() -> Path:
    return paths.CONFIGS / "campaign.yaml"


def load_campaign_config() -> dict:
    p = campaign_config_path()
    if not p.exists():
        return {}
    return load_yaml(p) or {}


_NULL_WORDS = {"", "null", "none", "unlimited", "disabled", "off", "no", "false", "~"}


def parse_limit(value: Any, name: str = "limit", warnings: list[str] | None = None) -> float | None:
    """A campaign limit. None / absent / 'null' / 'unlimited' / 'disabled' / false -> None (NO limit).
    A non-negative number -> that number (an explicit 0 is a real zero and blocks; null is never zero).
    Malformed values are reported and treated as no limit: the user's authorisation is uncapped, and a typo must not
    silently stop the campaign."""
    def warn(msg: str) -> None:
        if warnings is not None:
            warnings.append(f"{name}: {msg}")

    if value is None:
        return None
    if isinstance(value, bool):
        if value:
            warn("boolean true is not a limit; treated as no limit")
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if value < 0:
            warn(f"negative value {value} is not a limit; treated as no limit")
            return None
        return float(value)
    if isinstance(value, str):
        t = value.strip().lower()
        if t in _NULL_WORDS:
            return None
        try:
            return parse_limit(float(t), name, warnings)
        except ValueError:
            warn(f"unparsable value {value!r}; treated as no limit")
            return None
    warn(f"unsupported type {type(value).__name__}; treated as no limit")
    return None


@dataclasses.dataclass
class Limits:
    gpu_hours: float | None
    gpus: float | None
    candidates: float | None
    require_approval_to_scale: bool
    warnings: list[str]


def effective_limits(camp: Mapping[str, Any] | None = None) -> Limits:
    camp = load_campaign_config() if camp is None else camp
    c = camp.get("campaign", {}) if isinstance(camp, Mapping) else {}
    w: list[str] = []
    return Limits(gpu_hours=parse_limit(c.get("gpu_hour_limit"), "gpu_hour_limit", w), gpus=parse_limit(c.get("gpu_count_limit"), "gpu_count_limit", w),
                  candidates=parse_limit(c.get("generated_candidate_limit"), "generated_candidate_limit", w),
                  require_approval_to_scale=c.get("require_approval_to_scale") is True, warnings=w)


# ======================================================================================================== decisions / gates / freeze


def decisions_path() -> Path:
    return paths.REPORTS / DECISIONS_FILE


def read_decisions() -> list[dict]:
    p = decisions_path()
    out: list[dict] = []
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def _norm_verb(d: Mapping[str, Any]) -> str:
    return str(d.get("decision", "")).strip().lower().replace(" ", "_")


@dataclasses.dataclass
class GateState:
    """Latest-wins evaluation of the decision ledger, per (stage, scope); scope = recipe_id > family > '*' (global)."""
    advance: dict[tuple[str, str], bool] = dataclasses.field(default_factory=dict)
    approve: dict[tuple[str, str], bool] = dataclasses.field(default_factory=dict)
    retired: dict[str, bool] = dataclasses.field(default_factory=dict)
    freeze_override: dict | None = None
    n_decisions: int = 0

    def _scoped(self, table: Mapping, stage: str, recipe_id: str, family: str | None) -> bool | None:
        for scope in (recipe_id, family, "*"):
            if scope is None:
                continue
            v = table.get((stage, scope))
            if v is not None:
                return v
        return None

    def is_advanced(self, stage: str, recipe_id: str, family: str | None) -> bool:
        return bool(self._scoped(self.advance, stage, recipe_id, family))

    def is_approved(self, stage: str, recipe_id: str, family: str | None) -> bool:
        return bool(self._scoped(self.approve, stage, recipe_id, family))

    def is_retired(self, recipe_id: str, family: str | None) -> bool:
        for scope in (recipe_id, family):
            if scope is not None and scope in self.retired:
                return self.retired[scope]
        return False


def evaluate_decisions(decisions: Iterable[Mapping[str, Any]]) -> GateState:
    gs = GateState()
    for d in decisions:
        gs.n_decisions += 1
        verb = _norm_verb(d)
        stage = str(d.get("stage", "")).strip().lower()
        scope = d.get("recipe_id") or d.get("family") or "*"
        if verb == "advance":
            gs.advance[(stage, scope)] = True
        elif verb == "hold":
            gs.advance[(stage, scope)] = False
        elif verb == "approve_scale":
            gs.approve[(stage, scope)] = True
        elif verb == "retire" and scope != "*":
            gs.retired[scope] = True
        elif verb == "resume" and scope != "*":
            gs.retired[scope] = False
        elif verb == "set_generation_freeze":
            det = d.get("detail") or {}
            if isinstance(det, Mapping) and det.get("generation_freeze_utc"):
                gs.freeze_override = {"utc": det["generation_freeze_utc"], "decided_utc": d.get("utc"), "rationale": d.get("rationale")}
    return gs


def _parse_dt(text: Any) -> _dt.datetime | None:
    if not text:
        return None
    try:
        t = _dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=_dt.timezone.utc)
    return t.astimezone(_dt.timezone.utc)


def deadline_info(now: float, camp: Mapping[str, Any], gs: GateState | None = None) -> dict:
    """Deadline, current generation-freeze time (config, or a logged `set_generation_freeze` decision), time left."""
    dl = _parse_dt((camp.get("deadline") or {}).get("utc"))
    hours = (camp.get("campaign") or {}).get("generation_freeze_hours_before_deadline", 24)
    cfg_freeze = _parse_dt((camp.get("deadline") or {}).get("generation_freeze_utc"))
    if cfg_freeze is None and dl is not None:
        cfg_freeze = dl - _dt.timedelta(hours=float(hours))
    warn: list[str] = []
    if dl is not None and cfg_freeze is not None and (camp.get("deadline") or {}).get("generation_freeze_utc") and hours is not None:
        calc = dl - _dt.timedelta(hours=float(hours))
        if abs((calc - cfg_freeze).total_seconds()) > 60:
            warn.append(f"configs/campaign.yaml: generation_freeze_utc {cfg_freeze.isoformat()} != deadline - {hours} h = {calc.isoformat()}")
    freeze, source = cfg_freeze, "configs/campaign.yaml"
    if gs is not None and gs.freeze_override:
        t = _parse_dt(gs.freeze_override["utc"])
        if t is not None:
            freeze, source = t, f"decision {gs.freeze_override.get('decided_utc')}"
    nowdt = _dt.datetime.fromtimestamp(now, _dt.timezone.utc)
    return {"now_utc": nowdt.strftime("%Y-%m-%dT%H:%M:%SZ"), "deadline_utc": dl.strftime("%Y-%m-%dT%H:%M:%SZ") if dl else None,
            "freeze_utc": freeze.strftime("%Y-%m-%dT%H:%M:%SZ") if freeze else None, "freeze_source": source if freeze else None,
            "config_freeze_utc": cfg_freeze.strftime("%Y-%m-%dT%H:%M:%SZ") if cfg_freeze else None,
            "hours_to_deadline": None if dl is None else round((dl - nowdt).total_seconds() / 3600.0, 3),
            "hours_to_freeze": None if freeze is None else round((freeze - nowdt).total_seconds() / 3600.0, 3),
            "past_deadline": bool(dl is not None and nowdt >= dl), "frozen": bool(freeze is not None and nowdt >= freeze), "warnings": warn}


# ======================================================================================================== recipes


_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_]\w*(?:\.\w+|\[\w+\])*)(?:\s*\|\s*(raw))?\s*\}\}")


def render_template(template: str, ctx: Mapping[str, Any]) -> str:
    """Substitute `{{ name }}` placeholders in a command template. Every substituted value is shell-quoted (a parameter can never
    inject shell syntax); `{{ name | raw }}` inserts text unquoted. Ordinary braces (`${VAR}`, JSON, Python dicts) are left alone.
    Names: run_id task_id recipe_id family backend stage seed k task_dir designs_per_task root, and params.<key> / inputs.<name>.
    An unknown name raises KeyError (caught by the recipe validator, never at job time)."""
    def lookup(expr: str) -> Any:
        m = re.match(r"([A-Za-z_]\w*)(.*)$", expr)
        root, rest = m.group(1), m.group(2)
        if root not in ALLOWED_PLACEHOLDERS:
            raise KeyError(f"unknown placeholder {root!r}; allowed: {ALLOWED_PLACEHOLDERS}")
        val: Any = ctx[root]
        for seg in re.findall(r"\.(\w+)|\[(\w+)\]", rest):
            key = seg[0] or seg[1]
            if isinstance(val, Mapping):
                if key not in val:
                    raise KeyError(f"{expr!r}: no key {key!r} in {root}")
                val = val[key]
            else:
                raise KeyError(f"{expr!r}: {root} has no sub-keys")
        return val

    def sub(m: re.Match) -> str:
        v = lookup(m.group(1))
        return str(v) if m.group(2) == "raw" else shlex.quote(str(v))

    return _PLACEHOLDER_RE.sub(sub, template)


@dataclasses.dataclass
class Recipe:
    recipe_id: str
    family: str | None
    backend: str
    stage: str
    role: str
    n_tasks_target: int | None
    designs_per_task: int | None
    seeds: dict
    resources: dict
    env: dict
    command: str
    prepare_command: str | None
    inputs: dict
    expected_outputs: list
    params: dict
    collector: str | None
    scheduling: dict
    raw: dict
    source: str = ""

    def max_in_flight(self, cfg: Mapping) -> int:
        v = self.scheduling.get("max_in_flight")
        return int(v) if v is not None else int(cfg["controller"]["default_max_in_flight"])

    @property
    def active(self) -> bool:
        return bool(self.scheduling.get("active", True))


def recipes_dir() -> Path:
    return paths.CONFIGS / "recipes"


def _closest(word: str, options: Iterable[str]) -> str | None:
    import difflib

    m = difflib.get_close_matches(word, list(options), n=1, cutoff=0.7)
    return m[0] if m else None


def validate_recipe(raw: Any, *, cfg: Mapping | None = None, source: str = "<recipe>", lenient: bool = False) -> tuple[Recipe | None, list[str], list[str]]:
    """Returns (recipe or None, errors, warnings). A recipe with errors is never run. No scientific parameter is checked here:
    `params` is opaque to the controller (hashed into task signatures and passed to the command through the template)."""
    cfg = cfg or slurm.load_config()
    errs: list[str] = []
    warns: list[str] = []
    if not isinstance(raw, Mapping):
        return None, [f"{source}: recipe must be a mapping"], warns
    stages = cfg["stages"]["order"]
    families = set(cfg["stages"]["known_families"])
    xprefix = cfg["stages"]["family_prefix_exploratory"]
    for k in raw:
        if k in RECIPE_KEYS or str(k).startswith("x_"):
            continue
        hint = _closest(str(k), RECIPE_KEYS)
        msg = f"unknown key {k!r}" + (f" (did you mean {hint!r}?)" if hint else " (put free-form parameters under `params:`; extension keys start with x_)")
        (warns if lenient else errs).append(msg)
    rid = raw.get("recipe_id")
    if not isinstance(rid, str) or not RECIPE_ID_RE.match(rid):
        errs.append("recipe_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,62}")
        rid = None
    stem = Path(source).stem
    if rid and source != "<recipe>" and stem != rid:
        warns.append(f"recipe_id {rid!r} differs from the file name {stem!r}")
    stage = raw.get("stage")
    if stage not in stages:
        errs.append(f"stage must be one of {stages}")
    role = raw.get("role") or ("generation" if stage in ("smoke", "pilot", "prod") else "evaluation")
    if role not in ROLES:
        errs.append(f"role must be one of {ROLES}")
    family = raw.get("family")
    if role == "generation" and not family:
        errs.append("a generation recipe needs a family")
    if family is not None and not (family in families or (isinstance(family, str) and family.startswith(xprefix) and len(family) > len(xprefix))):
        errs.append(f"family {family!r} must be one of {sorted(families)} or start with {xprefix!r}")
    backend = raw.get("backend")
    if not isinstance(backend, str) or not re.fullmatch(r"[a-z0-9_]+", backend or ""):
        errs.append("backend must be a lower-case token such as boltzgen, boltz2, af2, analysis")
    n_target = raw.get("n_tasks_target")
    if n_target is not None and (isinstance(n_target, bool) or not isinstance(n_target, int) or n_target < 1):
        errs.append("n_tasks_target must be an integer >= 1 or null (unbounded)")
    dpt = raw.get("designs_per_task")
    if dpt is not None and (isinstance(dpt, bool) or not isinstance(dpt, int) or dpt < 1):
        errs.append("designs_per_task must be an integer >= 1 or null")
    seeds = dict(raw.get("seeds") or {"policy": "sequential", "base": 0})
    pol = seeds.get("policy", "sequential")
    if pol not in SEED_POLICIES:
        errs.append(f"seeds.policy must be one of {SEED_POLICIES}")
    elif pol == "list":
        vals = seeds.get("values")
        if not (isinstance(vals, list) and vals and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**31 for v in vals)):
            errs.append("seeds.values must be a non-empty list of integers in [0, 2^31)")
        elif len(set(vals)) != len(vals):
            errs.append("seeds.values must be unique")
    else:
        base = seeds.get("base", 0)
        if isinstance(base, bool) or not isinstance(base, int) or not 0 <= base < 2**31:
            errs.append("seeds.base must be an integer in [0, 2^31)")
    res = dict(raw.get("resources") or {})
    jc = res.get("job_class")
    if jc not in cfg["job_classes"]:
        errs.append(f"resources.job_class must be one of {sorted(cfg['job_classes'])}")
    else:
        for key in ("time", "mem"):
            if key in res and not isinstance(res[key], str):
                errs.append(f"resources.{key} must be a quoted string (YAML reads 4:00:00 as a number)")
        try:
            slurm.resolve_resources(jc, option=res.get("option"), overrides=_resource_overrides(res), cfg=cfg)
        except slurm.ResourceError as e:
            errs.append(f"resources: {e}")
    env = raw.get("env") or {}
    if not isinstance(env, Mapping):
        errs.append("env must be a mapping")
        env = {}
    for k, v in env.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)):
            errs.append(f"env key {k!r} is not a valid variable name")
        elif str(k).startswith(RESERVED_ENV_PREFIXES):
            errs.append(f"env key {k!r} uses a prefix reserved for the wrappers {RESERVED_ENV_PREFIXES}")
        if not isinstance(v, (str, int, float, bool)):
            errs.append(f"env value of {k!r} must be a scalar")
    inputs = raw.get("inputs") or {}
    if isinstance(inputs, list):
        inputs = {f"in{i}": p for i, p in enumerate(inputs)}
    if not isinstance(inputs, Mapping):
        errs.append("inputs must be a mapping name -> path (or a list of paths)")
        inputs = {}
    for name, p in inputs.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)):
            errs.append(f"input name {name!r} must be an identifier")
        if not isinstance(p, str) or not p or ".." in Path(p).parts:
            errs.append(f"input {name!r}: path must be a non-empty string without '..'")
    outs = raw.get("expected_outputs") or []
    if not isinstance(outs, list) or any((not isinstance(o, str)) or o.startswith("/") or ".." in Path(o).parts for o in outs):
        errs.append("expected_outputs must be a list of relative glob patterns without '..'")
    params = raw.get("params") or {}
    if not isinstance(params, Mapping):
        errs.append("params must be a mapping")
        params = {}
    else:
        try:
            json.dumps(params)
        except (TypeError, ValueError):
            errs.append("params must be JSON-serialisable")
    cmd = raw.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        errs.append("command (the task command template) is required")
    else:
        for key, tmpl in (("command", cmd), ("prepare_command", raw.get("prepare_command"))):
            if tmpl is None:
                continue
            if not isinstance(tmpl, str):
                errs.append(f"{key} must be a string")
                continue
            try:
                render_template(tmpl, _dummy_context(params, inputs))
            except (KeyError, IndexError, ValueError, AttributeError) as e:
                errs.append(f"{key}: bad placeholder ({type(e).__name__}: {e})")
    coll = raw.get("collector")
    if coll is not None and (not isinstance(coll, str) or not re.fullmatch(r"[A-Za-z_][\w.]*(:[A-Za-z_]\w*)?", coll)):
        errs.append("collector must be 'package.module:function' or a registered collector name")
    sched = dict(raw.get("scheduling") or {})
    for k in sched:
        if k not in ("max_in_flight", "active", "submit_mode", "array_concurrency"):
            errs.append(f"unknown scheduling key {k!r}")
    mif = sched.get("max_in_flight")
    if mif is not None and (isinstance(mif, bool) or not isinstance(mif, int) or mif < 1):
        errs.append("scheduling.max_in_flight must be an integer >= 1 or null")
    if sched.get("submit_mode", "single") not in SUBMIT_MODES:
        errs.append(f"scheduling.submit_mode must be one of {SUBMIT_MODES}")
    ac = sched.get("array_concurrency")
    if ac is not None and (isinstance(ac, bool) or not isinstance(ac, int) or ac < 1):
        errs.append("scheduling.array_concurrency must be an integer >= 1 or null")
    if "active" in sched and not isinstance(sched["active"], bool):
        errs.append("scheduling.active must be true/false")
    if errs:
        return None, [f"{source}: {e}" for e in errs], [f"{source}: {w}" for w in warns]
    rec = Recipe(recipe_id=rid, family=family, backend=backend, stage=stage, role=role, n_tasks_target=n_target, designs_per_task=dpt,
                 seeds=seeds, resources=res, env={str(k): str(v) for k, v in env.items()}, command=cmd, prepare_command=raw.get("prepare_command"),
                 inputs={str(k): str(v) for k, v in inputs.items()}, expected_outputs=list(outs), params=dict(params), collector=coll,
                 scheduling=sched, raw=dict(raw), source=source)
    return rec, [], [f"{source}: {w}" for w in warns]


def _resource_overrides(res: Mapping[str, Any]) -> dict:
    return {k: res[k] for k in ("cpus", "mem", "time", "gpus", "requeue", "constraint", "exclude_nodes") if res.get(k) is not None}


def _dummy_context(params: Mapping, inputs: Mapping) -> dict:
    return {"run_id": "r", "task_id": "t", "recipe_id": "x", "family": "f", "backend": "b", "stage": "s", "seed": 0, "k": 0, "task_dir": "/d",
            "designs_per_task": 1, "root": "/r", "params": dict(params), "inputs": {str(n): "/p" for n in inputs}}


def load_recipes(*, cfg: Mapping | None = None, lenient: bool = False) -> tuple[dict[str, Recipe], list[str], list[str]]:
    """All valid recipes in configs/recipes/*.yaml (files starting with _ or . are documentation/examples and skipped)."""
    cfg = cfg or slurm.load_config()
    out: dict[str, Recipe] = {}
    errors: list[str] = []
    warnings: list[str] = []
    d = recipes_dir()
    if not d.is_dir():
        return out, errors, warnings
    for f in sorted(list(d.glob("*.yaml")) + list(d.glob("*.yml"))):
        if f.name.startswith(("_", ".")):
            continue
        try:
            raw = load_yaml(f)
        except Exception as e:                       # YAML syntax error: reported, never fatal for the other recipes
            errors.append(f"{f.name}: unreadable YAML ({type(e).__name__}: {str(e)[:200]})")
            continue
        rec, errs, warns = validate_recipe(raw, cfg=cfg, source=str(f.name), lenient=lenient)
        errors += errs
        warnings += warns
        if rec is None:
            continue
        if rec.recipe_id in out:
            errors.append(f"{f.name}: duplicate recipe_id {rec.recipe_id!r} (also in {out[rec.recipe_id].source})")
            continue
        out[rec.recipe_id] = rec
    return out, errors, warnings


_INPUT_CACHE: dict[tuple[str, int, int], str | None] = {}


def input_hash(rel: str) -> str | None:
    """sha256 of an input file/directory; cached by (path, mtime, size) for files. None if missing."""
    p = Path(rel)
    p = p if p.is_absolute() else paths.ROOT / p
    try:
        if p.is_file():
            st = p.stat()
            key = (str(p), st.st_mtime_ns, st.st_size)
            if key not in _INPUT_CACHE:
                _INPUT_CACHE[key] = sha256_file(p)
            return _INPUT_CACHE[key]
    except OSError:
        return None
    return path_hash(p)


def recipe_task_hash(r: Recipe) -> str:
    """Identity of what a task of this recipe computes: everything that defines the task, including the CONTENT of its declared
    inputs. Scheduling knobs (targets, concurrency, resources, collector, documentation) are not part of it."""
    return json_hash({"family": r.family, "backend": r.backend, "stage": r.stage, "role": r.role, "designs_per_task": r.designs_per_task,
                      "seeds": r.seeds, "env": r.env, "command": r.command, "prepare_command": r.prepare_command, "params": r.params,
                      "expected_outputs": r.expected_outputs, "inputs": {k: {"path": v, "sha256": input_hash(v)} for k, v in sorted(r.inputs.items())}})


# ======================================================================================================== seeds


def seed_for(r: Recipe, k: int, used: Iterable[int] = ()) -> int:
    """Generation seed of task slot k. sequential: base + k. hash: sha256(recipe_id|base|k), re-hashed until unused among `used`
    (deterministic given the slots created so far). list: values[k] (a recipe cannot outgrow its list)."""
    pol = r.seeds.get("policy", "sequential")
    if pol == "list":
        vals = r.seeds["values"]
        if k >= len(vals):
            raise IndexError(f"seed list of recipe {r.recipe_id} exhausted at slot {k}")
        return int(vals[k])
    base = int(r.seeds.get("base", 0))
    if pol == "sequential":
        return (base + k) % (2**31)
    used = set(used)
    salt = 0
    while True:
        h = int(json_hash([r.recipe_id, base, k, salt])[:8], 16) % (2**31)
        if h not in used:
            return h
        salt += 1


# ======================================================================================================== runs and tasks


@dataclasses.dataclass
class RunInfo:
    run_id: str
    dir: Path
    stage: str
    recipe_id: str
    recipe_hash: str
    created_utc: str
    config: dict


def list_runs() -> list[RunInfo]:
    out: list[RunInfo] = []
    if not paths.RUNS.is_dir():
        return out
    for d in sorted(paths.RUNS.iterdir()):
        f = d / "run_config.yaml"
        if not f.is_file():
            continue
        try:
            c = load_yaml(f) or {}
        except Exception:
            continue
        if not isinstance(c, Mapping) or "recipe_id" not in c:
            continue
        out.append(RunInfo(run_id=d.name, dir=d, stage=str(c.get("stage")), recipe_id=str(c["recipe_id"]), recipe_hash=str(c.get("recipe_task_hash")),
                           created_utc=str(c.get("created_utc")), config=dict(c)))
    return out


def new_run_id(stage: str, now: float) -> str:
    date = _dt.datetime.fromtimestamp(now, _dt.timezone.utc).strftime("%Y%m%d")
    n = 0
    if paths.RUNS.is_dir():
        for d in paths.RUNS.iterdir():
            m = re.fullmatch(rf"{date}_{stage}_(\d{{3}})", d.name)
            if m:
                n = max(n, int(m.group(1)))
    return f"{date}_{stage}_{n + 1:03d}"


def create_run(r: Recipe, rhash: str, now: float) -> RunInfo:
    import yaml

    run_id = new_run_id(r.stage, now)
    d = paths.RUNS / run_id
    (d / "tasks").mkdir(parents=True, exist_ok=False)
    cfg = {"run_id": run_id, "stage": r.stage, "recipe_id": r.recipe_id, "recipe_task_hash": rhash, "family": r.family, "backend": r.backend,
           "role": r.role, "created_utc": utc_now_iso(), "note": "one run = one recipe snapshot; a changed recipe/inputs hash starts a new run",
           "recipe": json.loads(json.dumps(r.raw, default=str))}
    atomic_write_text(d / "run_config.yaml", yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
    return RunInfo(run_id, d, r.stage, r.recipe_id, rhash, cfg["created_utc"], cfg)


@dataclasses.dataclass
class TaskInfo:
    task_id: str
    dir: Path
    spec: dict
    run_id: str


_SPEC_CACHE: dict[tuple[str, int], dict | None] = {}


def read_spec(task_dir: Path) -> dict | None:
    f = task_dir / slurm.TASK_SPEC_FILE
    try:
        key = (str(f), f.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _SPEC_CACHE:
        try:
            _SPEC_CACHE[key] = read_json(f)
        except Exception:
            _SPEC_CACHE[key] = None
    return _SPEC_CACHE[key]


def list_tasks(run: RunInfo) -> dict[str, TaskInfo]:
    out: dict[str, TaskInfo] = {}
    td = run.dir / "tasks"
    if not td.is_dir():
        return out
    for d in sorted(td.iterdir()):
        spec = read_spec(d)
        if spec:
            out[d.name] = TaskInfo(d.name, d, spec, run.run_id)
    return out


def task_context(r: Recipe, run_id: str, task_id: str, k: int, seed: int, task_dir: Path) -> dict:
    return {"run_id": run_id, "task_id": task_id, "recipe_id": r.recipe_id, "family": r.family or "", "backend": r.backend, "stage": r.stage,
            "seed": seed, "k": k, "task_dir": str(task_dir), "designs_per_task": r.designs_per_task if r.designs_per_task is not None else "",
            "root": str(paths.ROOT), "params": dict(r.params),
            "inputs": {n: str(Path(p) if Path(p).is_absolute() else paths.ROOT / p) for n, p in r.inputs.items()}}


def create_task(r: Recipe, run: RunInfo, k: int, *, now: float, fingerprint: str | None = None, used_seeds: Iterable[int] = (),
                seed: int | None = None) -> TaskInfo:
    """Create runs/<run_id>/tasks/<task_id>/{task_spec.json, run_task.sh, manifest.json}. The task directory is isolated: nothing
    else ever writes into it except the task command and the wrapper. Declared inputs must exist (else ValueError)."""
    seed = seed_for(r, k, used_seeds) if seed is None else seed
    task_id = f"{r.recipe_id}_s{seed}_{k}"
    tdir = run.dir / "tasks" / task_id
    hashes = {n: input_hash(p) for n, p in r.inputs.items()}
    missing = sorted(n for n, h in hashes.items() if h is None)
    if missing:
        raise ValueError(f"recipe {r.recipe_id}: declared input(s) missing: {', '.join(f'{n}={r.inputs[n]}' for n in missing)}")
    tdir.mkdir(parents=True, exist_ok=True)
    ctx = task_context(r, run.run_id, task_id, k, seed, tdir)
    command = render_template(r.command, ctx)
    sig = json_hash({"recipe_task_hash": run.recipe_hash, "k": k, "seed": seed, "command": command, "env": r.env, "params": r.params, "inputs": hashes,
                     "designs_per_task": r.designs_per_task})
    spec = {"schema": 1, "task_id": task_id, "run_id": run.run_id, "recipe_id": r.recipe_id, "family": r.family, "backend": r.backend, "stage": r.stage,
            "role": r.role, "k": k, "seed": seed, "designs_per_task": r.designs_per_task, "job_class": r.resources["job_class"], "command": command,
            "env": r.env, "inputs": dict(r.inputs), "input_hashes": hashes, "params": r.params, "expected_outputs": r.expected_outputs,
            "empty_check_suffixes": [".cif", ".npz", ".pdb"], "recipe_hash": run.recipe_hash, "signature": sig, "created_utc": utc_now_iso()}
    exports = "".join(f"export {n}={shlex.quote(str(v))}\n" for n, v in {**r.env, "TASK_ID": task_id, "RUN_ID": run.run_id, "RECIPE_ID": r.recipe_id,
                                                                     "TASK_SEED": seed, "TASK_DESIGNS": ctx["designs_per_task"],
                                                                     "TASK_SIGNATURE": sig, "TASK_FAMILY": r.family or ""}.items())
    script = ("#!/bin/bash\n# Generated by glp1r_design.campaign from recipe " + r.recipe_id + " (task " + task_id + "). Do not edit; its sha256 is in manifest.json.\n"
              'set -uo pipefail\ncd "$(dirname "$(readlink -f "$0")")"\n' + exports + command.rstrip("\n") + "\n")
    atomic_write_json(tdir / slurm.TASK_SPEC_FILE, spec)
    atomic_write_text(tdir / slurm.RUN_SCRIPT_FILE, script)
    os.chmod(tdir / slurm.RUN_SCRIPT_FILE, 0o755)
    manifest = {"task_id": task_id, "command": command, "params": {"seed": seed, "k": k, "designs_per_task": r.designs_per_task, **r.params},
                "inputs": {n: {"path": r.inputs[n], "sha256": h} for n, h in hashes.items()},
                "outputs": {}, "code_fingerprint": fingerprint or code_fingerprint(), "host": {"created_by": "glp1r campaign", "hostname": os.uname().nodename.split(".")[0]},
                "started_utc": None, "finished_utc": None, "exit_code": None,
                "extra": {"run_id": run.run_id, "recipe_id": r.recipe_id, "recipe_hash": run.recipe_hash, "signature": sig,
                          "run_task_sh_sha256": sha256_file(tdir / slurm.RUN_SCRIPT_FILE)}}
    atomic_write_json(tdir / "manifest.json", manifest)
    if r.prepare_command:
        _run_prepare(r, ctx, tdir, sig)
    spec2 = read_json(tdir / slurm.TASK_SPEC_FILE)
    return TaskInfo(task_id, tdir, spec2, run.run_id)


def _run_prepare(r: Recipe, ctx: Mapping, tdir: Path, sig: str) -> None:
    """Optional per-task preparation (e.g. sampling hotspots with the task seed) on the controller host: must be light.
    A failure writes FAILED.json(input_error) so the task is never submitted and is reported for diagnosis."""
    cfg = slurm.load_config()
    cmd = render_template(r.prepare_command or "", ctx)
    env = slurm.clean_env({"TASK_DIR": str(tdir), "TASK_ID": ctx["task_id"], "TASK_SEED": ctx["seed"], "RUN_ID": ctx["run_id"],
                           "GLP1R_ROOT": str(paths.ROOT), **r.env})
    try:
        cp = subprocess.run(["bash", "-c", cmd], cwd=str(tdir), env=env, capture_output=True, text=True, timeout=cfg["controller"]["prepare_timeout_s"])
        ok, msg = cp.returncode == 0, (cp.stderr or cp.stdout)[-800:]
    except subprocess.TimeoutExpired:
        ok, msg = False, f"prepare_command exceeded {cfg['controller']['prepare_timeout_s']} s"
    if not ok:
        atomic_write_json(tdir / "FAILED.json", {"signature": sig, "exit_code": 64, "fail_class": "input_error", "writer": "campaign.prepare",
                                                 "reason": f"prepare_command failed: {msg}", "finished_utc": utc_now_iso()})


def ensure_prepared(r: Recipe, task: TaskInfo) -> bool:
    """After an operator `retry` of a task whose prepare_command failed, run the preparation again before the task is submitted.
    True if the task may be submitted."""
    f = task.dir / "FAILED.json"
    if not f.exists():
        return True
    try:
        rec = read_json(f)
    except Exception:
        return True
    if rec.get("writer") != "campaign.prepare":
        return True                      # a job's FAILED.json: the wrapper archives it when the next attempt starts
    hist = task.dir / "attempts"
    hist.mkdir(exist_ok=True)
    f.rename(hist / f"{len(list(hist.glob('*_FAILED.json'))) + 1:03d}_FAILED.json")
    if r.prepare_command:
        ctx = task_context(r, task.run_id, task.task_id, int(task.spec.get("k", 0)), int(task.spec.get("seed", 0)), task.dir)
        _run_prepare(r, ctx, task.dir, task.spec.get("signature", ""))
    return not f.exists()


def task_overrides(tdir: Path) -> dict:
    f = tdir / slurm.OVERRIDES_FILE
    if f.exists():
        try:
            return read_json(f)
        except Exception:
            return {}
    return {}


def save_task_overrides(tdir: Path, ov: Mapping[str, Any], reason: str) -> None:
    cur = task_overrides(tdir)
    if all(cur.get(k) == v for k, v in ov.items() if k != "history"):
        return                                                          # idempotent: a retry that waits several ticks does not grow the history
    hist = list(cur.get("history") or [])
    hist.append({"utc": utc_now_iso(), "reason": reason, "set": {k: v for k, v in ov.items() if k != "history"}})
    new = {**{k: v for k, v in cur.items() if k != "history"}, **{k: v for k, v in ov.items()}, "history": hist}
    atomic_write_json(tdir / slurm.OVERRIDES_FILE, new)


def resolve_task_resources(r: Recipe, tdir: Path, cfg: Mapping, *, estimator: Callable | None = None) -> tuple[slurm.Resources, dict]:
    """Recipe resources, then the task's own overrides (retry escalations), through option selection. Returns (resources, overrides)."""
    ov = task_overrides(tdir)
    res = dict(r.resources)
    merged = _resource_overrides(res)
    for k in ("time_s", "mem_mb", "cpus", "gpus"):          # retry escalations (seconds / MB) take precedence over the recipe's text values
        if ov.get(k) is not None:
            merged[k] = ov[k]
    if ov.get("exclude_nodes"):
        merged["exclude_nodes"] = list(dict.fromkeys(list(merged.get("exclude_nodes") or []) + list(ov["exclude_nodes"])))
    start = 0
    explicit = res.get("option")
    if explicit is not None and not isinstance(explicit, int):
        names = [o["name"] for o in cfg["job_classes"][res["job_class"]]["options"]]
        start = names.index(explicit) if explicit in names else 0
    elif isinstance(explicit, int):
        start = explicit
    if ov.get("start_option") is not None:
        start = max(start, int(ov["start_option"]))
    mingpu = ov.get("min_gpu_mem_gib")
    if res.get("min_gpu_mem_gib") is not None:
        mingpu = max(float(mingpu or 0), float(res["min_gpu_mem_gib"]))
    out = slurm.choose_option(res["job_class"], overrides=merged, start_index=start, min_gpu_mem_gib=mingpu, estimator=estimator, cfg=cfg)
    return out, ov


# ======================================================================================================== task state


@dataclasses.dataclass
class TaskState:
    state: str          # done | stale | running | queued | submitting | pending_submit | retry_wait | settling | needs_diagnosis | stopped
    reason: str = ""
    klass: str | None = None
    not_before: float | None = None
    retry_overrides: dict = dataclasses.field(default_factory=dict)
    retry_of: str | None = None
    job_key: str | None = None
    n_attempts: int = 0


_DONE_CACHE: dict[tuple[str, int, int, str], bool] = {}


def done_valid(tdir: Path, signature: str) -> bool:
    f = tdir / "DONE.json"
    try:
        st = f.stat()
    except OSError:
        return False
    key = (str(f), st.st_mtime_ns, st.st_size, signature)
    if key not in _DONE_CACHE:
        _DONE_CACHE[key] = is_done(tdir, signature)
    return _DONE_CACHE[key]


def derive_task_state(task: TaskInfo, recipe: Recipe | None, table: slurm.JobTable, snapshot: Mapping[str, Mapping], now: float, cfg: Mapping) -> TaskState:
    """The state of a task as a pure function of disk + job ledger + the latest queue snapshot (never of controller memory)."""
    tid, tdir, spec = task.task_id, task.dir, task.spec
    sig = spec.get("signature")
    if sig and done_valid(tdir, sig):
        return TaskState("done")
    attempts = table.attempts_for_task(tid, task.run_id)
    n_att = len(attempts)
    failed_f = tdir / "FAILED.json"
    if table.task_has_open_intent(tid):
        return TaskState("submitting", "submit intent recorded; waiting for the job id or adoption", n_attempts=n_att)
    entries = table.entries_for_task(tid, task.run_id)
    open_e = [e for e in entries if not e.done]
    if open_e:
        e = open_e[-1]
        st = (snapshot.get(e.job_key) or {}).get("state", "UNKNOWN")
        return TaskState("running" if st in ("RUNNING", "COMPLETING", "SUSPENDED") else "queued", f"job {e.job_key} {st}", job_key=e.job_key, n_attempts=n_att)
    auth = table.retries_authorised.get(tid)
    if failed_f.exists() and not entries:
        # the task failed before any job (prepare_command): diagnosis, never submitted
        try:
            rec = read_json(failed_f)
        except Exception:
            rec = {}
        if auth is None:
            return TaskState("needs_diagnosis", f"FAILED.json without any job: {rec.get('reason', '')}", klass=rec.get("fail_class"), n_attempts=n_att)
    if not entries:
        return TaskState("pending_submit", n_attempts=n_att)
    # at least one job ended
    last_e = entries[-1]
    last = attempts[-1] if attempts else None
    if last is None:
        return TaskState("pending_submit", "job ended without an attempt record", n_attempts=n_att)
    if auth is not None:
        auth += 1.0                                                     # event timestamps have 1 s resolution: an attempt that ended in the same second is "before"
    if auth is not None and (last.get("end_epoch") or 0) <= auth:
        last_sub = table.last_submit_epoch(tid, task.run_id)
        nb = (last_sub + float(cfg["controller"]["resubmit_cooldown_s"])) if last_sub else 0.0
        if nb > now:
            return TaskState("retry_wait", "retry authorised by the operator; waiting for the re-submission cool-down", not_before=nb, retry_of=last_e.job_key,
                             n_attempts=n_att)
        return TaskState("pending_submit", "retry authorised by the operator", n_attempts=n_att)
    if last["classification"] == "success":
        dn = tdir / "DONE.json"
        if dn.exists():
            try:
                d = read_json(dn)
            except Exception:
                d = {}
            if d.get("exit_code") == 0 and d.get("signature") != sig:
                return TaskState("stale", "DONE.json signature differs from the task signature (inputs/params changed since the result)", n_attempts=n_att)
        if now - (last.get("end_epoch") or now) < float(cfg["controller"]["settle_s"]):
            return TaskState("settling", "job COMPLETED; waiting for DONE.json to become visible", job_key=last_e.job_key, n_attempts=n_att)
        return TaskState("needs_diagnosis", "job COMPLETED but no valid DONE.json (the wrapper did not finish its bookkeeping)", klass="execution_error",
                         n_attempts=n_att)
    try:
        res, ov = resolve_task_resources(recipe, tdir, cfg) if recipe else (None, {})
    except slurm.ResourceError as e:
        return TaskState("needs_diagnosis", f"no feasible resource option: {e}", klass=last["classification"], n_attempts=n_att)
    if res is None:
        return TaskState("needs_diagnosis", "recipe not loaded", klass=last["classification"], n_attempts=n_att)
    dec = slurm.decide_retry(attempts, res, ov, cfg=cfg, authorised_after=auth)
    if dec.action == "retry":
        # a retry waits for the policy back-off AND for the re-submission cool-down since the task's last sbatch (submit() enforces the same rule)
        last_sub = table.last_submit_epoch(tid, task.run_id)
        nb = max(dec.not_before or 0.0, (last_sub + float(cfg["controller"]["resubmit_cooldown_s"])) if last_sub else 0.0)
        return TaskState("retry_wait", dec.reason, klass=dec.klass, not_before=nb, retry_overrides=dec.overrides, retry_of=last_e.job_key,
                         n_attempts=n_att)
    if dec.action == "diagnose":
        return TaskState("needs_diagnosis", dec.reason, klass=dec.klass, n_attempts=n_att)
    return TaskState("stopped", dec.reason, klass=dec.klass, n_attempts=n_att)


# ======================================================================================================== survey + tick


@dataclasses.dataclass
class RecipeSurvey:
    recipe: Recipe
    rhash: str
    run: RunInfo | None
    tasks: dict[str, TaskInfo]
    states: dict[str, TaskState]
    counts: Counter
    runnable: bool
    block_reason: str | None
    superseded_runs: list[str]


def recipe_gate(r: Recipe, gs: GateState, limits: Limits, dl: Mapping, cfg: Mapping, usage: Mapping | None = None) -> tuple[bool, str | None]:
    """May this recipe create/submit tasks now? Null/absent limits never block."""
    if not r.active:
        return False, "scheduling.active is false"
    if gs.is_retired(r.recipe_id, r.family):
        return False, "retired by a decision"
    gate = cfg["stages"]["gates"].get(r.stage)
    if gate and not gs.is_advanced(gate["stage"], r.recipe_id, r.family):
        return False, f"waiting for decision '{gate['decision']}' at stage {gate['stage']}"
    if limits.require_approval_to_scale and r.stage in ("prod", "final") and not gs.is_approved(r.stage, r.recipe_id, r.family):
        return False, "configs/campaign.yaml require_approval_to_scale is true and no approve_scale decision exists"
    if r.role in cfg["stages"]["generation_roles"]:
        if dl.get("frozen"):
            return False, f"generation frozen since {dl.get('freeze_utc')}"
        if limits.gpu_hours is not None and usage and usage.get("gpu_hours") is not None and usage["gpu_hours"] >= limits.gpu_hours:
            return False, f"gpu_hour_limit {limits.gpu_hours} reached ({usage['gpu_hours']:.2f} used)"
        if limits.candidates is not None and usage and usage.get("candidates") is not None and usage["candidates"] >= limits.candidates:
            return False, f"generated_candidate_limit {limits.candidates} reached"
    return True, None


def survey_recipe(r: Recipe, runs: Sequence[RunInfo], table: slurm.JobTable, snapshot: Mapping, now: float, cfg: Mapping, gs: GateState, limits: Limits,
                  dl: Mapping, usage: Mapping | None) -> RecipeSurvey:
    rhash = recipe_task_hash(r)
    mine = [x for x in runs if x.recipe_id == r.recipe_id]
    current = [x for x in mine if x.recipe_hash == rhash]
    run = current[-1] if current else None
    tasks = list_tasks(run) if run else {}
    states = {tid: derive_task_state(t, r, table, snapshot, now, cfg) for tid, t in tasks.items()}
    ok, why = recipe_gate(r, gs, limits, dl, cfg, usage)
    return RecipeSurvey(r, rhash, run, tasks, states, Counter(s.state for s in states.values()), ok, why, [x.run_id for x in mine if x.recipe_hash != rhash])


def accounting_usage() -> dict:
    """GPU-hours and candidate counts from the ledger's accounting snapshot; unknown stays None (never 0)."""
    out: dict[str, Any] = {"gpu_hours": None, "candidates": None, "source": None}
    f = slurm.accounting_tsv()
    if not f.exists():
        return out
    try:
        import csv

        with open(f, "r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        tot = slurm.accounting_totals(rows)
        out["gpu_hours"] = (tot["gpu_hours"] or 0.0) + (tot["gpu_hours_provisional"] or 0.0) if (tot["gpu_hours"] is not None or tot["gpu_hours_provisional"] is not None) else None
        cands = [int(r["n_candidates_completed"]) for r in rows if r.get("n_candidates_completed") not in (None, "") and r.get("classification") == "success"]
        out["candidates"] = sum(cands) if cands else None
        out["totals"] = tot
        out["source"] = str(f)
    except Exception as e:                    # accounting trouble must never stop the campaign or become a zero budget
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def load_state() -> dict:
    f = paths.LEDGER / STATE_FILE
    if f.exists():
        try:
            return read_json(f)
        except Exception:
            return {}
    return {}


def save_state(st: Mapping) -> None:
    atomic_write_json(paths.LEDGER / STATE_FILE, dict(st))


COLLECTORS: dict[str, Callable[..., Any]] = {}


def register_collector(name: str, fn: Callable[..., Any]) -> None:
    """Register an in-process collector: fn(task_dir=Path, spec=dict, recipe=Recipe) -> JSON-serialisable summary or None."""
    COLLECTORS[name] = fn


def _load_collector(name: str) -> Callable[..., Any]:
    if name in COLLECTORS:
        return COLLECTORS[name]
    if ":" in name:
        mod, fn = name.split(":", 1)
        return getattr(importlib.import_module(mod), fn)
    raise KeyError(f"collector {name!r} is neither registered nor 'module:function'")


def run_collectors(sv: RecipeSurvey, cfg: Mapping, now: float, report: dict) -> int:
    """Call the recipe's collector once per finished task (idempotent: COLLECTED.json carries the task signature; written only
    after the collector succeeded, so a failed collection is retried on later ticks with a back-off, never counted)."""
    name = sv.recipe.collector
    if not name:
        return 0
    n = 0
    try:
        fn = _load_collector(name)
    except Exception as e:
        report["errors"].append(f"{sv.recipe.recipe_id}: collector {name!r} cannot be loaded: {type(e).__name__}: {e}")
        return 0
    for tid, st in sv.states.items():
        if st.state != "done":
            continue
        t = sv.tasks[tid]
        sig = t.spec.get("signature")
        cf = t.dir / "COLLECTED.json"
        if cf.exists():
            try:
                if read_json(cf).get("signature") == sig:
                    continue
            except Exception:
                pass
        ff = t.dir / "COLLECT_FAILED.json"
        if ff.exists() and now - ff.stat().st_mtime < float(cfg["controller"]["collector_timeout_s"]):
            continue
        try:
            result = fn(task_dir=t.dir, spec=t.spec, recipe=sv.recipe)
            atomic_write_json(cf, {"signature": sig, "collected_utc": utc_now_iso(), "collector": name, "result": result})
            if ff.exists():
                ff.unlink()
            n += 1
        except Exception as e:
            atomic_write_json(ff, {"signature": sig, "utc": utc_now_iso(), "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-1500:]})
            report["errors"].append(f"{sv.recipe.recipe_id}/{tid}: collector failed: {type(e).__name__}: {e}")
    return n


def next_slot(r: Recipe, runs: Sequence[RunInfo], current_tasks: Mapping[str, TaskInfo]) -> int:
    """Slot index k of the next task. Slots continue across the superseded runs of the same recipe (sequential / hash seed policies), so a task
    id (= Slurm job name) is never reused by a new run while an old run's job may still be in the queue. A `list` seed policy indexes the list
    by k, so it restarts per run (the duplicate guard then conservatively blocks a same-named task until the old job leaves the queue)."""
    if r.seeds.get("policy") == "list":
        return max([t.spec.get("k", -1) for t in current_tasks.values()] + [-1]) + 1
    ks = [-1]
    for run in runs:
        if run.recipe_id == r.recipe_id:
            ks += [t.spec.get("k", -1) for t in list_tasks(run).values()]
    return max(ks) + 1


def gpus_in_flight(table: slurm.JobTable) -> int:
    n = 0
    for e in table.open_entries():
        res = e.submit.get("resources") or {}
        if res.get("kind") == "gpu":
            n += int(res.get("gpus") or 0)
    return n


def tick(*, now: float | None = None, dry_run: bool = False, do_sync: bool = True, max_submit: int | None = None, write_status_file: bool = True) -> dict:
    """One controller pass. Returns a report dict; report['locked'] is True (and nothing was done) if another tick holds the lock."""
    cfg = slurm.load_config()
    now = time.time() if now is None else now
    lock = slurm.FileLock(paths.LEDGER / "campaign_tick.lock", ttl_s=cfg["controller"]["lock_ttl_s"], owner="campaign-tick")
    if not lock.try_acquire():
        return {"locked": True, "holder": lock.holder(), "utc": utc_now_iso()}
    report: dict[str, Any] = {"locked": False, "utc": utc_now_iso(), "dry_run": dry_run, "errors": [], "warnings": [], "recipes": {}, "submitted": [], "created": 0,
                              "collected": 0}
    try:
        camp = load_campaign_config()
        limits = effective_limits(camp)
        report["warnings"] += limits.warnings
        gs = evaluate_decisions(read_decisions())
        dl = deadline_info(now, camp, gs)
        report["warnings"] += dl["warnings"]
        report["deadline"] = dl
        state = load_state()
        # refresh_ok: True = squeue AND sacct were read successfully just now; False = a query failed; None = no refresh was attempted
        # (dry run / --no-sync). Task creation, submission and every committed count need refresh_ok is not False: a decision is never made
        # on a state that could not be verified (TNF lesson: duplicates came from acting on stale queue snapshots).
        refresh_ok: bool | None = None
        if do_sync and not dry_run:
            try:
                sr = slurm.sync(now=now, cfg=cfg)
                report["sync"] = {"ok": sr.ok, "errors": sr.errors, "open": sr.n_open_after, "new_attempts": sr.new_attempts}
                report["errors"] += [f"sync: {e}" for e in sr.errors]
                table, snapshot = sr.table, (sr.snapshot if sr.ok else _load_snapshot())
                refresh_ok = bool(sr.ok)
            except Exception as e:
                report["errors"].append(f"sync failed: {type(e).__name__}: {e}")
                table, snapshot = slurm.load_table(), _load_snapshot()
                refresh_ok = False
            qv = slurm.refresh_queue(cfg)             # the whole-user queue too (also when the ledger has no open job): an unreadable queue is a failed refresh
            report["queue_jobs_seen"] = len(qv.rows) if qv.ok else None
            if not qv.ok:
                report["errors"].append(f"queue refresh: {qv.error}")
                refresh_ok = False
        else:
            table, snapshot = slurm.load_table(), _load_snapshot()
        report["refresh_ok"] = refresh_ok
        schedule = refresh_ok is not False
        if not schedule:
            report["warnings"].append("job refresh failed: no task is created or submitted this tick and no counts are committed; the next tick retries")
        lock.heartbeat()
        usage = accounting_usage()
        report["usage"] = {k: usage.get(k) for k in ("gpu_hours", "candidates", "source")}
        if limits.gpu_hours is not None and usage.get("gpu_hours") is None:
            report["warnings"].append("gpu_hour_limit is set but GPU usage is unknown (accounting unreadable): not treated as zero, not blocking")
        recipes, rerrs, rwarns = load_recipes(cfg=cfg)
        report["recipe_errors"] = rerrs
        report["warnings"] += rwarns
        runs = list_runs()
        est_memo: dict[slurm.Resources, float | None] = {}

        def estimator(x: slurm.Resources) -> float | None:
            if x not in est_memo:
                est_memo[x] = slurm.estimate_start(x, cfg=cfg)
            return est_memo[x]

        throttled_until = float(state.get("throttled_until") or 0.0)
        submits_left = int(cfg["controller"]["max_submits_per_tick"]) if max_submit is None else int(max_submit)
        fp = code_fingerprint()
        gpu_flight = gpus_in_flight(table)
        for rid in sorted(recipes):
            r = recipes[rid]
            rep: dict[str, Any] = {}
            report["recipes"][rid] = rep
            try:
                sv = survey_recipe(r, runs, table, snapshot, now, cfg, gs, limits, dl, usage)
                report["collected"] += 0 if dry_run else run_collectors(sv, cfg, now, report)
                rep.update({"stage": r.stage, "runnable": sv.runnable, "block_reason": sv.block_reason, "counts": dict(sv.counts), "run_id": sv.run.run_id if sv.run else None})
                if sv.superseded_runs:
                    rep["superseded_runs"] = sv.superseded_runs
                if not sv.runnable or not schedule:
                    continue
                in_flight = sv.counts["queued"] + sv.counts["running"] + sv.counts["submitting"]
                mif = r.max_in_flight(cfg)
                free = max(0, mif - in_flight)
                ready = [tid for tid, s in sv.states.items() if s.state == "pending_submit" or (s.state == "retry_wait" and (s.not_before or 0) <= now)]
                ready.sort(key=lambda tid: (0 if sv.states[tid].state == "retry_wait" else 1, tid))
                created_k = len(sv.tasks)
                remaining_target = math.inf if r.n_tasks_target is None else max(0, r.n_tasks_target - created_k)
                n_new = int(min(max(0, free - len(ready)), remaining_target))
                run = sv.run
                new_tasks: list[TaskInfo] = []
                if n_new > 0 and not dry_run:
                    if run is None:
                        run = create_run(r, sv.rhash, now)
                        runs.append(run)
                        rep["run_id"] = run.run_id
                    used = [t.spec.get("seed") for t in sv.tasks.values()]
                    k0 = next_slot(r, runs, sv.tasks)
                    for j in range(n_new):
                        try:
                            nt = create_task(r, run, k0 + j, now=now, fingerprint=fp, used_seeds=used + [t.spec["seed"] for t in new_tasks])
                        except (ValueError, IndexError) as e:
                            report["errors"].append(f"{rid}: cannot create task: {e}")
                            break
                        new_tasks.append(nt)
                        sv.tasks[nt.task_id] = nt
                        sv.states[nt.task_id] = derive_task_state(nt, r, table, snapshot, now, cfg)
                        if sv.states[nt.task_id].state == "pending_submit":
                            ready.append(nt.task_id)
                    report["created"] += len(new_tasks)
                    rep["created"] = len(new_tasks)
                elif n_new > 0:
                    rep["would_create"] = n_new
                batch = ready[:free]
                if not batch:
                    continue
                # hysteresis: one sbatch (array) for many tasks, so the hourly submission limit is respected
                min_batch = max(1, math.ceil(float(cfg["controller"]["refill_fraction"]) * mif))
                last_sub = float((state.get("last_submit") or {}).get(rid) or 0)
                tail = remaining_target <= len(new_tasks) and len(batch) >= len(ready)
                if not (len(batch) >= min_batch or in_flight == 0 or tail or now - last_sub >= float(cfg["controller"]["idle_flush_s"])):
                    rep["deferred"] = f"{len(batch)} ready < refill batch {min_batch}"
                    continue
                if limits.gpus is not None:
                    per = max(1, slurm.resolve_resources(r.resources["job_class"], overrides=_resource_overrides(r.resources), cfg=cfg).gpus)
                    allow = int(max(0, math.floor((limits.gpus - gpu_flight) / per)))
                    if allow < len(batch):
                        rep["limited_by_gpu_count_limit"] = {"limit": limits.gpus, "in_flight_gpus": gpu_flight}
                        batch = batch[:allow]
                        if not batch:
                            continue
                groups: dict[slurm.Resources, list[str]] = {}
                resolve_err: dict[str, str] = {}
                for tid in batch:
                    if not dry_run and not ensure_prepared(r, sv.tasks[tid]):
                        resolve_err[tid] = "prepare_command failed again (see FAILED.json)"
                        continue
                    stt = sv.states[tid]
                    if stt.state == "retry_wait" and stt.retry_overrides and not dry_run:
                        save_task_overrides(sv.tasks[tid].dir, stt.retry_overrides, stt.reason)      # BEFORE the resources are resolved: the retry must use them
                    try:
                        res, _ov = resolve_task_resources(r, sv.tasks[tid].dir, cfg, estimator=estimator)
                    except slurm.ResourceError as e:
                        resolve_err[tid] = str(e)
                        continue
                    groups.setdefault(res, []).append(tid)
                for tid, msg in resolve_err.items():
                    report["errors"].append(f"{rid}/{tid}: no feasible resources: {msg}")
                for res, tids in groups.items():
                    if submits_left <= 0:
                        rep["deferred_groups"] = rep.get("deferred_groups", 0) + 1
                        continue
                    if dry_run:
                        rep.setdefault("would_submit", []).append({"tasks": len(tids), "resources": res.to_dict()})
                        continue
                    if now < throttled_until:
                        rep["throttled_until"] = slurm.epoch_to_iso(throttled_until)
                        break
                    refs = []
                    for tid in tids:
                        t = sv.tasks[tid]
                        refs.append({"task_id": tid, "task_dir": str(t.dir), "run_id": t.run_id, "recipe_id": rid, "stage": r.stage, "family": r.family,
                                     "backend": r.backend, "role": r.role, "attempt": sv.states[tid].n_attempts + 1})
                    mode = r.scheduling.get("submit_mode", "single")        # single: job name == task id exactly (duplicate guard); array is opt-in
                    units = [refs] if (mode == "array" and len(refs) > 1) else [[x] for x in refs]
                    for unit in units:
                        if submits_left <= 0:
                            break
                        try:
                            sr_ = slurm.submit(res, tasks=unit, as_array=len(unit) > 1, array_concurrency=r.scheduling.get("array_concurrency"), now=now, cfg=cfg,
                                               retry_of=sv.states[unit[0]["task_id"]].retry_of)
                            submits_left -= 1
                            if sr_.skipped:
                                rep.setdefault("skipped", {}).update(sr_.skipped)
                                for tid_, why_ in sr_.skipped.items():
                                    if why_.startswith(("queue has job", "ledger job")):
                                        report["warnings"].append(f"{rid}/{tid_}: not submitted: {why_} (the queue already holds it; the ledger will adopt or the job will finish)")
                            if sr_.job_id:
                                report["submitted"].append({"recipe": rid, "job_id": sr_.job_id, "n_tasks": len(sr_.task_ids), "array": sr_.array, "option": res.option})
                                state.setdefault("last_submit", {})[rid] = now
                                gpu_flight += res.gpus * len(sr_.task_ids)
                            time.sleep(float(cfg["controller"]["submit_pause_s"]))
                            lock.heartbeat()
                        except slurm.SubmitThrottled as e:
                            throttled_until = now + e.retry_after_s
                            state["throttled_until"] = throttled_until
                            report["errors"].append(f"{rid}: submission throttled: {e}")
                            break
                        except slurm.SubmitError as e:
                            if e.reason == "queue_unknown":                  # the pre-submission squeue refresh failed: stop submitting this tick (fail closed)
                                submits_left = 0
                            if e.reason in ("error", "unparsable"):          # scheduler trouble: back off globally; request problems are per recipe
                                throttled_until = now + float(cfg["controller"]["submit_failure_backoff_s"])
                                state["throttled_until"] = throttled_until
                            report["errors"].append(f"{rid}: submit failed ({e.reason}): {e}")
                            break
                        except slurm.ResourceError as e:
                            report["errors"].append(f"{rid}: invalid resources: {e}")
                            break
            except Exception as e:
                report["errors"].append(f"{rid}: tick error {type(e).__name__}: {e}")
                log.error("recipe %s: %s", rid, traceback.format_exc())
        state["last_tick_utc"] = report["utc"]
        state["tick_count"] = int(state.get("tick_count", 0)) + 1
        if refresh_ok:
            # counts are committed only after a successful refresh of squeue AND sacct
            state["last_good_refresh_utc"] = report["utc"]
            state["consecutive_refresh_failures"] = 0
            state["recipe_counts"] = {rid_: rep_.get("counts", {}) for rid_, rep_ in report["recipes"].items() if "counts" in rep_}
        elif refresh_ok is False:
            state["consecutive_refresh_failures"] = int(state.get("consecutive_refresh_failures", 0)) + 1
            state["last_failed_refresh_utc"] = report["utc"]
        if not dry_run:
            save_state(state)
            if write_status_file:
                try:
                    write_status(now=now, table=slurm.load_table(), snapshot=snapshot, tick_report=report)
                except Exception as e:
                    report["errors"].append(f"status: {type(e).__name__}: {e}")
        return report
    finally:
        lock.release()


def _load_jobs_state() -> dict:
    f = slurm.jobs_state_json()
    if f.exists():
        try:
            d = read_json(f)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


def _load_snapshot() -> dict:
    return _load_jobs_state().get("jobs", {})


def loop(interval: float, *, max_ticks: int | None = None, max_seconds: float | None = None, dry_run: bool = False) -> int:
    """Run tick() repeatedly until SIGTERM/SIGINT/USR1, max_ticks or max_seconds. A held lock (another controller) is skipped, not an error."""
    stop = {"flag": False}

    def handler(signum, frame):  # noqa: ANN001
        stop["flag"] = True
        log.warning("signal %s: stopping after the current tick", signum)

    for s in (_signal.SIGTERM, _signal.SIGINT, _signal.SIGUSR1):
        _signal.signal(s, handler)
    t_end = None if max_seconds is None else time.time() + max_seconds
    n = 0
    while not stop["flag"]:
        try:
            rep = tick(dry_run=dry_run)
            if rep.get("locked"):
                log.info("tick skipped: lock held by %s", rep.get("holder"))
            else:
                log.info("tick: created=%s submitted=%s collected=%s errors=%s", rep.get("created"), len(rep.get("submitted", [])), rep.get("collected"),
                         len(rep.get("errors", [])))
                for e in rep.get("errors", [])[:5]:
                    log.warning("  %s", e)
        except Exception:
            log.error("tick crashed (continuing): %s", traceback.format_exc())
        n += 1
        if (max_ticks is not None and n >= max_ticks) or (t_end is not None and time.time() >= t_end):
            break
        waited = 0.0
        while waited < interval and not stop["flag"]:
            time.sleep(min(1.0, interval - waited))
            waited += 1.0
    return EXIT_OK


# ======================================================================================================== status report


def read_candidate_counts() -> dict:
    """Candidate counts from the merged ledger if the ledger module has written it; otherwise 'unavailable' (never 0)."""
    for name in ("candidates.parquet", "candidates.tsv"):
        f = paths.LEDGER / name
        if not f.exists():
            continue
        try:
            import pandas as pd

            df = pd.read_parquet(f) if name.endswith(".parquet") else pd.read_csv(f, sep="\t")
            out: dict[str, Any] = {"file": f.name, "rows": int(len(df))}
            if "cand_id" in df.columns:
                out["unique_cand_id"] = int(df["cand_id"].nunique())
            for col in ("id_family", "family"):
                if col in df.columns:
                    out["by_family"] = {str(k): int(v) for k, v in df[col].value_counts(dropna=False).items()}
                    break
            return out
        except Exception as e:
            return {"file": f.name, "unavailable": f"{type(e).__name__}: {e}"}
    return {"unavailable": "ledger/candidates.* not written yet"}


def render_status(*, now: float, cfg: Mapping, table: slurm.JobTable, snapshot: Mapping, tick_report: Mapping | None = None) -> str:
    camp = load_campaign_config()
    limits = effective_limits(camp)
    decisions = read_decisions()
    gs = evaluate_decisions(decisions)
    dl = deadline_info(now, camp, gs)
    recipes, rerrs, rwarns = load_recipes(cfg=cfg)
    runs = list_runs()
    usage = accounting_usage()
    L: list[str] = []
    L.append("# Campaign status")
    L.append("")
    L.append(f"Generated {dl['now_utc']} by `glp1r campaign` (computational campaign state; nothing here is experimental evidence).")
    L.append("")
    L.append("## Clock")
    L.append(f"* Competition deadline: {dl['deadline_utc']} ({dl['hours_to_deadline']} h left{'; PAST THE DEADLINE: work after it is continued research, not an on-time submission' if dl['past_deadline'] else ''})")
    L.append(f"* Current generation-freeze time: **{dl['freeze_utc']}** (source: {dl['freeze_source']}; {dl['hours_to_freeze']} h left; "
             f"{'FROZEN: only evaluation/analysis tasks are launched' if dl['frozen'] else 'generation open'})")
    for w in dl["warnings"]:
        L.append(f"* WARNING {w}")
    L.append("")
    L.append("## Job refresh")
    js = _load_jobs_state()
    L.append(f"* Last successful squeue+sacct refresh: {js.get('last_ok_utc') or 'never'}; last attempt: {js.get('observed_utc') or 'never'} "
             f"(queue_ok={js.get('queue_ok')}, acct_ok={js.get('acct_ok')}). Job states and counts below are from the last successful refresh.")
    if tick_report and tick_report.get("refresh_ok") is False:
        L.append("* WARNING the latest refresh FAILED: no task was created or submitted and no counts were committed in that tick; the next tick retries.")
    L.append("")
    L.append("## Limits and accounting")
    fmt = lambda v: "no limit (null)" if v is None else str(v)  # noqa: E731
    L.append(f"* gpu_hour_limit: {fmt(limits.gpu_hours)}; gpu_count_limit: {fmt(limits.gpus)}; generated_candidate_limit: {fmt(limits.candidates)}; "
             f"require_approval_to_scale: {limits.require_approval_to_scale}")
    L.append("* Resource accounting is for reproducibility and diagnosis, not a budget.")
    tot = usage.get("totals")
    if tot:
        L.append(f"* Recorded GPU-hours (all attempts incl. failed ones): {tot['gpu_hours'] if tot['gpu_hours'] is not None else 'unknown'}"
                 f" (+ {tot['gpu_hours_provisional'] if tot['gpu_hours_provisional'] is not None else 0:.2f} provisional for running jobs); by GPU type: {tot['by_gpu_type'] or 'none yet'}; "
                 f"attempts: {tot['n_attempts']}; failed by class: {tot['failed_by_class'] or 'none'}")
    else:
        L.append("* No accounting rows yet (reports/resource_accounting.tsv).")
    for w in limits.warnings:
        L.append(f"* WARNING {w}")
    L.append("")
    L.append("## Running / queued jobs (ledger/jobs.jsonl)")
    open_e = table.open_entries()
    by_job: dict[str, list] = {}
    for e in open_e:
        by_job.setdefault(e.job_id, []).append(e)
    if not by_job:
        L.append("* none")
    for jid, es in sorted(by_job.items(), key=lambda kv: int(kv[0]))[:40]:
        states = Counter((snapshot.get(e.job_key) or {}).get("state", "UNKNOWN") for e in es)
        sub = es[0].submit
        res = sub.get("resources") or {}
        L.append(f"* job {jid} `{sub.get('job_name')}` class {sub.get('job_class')}/{sub.get('option')} {res.get('gres') or 'cpu'} "
                 f"x{len(es)} task(s): {dict(states)}")
    if len(by_job) > 40:
        L.append(f"* ... and {len(by_job) - 40} more jobs")
    L.append("")
    L.append("## Stages and decisions")
    order = cfg["stages"]["order"]
    for st in order:
        adv = [(k, v) for k, v in gs.advance.items() if k[0] == st]
        gate = cfg["stages"]["gates"].get(st)
        L.append(f"* **{st}**: advance decisions {[('/'.join([k[1]]), v) for k, v in adv] or 'none'}; gate: "
                 f"{'none (always open)' if not gate else 'needs `' + gate['decision'] + '` at stage ' + gate['stage']}")
    L.append("")
    if decisions:
        L.append("Latest decisions (reports/campaign_decisions.jsonl):")
        for d in decisions[-int(cfg["controller"]["status_keep_decisions"]):]:
            L.append(f"* {d.get('utc')} [{d.get('stage')}] **{d.get('decision')}**{' ' + str(d.get('family')) if d.get('family') else ''}: {str(d.get('rationale'))[:200]}")
    else:
        L.append("No decisions recorded yet.")
    L.append("")
    L.append("## Recipes and tasks")
    L.append("| recipe | stage | family | runnable | run | created/target | queued | running | done | retry | diagnose | other |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    diag: list[str] = []
    next_actions: list[str] = []
    n_active = 0
    for rid in sorted(recipes):
        r = recipes[rid]
        sv = survey_recipe(r, runs, table, snapshot, now, cfg, gs, limits, dl, usage)
        c = sv.counts
        n_active += 1 if sv.runnable else 0
        other = sum(v for k, v in c.items() if k not in ("queued", "running", "done", "retry_wait", "needs_diagnosis", "pending_submit"))
        L.append(f"| {rid} | {r.stage} | {r.family or '-'} | {'yes' if sv.runnable else 'no: ' + str(sv.block_reason)} | {sv.run.run_id if sv.run else '-'} | "
                 f"{len(sv.tasks)}/{r.n_tasks_target if r.n_tasks_target is not None else 'unbounded'} | {c['queued'] + c['submitting']} | {c['running']} | {c['done']} | "
                 f"{c['retry_wait']} | {c['needs_diagnosis']} | {other + c['pending_submit']} |")
        for tid, s in sv.states.items():
            if s.state == "needs_diagnosis" and len(diag) < 10:
                diag.append(f"{tid} [{s.klass}]: {s.reason}")
        if not sv.runnable and sv.block_reason and "waiting for decision" in sv.block_reason:
            next_actions.append(f"recipe `{rid}` ({r.stage}) is gated: {sv.block_reason}; record it with `glp1r campaign decide` once the evidence supports it")
        if sv.superseded_runs:
            next_actions.append(f"recipe `{rid}` changed (or its inputs changed): earlier run(s) {sv.superseded_runs} are superseded and not counted")
    if not recipes:
        L.append("| (no valid recipes in configs/recipes/) | | | | | | | | | | | |")
    for e in rerrs:
        L.append(f"\n* RECIPE ERROR {e}")
    L.append("")
    L.append("## Candidates (merged ledger, if present)")
    L.append(f"* {json.dumps(read_candidate_counts())}")
    L.append("")
    L.append("## Next actions")
    if diag:
        L.append(f"* {len(diag)}+ task(s) need diagnosis (never retried blindly):")
        L += [f"  * {d}" for d in diag]
    for a in next_actions:
        L.append(f"* {a}")
    if rerrs:
        L.append(f"* fix {len(rerrs)} recipe error(s) (see above) with `glp1r campaign validate-recipes`")
    if recipes and n_active == 0:
        L.append("* no recipe is runnable right now (see the table)")
    if not recipes:
        L.append("* write recipes in configs/recipes/ (schema: configs/recipes/README.md)")
    if dl["hours_to_freeze"] is not None and 0 < dl["hours_to_freeze"] < 48:
        L.append(f"* generation freeze in {dl['hours_to_freeze']} h: finish launching generation, shift effort to evaluation and packaging")
    if tick_report:
        L.append("")
        L.append("## Last tick")
        L.append(f"* {tick_report.get('utc')}: created {tick_report.get('created')}, submitted {len(tick_report.get('submitted', []))}, collected {tick_report.get('collected')}")
        for e in (tick_report.get("errors") or [])[:10]:
            L.append(f"* ERROR {e}")
        for w in (tick_report.get("warnings") or [])[:10]:
            L.append(f"* warning {w}")
    L.append("")
    return "\n".join(L)


def write_status(*, now: float | None = None, table: slurm.JobTable | None = None, snapshot: Mapping | None = None, tick_report: Mapping | None = None) -> Path:
    cfg = slurm.load_config()
    now = time.time() if now is None else now
    table = table or slurm.load_table()
    snapshot = snapshot if snapshot is not None else _load_snapshot()
    out = paths.REPORTS / "campaign_status.md"
    atomic_write_text(out, render_status(now=now, cfg=cfg, table=table, snapshot=snapshot, tick_report=tick_report))
    return out


# ======================================================================================================== decisions (single writer)


def record_decision(*, stage: str, decision: str, rationale: str, evidence: Sequence[str] = (), counts: Mapping | None = None, author: str = "coordinator",
                    family: str | None = None, recipe_id: str | None = None, detail: Mapping | None = None, allow_later_freeze: bool = False,
                    now: float | None = None) -> dict:
    """Append to reports/campaign_decisions.jsonl: {utc, stage, decision, rationale, evidence_paths, counts, author} (+ family / recipe_id / detail)."""
    cfg = slurm.load_config()
    verb = decision.strip().lower().replace(" ", "_")
    if not rationale or len(rationale.strip()) < 10:
        raise ValueError("a decision needs a rationale (at least a sentence): the ledger is the scientific audit trail")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", stage.strip().lower()):
        raise ValueError(f"bad stage {stage!r}")
    known = cfg["stages"]["known_decision_verbs"]
    if verb not in known and not re.fullmatch(r"[a-z][a-z0-9_]*", verb):
        raise ValueError(f"bad decision verb {decision!r}")
    rec = {"utc": utc_now_iso(), "stage": stage.strip().lower(), "decision": verb, "rationale": rationale.strip(), "evidence_paths": list(evidence),
           "counts": dict(counts or {}), "author": author}
    if family:
        rec["family"] = family
    if recipe_id:
        rec["recipe_id"] = recipe_id
    if verb == "set_generation_freeze":
        t = _parse_dt((detail or {}).get("generation_freeze_utc"))
        if t is None:
            raise ValueError("set_generation_freeze needs detail.generation_freeze_utc (ISO-8601)")
        camp = load_campaign_config()
        dl = deadline_info(now if now is not None else time.time(), camp, evaluate_decisions(read_decisions()))
        if dl["deadline_utc"] and t >= _parse_dt(dl["deadline_utc"]):
            raise ValueError("the generation freeze must precede the deadline")
        if dl["config_freeze_utc"] and t > _parse_dt(dl["config_freeze_utc"]) and not allow_later_freeze:
            raise ValueError("moving the freeze LATER than the configured time shortens the review window; pass --allow-later with a rationale that preserves review time")
        rec["detail"] = {"generation_freeze_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ")}
    elif detail:
        rec["detail"] = dict(detail)
    unknown = [] if verb in known else [f"decision verb {verb!r} has no gating effect (known: {known})"]
    rec["_warnings"] = unknown
    lock = slurm.FileLock(paths.REPORTS / ".decisions.lock", ttl_s=60, owner="decide", wait_s=30)
    with lock:
        out = {k: v for k, v in rec.items() if k != "_warnings"}
        append_jsonl(decisions_path(), out)
    return rec


# ======================================================================================================== operator helpers


def find_task(task_id: str) -> tuple[RunInfo, TaskInfo] | None:
    for run in reversed(list_runs()):
        d = run.dir / "tasks" / task_id
        if (d / slurm.TASK_SPEC_FILE).exists():
            return run, TaskInfo(task_id, d, read_json(d / slurm.TASK_SPEC_FILE), run.run_id)
    return None


def authorise_retry(task_id: str, reason: str) -> None:
    slurm.append_event({"event": "retry", "task_id": task_id, "reason": reason})


def rerun_done_task(task_id: str, reason: str) -> Path:
    """Explicit re-run of a task that has a DONE.json: archive it (history is kept), then authorise fresh attempts."""
    found = find_task(task_id)
    if not found:
        raise KeyError(task_id)
    _run, t = found
    hist = t.dir / "attempts"
    hist.mkdir(exist_ok=True)
    for name in ("DONE.json", "FAILED.json", "COLLECTED.json"):
        f = t.dir / name
        if f.exists():
            f.rename(hist / f"{len(list(hist.glob('*_' + name))) + 1:03d}_{name}")
    authorise_retry(task_id, reason)
    return t.dir


SMOKE_CPU_COMMAND = (
    'echo "SMOKE_CPU host=$(hostname -s) job=${SLURM_JOB_ID:-none} utc=$(date -u +%FT%TZ) inherited_SACCT_FORMAT=${SACCT_FORMAT:-unset}"\n'
    'echo "SLURM_FROM_COMPUTE_NODE squeue:"; squeue -h -u "$USER" -o "%i %T" | head -3\n'
    'echo "SLURM_FROM_COMPUTE_NODE test-only:"; sbatch --test-only -A gerstein -p day -t 00:05:00 --mem=1G --wrap hostname 2>&1 | head -2\n'
    'printf \'{"smoke": "cpu", "host": "%s"}\\n\' "$(hostname -s)" > smoke_result.json\n'
    'printf \'{"n_candidates_completed": null, "note": "infrastructure smoke, not a candidate run"}\\n\' > result_summary.json\n')

SMOKE_GPU_COMMAND = (
    'echo "SMOKE_GPU host=$(hostname -s) job=${SLURM_JOB_ID:-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} n_healthy=${GLP1R_N_GPU_HEALTHY:-?}"\n'
    '"${VENV_PY:-$BOLTZGEN_PY}" - <<\'PY\'\n'
    'import json, time, torch\n'
    'assert torch.cuda.is_available(), "no CUDA after the GPU guard"\n'
    'd = torch.device("cuda:0")\n'
    'a = torch.randn(4096, 4096, device=d); b = torch.randn(4096, 4096, device=d)\n'
    'torch.cuda.synchronize(); t = time.time()\n'
    'for _ in range(20):\n'
    '    c = a @ b\n'
    'torch.cuda.synchronize()\n'
    'out = {"smoke": "gpu", "device": torch.cuda.get_device_name(0), "total_mem_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),\n'
    '       "matmul_finite": bool(torch.isfinite(c).all().item()), "sec_for_20_matmuls": round(time.time() - t, 3), "torch": torch.__version__}\n'
    'json.dump(out, open("smoke_result.json", "w"))\n'
    'print("SMOKE_GPU_OK", out)\n'
    'PY\n'
    'printf \'{"n_candidates_completed": null, "note": "infrastructure smoke, not a candidate run"}\\n\' > result_summary.json\n')


def smoke_recipe(kind: str) -> Recipe:
    cfg = slurm.load_config()
    job_class = "gpu_smoke" if kind == "gpu" else "cpu_light"
    raw = {"recipe_id": f"infra_smoke_{kind}", "family": None, "backend": "infrastructure", "stage": "smoke", "role": "infrastructure",
           "resources": {"job_class": job_class, "time": "00:05:00", "mem": "8G" if kind == "cpu" else "16G", "cpus": 2 if kind == "cpu" else 4},
           "command": SMOKE_CPU_COMMAND if kind == "cpu" else SMOKE_GPU_COMMAND, "expected_outputs": ["smoke_result.json"], "scheduling": {"max_in_flight": 1},
           "description": f"wrapper end-to-end smoke ({kind}); an infrastructure check, not a scientific run"}
    rec, errs, _w = validate_recipe(raw, cfg=cfg, source="<built-in smoke>")
    if rec is None:
        raise RuntimeError("; ".join(errs))
    return rec


def submit_smoke(kind: str, *, now: float | None = None) -> dict:
    """Create and submit ONE infrastructure smoke task (tiny, <= 5 min) through exactly the wrapper path the campaign uses."""
    cfg = slurm.load_config()
    now = time.time() if now is None else now
    r = smoke_recipe(kind)
    run = create_run(r, recipe_task_hash(r), now)
    t = create_task(r, run, 0, now=now)
    res, _ = resolve_task_resources(r, t.dir, cfg)
    sr = slurm.submit(res, tasks=[{"task_id": t.task_id, "task_dir": str(t.dir), "run_id": run.run_id, "recipe_id": r.recipe_id, "stage": r.stage,
                                   "family": None, "backend": r.backend, "role": r.role, "attempt": 1}], now=now, cfg=cfg)
    return {"run_id": run.run_id, "task_id": t.task_id, "task_dir": str(t.dir), "job_id": sr.job_id, "partitions": list(res.partitions), "resources": res.to_dict()}


# ======================================================================================================== CLI


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str, sort_keys=True))


def cmd_status(a: argparse.Namespace) -> int:
    now = time.time()
    if a.sync:
        slurm.sync(now=now)
    out = write_status(now=now)
    print(out)
    if a.print:
        print(out.read_text())
    return EXIT_OK


def cmd_tick(a: argparse.Namespace) -> int:
    rep = tick(dry_run=a.dry_run, do_sync=not a.no_sync, max_submit=a.max_submit)
    _print_json(rep)
    if rep.get("locked"):
        return EXIT_LOCKED
    return EXIT_OK if not rep.get("errors") else EXIT_OK


def cmd_loop(a: argparse.Namespace) -> int:
    return loop(a.interval, max_ticks=a.max_ticks, max_seconds=a.max_seconds, dry_run=a.dry_run)


def cmd_decide(a: argparse.Namespace) -> int:
    detail = json.loads(a.detail) if a.detail else None
    if a.freeze_utc:
        detail = {**(detail or {}), "generation_freeze_utc": a.freeze_utc}
    try:
        rec = record_decision(stage=a.stage, decision=a.decision, rationale=a.rationale, evidence=a.evidence or [], counts=json.loads(a.counts) if a.counts else None,
                              author=a.author, family=a.family, recipe_id=a.recipe_id, detail=detail, allow_later_freeze=a.allow_later)
    except ValueError as e:
        print(f"decide: {e}", file=sys.stderr)
        return EXIT_ERROR
    for w in rec.pop("_warnings", []):
        print(f"warning: {w}", file=sys.stderr)
    for p in rec.get("evidence_paths", []):
        if not (paths.ROOT / p).exists() and not Path(p).exists():
            print(f"warning: evidence path does not exist: {p}", file=sys.stderr)
    _print_json(rec)
    return EXIT_OK


def cmd_freeze_check(a: argparse.Namespace) -> int:
    camp = load_campaign_config()
    gs = evaluate_decisions(read_decisions())
    dl = deadline_info(time.time(), camp, gs)
    if a.json:
        _print_json(dl)
    else:
        print(f"now {dl['now_utc']} | freeze {dl['freeze_utc']} ({dl['freeze_source']}; {dl['hours_to_freeze']} h) | deadline {dl['deadline_utc']} ({dl['hours_to_deadline']} h)")
        print("PAST THE DEADLINE" if dl["past_deadline"] else ("GENERATION FROZEN" if dl["frozen"] else "generation open"))
        for w in dl["warnings"]:
            print("warning:", w)
    return EXIT_PAST_DEADLINE if dl["past_deadline"] else (EXIT_FROZEN if dl["frozen"] else EXIT_OK)


def cmd_validate(a: argparse.Namespace) -> int:
    cfg = slurm.load_config()
    if a.files:
        n_err = 0
        for f in a.files:
            rec, errs, warns = validate_recipe(load_yaml(f), cfg=cfg, source=str(f), lenient=a.lenient)
            for w in warns:
                print("warning:", w)
            for e in errs:
                print("ERROR:", e)
            n_err += len(errs)
            if rec:
                print(f"OK {rec.recipe_id}: stage {rec.stage}, family {rec.family}, backend {rec.backend}, class {rec.resources['job_class']}, "
                      f"task hash {recipe_task_hash(rec)[:12]}")
        return EXIT_ERROR if n_err else EXIT_OK
    recipes, errs, warns = load_recipes(cfg=cfg, lenient=a.lenient)
    for w in warns:
        print("warning:", w)
    for e in errs:
        print("ERROR:", e)
    for rid, r in sorted(recipes.items()):
        print(f"OK {rid}: stage {r.stage}, family {r.family}, backend {r.backend}, class {r.resources['job_class']}, task hash {recipe_task_hash(r)[:12]}")
    print(f"{len(recipes)} valid recipe(s), {len(errs)} error(s)")
    return EXIT_ERROR if errs else EXIT_OK


def cmd_sync(a: argparse.Namespace) -> int:
    r = slurm.sync()
    _print_json({"ok": r.ok, "errors": r.errors, "open_before": r.n_open_before, "open_after": r.n_open_after, "new_attempts": r.new_attempts})
    return EXIT_OK if r.ok else EXIT_ERROR


def cmd_verify_config(a: argparse.Namespace) -> int:
    return slurm._cmd_verify(a)


def cmd_retry(a: argparse.Namespace) -> int:
    for tid in a.task_id:
        if a.rerun_done:
            rerun_done_task(tid, a.reason)
        else:
            authorise_retry(tid, a.reason)
        print(f"retry authorised for {tid}")
    return EXIT_OK


def cmd_enqueue(a: argparse.Namespace) -> int:
    cfg = slurm.load_config()
    recipes, errs, _ = load_recipes(cfg=cfg)
    if a.recipe_id not in recipes:
        print(f"unknown or invalid recipe {a.recipe_id}: {errs}", file=sys.stderr)
        return EXIT_ERROR
    r = recipes[a.recipe_id]
    run = next((x for x in reversed(list_runs()) if x.recipe_id == r.recipe_id and x.recipe_hash == recipe_task_hash(r)), None) or create_run(r, recipe_task_hash(r), time.time())
    t = create_task(r, run, a.k if a.k is not None else len(list_tasks(run)), now=time.time(), seed=a.seed)
    _print_json({"run_id": run.run_id, "task_id": t.task_id, "task_dir": str(t.dir)})
    return EXIT_OK


def cmd_test_only(a: argparse.Namespace) -> int:
    """`sbatch --test-only` for every option of every job class (or one class): nothing is submitted."""
    cfg = slurm.load_config()
    bad = 0
    for cname, cls in cfg["job_classes"].items():
        if a.job_class and cname != a.job_class:
            continue
        for i, opt in enumerate(cls["options"]):
            res = slurm.resolve_resources(cname, option=i, cfg=cfg)
            script = slurm.wrapper_script(res)
            args = slurm.sbatch_args(res, job_name=f"g1r_probe_{cname}", script=script, comment="glp1r:probe", test_only=True, cfg=cfg)
            cp = slurm.run_slurm(args, cfg=cfg)
            first = (cp.stderr + cp.stdout).strip().splitlines()
            ok = cp.ok and any("to start at" in x for x in first)
            bad += 0 if ok else 1
            print(f"{'OK ' if ok else 'BAD'} {cname:22s} {opt['name']:18s} {first[0][:140] if first else cp.error}")
    return EXIT_ERROR if bad else EXIT_OK


def cmd_smoke(a: argparse.Namespace) -> int:
    _print_json(submit_smoke(a.kind))
    return EXIT_OK


def cmd_task_info(a: argparse.Namespace) -> int:
    cfg = slurm.load_config()
    f = find_task(a.task_id)
    if not f:
        print("task not found", file=sys.stderr)
        return EXIT_ERROR
    run, t = f
    table = slurm.load_table()
    recipes, _, _ = load_recipes(cfg=cfg)
    st = derive_task_state(t, recipes.get(t.spec.get("recipe_id")), table, _load_snapshot(), time.time(), cfg)
    _print_json({"run_id": run.run_id, "task_dir": str(t.dir), "state": dataclasses.asdict(st), "attempts": table.attempts_for_task(a.task_id)})
    return EXIT_OK


def cmd_jobs(a: argparse.Namespace) -> int:
    f = slurm.jobs_tsv()
    print(f.read_text() if f.exists() else "no ledger/jobs.tsv yet (run `glp1r campaign sync`)")
    return EXIT_OK


def _add_subcommands(sub: Any) -> None:
    p = sub.add_parser("status", help="write reports/campaign_status.md")
    p.add_argument("--sync", action="store_true", help="query Slurm first")
    p.add_argument("--print", action="store_true")
    p.set_defaults(cfunc=cmd_status)
    p = sub.add_parser("tick", help="one idempotent, lock-protected controller pass")
    p.add_argument("--dry-run", action="store_true", help="decide and print what would happen; create/submit/write nothing")
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("--max-submit", type=int)
    p.set_defaults(cfunc=cmd_tick)
    p = sub.add_parser("loop", help="run tick repeatedly (hosted by slurm/campaign_controller.sbatch)")
    p.add_argument("--interval", type=float, default=60.0)
    p.add_argument("--max-ticks", type=int)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(cfunc=cmd_loop)
    p = sub.add_parser("decide", help="append a decision record to reports/campaign_decisions.jsonl")
    p.add_argument("--stage", required=True)
    p.add_argument("--decision", required=True, help="advance | hold | resume | retire | set_generation_freeze | approve_scale | adapt | note | <free text verb>")
    p.add_argument("--rationale", required=True)
    p.add_argument("--evidence", nargs="*")
    p.add_argument("--counts", help="JSON object with denominators")
    p.add_argument("--author", default=os.environ.get("GLP1R_AUTHOR", "coordinator"))
    p.add_argument("--family")
    p.add_argument("--recipe-id")
    p.add_argument("--detail", help="JSON object")
    p.add_argument("--freeze-utc", help="for set_generation_freeze: new ISO-8601 freeze time")
    p.add_argument("--allow-later", action="store_true", help="allow a freeze later than the configured one (needs a review-preserving rationale)")
    p.set_defaults(cfunc=cmd_decide)
    p = sub.add_parser("freeze-check", help="generation-freeze / deadline status; exit 10 = frozen, 11 = past the deadline")
    p.add_argument("--json", action="store_true")
    p.set_defaults(cfunc=cmd_freeze_check)
    p = sub.add_parser("validate-recipes", help="validate configs/recipes/*.yaml (or the given files)")
    p.add_argument("files", nargs="*")
    p.add_argument("--lenient", action="store_true", help="unknown keys become warnings")
    p.set_defaults(cfunc=cmd_validate)
    p = sub.add_parser("sync", help="query squeue/sacct and rebuild ledger/jobs.tsv + reports/resource_accounting.tsv")
    p.set_defaults(cfunc=cmd_sync)
    p = sub.add_parser("verify-config", help="compare configs/slurm.yaml facts with the live scheduler")
    p.set_defaults(cfunc=cmd_verify_config)
    p = sub.add_parser("retry", help="authorise fresh attempts for failed/diagnosed tasks (operator action)")
    p.add_argument("task_id", nargs="+")
    p.add_argument("--reason", default="operator retry after repair")
    p.add_argument("--rerun-done", action="store_true", help="also archive DONE.json and re-run a finished task")
    p.set_defaults(cfunc=cmd_retry)
    p = sub.add_parser("enqueue", help="create one more task of a recipe (explicit k/seed) outside the automatic top-up")
    p.add_argument("recipe_id")
    p.add_argument("--k", type=int)
    p.add_argument("--seed", type=int)
    p.set_defaults(cfunc=cmd_enqueue)
    p = sub.add_parser("test-only", help="sbatch --test-only for every job-class option (nothing is submitted)")
    p.add_argument("--job-class")
    p.set_defaults(cfunc=cmd_test_only)
    p = sub.add_parser("smoke", help="submit one tiny infrastructure smoke task through the real wrapper (cpu or gpu)")
    p.add_argument("kind", choices=["cpu", "gpu"])
    p.set_defaults(cfunc=cmd_smoke)
    p = sub.add_parser("task-info", help="state and attempts of one task")
    p.add_argument("task_id")
    p.set_defaults(cfunc=cmd_task_info)
    p = sub.add_parser("jobs", help="print ledger/jobs.tsv")
    p.set_defaults(cfunc=cmd_jobs)


def register(subparsers: Any) -> None:
    """`glp1r campaign <subcommand>` (cli.py contract)."""
    sp = subparsers.add_parser("campaign", help="resumable campaign controller: tick/loop/status/decide/freeze-check (see src/glp1r_design/campaign.py)")
    sub = sp.add_subparsers(dest="campaign_cmd", metavar="<subcommand>")
    _add_subcommands(sub)
    sp.set_defaults(func=lambda args: (sp.print_help() or EXIT_ERROR) if not getattr(args, "campaign_cmd", None) else args.cfunc(args))


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone entry point: `python -m glp1r_design.campaign <subcommand>`. The controller job and the wrappers use this form so that a
    half-written sibling module (the shared glp1r CLI imports every command module) can never take the campaign down."""
    ap = argparse.ArgumentParser(prog="python -m glp1r_design.campaign", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="campaign_cmd", metavar="<subcommand>")
    _add_subcommands(sub)
    args = ap.parse_args(argv)
    if not getattr(args, "campaign_cmd", None):
        ap.print_help()
        return EXIT_ERROR
    return int(args.cfunc(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
