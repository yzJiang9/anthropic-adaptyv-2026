"""Evidence depth of a candidate: the autopilot's FINALIST definition applied to the merged ledger (docs/evidence_depth_selection_spec.md).

Why this module exists (independent review 2026-10-14): the provisional top 20 were chosen by composite rank among all gated-in candidates although only 2 of
them had the full finalist evidence. Exploratory ranking (to allocate compute) and the final-submission pool must be explicitly different things. This module
turns "has the full evidence" into a candidate-level field that the ranker, the export and the readiness file all read in the same way.

Definition (identical to ``autopilot.finalist_required`` for the shipped ``configs/predict.yaml``; a test compares the two row lists):

* the REQUIRED rows are the combinations (predictor, receptor model, terminal scenario, seed) of ``configs/predict.yaml profiles.<profile>`` (default
  ``finalist``): Boltz-2 = receptor models x scenarios x the profile's seeds, AF2-multimer v3 = receptor models x scenarios x ONE row (its five parameter sets
  live inside the row); with the shipped profile 4 x 4 x 5 + 4 x 4 x 1 = 96 rows;
* a required row is PRESENT when the ledger holds an ``ok``, stratum-valid prediction row of that combination whose template mode is
  ``receptor_template_only`` (the finalist plans never use another mode; an assisted row never fulfils a required row);
* a required row is EVALUATED when, in addition, the geometry module produced a result for that structure (``geom_contact_class`` is not null);
* ``complete`` = every required row is present AND evaluated; ``partial`` = not complete, but at least one ok row exists beyond the triage/screen rows
  (the rows the cheap profiles already produce; the autopilot calls this "deep checks started"); ``minimal`` = everything else (this includes a candidate
  without any ok row: the count columns then say 0).

Honesty rules: a missing geometry result is "not analysed yet", never a failure; a failed or infrastructure-failed row (preempted node, bad GPU, cancelled job)
is not a molecular failure and not evidence either: it is simply absent. Depth never changes a gate, an axis, an order, a diversity cap or the
terminal-robustness class; it only decides whether a candidate may enter the FINAL pool (``selection.require_evidence_depth``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import common
from .schemas import Layout

DEPTHS = ("minimal", "partial", "complete")                       # candidate depth, increasing
DEPTH_RANK = {d: i for i, d in enumerate(DEPTHS)}
REQUIRE_LEVELS = ("any", "partial", "complete")                   # configs/ranking.yaml selection.require_evidence_depth: the MINIMUM depth of the final pool
REQUIRE_RANK = {"any": 0, "partial": 1, "complete": 2}
EXPLORATORY_LABEL = "exploratory: evidence incomplete"
POOL_LABELS = ("final_pool", "final_reserve", "provisional_complete", EXPLORATORY_LABEL)
PREDICTOR_NAMES = {"boltz2": "boltz2", "af2": "af2_multimer_v3"}   # predict.yaml profile aliases -> predictor names in prediction rows (predict.PREDICTOR_*)
TEMPLATE_MODE = "receptor_template_only"
DEPTH_COLUMNS = ("rank_evidence_depth", "rank_depth_required_n", "rank_depth_ok_n", "rank_depth_geometry_n", "rank_depth_gaps")
EVIDENCE_DEPTH_KEYS = ("profile", "predict_config", "not_applicable")
KEY_COLS = ["predictor", "model_id", "terminal_scenario", "seed"]


class DepthConfigError(ValueError):
    """The evidence-depth configuration cannot be turned into a required-row list."""


class DepthConfigMissing(DepthConfigError):
    """configs/predict.yaml (the source of the required-row list) does not exist in this root."""


@dataclass(frozen=True)
class DepthSpec:
    required: tuple          # ((predictor, model_id, terminal_scenario, seed), ...) in profile order
    screen: frozenset        # rows the triage/screen profiles already produce (not "deep checks")
    not_applicable: tuple    # ((predictor, model_id), ...) explicitly exempted by configs/ranking.yaml (default none)
    profile: str
    source: str              # path of the predict config relative to the root
    source_sha256: str | None

    @property
    def n_required(self) -> int:
        return len(self.required)

    @property
    def rows_sha256(self) -> str:
        return common.json_hash([list(r) for r in self.required])

    def classes(self) -> list[tuple[str, str]]:
        return list(dict.fromkeys((r[0], r[1]) for r in self.required))

    def as_report(self) -> dict[str, Any]:
        per_class = {f"{p}|{m}": sum(1 for r in self.required if r[0] == p and r[1] == m) for p, m in self.classes()}
        return {"profile": self.profile, "source": self.source, "source_sha256": self.source_sha256, "n_required": self.n_required,
                "required_rows_sha256": self.rows_sha256, "required_per_class": per_class,
                "n_screen_rows": sum(1 for r in self.required if r in self.screen),
                "not_applicable": [{"predictor": p, "model_id": m} for p, m in self.not_applicable]}


# --------------------------------------------------------------------------------------------- required rows


def _merge_predict_config(user: Mapping[str, Any]) -> dict[str, Any]:
    """The same merge as ``predict.load_config`` (defaults + the user file, one level of nesting plus the profile dictionaries), but for any predict.yaml."""
    from . import predict                                   # lazily: DEFAULTS only (this module stays importable without the prediction stack)

    cfg = json.loads(json.dumps(predict.DEFAULTS))
    for k, v in (user or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            for k2, v2 in v.items():
                if isinstance(v2, dict) and isinstance(cfg[k].get(k2), dict):
                    cfg[k][k2].update(v2)
                else:
                    cfg[k][k2] = v2
        else:
            cfg[k] = v
    return cfg


def required_rows(profiles: Mapping[str, Any], profile: str = "finalist", not_applicable: Sequence[tuple[str, str]] = ()
                  ) -> tuple[list[tuple[str, str, str, int]], frozenset, list[tuple[str, str]]]:
    """(required rows, screen rows, exempted classes) of ``profiles[profile]``; the rule of ``autopilot.finalist_required``. Raises DepthConfigError for an
    empty list (never an empty conjunction), a repeated row or an unknown predictor alias."""
    prof = profiles.get(profile)
    if not isinstance(prof, Mapping):
        raise DepthConfigError(f"profile {profile!r} not found in the predict configuration (known: {sorted(profiles)})")
    na = {(str(p), str(m)) for p, m in not_applicable}
    rows: list[tuple[str, str, str, int]] = []
    exempt: list[tuple[str, str]] = []
    try:
        for alias in prof["predictors"]:
            if alias not in PREDICTOR_NAMES:
                raise DepthConfigError(f"profile {profile!r}: unknown predictor alias {alias!r} (known: {sorted(PREDICTOR_NAMES)})")
            seeds = [int(s) for s in (prof["boltz2"]["seeds"] if alias == "boltz2" else list(prof["af2"]["seeds"])[:1])]
            for m in prof["receptor_models"]:
                if (PREDICTOR_NAMES[alias], str(m)) in na:
                    exempt.append((PREDICTOR_NAMES[alias], str(m)))
                    continue
                rows += [(PREDICTOR_NAMES[alias], str(m), str(sc), int(sd)) for sc in prof["scenarios"] for sd in seeds]
    except (KeyError, TypeError, ValueError) as e:
        raise DepthConfigError(f"profile {profile!r} is incomplete or malformed ({type(e).__name__}: {e})") from e
    if not rows:
        raise DepthConfigError(f"profile {profile!r} yields no required prediction row: an empty list would make every candidate 'complete'")
    if len(set(rows)) != len(rows):
        raise DepthConfigError(f"profile {profile!r} lists a required prediction row more than once (repeated model, scenario or seed)")
    unknown_na = sorted(na - set(exempt))
    if unknown_na:
        raise DepthConfigError(f"selection.evidence_depth.not_applicable lists {unknown_na}, which are not part of profile {profile!r}")
    screen: set[tuple[str, str, str, int]] = set()
    for pn in ("triage", "screen"):
        p = profiles.get(pn) or {}
        if "boltz2" in (p.get("predictors") or []):
            screen |= {(PREDICTOR_NAMES["boltz2"], str(m), str(sc), int(sd)) for m in p["receptor_models"] for sc in p["scenarios"] for sd in p["boltz2"]["seeds"]}
    return rows, frozenset(screen), exempt


def parse_not_applicable(raw: Any) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for it in (raw or []):
        if not (isinstance(it, Mapping) and set(it) == {"predictor", "model_id"} and all(isinstance(it[k], str) and it[k].strip() for k in it)):
            raise DepthConfigError("selection.evidence_depth.not_applicable entries must be {predictor: <name>, model_id: <id>}")
        out.append((it["predictor"].strip(), it["model_id"].strip()))
    return out


def build_spec(selection_cfg: Mapping[str, Any], layout: Layout) -> DepthSpec:
    """Required-row list from ``selection.evidence_depth`` of configs/ranking.yaml and the predict configuration of THIS root."""
    ed = selection_cfg.get("evidence_depth") or {}
    if not isinstance(ed, Mapping) or set(ed) - set(EVIDENCE_DEPTH_KEYS):
        raise DepthConfigError(f"selection.evidence_depth may only contain {EVIDENCE_DEPTH_KEYS}")
    profile = str(ed.get("profile", "finalist"))
    rel = str(ed.get("predict_config", "configs/predict.yaml"))
    path = layout.abs(rel)
    try:
        Path(os.path.normpath(path)).relative_to(layout.root)            # lexical containment (a symlinked config file is the owner's choice); `..` cannot leave the root
    except ValueError:
        raise DepthConfigError(f"selection.evidence_depth.predict_config {rel!r} lies outside the project root") from None
    if not path.exists():
        raise DepthConfigMissing(f"the predict configuration {rel!r} that defines the required prediction rows does not exist in this root")
    try:
        user = common.load_yaml(path) or {}
    except Exception as e:                                   # noqa: BLE001 - a YAML syntax error in an edit: report it, never a traceback
        raise DepthConfigError(f"{rel} cannot be read: {type(e).__name__}: {e}") from e
    if not isinstance(user, Mapping):
        raise DepthConfigError(f"{rel} must contain a YAML mapping")
    cfg = _merge_predict_config(user)
    rows, screen, exempt = required_rows(cfg["profiles"], profile, parse_not_applicable(ed.get("not_applicable")))
    return DepthSpec(tuple(rows), screen, tuple(exempt), profile, rel, common.sha256_file(path))


# --------------------------------------------------------------------------------------------- depth per candidate


def _frame(ids: Sequence[str], depth: Sequence[Any], n_req: Any, n_ok: Any, n_geom: Any, gaps: Sequence[Any]) -> pd.DataFrame:
    """Depth table indexed by cand_id (positional columns: arrays and lists only, a Series here would be re-aligned to the index)."""
    return pd.DataFrame({"rank_evidence_depth": np.array(list(depth), dtype=object),
                         "rank_depth_required_n": pd.array(n_req, dtype="Int64"), "rank_depth_ok_n": pd.array(n_ok, dtype="Int64"),
                         "rank_depth_geometry_n": pd.array(n_geom, dtype="Int64"), "rank_depth_gaps": np.array(list(gaps), dtype=object)},
                        index=pd.Index(list(ids), name="cand_id"))


def unavailable_frame(ids: Sequence[str]) -> pd.DataFrame:
    """Depth columns when no required-row list exists in this root (gate ``any``): explicit nulls, never a depth that was not measured."""
    n = len(ids)
    return _frame(ids, [None] * n, [pd.NA] * n, [pd.NA] * n, [pd.NA] * n, [None] * n)


def compute_depth(pred: pd.DataFrame, cand_ids: Sequence[str], spec: DepthSpec) -> pd.DataFrame:
    """Depth of every candidate in ``cand_ids`` from the ledger predictions table (all statuses). Deterministic; independent of every ranking column."""
    ids = list(cand_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("compute_depth: candidate ids must be unique")
    n, nr = len(ids), spec.n_required
    P = np.zeros((n, nr), dtype=bool)          # required row present (ok prediction)
    G = np.zeros((n, nr), dtype=bool)          # ... and evaluated by the geometry module
    need = {"cand_id", "predictor", "model_id", "terminal_scenario", "seed", "status", "template_mode"}
    if n and not pred.empty and need <= set(pred.columns):
        ok = pred["status"].eq("ok") & pred["template_mode"].eq(TEMPLATE_MODE)
        if "stratum_valid" in pred.columns:
            ok &= pred["stratum_valid"].fillna(False).astype(bool)          # the same replicate rule as rank.replicate_table
        rows = pred.loc[ok, ["cand_id", "predictor", "model_id", "terminal_scenario", "seed"]].copy()
        rows["seed"] = pd.to_numeric(rows["seed"], errors="coerce")
        has_geom = (pred.loc[ok, "geom_contact_class"].notna() & pred.loc[ok, "geom_contact_class"].astype(str).str.strip().ne("")
                    if "geom_contact_class" in pred.columns else pd.Series(False, index=rows.index))
        rows["_g"] = has_geom.to_numpy(dtype=bool)
        sd = rows["seed"].astype("float64").to_numpy()
        rows = rows[np.isfinite(sd) & (sd == np.floor(sd))].copy()           # a seed is an integer: 11.5 must not be truncated into the required seed 11; NaN/inf are no seed
        rows["seed"] = rows["seed"].astype(int)
        req = pd.DataFrame(list(spec.required), columns=KEY_COLS)
        req["_r"] = np.arange(nr)
        m = rows.merge(req, on=KEY_COLS, how="inner")
        if len(m):
            ci = pd.Index(ids).get_indexer(m["cand_id"])
            keep = ci >= 0
            ci, ri, gg = ci[keep], m["_r"].to_numpy()[keep], m["_g"].to_numpy(dtype=bool)[keep]
            P[ci, ri] = True
            G[ci[gg], ri[gg]] = True
    is_screen = np.array([r in spec.screen for r in spec.required], dtype=bool)
    n_ok, n_geom = P.sum(axis=1), G.sum(axis=1)
    deep_ok = (P & ~is_screen[None, :]).sum(axis=1)
    depth = np.where(n_geom == nr, "complete", np.where(deep_ok > 0, "partial", "minimal"))
    classes = spec.classes()
    cls_idx = {c: j for j, c in enumerate(classes)}
    onehot = np.zeros((nr, len(classes)), dtype=np.int64)
    for k, r in enumerate(spec.required):
        onehot[k, cls_idx[(r[0], r[1])]] = 1
    miss_pred = (~P).astype(np.int64) @ onehot
    miss_geom = (P & ~G).astype(np.int64) @ onehot
    labels = [f"{p}|{m_}" for p, m_ in classes]
    gaps: list[str] = []
    for i in range(n):
        if depth[i] == "complete":
            gaps.append("{}")
            continue
        g: dict[str, dict[str, int]] = {}
        mp = {labels[j]: int(miss_pred[i, j]) for j in range(len(labels)) if miss_pred[i, j]}
        mg = {labels[j]: int(miss_geom[i, j]) for j in range(len(labels)) if miss_geom[i, j]}
        if mp:
            g["missing_prediction"] = mp
        if mg:
            g["missing_geometry"] = mg
        gaps.append(json.dumps(g, sort_keys=True, separators=(",", ":")))
    return _frame(ids, depth, [nr] * n, n_ok.tolist(), n_geom.tolist(), gaps)


def depth_ok_mask(depth: Sequence[Any], require: str) -> np.ndarray:
    """Candidates whose depth satisfies the configured minimum; ``any`` admits everybody (including an unknown depth), a stricter level admits only a known depth
    that reaches it (an unknown depth is never sufficient)."""
    if require not in REQUIRE_RANK:
        raise DepthConfigError(f"require_evidence_depth must be one of {REQUIRE_LEVELS}, got {require!r}")
    n = len(depth)
    if require == "any":
        return np.ones(n, dtype=bool)
    need = REQUIRE_RANK[require]
    return np.array([(d in DEPTH_RANK) and DEPTH_RANK[d] >= need for d in depth], dtype=bool)


def pool_labels(depth: Sequence[Any], rankable: np.ndarray, selected: np.ndarray, reserve: np.ndarray, provisional: np.ndarray) -> list[str | None]:
    """``rank_pool_label``: the depth statement comes first, so an exploratory-only candidate is never presented as part of a pool (also under ``any``).
    Unknown depth (no required-row list in this root) leaves the label null."""
    out: list[str | None] = []
    for i, d in enumerate(depth):
        if d not in DEPTH_RANK or not rankable[i]:
            out.append(None)
        elif d != "complete":
            out.append(EXPLORATORY_LABEL)
        elif selected[i]:
            out.append("final_pool")
        elif reserve[i]:
            out.append("final_reserve")
        elif provisional[i]:
            out.append("provisional_complete")
        else:
            out.append(None)
    return out


# --------------------------------------------------------------------------------------------- pool composition


def _nonempty(s: pd.Series) -> pd.Series:
    t = s.astype("object")
    return t.where(t.notna() & t.astype(str).str.strip().ne("") & t.astype(str).str.lower().ne("nan"), None)


def effective_root(frame: pd.DataFrame) -> pd.Series:
    """Independent generation root of each candidate: the stage-1 root lineage of a staged chain (``gen_root_lineage_id``), else the primary lineage of the root
    ancestor (``rank_cluster_lineage``), else the primary lineage. Sequence variants and staged extensions of one backbone share it."""
    out = pd.Series([None] * len(frame), index=frame.index, dtype="object")
    for col in ("gen_root_lineage_id", "rank_cluster_lineage", "id_primary_lineage_id"):
        if col in frame.columns:
            v = _nonempty(frame[col])
            out = out.where(out.notna(), v)
    return out


def _vc(s: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(_nonempty(s).fillna("null").value_counts().items(), key=lambda kv: str(kv[0]))}


def pool_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Composition of a candidate pool (rows of the merged candidate+ranking table): counts only, computed from ledger/ranking columns."""
    n = int(len(frame))
    out: dict[str, Any] = {"n": n}
    if n == 0:
        return out | {"effective_independent_root_lineages": 0, "pose_groups": 0, "sequence_clusters": 0, "families": {}}
    roots = effective_root(frame)
    out["effective_independent_root_lineages"] = int(roots.dropna().nunique())
    out["n_without_root_label"] = int(roots.isna().sum())
    out["max_per_root_lineage"] = int(roots.dropna().value_counts().max()) if roots.notna().any() else 0
    for key, col in (("pose_groups", "clu_pose_group"), ("sequence_clusters", "clu_sequence_id")):
        if col in frame.columns:
            v = _nonempty(frame[col])
            out[key] = int(v.dropna().astype(str).nunique())
            out[f"n_without_{key[:-1] if key.endswith('s') else key}"] = int(v.isna().sum())
            out[f"max_per_{key[:-1]}"] = int(v.dropna().astype(str).value_counts().max()) if v.notna().any() else 0
        else:
            out[key] = None
    out["families"] = _vc(frame["id_family"]) if "id_family" in frame.columns else {}
    for key, col in (("novelty_review", "nov_eligibility_review"), ("eligibility_review", "rev_eligibility_review"), ("terminal_robustness", "rev_terminal_robustness"),
                     ("second_predictor", "rev_terminal_second_predictor"), ("evidence_depth", "rank_evidence_depth"), ("format_flag", "rev_terminal_format_flag")):
        if col in frame.columns:
            out[key] = _vc(frame[col])
    return out


def shortfall(n_pool: int, n_reserve: int, cap: int, target: int, reserve_target: int) -> dict[str, Any]:
    """Exact shortfall of a pool against the submission cap/target and the reserve target (never negative)."""
    want = min(int(cap), int(target))
    return {"target": int(target), "cap": int(cap), "reserve_target": int(reserve_target), "n_pool": int(n_pool), "n_reserve": int(n_reserve),
            "shortfall_pool": max(0, want - int(n_pool)), "shortfall_reserve": max(0, int(reserve_target) - int(n_reserve))}


def shortfall_text(what: str, sf: Mapping[str, Any], *, with_reserve: bool = True) -> str:
    """One sentence with the exact numbers: pool size against the slots and (optionally) the reserve against its target."""
    t = f"{what}: {sf['n_pool']} candidate(s) for {min(sf['cap'], sf['target'])} slot(s) (shortfall {sf['shortfall_pool']})"
    return t + (f"; reserve {sf['n_reserve']} of {sf['reserve_target']} (shortfall {sf['shortfall_reserve']})" if with_reserve else "")
