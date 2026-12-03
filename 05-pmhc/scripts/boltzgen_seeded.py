#!/usr/bin/env python
"""Seeded launcher for the BoltzGen CLI (BoltzGen 0.3.2 has no ``--seed`` option).

Usage (run with the BoltzGen venv python, ``$BOLTZGEN_PY``; everything after the launcher's own options is passed to BoltzGen
unchanged)::

    $BOLTZGEN_PY scripts/boltzgen_seeded.py --seed 11 [--deterministic] [--seed-record PATH] \
        run spec.yaml --output OUT --protocol peptide-anything --num_designs 20 --cache "$BOLTZGEN_MODELS" ...

What it does (verified against the installed 0.3.2 code, see reports/backends.md section 3.5):

1. re-executes itself once with ``PYTHONHASHSEED=<seed>`` (set-iteration order of strings is then reproducible);
2. seeds python ``random``, ``numpy.random`` (global state), ``torch`` and all CUDA generators;
3. BoltzGen's featurizer draws fresh OS entropy (``np.random.default_rng(None)``) for every sample: this is patched so that
   a ``None`` seed returns a generator derived from (seed, worker id, call counter), which is deterministic as long as the
   number of DataLoader workers is unchanged;
4. ``run`` / ``execute`` are forced to ``--no_subprocess`` and ``--devices 1`` (steps would otherwise run in child processes that
   do not inherit the seeds; BoltzGen documents ``--no_subprocess`` as unsafe for more than one device);
5. every pipeline step (design, inverse_folding, folding, design_folding, analysis, filtering) is re-seeded from
   ``seed + step offset`` when it starts, so a step's output does not depend on which earlier steps were executed in the same
   process (resumability with ``--reuse`` / ``--steps``);
6. ``--deterministic`` additionally asks torch for deterministic algorithms (``warn_only``), disables cuDNN benchmarking and sets
   ``CUBLAS_WORKSPACE_CONFIG``; this can slow things down and does not guarantee bitwise identical output (see report).

It does NOT make GPU results bitwise reproducible in general: non-deterministic CUDA kernels, bf16 autocast, cuequivariance
kernels and different GPU types can change coordinates. Whether two runs with the same seed gave identical backbones on a given
GPU type must be MEASURED (reports/backends.md); the seed is provenance, not a reproducibility guarantee.

A JSON record (seed, versions, patched components, argv, exit code, UTC times) is written to ``--seed-record`` (default:
``<OUTPUT>/seed_record_<utc>.json`` when ``--output`` is present, otherwise ``./seed_record_<utc>.json``). The exit code of
BoltzGen is propagated; a failure is recorded as a failure.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path

STEP_OFFSETS = {
    "design": 0,
    "inverse_folding": 1,
    "folding": 2,
    "design_folding": 3,
    "affinity": 4,
    "analysis": 5,
    "filtering": 6,
}
SEED_MAX = 2**31 - 1
BOLTZGEN_NO_SUBPROCESS_COMMANDS = {"run", "execute"}


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_own_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--seed", type=int, required=True, help=f"generation seed (0..{SEED_MAX}); recorded as provenance")
    ap.add_argument("--deterministic", action="store_true", help="request deterministic torch/cuDNN algorithms (warn_only)")
    ap.add_argument("--seed-record", default=None, help="where to write the JSON record (default: next to --output)")
    ap.add_argument("--no-reexec", action="store_true", help="do not re-exec with PYTHONHASHSEED (tests only)")
    ns, rest = ap.parse_known_args(argv)
    if not (0 <= ns.seed <= SEED_MAX):
        ap.error(f"--seed must be within 0..{SEED_MAX}")
    return ns, rest


def _maybe_reexec(seed: int, argv: list[str], no_reexec: bool) -> None:
    """PYTHONHASHSEED must be set before the interpreter starts; re-exec once (cheap: nothing heavy is imported yet)."""
    if no_reexec or os.environ.get("PYTHONHASHSEED") == str(seed):
        return
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *argv], env)


def _find_output(args: list[str]) -> Path | None:
    for i, a in enumerate(args):
        if a == "--output" and i + 1 < len(args):
            return Path(args[i + 1])
        if a.startswith("--output="):
            return Path(a.split("=", 1)[1])
    return None


def _command(args: list[str]) -> str | None:
    for a in args:
        if not a.startswith("-"):
            return a
    return None


def _force_single_process(args: list[str]) -> tuple[list[str], list[str]]:
    """Return (args, notes) with --no_subprocess / --devices 1 enforced for run/execute."""
    notes: list[str] = []
    cmd = _command(args)
    if cmd not in BOLTZGEN_NO_SUBPROCESS_COMMANDS:
        return args, notes
    out = list(args)
    if "--no_subprocess" not in out:
        out.append("--no_subprocess")
        notes.append("added --no_subprocess (seeds must reach every pipeline step)")
    dev = None
    for i, a in enumerate(out):
        if a == "--devices" and i + 1 < len(out):
            dev = out[i + 1]
        elif a.startswith("--devices="):
            dev = a.split("=", 1)[1]
    if dev is None:
        out += ["--devices", "1"]
        notes.append("added --devices 1")
    elif dev != "1":
        raise SystemExit(f"boltzgen_seeded.py supports exactly one device (got --devices {dev}); use one process per GPU")
    return out, notes


def _seed_everything(seed: int, deterministic: bool) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _patch_default_rng(base_seed: int) -> dict:
    """np.random.default_rng(None) -> deterministic generator (seed, worker id + 1, call counter)."""
    import numpy as np
    import torch.utils.data as tud

    if getattr(np.random.default_rng, "_glp1r_seeded", False):
        return {"default_rng_patched": True, "already": True}
    original = np.random.default_rng
    counter = {"n": 0}

    def seeded_default_rng(seed=None):
        if seed is not None:
            return original(seed)
        counter["n"] += 1
        info = tud.get_worker_info()
        worker = 0 if info is None else info.id + 1
        return original([int(base_seed), int(worker), int(counter["n"])])

    seeded_default_rng._glp1r_seeded = True  # type: ignore[attr-defined]
    seeded_default_rng._glp1r_original = original  # type: ignore[attr-defined]
    np.random.default_rng = seeded_default_rng
    return {"default_rng_patched": True, "already": False}


def _patch_step_reseed(base_seed: int, deterministic: bool) -> list[str]:
    """Wrap Task.run of the step classes so each step starts from seed + offset and releases cached CUDA memory at the end."""
    import gc

    patched: list[str] = []

    def wrap(cls) -> None:
        orig = cls.run
        if getattr(orig, "_glp1r_wrapped", False):
            return

        def run(self, *a, **k):
            step = os.environ.get("BOLTZGEN_PIPELINE_STEP", "unknown")
            _seed_everything(base_seed + STEP_OFFSETS.get(step, 9), deterministic)
            print(f"[boltzgen_seeded] step={step} reseeded with {base_seed + STEP_OFFSETS.get(step, 9)}", flush=True)
            try:
                return orig(self, *a, **k)
            finally:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

        run._glp1r_wrapped = True  # type: ignore[attr-defined]
        cls.run = run
        patched.append(f"{cls.__module__}.{cls.__name__}.run")

    from boltzgen.task.analyze.analyze import Analyze
    from boltzgen.task.filter.filter import Filter
    from boltzgen.task.predict.predict import Predict

    for c in (Predict, Analyze, Filter):
        wrap(c)
    return patched


def _versions() -> dict:
    out: dict = {"python": sys.version.split()[0], "executable": sys.executable}
    try:
        import importlib.metadata as md

        for p in ("boltzgen", "torch", "numpy", "pytorch-lightning", "cuequivariance"):
            try:
                out[p] = md.version(p)
            except md.PackageNotFoundError:
                out[p] = None
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        out["cuda_runtime"] = torch.version.cuda
        out["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            out["gpu_name"] = torch.cuda.get_device_name(0)
            out["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception:  # noqa: BLE001
        pass
    return out


def _write_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ns, rest = _parse_own_args(argv)
    _maybe_reexec(ns.seed, argv, ns.no_reexec)

    rest, notes = _force_single_process(rest)
    out_dir = _find_output(rest)
    rec_path = Path(ns.seed_record) if ns.seed_record else (out_dir or Path(".")) / f"seed_record_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"

    record: dict = {
        "schema": "glp1r.boltzgen_seeded.v1",
        "seed": ns.seed,
        "deterministic_flag": bool(ns.deterministic),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "argv_boltzgen": rest,
        "launcher_notes": notes,
        "step_seed_offsets": STEP_OFFSETS,
        "started_utc": _utc(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "reproducibility_statement": (
            "seeded generation; bitwise reproducibility across runs/GPU types is NOT guaranteed and must be measured"
        ),
    }
    t0 = time.time()
    rc = 1
    try:
        _seed_everything(ns.seed, ns.deterministic)
        record["patches"] = _patch_default_rng(ns.seed)
        record["step_patches"] = _patch_step_reseed(ns.seed, ns.deterministic)
        record["versions"] = _versions()
        from boltzgen.cli import boltzgen as bg

        sys.argv = ["boltzgen", *rest]
        try:
            bg.main()
            rc = 0
        except SystemExit as e:  # argparse errors / explicit exits
            rc = int(e.code) if isinstance(e.code, int) else (0 if e.code in (None, 0) else 1)
    except BaseException as e:  # noqa: BLE001 -- recorded, then re-raised as non-zero exit
        record["exception"] = f"{type(e).__name__}: {e}"
        rc = rc if rc not in (0, None) else 1
        raise
    finally:
        record["exit_code"] = rc
        record["finished_utc"] = _utc()
        record["elapsed_s"] = round(time.time() - t0, 1)
        try:
            _write_record(rec_path, record)
        except OSError as e:  # never mask the real outcome
            print(f"[boltzgen_seeded] could not write {rec_path}: {e}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
