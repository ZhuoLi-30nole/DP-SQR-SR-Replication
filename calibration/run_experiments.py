#!/usr/bin/env python3
"""Run reproducible synthetic experiments in independent worker processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

# Set this before NumPy/SciPy imports, including in each macOS spawn child.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from threadpoolctl import threadpool_limits  # noqa: E402

from dpsqr_study.experiments import build_tasks, simulate  # noqa: E402
from dpsqr_study.theory import continuous_bounds  # noqa: E402
from source_compatibility import compatible_source  # noqa: E402

NAMES = ("main", "heavy_tail", "working_size", "calibration")
BLAS_LIMIT = None


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".",
        suffix=".tmp", delete=False
    ) as target:
        try:
            json.dump(value, target, ensure_ascii=False, allow_nan=False, sort_keys=True)
            target.write("\n")
            name = target.name
        except BaseException:
            Path(target.name).unlink(missing_ok=True)
            raise
    os.replace(name, path)


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"This output directory is already running: {out}") from error
        yield


def source_hash():
    files = [Path(__file__), *sorted((ROOT / "src").rglob("*.py"))]
    digest = hashlib.sha256()
    for file in files:
        digest.update(str(file.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def worker_setup():
    global BLAS_LIMIT
    BLAS_LIMIT = threadpool_limits(limits=1)


def worker_count(args):
    if args.workers is not None:
        if args.workers < 1:
            raise ValueError("--workers must be >= 1")
        return args.workers
    cap = {"main": 3, "heavy_tail": 3, "working_size": 4, "calibration": 5}
    default = 2 if args.profile == "smoke" else cap[args.experiment]
    if args.experiment == "calibration" and args.calibration_engine == "dense":
        default = min(default, 2)
    return min(default, os.cpu_count() or 1)


def execute(args, protocol, out, workers):
    repetitions = args.repeats if args.repeats is not None else (
        2 if args.profile == "smoke" else protocol["repeats"])
    if repetitions < 1 or (args.max_jobs is not None and args.max_jobs < 1):
        raise ValueError("Repetitions and job limits must be positive.")
    tasks = build_tasks(args.experiment, protocol, repetitions, args.profile)
    engine = args.calibration_engine if args.experiment == "calibration" else None
    settings = dict(experiment=args.experiment, profile=args.profile, protocol=protocol,
                    calibration_engine=engine, source_sha256=source_hash(),
                    python=sys.version.split()[0], numpy=version("numpy"),
                    scipy=version("scipy"))
    with output_lock(out):
        job_dir = out / "checkpoints"
        job_dir.mkdir(exist_ok=True)
        manifest = out / "manifest.json"
        start = datetime.now(timezone.utc).isoformat()
        legacy_source = None
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            old_settings = dict(previous["settings"])
            old_source = old_settings.pop("source_sha256")
            other_settings = {key: value for key, value in settings.items() if key != "source_sha256"}
            if old_settings != other_settings or not compatible_source(old_source, settings["source_sha256"]):
                raise ValueError("Output manifest differs in design, code, engine or library versions. "
                                 "Use a separate --out directory.")
            start = previous["started_utc"]
            legacy_source = previous.get("legacy_checkpoint_source_sha256")
            if old_source != settings["source_sha256"] and legacy_source is None:
                legacy_source = old_source
        if args.experiment == "calibration" and args.profile == "paper":
            atomic_json(out / "theory_bounds.json", continuous_bounds(protocol["calibration"]))
        run_manifest = dict(settings=settings, started_utc=start,
                            expected_jobs=[task.key for task in tasks])
        if legacy_source is not None:
            run_manifest["legacy_checkpoint_source_sha256"] = legacy_source
        atomic_json(manifest, run_manifest)
        pending = [task for task in tasks if not (job_dir / (task.key + ".json")).is_file()]
        selected = pending if args.max_jobs is None else pending[:args.max_jobs]
        complete = len(tasks) - len(pending)
        print(f"{args.experiment}/{args.profile}: completed {complete}/{len(tasks)}, "
              f"starting {len(selected)} with {workers} worker(s) in {out}", flush=True)
        if not selected:
            return
        failures = []
        with ProcessPoolExecutor(max_workers=min(workers, len(selected)),
                                 mp_context=mp.get_context("spawn"),
                                 initializer=worker_setup) as pool:
            futures = {pool.submit(simulate, task, protocol, args.profile, engine): task
                       for task in selected}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    failures.append((task.key, str(error)))
                    print(f"FAILED {task.key}: {error}", file=sys.stderr, flush=True)
                    continue
                result["source_sha256"] = settings["source_sha256"]
                atomic_json(job_dir / (task.key + ".json"), result)
                complete += 1
                print(f"{complete}/{len(tasks)} {task.key} ({result['seconds']:.1f} s)",
                      flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} task(s) failed; successful checkpoints were saved.")
        if complete < len(tasks):
            print("Task limit reached. Continue with the same output directory and repetition count.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=NAMES)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/protocol.json")
    parser.add_argument("--profile", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--max-jobs", type=int, help="Execute at most this many incomplete jobs.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--calibration-engine", choices=("bridge", "dense"), default="bridge")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    if args.experiment != "calibration" or args.calibration_engine != "bridge":
        parser.error("Use the calibration bridge engine.")
    if args.authorize_formal:
        if args.repeats != 300 or args.config.resolve() != (ROOT / "configs/formal_candidate.json").resolve() or args.out is None:
            parser.error("Formal runs require 300 repeats, the formal candidate config and a separate output directory.")
    elif args.repeats != 10:
        parser.error("The pilot requires --repeats 10.")
    protocol = json.loads(args.config.read_text(encoding="utf-8"))
    out = (args.out or ROOT / "runs" / args.profile / args.experiment).resolve()
    execute(args, protocol, out, worker_count(args))


if __name__ == "__main__":
    main()
