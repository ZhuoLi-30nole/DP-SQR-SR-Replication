"""Local CLI for the v1.0 redesign."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

# Before importing NumPy, including in a macOS spawn worker.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]

import psutil

from dpsqr.study import atomic_json, digest, source_digest
from scripts.revision_experiments_v3 import exclusive_output
from simulation_redesign.design import EXPERIMENTS, methods, scenarios, task_methods
from simulation_redesign.reporting import summarize
from simulation_redesign.runner import data_id, run_batch, seed


def read(path):
    return json.loads(path.read_text())


def code_version():
    return digest([source_digest(), (ROOT/"scripts/revision_experiments_v3.py").read_text(),
                   [(name, (HERE/name).read_text()) for name in
                    ("design.py", "fit.py", "runner.py", "reporting.py", "run_simulations.py")]])


def scenario_id(scenario):
    return digest(scenario)[:16]


def make_plan(args, config):
    plan = scenarios(args.experiment, config)
    if args.mode == "calibration":
        if args.experiment != "main":
            raise ValueError("Calibration uses representative main settings")
        pairs = [(0., .5, .5), (.3, .25, .5), (.3, .5, 1.), (.3, .75, 1.)]
        plan = [row for row in plan if row["n"] == 10000
                and (row["rho"], row["tau"], row["epsilon"]) in pairs]
    if args.mode == "smoke":
        if args.real_size:
            median = [r for r in plan if r["tau"] == .5 and r["rho"] == .3
                      and r["epsilon"] == 1. and not r.get("reuse_main")]
            if not median:
                raise ValueError("No representative median setting for this resource probe")
            high = max(median, key=lambda r: r["n"])
            return [high]
        if args.experiment == "support_b":
            keep = plan
        elif args.experiment == "weak":
            keep = [r for r in plan if r["rho"] == .3]
        elif args.experiment == "unbounded":
            keep = [r for r in plan if r["rho"] == .3 and r["epsilon"] == 1.]
        elif args.experiment == "tails":
            keep = [r for r in plan if r["tau"] == .5 and r["epsilon"] == 1.]
        else:
            keep = [next((r for r in plan if r["tau"] == .5 and r["rho"] == .3
                          and r["epsilon"] == 1. and r["n"] == 10000), plan[0])]
        plan = [dict(row, n=96, p=32, test_n=64, _smoke_steps=4, reuse_main=False)
                for row in keep]
    return plan


def checkpoint(out, task):
    return out/"checkpoints"/f'{task["scenario_id"]}-rep{task["rep"]:04d}.json'


def can_skip(payload):
    return all(row["status"] != "execution_error" for row in payload["rows"])


def error_result(task, error):
    config, experiment, scenario = task["config"], task["experiment"], task["scenario"]
    names = task_methods(experiment, scenario, config, task["mode"])
    root = seed(config["seed"], task["mode"], "data", data_id(scenario), task["rep"])
    fit_root = seed(config["seed"], task["mode"], "fit", experiment, scenario, task["rep"])
    return dict(rows=[
        dict(scenario, experiment_id=experiment, rep_id=task["rep"], mode=task["mode"],
             method=name, scenario_id=task["scenario_id"], status="execution_error",
             config_hash=task["config_hash"], code_version=task["code_version"], attempt=task["attempt"],
             error=type(error).__name__+": "+str(error), traceback=traceback.format_exc(),
             delta=scenario["n"]**(-config.get("delta_exponent", 2)), noise=scenario.get("noise", "gaussian"), dgp=scenario.get("dgp", "main"),
             distribution=scenario.get("distribution", "uniform" if scenario["intercept"] else "normal_block"),
             allocation=scenario.get("allocation"), initial_hits=scenario.get("initial_hits"),
             train_seed=str(seed(root, "train")), test_seed=str(seed(root, "test")),
             method_seed=str(seed(fit_root, name)))
        for name in names], worker_peak_rss_bytes=None, batch_seconds=None, data_seconds=None)


def save_result(out, task, result):
    path = checkpoint(out, task)
    if path.exists():
        previous = read(path)
        archive = path.with_name(f'{path.stem}.attempt-{task["attempt"]-1}.json')
        if not archive.exists():
            atomic_json(archive, previous)
        terminal = {row["method"]: row for row in previous["rows"]
                    if row["status"] != "execution_error"}
        result["rows"] = [terminal.get(row["method"], row) for row in result["rows"]]
    result.update(attempt=task["attempt"], scenario_id=task["scenario_id"], rep=task["rep"])
    atomic_json(path, result)


def reuse_main(task, main_output):
    setting = task["scenario"]
    source_setting = {k: v for k, v in setting.items() if k not in ("reuse_main", "allocation", "noise")}
    sid = scenario_id(source_setting)
    source = checkpoint(main_output, dict(scenario_id=sid, rep=task["rep"]))
    if not source.is_file():
        return None
    payload = read(source)
    if not can_skip(payload):
        return None
    data_root = seed(task["config"]["seed"], task["mode"], "data", data_id(source_setting), task["rep"])
    selected = [row for row in payload["rows"]
                if row["method"] in methods(task["experiment"], setting, task["config"])]
    if len(selected) != len(methods(task["experiment"], setting, task["config"])):
        raise ValueError("Main output lacks required methods")
    for row in selected:
        if (row["mode"] != task["mode"] or row["code_version"] != task["code_version"]
                or row["train_seed"] != str(seed(data_root, "train"))
                or row["test_seed"] != str(seed(data_root, "test"))):
            raise ValueError("Main checkpoint has incompatible code, mode or data")
        row.update(reused_from=str(source), reused_config_hash=row["config_hash"],
                   config_hash=task["config_hash"], scenario_id=task["scenario_id"],
                   experiment_id=task["experiment"], allocation=setting.get("allocation"))
    return dict(rows=selected, worker_peak_rss_bytes=None, batch_seconds=0., data_seconds=0.)


def run_tasks(tasks, workers, save):
    if not tasks:
        return
    if workers == 1:
        for task in tasks:
            try:
                result = run_batch(task)
            except Exception as error:
                result = error_result(task, error)
            save(task, result)
        return
    iterator = iter(tasks)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {pool.submit(run_batch, task): task
                   for task in (next(iterator, None) for _ in range(workers)) if task is not None}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                task = pending.pop(future)
                try:
                    result = future.result()
                except Exception as error:
                    result = error_result(task, error)
                save(task, result)
                following = next(iterator, None)
                if following is not None:
                    try:
                        pending[pool.submit(run_batch, following)] = following
                    except Exception as error:
                        save(following, error_result(following, error))
                        for unscheduled in iterator:
                            save(unscheduled, error_result(unscheduled, error))


def execute(args, config, plan, out):
    version = code_version()
    identity = dict(config=config, code_version=version, experiment=args.experiment,
                    mode=args.mode, reps=args.reps, settings=plan,
                    main_output=str(args.main_output) if args.main_output else None)
    fingerprint = digest(identity)
    spec = out/"run_spec.json"
    if spec.exists():
        if not args.resume:
            raise ValueError("Existing run output requires --resume")
        if read(spec)["config_hash"] != fingerprint:
            raise ValueError("Configuration or code changed. Use a fresh output.")
    elif any(path.name != ".run.lock" for path in out.iterdir()):
        raise ValueError("Nonempty output has no matching run spec")
    else:
        atomic_json(spec, dict(identity, config_hash=fingerprint))
    if args.main_output:
        main = read(args.main_output/"run_spec.json")
        if any(main[key] != identity[key] for key in ("config", "code_version", "mode", "reps")) or main["experiment"] != "main":
            raise ValueError("Main output must use the same config, mode, reps and source version")

    all_tasks, todo, waiting = [], [], []
    started = perf_counter()
    for setting in plan:
        for rep in range(args.reps):
            task = dict(experiment=args.experiment, scenario=setting, mode=args.mode,
                        rep=rep, config=config, config_hash=fingerprint, code_version=version,
                        scenario_id=scenario_id(setting), attempt=1)
            path = checkpoint(out, task)
            all_tasks.append(task)
            if path.exists():
                old = read(path)
                if can_skip(old):
                    continue
                task["attempt"] = old["attempt"]+1
            if setting.get("reuse_main"):
                replay = reuse_main(task, args.main_output) if args.main_output else None
                if replay is not None:
                    save_result(out, task, replay)
                else:
                    waiting.append(dict(scenario_id=task["scenario_id"], rep=rep))
                continue
            todo.append(task)

    available = psutil.virtual_memory().available
    bytes_by_default = max(256*1024**2, max(8*r["p"]*(3*r["n"]+r["test_n"]) for r in plan)+256*1024**2)
    bytes_per_worker = max(bytes_by_default, int(args.observed_worker_gib*1024**3))
    cap = max(1, int(.65*available/bytes_per_worker))
    workers = min(args.jobs, os.cpu_count() or 1, cap, len(todo)) if todo else 0
    manifest = dict(expected_batches=len(all_tasks), pending_reuse=waiting,
                    requested_jobs=args.jobs, effective_jobs=workers, config_hash=fingerprint,
                    bytes_per_worker_bound=bytes_per_worker, available_before_bytes=available,
                    complete=False, python=sys.executable, host=platform.platform())
    atomic_json(out/"manifest.json", manifest)
    print(f"{args.experiment}/{args.mode}: {len(todo)} pending, {workers} workers, "
          f"{len(waiting)} waiting for compatible main checkpoints", flush=True)

    done = 0

    def save(task, result):
        nonlocal done
        save_result(out, task, result)
        done += 1
        failures = [row["method"] for row in result["rows"] if row["status"] != "ok"]
        print(f"[{done}/{len(todo)}] {task['scenario_id']} rep {task['rep']}"
              + (f" errors={','.join(failures)}" if failures else ""), flush=True)

    run_tasks(todo, workers, save)
    batches = [read(checkpoint(out, task)) for task in all_tasks if checkpoint(out, task).exists()]
    rows = [row for batch in batches for row in batch["rows"]]
    peaks = [batch["worker_peak_rss_bytes"] for batch in batches if batch["worker_peak_rss_bytes"]]
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("ok", "algorithm_failure", "execution_error")}
    times = [{key: batch[key] for key in ("scenario_id", "rep", "attempt", "batch_seconds",
                                          "data_seconds", "worker_peak_rss_bytes")} for batch in batches]
    atomic_json(out/"resources.json", times)
    if rows:
        summarize(rows, out, figures=not args.no_figures)
    manifest.update(completed_batches=len(batches), row_counts=counts, wall_seconds=perf_counter()-started,
                    largest_worker_rss_bytes=max(peaks, default=None),
                    available_after_bytes=psutil.virtual_memory().available,
                    complete=not waiting and len(batches) == len(all_tasks) and not counts["execution_error"])
    atomic_json(out/"manifest.json", manifest)
    return 1 if any(row["status"] != "ok" for row in rows) or waiting else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--mode", choices=("smoke", "calibration", "pilot", "formal"), default="smoke")
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--observed-worker-gib", type=float, default=0.)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--main-output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Print a task plan without running")
    parser.add_argument("--real-size", action="store_true", help="One representative smoke setting at full dimensions")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--authorize-formal", action="store_true")
    args = parser.parse_args()
    config = read(args.config)
    if args.main_output:
        args.main_output = args.main_output.resolve()
    target = {"smoke": 1, "calibration": 2, "pilot": 10, "formal": 300}[args.mode]
    if args.reps is None:
        args.reps = target
    if args.mode in ("pilot", "formal") and args.reps != target:
        parser.error(f"{args.mode} requires exactly {target} repetitions")
    if args.mode == "formal" and not args.authorize_formal and not args.plan:
        parser.error("Formal runs require explicit authorization after G1")
    if args.mode in ("pilot", "formal") and not config["stage3_selected"] and not args.plan:
        parser.error("Pilot/formal require the configuration selected in stage 3")
    if args.jobs < 1 or args.reps < 1 or args.observed_worker_gib < 0:
        parser.error("Invalid jobs, repetition or memory setting")
    if (args.mode == "smoke" and args.reps > 2) or (args.mode == "calibration" and args.reps > 30):
        parser.error("Too many repetitions for this mode")
    if args.real_size and args.mode != "smoke":
        parser.error("--real-size applies only to smoke")
    plan = make_plan(args, config)
    if args.plan:
        print(json.dumps(dict(experiment=args.experiment, mode=args.mode, repetitions=args.reps,
                              settings=plan, methods=[task_methods(args.experiment, r, config, args.mode) for r in plan]),
                         indent=2))
        return 0
    if args.experiment == "theory":
        parser.error("Use audit_theory.py on the existing n=100000, p=120000 archive")
    out = (args.output or HERE/"results"/args.mode/args.experiment).resolve()
    if not out.is_relative_to((HERE/"results").resolve()) or out == (HERE/"results").resolve():
        parser.error("Use an output subdirectory of simulation_redesign/results")
    with exclusive_output(out):
        return execute(args, config, plan, out)


if __name__ == "__main__":
    raise SystemExit(main())
