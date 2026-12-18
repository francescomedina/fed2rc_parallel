"""Measure the Fed2RC pilot on one exclusive Broadwell Slurm node."""

import argparse
import csv
import itertools
import os
from pathlib import Path
import resource
import runpy
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from time import perf_counter, time


CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
DATASETS = ("StarLightCurves", "Crop", "ElectricDevices", "UWaveGestureLibraryAll", "GunPoint")
THREADS = (1, 2, 4, 8)
SMOKE = ("GunPoint", 10000, 1000, 4)
CSV_FIELDS = (
    "phase", "dataset", "kernels", "alpha_candidates", "threads", "seed",
    "elapsed_seconds", "step_seconds", "max_rss_kib", "returncode", "log",
)


def measure_process():
    sys.argv = sys.argv[2:]
    start = perf_counter()
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            rss //= 1024
        print(f"FED2RC_TIME,{perf_counter() - start:.3f},{rss}", file=sys.stderr, flush=True)


def run_case(phase, case, *, output, deadline):
    remaining = deadline - time()
    if remaining < 120:
        return None

    dataset, kernels, alphas, threads = case
    log_path = output / f"{phase}-{dataset}-k{kernels}-a{alphas}-t{threads}.log"
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_PLACES="cores",
        OMP_PROC_BIND="close", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", LC_ALL="C",
        SLURM_EXPORT_ENV="ALL",
    )
    command = [
        "srun", "--nodes=1", "--ntasks=1", "--exact", "--cpus-per-task=8",
        "--threads-per-core=1", "--cpu-bind=verbose,threads", "--mem=24G",
        f"--time={int(remaining // 60)}",
        sys.executable, "-u", "hpc_pilot.py", "--measure", "fed2rc_no_fluke.py", "--debug",
        "--engine", "parallel", "--lambda-solver", "two_stage", "--blas-threads", "1",
        "--clients", "4", "--rounds", "100", "--datasets", dataset,
        "--experiment-seeds", "1", "--kernels", str(kernels),
        "--alpha-candidates", str(alphas),
    ]
    start = perf_counter()
    with log_path.open("w") as log:
        try:
            result = subprocess.run(command, cwd=CODE_DIR, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=remaining)
            returncode = result.returncode
        except subprocess.TimeoutExpired:
            log.write("\nPilot deadline reached.\n")
            returncode = 124
    step_seconds = round(perf_counter() - start, 3)

    elapsed, rss = "", ""
    with log_path.open(errors="replace") as log:
        for line in log:
            if line.startswith("FED2RC_TIME,"):
                _, elapsed, rss = line.strip().split(",")
    return (phase, dataset, kernels, alphas, threads, 1, elapsed, step_seconds,
            rss, returncode, log_path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print pilot cases without Slurm")
    parser.add_argument("--resume-from", type=Path, action="append", default=[], metavar="CSV",
                        help="Skip successful cases recorded by an earlier job. Repeat for multiple CSVs.")
    args = parser.parse_args()
    packed = [(ds, k, a, t) for k, a, ds, t in itertools.product(
        (10000, 1000, 100), (1000, 500, 100), DATASETS, THREADS)]
    isolated = [("ElectricDevices", 10000, 1000, t) for t in THREADS]
    phases = (("smoke", 1, [SMOKE]), ("packed", 4, packed), ("isolated", 1, isolated))
    completed = set()
    for path in args.resume_from:
        try:
            with path.open(newline="") as handle:
                rows = csv.DictReader(handle)
                if rows.fieldnames != list(CSV_FIELDS):
                    parser.error(f"not a pilot measurements CSV: {path}")
                for row in rows:
                    if row["returncode"] == "0" and row["seed"] == "1":
                        completed.add((row["phase"], row["dataset"], int(row["kernels"]),
                                       int(row["alpha_candidates"]), int(row["threads"])))
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read pilot measurements from {path}: {exc}")
    planned = []
    for phase, workers, cases in phases:
        pending = [case for case in cases if (phase, *case) not in completed]
        if args.resume_from:
            print(f"{phase}: reusing {len(cases) - len(pending)} successful measurements", flush=True)
        if pending:
            planned.append((phase, workers, pending))

    if args.dry_run:
        for phase, workers, cases in planned:
            print(f"{phase}: {len(cases)} cases, up to {workers} concurrent")
            for dataset, kernels, alphas, threads in cases:
                print(f"  {dataset} kernels={kernels} alpha_candidates={alphas} threads={threads}")
        return 0

    job_id = os.environ.get("SLURM_JOB_ID")
    job_end = os.environ.get("SLURM_JOB_END_TIME")
    if not job_id or os.environ.get("SLURM_JOB_NUM_NODES") != "1" or not job_end:
        parser.error("submit broadwell_pilot.sbatch for one Slurm node")
    if not shutil.which("srun"):
        parser.error("srun is required")
    archive = ROOT / "UCRArchive_2018"
    required = (archive / dataset / f"{dataset}_{split}.tsv"
                for dataset, split in itertools.product(DATASETS, ("TRAIN", "TEST")))
    missing = [path for path in required if not path.is_file()]
    if missing:
        parser.error("missing UCR files:\n" + "\n".join(map(str, missing)))

    deadline = int(job_end) - 120
    output = ROOT / "results" / "hpc_pilot" / job_id
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    if restart != "0":
        output /= f"restart-{restart}"
    output.mkdir(parents=True, exist_ok=True)
    measurements = output / "measurements.csv"
    print(f"Node {os.uname().nodename}. Writing measurements to {measurements}", flush=True)
    incomplete = False
    with measurements.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_FIELDS)
        handle.flush()
        for phase, workers, cases in planned:
            measure = partial(run_case, phase, output=output, deadline=deadline)
            failures, skipped = 0, 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for future in as_completed([pool.submit(measure, case) for case in cases]):
                    row = future.result()
                    if row is None:
                        skipped += 1
                        continue
                    writer.writerow(row)
                    handle.flush()
                    print(f"{row[-1]} exit={row[-2]} elapsed={row[6]}s rss={row[8]}KiB", flush=True)
                    failures += row[-2] != 0
            print(f"{phase}: {len(cases) - failures - skipped}/{len(cases)} succeeded, "
                  f"{failures} failed, {skipped} skipped", flush=True)
            incomplete |= bool(failures or skipped)
            if skipped or (phase == "smoke" and failures):
                break
    return int(incomplete)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        measure_process()
    else:
        sys.exit(main())
