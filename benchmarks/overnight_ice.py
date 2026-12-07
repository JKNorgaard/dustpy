"""Interleave baseline/shared M1 timings and summarize equally weighted node results."""
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import tempfile

THREADS = (1, 4, 8)
VERSIONS = ("baseline", "shared")
REPEATS = 6
STEPS = 80


def run(root, dump, directory):
    host = socket.gethostname()
    report = directory / f"{host}.jsonl"
    baseline = root / "dustpy-ice-baseline"
    head = subprocess.check_output(["git", "-C", baseline, "rev-parse", "HEAD"], text=True).strip()
    if not head.startswith("f05ef68") or subprocess.call(
            ["git", "-C", baseline, "diff", "--quiet", "HEAD", "--", "dustpy"]):
        raise RuntimeError("Expected the clean f05ef68 baseline")
    reference = None
    with tempfile.TemporaryDirectory() as tmp, report.open("x", buffering=1) as log:
        output = Path(tmp) / "worker.json"
        for repeat in range(REPEATS):
            # Rotate thread counts; change which implementation runs first each round.
            idx = (repeat + int(os.environ.get("SLURM_PROCID", 0))) % len(THREADS)
            for threads in THREADS[idx:] + THREADS[:idx]:
                for version in (VERSIONS if repeat % 2 == 0 else VERSIONS[::-1]):
                    name = "dustpy-ice-baseline" if version == "baseline" else "dustpy-parallel-ice"
                    env = dict(os.environ, NUMBA_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
                    print(f"{host} | round {repeat+1} | {threads} threads | {version} starting", flush=True)
                    profile = [directory / f"{host}-{version}-round{repeat+1}.prof"] if threads == 8 else []
                    subprocess.run([root/"envs"/name/"bin/python", Path(__file__).with_name("shared_ice.py"),
                                    "--worker", version, root/name, dump, output, str(STEPS), "--detailed", *profile],
                                   env=env, check=True)
                    row = json.loads(output.read_text())
                    row.update(host=host, version=version, repeat=repeat+1, requested=threads)
                    log.write(json.dumps(row) + "\n")
                    if reference is None:
                        reference = row["digest"]
                    if row["digest"] != reference or row["threads"] != threads:
                        raise RuntimeError(f"Numerical or thread-count mismatch on {host}: {row['version']}")
                    if row["cpus"] is not None and len(row["cpus"]) < max(THREADS):
                        raise RuntimeError(f"Expected access to 8 CPUs, got {row['cpus']}")
                    print(f"{host} | {row['step']:.4f} s/step | {row['rhs']:.4f} s RHS/step", flush=True)


def summarize(directory):
    by_thread = {t: [] for t in THREADS}
    for path in sorted(directory.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        lookup = {(r["version"], r["requested"], r["repeat"]): r for r in rows}
        print(f"\n{path.stem} | median seconds per full step | paired baseline/shared speedup")
        for threads in THREADS:
            pairs = [(lookup["baseline", threads, i], lookup["shared", threads, i])
                     for i in range(1, REPEATS + 1)]
            old, new = (median(r["step"] for r in group) for group in zip(*pairs))
            ratios = [a["step"] / b["step"] for a, b in pairs]
            by_thread[threads].append(new)
            print(f"{threads} threads | baseline {old:.4f} | shared {new:.4f} | "
                  f"{median(ratios):.3f}x (range {min(ratios):.3f}–{max(ratios):.3f})")
        scaling = [lookup["shared", 4, i]["step"] / lookup["shared", 8, i]["step"]
                   for i in range(1, REPEATS + 1)]
        print(f"Shared 4-thread time / 8-thread time | {median(scaling):.3f}x "
              f"(range {min(scaling):.3f}–{max(scaling):.3f})")
        for version in VERSIONS:
            slow = max((r for r in rows if r["version"] == version and r["requested"] == 8),
                       key=lambda r: r["step"])
            integrate, update, rhs = [sum(col)/len(col) for col in zip(*slow["samples"])]
            print(f"Slowest 8-thread {version} run | {integrate:.4f} s integrate | "
                  f"{rhs:.4f} s RHS | {update-rhs:.4f} s other updates per step")
    print("\nShared updater | median of node medians (seconds per full step)")
    for threads, times in by_thread.items():
        print(f"{threads} threads | {median(times):.4f} s/step")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summarize(Path(sys.argv[2]))
    else:
        run(*(Path(arg).resolve() for arg in sys.argv[1:]))
