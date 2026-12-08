"""Measure the two optimizations in matched rounds and plot the full-step timings."""
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import tempfile

STAGES = ("baseline", "shared", "overlap")
PAIRS = (("baseline", "shared"), ("shared", "overlap"), ("baseline", "overlap"))
ROUNDS = 10
THREADS = (1, 4, 8)
STEPS = 12


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_gains(summary, threads, rounds, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    gains = {(s["reference"], s["candidate"], s["reference_threads"]): s for s in summary
             if s["reference_threads"] == s["candidate_threads"]}
    styles = (("Shared updater", "#5579A4", "o"), ("Adding LU overlap", "#B66727", "s"),
              ("Both changes", "#006B63", "D"))
    ax.axvline(0, color=".5", ls="--", lw=1)
    for j, ((first, last), (label, color, marker)) in enumerate(zip(PAIRS, styles)):
        for k, n in enumerate(threads):
            row = gains[first, last, n]
            y = len(threads)-1-k + (1-j)*.20
            low, high = (100*(1-1/row[key]) for key in ("min_speedup", "max_speedup"))
            ax.hlines(y, low, high, color=color, lw=1.6)
            ax.plot(row["median_percent_time_saved"], y, marker, color=color,
                    ms=6.5, label=label if k == 0 else None)
    ax.set(yticks=range(len(threads)), yticklabels=[f"{n} core" if n == 1 else f"{n} cores"
                                                   for n in reversed(threads)],
           ylim=(-.5, len(threads)-.5), xlabel="Full-step wall time saved (%)")
    ax.set_title(f"M1 simulation performance · {rounds} paired rounds", loc="left", pad=36)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3, borderaxespad=0)
    ax.grid(axis="x", alpha=.15)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=210)
    plt.close(fig)


def summarize(rows, directory):
    rounds = sorted({int(row["round"]) for row in rows})
    threads = sorted({int(row["threads"]) for row in rows})
    times = {(int(r["round"]), r["stage"], int(r["threads"])): float(r["seconds_per_step"])
             for r in rows}
    summary = []

    def compare(first, last, n, m):
        values = [times[i, first, n] / times[i, last, m] for i in rounds]
        summary.append(dict(reference=first, candidate=last, reference_threads=n, candidate_threads=m,
                            median_speedup=median(values), min_speedup=min(values), max_speedup=max(values),
                            median_percent_time_saved=median(100*(1-1/v) for v in values)))
        print(f"{first} ({n}) → {last} ({m}): {median(values):.3f}x "
              f"({min(values):.3f}–{max(values):.3f})")

    for stage in STAGES:
        for n, m in combinations(threads, 2):
            compare(stage, stage, n, m)
    for first, last in PAIRS:
        for n in threads:
            compare(first, last, n, n)
    save_rows(directory / "speedups.csv", summary)
    plot_gains(summary, threads, len(rounds), directory / "speedups")


def benchmark(root, dump, directory):
    node = socket.gethostname()
    rows = []
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "worker.json"
        for offset in range(ROUNDS):
            i = offset + 1
            for k in range(3):
                threads = THREADS[(k + offset) % 3]
                for j in range(3):
                    stage = STAGES[(j + k + 2*offset) % 3]
                    position = 3*k + j + 1
                    name = "dustpy-ice-baseline" if stage == "baseline" else "dustpy-parallel-ice"
                    checkout = root / name
                    python = root / "envs" / name / "bin/python"
                    print(f"Round {i}/{ROUNDS} | {threads} threads | {stage}", flush=True)
                    subprocess.run([python, __file__, "--worker", checkout, dump, stage, result, str(threads)],
                                   env=dict(os.environ, NUMBA_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads)),
                                   check=True)
                    row = json.loads(result.read_text())
                    if reference is None:
                        reference = row["digest"]
                    if row["digest"] != reference:
                        raise RuntimeError(f"Timesteps or final surface densities differ for {stage}, round {i}")
                    rows.append(dict(round=i, position=position, stage=stage, node=node, steps=STEPS, **row))
                    save_rows(directory / "runs.csv", rows)
                    print(f"  {row['seconds_per_step']:.5f} s/step", flush=True)
    summarize(rows, directory)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        checkout, dump, stage, output, threads = sys.argv[2:]
        threads = int(threads)
        if hasattr(os, "sched_getaffinity"):
            cpus = sorted(os.sched_getaffinity(0))
            if len(cpus) < threads:
                raise RuntimeError(f"Requested {threads} threads but only {len(cpus)} CPUs are available")
            os.sched_setaffinity(0, cpus[:threads])
        from profile_lu_overlap import profile_run, std, get_num_threads
        checkout = Path(checkout).resolve()
        for module in (std.dust, std.ice, std.volatiles):
            if Path(module.__file__).resolve().parent != checkout / "dustpy/std":
                raise RuntimeError(f"Unexpected module for {stage}: {module.__file__}")
        commit = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
        if stage == "baseline" and not commit.startswith("f05ef68"):
            raise RuntimeError(f"Expected baseline f05ef68, found {commit}")
        subprocess.run(["git", "-C", checkout, "diff", "--quiet", "HEAD", "--", "dustpy"], check=True)
        if get_num_threads() != threads:
            raise RuntimeError("Unexpected Numba thread count")
        row = profile_run(dump, stage, STEPS)
        Path(output).write_text(json.dumps(dict(commit=commit, threads=get_num_threads(), **row)))
    elif sys.argv[1] == "--plot":
        directory = Path(sys.argv[2])
        with (directory / "runs.csv").open(newline="") as stream:
            summarize(list(csv.DictReader(stream)), directory)
    else:
        benchmark(*(Path(a).resolve() for a in sys.argv[1:]))
