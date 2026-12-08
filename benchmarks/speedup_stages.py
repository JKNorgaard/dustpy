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
LABELS = ("Baseline", "Shared updater", "Shared + LU overlap")
THREADS = (1, 4, 8)
STEPS = 12


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = sorted({int(row["round"]) for row in rows})
    threads = sorted({int(row["threads"]) for row in rows})
    times = {(int(r["round"]), r["stage"], int(r["threads"])): float(r["seconds_per_step"])
             for r in rows}
    pairs = [("baseline", "shared"), ("shared", "overlap"), ("baseline", "overlap")]
    summary = []

    def compare(first, last, n, m):
        values = [times[i, first, n] / times[i, last, m] for i in rounds]
        summary.append(dict(reference=first, candidate=last, reference_threads=n, candidate_threads=m,
                            median_speedup=median(values), min_speedup=min(values), max_speedup=max(values),
                            median_percent_time_saved=median(100*(1-1/v) for v in values)))
        print(f"{first} ({n}) → {last} ({m}): {median(values):.3f}x "
              f"({min(values):.3f}–{max(values):.3f})")
        return values

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    colors = ("#345e93", "#008474", "#a14f21")
    for j, (stage, label, color) in enumerate(zip(STAGES, LABELS, colors)):
        x = [k + (j-1)*.09 for k in range(len(threads))]
        values = [[times[i, stage, n] for i in rounds] for n in threads]
        for pos, samples in zip(x, values):
            ax.scatter([pos]*len(samples), samples, color=color, alpha=.45, s=14)
        ax.plot(x, [median(v) for v in values], "o-", color=color, label=label, ms=5)
        for n, m in combinations(threads, 2):
            compare(stage, stage, n, m)
    bx.axvline(1, color=".6", lw=1, ls="--")
    for j, ((first, last), label, color) in enumerate(zip(
            pairs, ("Shared updater only", "Add LU overlap", "Both vs. baseline"), colors)):
        for k, n in enumerate(threads):
            values = compare(first, last, n, n)
            y = k + (j-1)*.18
            bx.hlines(y, min(values), max(values), color=color)
            bx.scatter(median(values), y, color=color, label=label if k == 0 else None)
    save_rows(directory / "speedups.csv", summary)
    ax.set(xticks=range(len(threads)), xticklabels=threads, xlabel="Numba threads",
           ylabel="Wall time per full step (s)", title="Full-step timing")
    bx.set(yticks=range(len(threads)), yticklabels=threads, ylabel="Numba threads",
           xlabel="Paired speedup (×)", title="Optimization gains by thread count")
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18))
    fig.suptitle(f"M1 restart · {rows[0]['node']} · {len(rounds)} matched rounds")
    fig.savefig(directory / "speedups.pdf")
    fig.savefig(directory / "speedups.png", dpi=200)
    plt.close(fig)


def benchmark(root, dump, directory):
    node = socket.gethostname()
    rows = []
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "worker.json"
        for offset in range(3):
            i = offset + 1
            for k in range(3):
                threads = THREADS[(k + offset) % 3]
                for j in range(3):
                    stage = STAGES[(j + k + 2*offset) % 3]
                    position = 3*k + j + 1
                    name = "dustpy-ice-baseline" if stage == "baseline" else "dustpy-parallel-ice"
                    checkout = root / name
                    python = root / "envs" / name / "bin/python"
                    print(f"Round {i}/3 | {threads} threads | {stage}", flush=True)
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
