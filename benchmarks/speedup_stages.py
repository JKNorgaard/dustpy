"""Measure the two optimizations in matched rounds and plot the full-step timings."""
import csv
from itertools import permutations
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import tempfile

STAGES = ("baseline", "shared", "overlap")
LABELS = ("Baseline", "Shared solid\nupdater", "Shared updater\n+ concurrent LU")
STEPS = 20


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
    times = {(int(r["round"]), r["stage"]): float(r["seconds_per_step"]) for r in rows}
    pairs = [("baseline", "shared"), ("shared", "overlap"), ("baseline", "overlap")]
    summary = []
    ratios = []
    for first, last in pairs:
        values = [times[i, first] / times[i, last] for i in rounds]
        ratios.append(values)
        m = median(values)
        summary.append(dict(reference=first, candidate=last, median_speedup=m,
                            min_speedup=min(values), max_speedup=max(values),
                            median_percent_time_saved=median([100*(1-1/v) for v in values])))
        print(f"{first} → {last}: {m:.3f}x ({min(values):.3f}–{max(values):.3f})")
    save_rows(directory / "speedups.csv", summary)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.4, 4.1), layout="constrained")
    colors = ("#345e93", "#008474", "#a14f21")
    for i in rounds:
        ax.plot(range(3), [times[i, s] for s in STAGES], color=".76", lw=1, zorder=1)
    for j, stage in enumerate(STAGES):
        values = [times[i, stage] for i in rounds]
        ax.scatter([j]*len(values), values, color=colors[j], s=21)
        ax.plot(j, median(values), marker="_", ms=24, mew=3, color="black")
    ax.set(xticks=range(3), xticklabels=LABELS, ylabel="Wall time per full step (s)",
           title="Matched runs and medians", xlim=(-.28, 2.28))
    bx.axvline(1, color=".6", lw=1, ls="--")
    for j, values in enumerate(ratios):
        bx.hlines(j, min(values), max(values), color=colors[j], lw=2)
        bx.scatter(median(values), j, color=colors[j], s=55)
    bx.set(yticks=range(3), yticklabels=["Shared updater only", "Add concurrent LU", "Both vs. baseline"],
           xlabel="Speedup (reference time / candidate time)", title="Median and range across rounds",
           ylim=(2.5, -.5))
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"M1 restart  ·  {rows[0]['node']}  ·  {rows[0]['threads']} threads")
    fig.savefig(directory / "speedups.pdf")
    fig.savefig(directory / "speedups.png", dpi=200)
    plt.close(fig)


def benchmark(root, dump, directory):
    node = socket.gethostname()
    rows = []
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "worker.json"
        for i, order in enumerate(permutations(STAGES), 1):
            for position, stage in enumerate(order, 1):
                name = "dustpy-ice-baseline" if stage == "baseline" else "dustpy-parallel-ice"
                checkout = root / name
                python = root / "envs" / name / "bin/python"
                print(f"Round {i}/6 | {stage}", flush=True)
                subprocess.run([python, __file__, "--worker", checkout, dump, stage, result], check=True)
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
        from profile_lu_overlap import profile_run, std, get_num_threads
        checkout, dump, stage, output = sys.argv[2:]
        checkout = Path(checkout).resolve()
        for module in (std.dust, std.ice, std.volatiles):
            if Path(module.__file__).resolve().parent != checkout / "dustpy/std":
                raise RuntimeError(f"Unexpected module for {stage}: {module.__file__}")
        commit = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
        if stage == "baseline" and not commit.startswith("f05ef68"):
            raise RuntimeError(f"Expected baseline f05ef68, found {commit}")
        subprocess.run(["git", "-C", checkout, "diff", "--quiet", "HEAD", "--", "dustpy"], check=True)
        if get_num_threads() != 4:
            raise RuntimeError("The speedup comparison requires four Numba threads")
        row = profile_run(dump, stage, STEPS)
        Path(output).write_text(json.dumps(dict(commit=commit, threads=get_num_threads(), **row)))
    elif sys.argv[1] == "--plot":
        directory = Path(sys.argv[2])
        with (directory / "runs.csv").open(newline="") as stream:
            summarize(list(csv.DictReader(stream)), directory)
    else:
        benchmark(*(Path(a).resolve() for a in sys.argv[1:]))
