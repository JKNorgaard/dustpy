"""Compare complete M1 steps on one node using the two cluster installations."""
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter


def measure(version, checkout, dump, output, steps, detailed=False, profile=None):
    import numpy as np
    from dustpy import readdump, std
    from numba import get_num_threads

    for module in (std.ice, std.volatiles):
        expected = checkout / "dustpy" / "std" / Path(module.__file__).name
        if Path(module.__file__).resolve() != expected.resolve():
            raise RuntimeError(f"Unexpected module for {version}: {module.__file__}")

    sim = readdump(dump)
    if version == "shared":
        std.volatiles.set_ice_updater(sim)
    fields = [sim.dust.Sigma, sim.gas.Sigma, sim.refractory_carbon.Sigma]
    for name in sim.volatiles.names:
        species = getattr(sim.volatiles, name)
        fields.extend((species.Sigmaice, species.Sigmavap))

    def advance():
        sim.integrator.integrate()
        sim.integrator.var += sim.t.prevstepsize
        sim.update()

    for _ in range(5 if detailed else 3):
        advance()
    timings = std.ice.assemble_rhs_timings
    timings.clear()
    dt = np.empty(steps)
    start = perf_counter()
    samples = []
    for i in range(steps):
        if detailed:
            before_rhs = timings.get("total", 0.)
            t0 = perf_counter()
            sim.integrator.integrate()
            sim.integrator.var += sim.t.prevstepsize
            t1 = perf_counter()
            sim.update()
            t2 = perf_counter()
            samples.append((t1 - t0, t2 - t1, timings["total"] - before_rhs))
        else:
            advance()
        dt[i] = sim.t.prevstepsize
    elapsed = perf_counter() - start

    calls = timings["calls"] / steps
    expected = len(sim.volatiles.names) + 1 if version == "baseline" else 1
    if calls != expected:
        raise RuntimeError(f"{version}: measured {calls} RHS assemblies/step, expected {expected}")
    digest = hashlib.sha256()
    for field in [dt, *fields]:
        digest.update(np.asarray(field).tobytes())
    result = dict(step=elapsed / steps, rhs=timings["total"] / steps,
                  calls=calls, digest=digest.hexdigest(), threads=get_num_threads())
    if detailed:
        from numba import threading_layer
        result.update(samples=samples, dt_seconds=dt.tolist(), threading_layer=threading_layer(),
                      cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    output.write_text(json.dumps(result))
    if profile is not None:
        import cProfile
        profiler = cProfile.Profile()
        for _ in range(3):
            profiler.runcall(advance)
        profiler.dump_stats(str(profile))


def benchmark(root, dump):
    steps = 20
    script = Path(__file__).resolve()
    versions = {"baseline": "dustpy-ice-baseline", "shared": "dustpy-parallel-ice"}
    commit = subprocess.check_output(
        ["git", "-C", str(root / versions["baseline"]), "rev-parse", "--short=7", "HEAD"],
        universal_newlines=True).strip()
    if commit != "f05ef68" or subprocess.call(
            ["git", "-C", str(root / versions["baseline"]), "diff", "--quiet", "HEAD", "--", "dustpy"]):
        raise RuntimeError("Baseline must be clean at f05ef68")
    print(f"Node {socket.gethostname()} | {dump} | 3 warmup + {steps} timed steps per run", flush=True)
    shared_step = {}
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "result.json"
        for threads in (1, 4, 8):
            results = {v: [] for v in versions}
            env = dict(os.environ, NUMBA_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", OMP_NUM_THREADS=str(threads))
            for repeat in range(3):
                order = list(versions) if repeat % 2 == 0 else list(reversed(versions))
                for version in order:
                    name = versions[version]
                    checkout = root / name
                    python = root / "envs" / name / "bin" / "python"
                    subprocess.run([str(python), str(script), "--worker", version, str(checkout),
                                    str(dump), str(output), str(steps)], env=env, check=True)
                    row = json.loads(output.read_text())
                    if row["threads"] != threads:
                        raise RuntimeError(f"Requested {threads} threads, got {row['threads']}")
                    if reference is None:
                        reference = row["digest"]
                    if row["digest"] != reference:
                        raise RuntimeError("Accepted timesteps or final surface densities differ from baseline")
                    results[version].append(row)
                    print(f"{threads} threads | pair {repeat+1} | {version:8} | "
                          f"{row['step']:.5f} s/step | {row['rhs']:.5f} s RHS/step | "
                          f"{row['calls']:g} assemblies/step", flush=True)
            shared_step[threads] = statistics.median(row["step"] for row in results["shared"])
            for key, label in (("step", "full step"), ("rhs", "RHS assembly")):
                ratios = [a[key] / b[key] for a, b in zip(results["baseline"], results["shared"])]
                print(f"{threads} threads | {label} speedup {statistics.median(ratios):.3f}x "
                      f"(paired range {min(ratios):.3f}–{max(ratios):.3f})", flush=True)

    print(f"Shared updater | 4 threads: {shared_step[4]:.5f} s/step | "
          f"8 threads: {shared_step[8]:.5f} s/step | "
          f"4-thread time / 8-thread time: {shared_step[4] / shared_step[8]:.3f}x", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        measure(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6]),
                detailed="--detailed" in sys.argv[7:],
                profile=sys.argv[8] if len(sys.argv) > 8 else None)
    else:
        benchmark(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
