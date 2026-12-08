"""Measure full M1 steps and time spent factorizing the dust and ice matrices."""
import hashlib
from pathlib import Path
import socket
from statistics import median
import sys
from threading import current_thread, main_thread
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import get_num_threads
from dustpy import readdump, std

STEPS = 50
PAIRS = 4


def advance(sim):
    sim.integrator.integrate()
    sim.integrator.var += sim.t.prevstepsize
    sim.update()


def timed_factorize(factorize, calls):
    def timed(matrix):
        start = perf_counter()
        lu = factorize(matrix)
        calls.append((start, perf_counter(), current_thread() is main_thread()))
        return lu
    return timed


def profile_run(dump, stage, steps):
    sim = readdump(dump)
    overlap = stage == "overlap"
    if stage != "baseline":
        std.volatiles.set_ice_updater(sim)
        sim.volatiles.parallel_factorization = overlap
    for _ in range(3):
        advance(sim)

    dust, ice = [], []
    std.ice.assemble_rhs_timings.clear()
    dt = np.empty(steps)
    with patch.object(std.dust, "factorize", timed_factorize(std.dust.factorize, dust)), \
         patch.object(std.ice, "factorize", timed_factorize(std.ice.factorize, ice)):
        start = perf_counter()
        for i in range(steps):
            advance(sim)
            dt[i] = sim.t.prevstepsize
        step = (perf_counter() - start) / steps

    if len(dust) != steps or len(ice) != steps:
        raise RuntimeError(f"Expected one dust and ice factorization per step, got {len(dust)}, {len(ice)}")
    expect_worker = overlap and get_num_threads() > 1
    if any(on_main == expect_worker for _, _, on_main in dust):
        raise RuntimeError("The dust solver did not run on the expected thread")

    fields = [dt, sim.dust.Sigma, sim.gas.Sigma, sim.refractory_carbon.Sigma]
    for name in sim.volatiles.names:
        species = getattr(sim.volatiles, name)
        fields.extend((species.Sigmaice, species.Sigmavap))
    digest = hashlib.sha256()
    for field in fields:
        digest.update(np.asarray(field).tobytes())

    simultaneous = sum(max(0., min(d1, i1) - max(d0, i0))
                       for (d0, d1, _), (i0, i1, _) in zip(dust, ice))
    timings = std.ice.assemble_rhs_timings
    expected = len(sim.volatiles.names) + int(hasattr(sim, "refractory_carbon")) if stage == "baseline" else 1
    if timings["calls"] != expected * steps:
        raise RuntimeError(f"Unexpected RHS assembly count for {stage}")
    return dict(seconds_per_step=step, rhs_seconds=timings["total"] / steps,
                assemblies_per_step=expected, dust_lu_seconds=sum(b-a for a,b,_ in dust)/steps,
                ice_lu_seconds=sum(b-a for a,b,_ in ice)/steps,
                simultaneous_lu_seconds=simultaneous/steps, digest=digest.hexdigest())


def measure(dump, overlap):
    row = profile_run(dump, "overlap" if overlap else "shared", STEPS)
    print(f"{'overlap' if overlap else 'serial':7} | {row['seconds_per_step']:.5f} s/step | "
          f"dust LU {1000 * row['dust_lu_seconds']:.1f} ms | "
          f"ice LU {1000 * row['ice_lu_seconds']:.1f} ms | "
          f"simultaneous LU {1000 * row['simultaneous_lu_seconds']:.1f} ms/step", flush=True)
    return row["seconds_per_step"], row["digest"]


def benchmark(dump):
    threads = get_num_threads()
    if threads < 2:
        raise RuntimeError("Set NUMBA_NUM_THREADS to at least 2 for the overlap comparison")
    print(f"Dust solver: {std.dust.__file__}", flush=True)
    print(f"{socket.gethostname()} | {threads} Numba threads | {STEPS} timed steps/run", flush=True)
    reference = None
    ratios = []
    times = {False: [], True: []}
    for pair in range(PAIRS):
        print(f"Pair {pair+1}/{PAIRS}", flush=True)
        for overlap in ((False, True) if pair % 2 == 0 else (True, False)):
            elapsed, digest = measure(dump, overlap)
            if reference is None:
                reference = digest
            if digest != reference:
                raise RuntimeError("Accepted timesteps or final surface densities differ from the first run")
            times[overlap].append(elapsed)
        ratios.append(times[False][-1] / times[True][-1])
    speedup = median(ratios)
    print(f"Median full step: serial {median(times[False]):.5f} s, overlap {median(times[True]):.5f} s")
    print(f"Paired speedup {speedup:.3f}x (range {min(ratios):.3f}–{max(ratios):.3f}); "
          f"wall time saved {100*(1-1/speedup):.1f}%. Numerical checks passed.")


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
