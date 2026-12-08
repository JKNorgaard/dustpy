"""Replay three M1 dust/solid matrix pairs with production SuperLU and threaded PARDISO."""
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from dustpy import readdump, std
from dustpy.std._linear_solver import factorize


def capture(dump):
    systems = {}
    sim = readdump(dump)
    std.volatiles.set_ice_updater(sim)

    def capture_factor(name):
        def factor(matrix):
            lu = factorize(matrix)

            class Solver:
                def solve(self, rhs):
                    solution = lu.solve(rhs)
                    systems[name].append((matrix, np.array(rhs), solution))
                    return solution
            return Solver()
        return factor

    original = (std.dust.factorize, std.ice.factorize)
    try:
        for name in ("dust", "ice"):
            systems[name] = []
            getattr(std, name).factorize = capture_factor(name)
        for _ in range(3):
            sim.integrator.integrate()
            sim.integrator.var += sim.t.prevstepsize
            sim.update()
    finally:
        std.dust.factorize, std.ice.factorize = original
    return systems


def save_system(path, matrix, rhs):
    a = matrix.tocsr()
    a.sort_indices()
    with path.open("wb") as stream:
        np.array([a.shape[0], a.nnz, rhs.size // a.shape[0]], dtype=np.int64).tofile(stream)
        a.indptr.astype(np.int64).tofile(stream)
        a.indices.astype(np.int64).tofile(stream)
        a.data.tofile(stream)
        rhs.ravel(order="F").tofile(stream)


def benchmark(dump, worker):
    systems = capture(dump)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "system.bin"
        output = Path(tmp) / "solution.bin"
        for name, rows in systems.items():
            baseline = []
            timings = {t: [] for t in (1, 4, 8)}
            errors = {t: [] for t in timings}
            for index, (matrix, rhs, reference) in enumerate(rows):
                for rep in range(6):
                    start = perf_counter()
                    lu = factorize(matrix)
                    middle = perf_counter()
                    lu.solve(rhs)
                    end = perf_counter()
                    if rep:
                        baseline.append((middle-start, end-middle))
                    del lu
                save_system(path, matrix, rhs)
                threads = list(timings)
                for t in threads[index:] + threads[:index]:
                    proc = subprocess.run([worker, path, output, str(t), "5"],
                                          check=True, stdout=subprocess.PIPE, text=True)
                    timings[t].extend(np.loadtxt(proc.stdout.splitlines(), ndmin=2))
                    x = np.fromfile(output).reshape(reference.shape, order="F")
                    # Check each RHS separately, so a massive tracer cannot hide errors in another.
                    tiny = np.finfo(float).tiny
                    err = abs(x-reference).max(axis=0) / np.maximum(abs(reference).max(axis=0), tiny)
                    residual = abs(matrix @ x-rhs).max(axis=0)
                    scale = (abs(matrix) @ abs(x) + abs(rhs)).max(axis=0)
                    backward = residual / np.maximum(scale, tiny)
                    if not np.all(np.isfinite([err, backward])):
                        raise RuntimeError(f"Nonfinite {name} solution or residual")
                    # Tiny populated bins can have a large fractional error despite a small norm.
                    nonzero = abs(reference) > 0
                    cell_error = np.max(abs((x[nonzero]-reference[nonzero]) / reference[nonzero]), initial=0.)
                    errors[t].append((np.max(err), np.max(backward), cell_error))
            base = np.array(baseline) * 1000
            print(f"{name}: SuperLU setup {np.median(base[:,0]):.2f}, solve {np.median(base[:,1]):.2f}, "
                  f"total {np.median(base.sum(axis=1)):.2f} ms", flush=True)
            for t, measurements in timings.items():
                samples = np.array(measurements) * 1000
                analysis, factor, solve = np.median(samples, axis=0)
                err, residual, cell_error = np.max(errors[t], axis=0)
                print(f"PARDISO {t}: analysis {analysis:.2f}, factor {factor:.2f}, solve {solve:.2f}, "
                      f"total {np.median(samples.sum(axis=1)):.2f} ms, "
                      f"relative difference {err:.3e}, scaled residual {residual:.3e}, "
                      f"max fractional difference in nonzero cells {cell_error:.3e}", flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
