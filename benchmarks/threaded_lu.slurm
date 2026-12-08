#!/bin/bash
#SBATCH --job-name=threaded-lu
#SBATCH --partition=astro2_ve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --output=threaded-lu-%j.out

# Submit from a shell with the Intel oneMKL development module loaded.
set -euo pipefail
root="$HOME/dustpy-development"
src="$root/dustpy-parallel-ice/benchmarks"
: "${MKLROOT:?Load the cluster oneMKL development module before submitting}"
lib="$MKLROOT/lib/intel64"
[[ -d "$lib" ]] || lib="$MKLROOT/lib"
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/threaded-lu.XXXXXXXX")
trap 'rm -f "$work/pardiso" "$work/frame.dmp"; rmdir "$work"' EXIT
gcc -O2 -std=gnu11 -DMKL_ILP64 -I"$MKLROOT/include" "$src/pardiso_worker.c" \
    -L"$lib" -Wl,-rpath,"$lib" -Wl,--no-as-needed \
    -lmkl_intel_ilp64 -lmkl_gnu_thread -lmkl_core -fopenmp -lpthread -lm -ldl -o "$work/pardiso"
cp "${1:-/lustre/astro/jacobkn/data_files/M1/frame.dmp}" "$work/frame.dmp"
export NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
echo "Node $(hostname) | MKLROOT=$MKLROOT"
srun --cpus-per-task=8 --cpu-bind=cores "$root/envs/dustpy-parallel-ice/bin/python" \
    "$src/threaded_lu.py" "$work/frame.dmp" "$work/pardiso"
