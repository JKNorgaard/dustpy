#!/bin/bash
#SBATCH --job-name=lu-overlap
#SBATCH --partition=astro2_ve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
#SBATCH --mem=8G
#SBATCH --output=lu-overlap-%j.out

set -euo pipefail
root="$HOME/dustpy-development"
src="$root/dustpy-parallel-ice"
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lu-overlap.XXXXXXXX")
trap 'rm -f "$work/frame.dmp"; rmdir "$work"' EXIT
cp "${1:-/lustre/astro/jacobkn/data_files/M1/frame.dmp}" "$work/frame.dmp"

export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
git -C "$src" rev-parse HEAD
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$root/envs/dustpy-parallel-ice/bin/python" "$src/benchmarks/profile_lu_overlap.py" "$work/frame.dmp"
