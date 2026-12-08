#!/bin/bash
#SBATCH --job-name=ice-stages
#SBATCH --partition=astro2_ve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:10:00
#SBATCH --mem=8G
#SBATCH --output=ice-stages-%j.out

set -euo pipefail
root="$HOME/dustpy-development"
src="$root/dustpy-parallel-ice"
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/ice-stages.XXXXXXXX")
trap 'rm -f "$work/frame.dmp"; rmdir "$work"' EXIT
cp "${1:-/lustre/astro/jacobkn/data_files/M1/frame.dmp}" "$work/frame.dmp"

export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
results="$SLURM_SUBMIT_DIR/ice-stages-$SLURM_JOB_ID"
mkdir "$results"
echo "Results: $results"
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$root/envs/dustpy-parallel-ice/bin/python" "$src/benchmarks/speedup_stages.py" "$root" "$work/frame.dmp" "$results"
