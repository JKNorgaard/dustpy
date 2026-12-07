#!/bin/bash
#SBATCH --job-name=ice-speed
#SBATCH --partition=astro2_ve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --output=ice-speed-%j.out

set -euo pipefail

root="$HOME/dustpy-development"
dump=${1:-/lustre/astro/jacobkn/data_files/M1/frame.dmp}

# All runs restart from the same copy, even if M1 writes a newer dump.
run_dir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/ice-speed.XXXXXXXX")
trap 'rm -f "$run_dir/frame.dmp"; rmdir "$run_dir"' EXIT
cp "$dump" "$run_dir/frame.dmp"

srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$root/envs/dustpy-ice-baseline/bin/python" \
    "$root/dustpy-parallel-ice/benchmarks/shared_ice.py" "$root" "$run_dir/frame.dmp"
