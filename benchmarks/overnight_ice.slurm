#!/bin/bash
#SBATCH --job-name=ice-overnight
#SBATCH --partition=astro2_ve
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH --mem=8G
#SBATCH --output=ice-overnight-%j.out

set -euo pipefail
root="$HOME/dustpy-development"
driver="$root/dustpy-parallel-ice/benchmarks/overnight_ice.py"
python="$root/envs/dustpy-ice-baseline/bin/python"
results="$SLURM_SUBMIT_DIR/ice-overnight-$SLURM_JOB_ID"
mkdir "$results"
cp "${1:-/lustre/astro/jacobkn/data_files/M1/frame.dmp}" "$results/frame.dmp"
echo "Shared M1 dump and per-node timings: $results"
git -C "$root/dustpy-parallel-ice" rev-parse HEAD
srun --kill-on-bad-exit=1 --cpu-bind=cores --cpus-per-task=8 \
    "$python" "$driver" "$root" "$results/frame.dmp" "$results"
"$python" "$driver" --summary "$results" | tee "$results/summary.txt"
