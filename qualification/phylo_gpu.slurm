#!/usr/bin/env bash
#SBATCH --job-name=fastestsfs-mini-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
report=${FASTESTSFS_GPU_RESULTS:-"$PWD/gpu-results-${SLURM_JOB_ID:-local}"}
mkdir -p "$report"
scratch=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
export TMPDIR="$scratch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
threads=${SLURM_CPUS_PER_TASK:-1}
if [[ -z ${FASTESTSFS_PHYLO_DIR:-} ]]; then
  FASTESTSFS_PHYLO_DIR=$(python -I -c 'from est_sfs_accel.phylo_native import library_path; print(library_path("cpu").parent)')
  export FASTESTSFS_PHYLO_DIR
fi

nvidia-smi > "$report/nvidia-smi.txt"
(command -v nvcc >/dev/null && nvcc --version || true) > "$report/cuda-toolkit.txt"
python -m est_sfs_accel --version > "$report/software.txt"
python qualification/phylo_frozen_extremes.py "$report/frozen-extremes.json" --backend native-cuda
python qualification/phylo_native_check.py --backend native-cuda --threads "$threads" \
  --output "$report/native-check.json"

sites=${FASTESTSFS_GPU_SITES:-100000}
for tips in 25 50 200 500; do
  for patterns in 128 0; do
    python qualification/cuda_compare.py --tips "$tips" --sites "$sites" --patterns "$patterns" \
      --threads "$threads" --output "$report/${tips}-${patterns}-all.json"
  done
done
python qualification/cuda_compare.py --tips 500 --sites "$sites" --focal --threads "$threads" \
  --output "$report/500-diverse-focal.json"
