#!/bin/bash
#SBATCH --job-name=c2l_seed
#SBATCH --account=sli68423_1965
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Full run with a different random seed, to measure run-to-run variability.
# Usage: sbatch run_seed.slurm 1     (results go to results/full_seed1/)
set -euo pipefail
cd /project2/sli68423_1965/ranzhu/module3
PY=/home1/ranzhu/.conda/envs/cell2loc_env/bin/python
export PYTHONNOUSERSITE="True"
SEED=$1

nvidia-smi
$PY run_cell2location.py --data_dir ./data --out_dir ./results --seed "$SEED"
$PY evaluate_pr.py --data_dir ./data \
    --my_result ./results/full_seed${SEED}/means_cell_abundance.csv \
    --out_dir ./results/full_seed${SEED}
