#!/bin/bash
#SBATCH --job-name=c2l_ln
#SBATCH --account=sli68423_1965
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd /project2/sli68423_1965/ranzhu/module3

# Full path: on CARC GPU nodes `conda activate` left `python` pointing at system Python
PY=/home1/ranzhu/.conda/envs/cell2loc_env/bin/python
export PYTHONNOUSERSITE="True"

nvidia-smi
$PY -c "import torch; x=torch.ones(3,device='cuda'); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU test:', (x*2).sum().item())"
TAG=full; [[ "${1:-}" == "--quick" ]] && TAG=quick

$PY run_cell2location.py --data_dir ./data --out_dir ./results "$@"
$PY evaluate_pr.py --data_dir ./data \
    --my_result ./results/${TAG}/means_cell_abundance.csv \
    --out_dir ./results/${TAG}
