# TRGN 599 Module 3: Partial reproduction of cell2location Fig. 4g

Paper: Kleshchevnikov, V. et al. Cell2location maps fine-grained cell types in spatial transcriptomics. *Nat Biotechnol* 40, 661–671 (2022). https://doi.org/10.1038/s41587-021-01139-4

**Target result:** Fig. 4g, precision-recall of the estimated proportion of `T_CD4+_TfH_GC` cells against histology-annotated germinal center (GC) spots in the 10x Visium human lymph node.

Fig. 4g prints no AUC value, so the published reference number is recomputed from the authors' saved model output in [vitkl/cell2location_paper](https://github.com/vitkl/cell2location_paper) with the same evaluation code (`evaluate_pr.py`): **PR-AUC = 0.711** (random baseline = GC prevalence = 0.094; 4,033 matched spots, 378 GC).

**My result (30,000 epochs, one Tesla V100, about 1 h per run):** PR-AUC 0.773 (seed 0), 0.782 (seed 1), 0.682 (seed 2); **mean ± SD = 0.746 ± 0.055**. The published 0.711 lies within this run-to-run range. Seed 0 curve: `pr_curve_TfH_GC.png`.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `download_data.py` | login node (needs internet) | Visium lymph node, scRNA-seq reference, GC annotation + authors' saved output |
| `run_cell2location.py` | GPU node | Official tutorial pipeline: NB regression signatures, then spatial mapping; seeds fixed (0) |
| `evaluate_pr.py` | anywhere (CPU) | PR curve and PR-AUC for `T_CD4+_TfH_GC`, my run vs published run |
| `run_c2l.slurm` | Slurm | Runs mapping + evaluation on USC CARC Discovery (seed 0) |
| `ai_log_full.txt` | (none) | Full AI conversation log for the AI-Use Disclosure (translated, speaker-labelled) |
| `run_seed.slurm` | Slurm | Same full run with another seed (`sbatch run_seed.slurm 1`) |

## How to run (USC CARC)

```bash
module purge && module load conda
export PYTHONNOUSERSITE="True"
conda create -y -n cell2loc_env python=3.10
conda activate cell2loc_env
pip install "cell2location[tutorials]"
pip uninstall -y torch   # default wheel is CUDA 13, which has no kernels for V100 (CC 7.0)
pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
pip install "pyro-ppl==1.9.1"   # 1.9.2 removed deep_getattr, which cell2location 0.1.5 imports

export OPENBLAS_NUM_THREADS=1   # login-node thread limit
wget -O ./data/sc.h5ad https://cell2location.cog.sanger.ac.uk/paper/integrated_lymphoid_organ_scrna/RegressionNBV4Torch_57covariates_73260cells_10237genes/sc.h5ad
python download_data.py --data_dir ./data      # login node
mkdir -p logs
sbatch run_c2l.slurm --quick                    # smoke test
sbatch run_c2l.slurm                            # full run
sbatch run_seed.slurm 1; sbatch run_seed.slurm 2  # extra seeds
```

Outputs go to `results/<quick|full>/`: `pr_auc_TfH_GC.csv`, `pr_curve_TfH_GC.png`, cell abundance CSVs, ELBO histories.

## Known deviations from the paper's protocol

- Current `cell2location` package (scvi-tools based `Cell2location` model) instead of the paper-era `CoLocationModelNB4V2`.
- Tutorial hyperparameters (`N_cells_per_location=30`, `detection_alpha=20`, 30,000 epochs); record any changes here.
- Score = posterior mean abundance converted to per-spot proportion, matching the Fig. 4f caption ("estimated cell proportion").
