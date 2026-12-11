"""Step 1 (run on a GPU node via Slurm).

Follows the official cell2location lymph node tutorial:
  (a) estimate reference signatures with NB regression
  (b) map 34 cell types onto Visium lymph node spots
Saves per-spot posterior cell abundance (means and q05) to CSV.

Usage:
  python run_cell2location.py --data_dir ./data --out_dir ./results --quick   # smoke test
  python run_cell2location.py --data_dir ./data --out_dir ./results           # full run

--quick only shortens training (20 + 1000 epochs) to check the pipeline end to end.
It does NOT subset spots, because the evaluation needs all annotated spots.
"""
import argparse
import os
import random

import numpy as np
import scanpy as sc
import scvi
import torch

import cell2location
from cell2location.models import Cell2location, RegressionModel
from cell2location.utils.filtering import filter_genes

SEED = 0


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scvi.settings.seed = seed


def load_visium(data_dir):
    sc.settings.datasetdir = data_dir
    adata_vis = sc.datasets.visium_sge(sample_id="V1_Human_Lymph_Node")  # read from cache
    adata_vis.var_names_make_unique()
    adata_vis.obs["sample"] = list(adata_vis.uns["spatial"].keys())[0]
    adata_vis.var["SYMBOL"] = adata_vis.var_names
    adata_vis.var.set_index("gene_ids", drop=True, inplace=True)
    # remove mitochondrial genes (tutorial step)
    adata_vis.var["MT_gene"] = [g.startswith("MT-") for g in adata_vis.var["SYMBOL"]]
    adata_vis.obsm["MT"] = adata_vis[:, adata_vis.var["MT_gene"].values].X.toarray()
    adata_vis = adata_vis[:, ~adata_vis.var["MT_gene"].values].copy()
    return adata_vis


def load_reference(data_dir):
    adata_ref = sc.read(os.path.join(data_dir, "sc.h5ad"))
    adata_ref.var["SYMBOL"] = adata_ref.var.index
    adata_ref.var.set_index("GeneID-2", drop=True, inplace=True)
    if adata_ref.raw is not None:
        del adata_ref.raw
    # tutorial gene filter
    selected = filter_genes(adata_ref, cell_count_cutoff=5, cell_percentage_cutoff2=0.03, nonz_mean_cutoff=1.12)
    return adata_ref[:, selected].copy()


def get_signatures(adata_ref):
    """Return genes x cell types DataFrame of reference signatures (handles varm or var export)."""
    names = list(adata_ref.uns["mod"]["factor_names"])
    if "means_per_cluster_mu_fg" in adata_ref.varm.keys():
        df = adata_ref.varm["means_per_cluster_mu_fg"].copy()
    else:
        cols = [c for c in adata_ref.var.columns if c.startswith("meansper_cluster_mu_fg_")]
        df = adata_ref.var[cols].copy()
    df.columns = names
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--out_dir", default="./results")
    p.add_argument("--quick", action="store_true", help="short training for a smoke test")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--ref_epochs", type=int, default=250)       # tutorial default
    p.add_argument("--map_epochs", type=int, default=30000)     # tutorial default
    p.add_argument("--n_cells_per_location", type=float, default=30)  # tutorial value
    p.add_argument("--detection_alpha", type=float, default=20)       # tutorial value
    a = p.parse_args()

    if a.quick:
        a.ref_epochs, a.map_epochs = 20, 1000
    tag = "quick" if a.quick else "full"
    if a.seed != SEED:
        tag += f"_seed{a.seed}"
    out = os.path.join(a.out_dir, tag)
    os.makedirs(out, exist_ok=True)

    set_seeds(a.seed)
    print("seed", a.seed)
    print("cell2location", cell2location.__version__, "| scvi-tools", scvi.__version__,
          "| torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())

    # (a) reference signatures
    adata_ref = load_reference(a.data_dir)
    print("Reference after filtering:", adata_ref.shape)
    RegressionModel.setup_anndata(adata=adata_ref, batch_key="Sample", labels_key="Subset",
                                  categorical_covariate_keys=["Method"])
    ref_mod = RegressionModel(adata_ref)
    ref_mod.train(max_epochs=a.ref_epochs)
    adata_ref = ref_mod.export_posterior(adata_ref, sample_kwargs={"num_samples": 1000, "batch_size": 2500})
    inf_aver = get_signatures(adata_ref)
    inf_aver.to_csv(os.path.join(out, "reference_signatures.csv"))
    np.save(os.path.join(out, "ref_elbo.npy"), np.asarray(ref_mod.history["elbo_train"]))

    # (b) spatial mapping
    adata_vis = load_visium(a.data_dir)
    shared = np.intersect1d(adata_vis.var_names, inf_aver.index)
    adata_vis = adata_vis[:, shared].copy()
    inf_aver = inf_aver.loc[shared, :].copy()
    print("Visium spots x shared genes:", adata_vis.shape)

    Cell2location.setup_anndata(adata=adata_vis, batch_key="sample")
    mod = Cell2location(adata_vis, cell_state_df=inf_aver,
                        N_cells_per_location=a.n_cells_per_location,
                        detection_alpha=a.detection_alpha)
    mod.train(max_epochs=a.map_epochs, batch_size=None, train_size=1)
    np.save(os.path.join(out, "map_elbo.npy"), np.asarray(mod.history["elbo_train"]))
    adata_vis = mod.export_posterior(adata_vis, sample_kwargs={"num_samples": 1000,
                                                               "batch_size": mod.adata.n_obs})

    for k in ["means", "q05"]:
        df = adata_vis.obsm[f"{k}_cell_abundance_w_sf"].copy()
        df.columns = list(adata_vis.uns["mod"]["factor_names"])
        df.to_csv(os.path.join(out, f"{k}_cell_abundance.csv"))
    print("Saved results to", out)


if __name__ == "__main__":
    main()
