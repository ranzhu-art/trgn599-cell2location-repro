"""Step 0 (run on the LOGIN node, which has internet; GPU nodes do not).

Downloads:
  1. 10x Visium human lymph node (V1_Human_Lymph_Node), same data as paper Fig. 4
  2. Integrated lymphoid-organ scRNA-seq reference (73,260 cells, 34 cell types)
  3. Ground-truth GC annotation + the authors' saved model output (from vitkl/cell2location_paper)

Usage:
  python download_data.py --data_dir ./data
"""
import argparse
import os
import subprocess

import scanpy as sc

SC_REF_URL = (
    "https://cell2location.cog.sanger.ac.uk/paper/integrated_lymphoid_organ_scrna/"
    "RegressionNBV4Torch_57covariates_73260cells_10237genes/sc.h5ad"
)
PAPER_REPO = "https://github.com/vitkl/cell2location_paper.git"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    a = p.parse_args()
    os.makedirs(a.data_dir, exist_ok=True)

    # 1. Visium lymph node (cached under data_dir)
    sc.settings.datasetdir = a.data_dir
    vis = sc.datasets.visium_sge(sample_id="V1_Human_Lymph_Node")
    print("Visium:", vis.shape)

    # 2. scRNA-seq reference
    ref = sc.read(os.path.join(a.data_dir, "sc.h5ad"), backup_url=SC_REF_URL)
    print("Reference:", ref.shape)

    # 3. Authors' paper repo (GC annotation + saved published-run output)
    repo_dir = os.path.join(a.data_dir, "cell2location_paper")
    if not os.path.exists(repo_dir):
        subprocess.run(["git", "clone", "--depth", "1", PAPER_REPO, repo_dir], check=True)
    gc = os.path.join(repo_dir, "notebooks/selected_results/lymph_nodes_analysis/manual_GC_annot.csv")
    assert os.path.exists(gc), f"GC annotation not found: {gc}"
    print("GC annotation:", gc)
    print("All downloads done.")


if __name__ == "__main__":
    main()
