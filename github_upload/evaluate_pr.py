"""Step 2 (CPU is fine; can run on the login node, it takes seconds).

Reproduces paper Fig. 4g: precision-recall of T_CD4+_TfH_GC estimated cell PROPORTION
against the histology GC annotation (positive = GC spot, negative = all other spots).

Also recomputes the same metric from the authors' saved published-run output
(CoLocationModelNB4V2 ... W_cell_density.csv in vitkl/cell2location_paper), because
Fig. 4g shows only the curve and prints no AUC value.

Usage:
  python evaluate_pr.py --data_dir ./data --my_result ./results/full/means_cell_abundance.csv --out_dir ./results/full
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

CELL_TYPE = "T_CD4+_TfH_GC"
LN_DIR = "cell2location_paper/notebooks/selected_results/lymph_nodes_analysis"


def proportion(abund, cell_type):
    """Per-spot proportion of one cell type = abundance / total abundance in that spot."""
    col = [c for c in abund.columns if c.endswith(cell_type)]
    assert len(col) == 1, f"Expected one column for {cell_type}, got {col}"
    return (abund.div(abund.sum(axis=1), axis=0))[col[0]]


def pr_metrics(y, score):
    prec, rec, _ = precision_recall_curve(y, score)
    return {"AP": average_precision_score(y, score), "PR_AUC": auc(rec, prec)}, (prec, rec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--my_result", required=True, help="means_cell_abundance.csv from run_cell2location.py")
    p.add_argument("--out_dir", default="./results")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ln = os.path.join(a.data_dir, LN_DIR)

    gc = pd.read_csv(os.path.join(ln, "manual_GC_annot.csv"), index_col=0)
    y_all = (gc["GC"] == "GC").astype(int)

    # authors' published run
    pub_file = glob.glob(os.path.join(ln, "CoLocationModelNB4V2_*", "W_cell_density.csv"))[0]
    runs = {
        "Published run (authors' saved output)": pd.read_csv(pub_file, index_col=0),
        "My run (this reproduction)": pd.read_csv(a.my_result, index_col=0),
    }

    rows, curves = [], {}
    for name, abund in runs.items():
        common = abund.index.intersection(y_all.index)
        y = y_all.loc[common]
        score = proportion(abund.loc[common], CELL_TYPE)
        m, curve = pr_metrics(y, score)
        rows.append({"run": name, "n_spots": len(common), "n_GC": int(y.sum()),
                     "baseline(prevalence)": y.mean(), **m})
        curves[name] = curve

    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    res.to_csv(os.path.join(a.out_dir, "pr_auc_TfH_GC.csv"), index=False)

    plt.figure(figsize=(4.5, 4))
    for name, (prec, rec) in curves.items():
        plt.plot(rec, prec, label=name)
    plt.axhline(res["baseline(prevalence)"].iloc[0], ls="--", c="grey", label="random baseline")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0, 1.05)
    plt.title("T_CD4+_TfH_GC vs GC annotation (Fig. 4g)")
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "pr_curve_TfH_GC.png"), dpi=200)
    print("Saved table and figure to", a.out_dir)


if __name__ == "__main__":
    main()
