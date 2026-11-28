"""
Shared helpers for visualization steps.
Reads SAVED results only; never retrains or re-evaluates anything.
"""

import json

import matplotlib
matplotlib.use("Agg")                 # save to file, no GUI window
import matplotlib.pyplot as plt
import pandas as pd

from load_data import PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULT_FILES = {
    "mi_ranking": RESULTS_DIR / "step6_mi_ranking.csv",
    "mi_validation": RESULTS_DIR / "step8_validation_metrics.csv",
    "mi_choice": RESULTS_DIR / "step8_config.json",
    "sfs_path": RESULTS_DIR / "sfs" / "sfs_path.csv",
    "sfs_choice": RESULTS_DIR / "sfs" / "sfs_step3_chosen_k.json",
    "l1_validation": RESULTS_DIR / "l1" / "l1_validation_by_c.csv",
    "l1_choice": RESULTS_DIR / "l1" / "l1_step3_chosen_c.json",
}

METHOD_COLORS = {"MI": "#1f77b4", "SFS": "#d62728", "L1": "#2ca02c"}
DPI = 200


def read_csv_checked(path):
    """Read a CSV with a clear error if the earlier step was not run."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier steps first.")
    return pd.read_csv(path)


def read_json_checked(path):
    """Read a JSON file with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier steps first.")
    with open(path) as f:
        return json.load(f)


def save_figure(fig, file_name):
    """Save a figure to results/figures/ and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / file_name
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path