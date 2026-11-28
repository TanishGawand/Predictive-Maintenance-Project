"""
SFS Step 4: Final evaluation of the SFS-selected features on the TEST engines.

- Reads the k chosen on validation in SFS Step 3 (no re-selection here).
- Trains on training engines only; evaluates on test engines once.
- Saves selected features, selection order, validation F1 per iteration,
  test metrics and configuration to results/sfs/final/.
- Does NOT compare with MI and does NOT write to the MI results.
- No plots are generated.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import SVC

from sfs_prepare import SFS_RESULTS_DIR, load_json
from fs import SFS_ORDER_JSON, SFS_PATH_CSV
from sfs_k_selection import SFS_CHOICE_JSON
from features import TARGET_COLUMN
from train import SPLIT_CONFIG_FILE, SPLIT_FILES
from k_selection import prepare_subset
from svm_classifier import SVM_PARAMS, evaluate_predictions

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SECONDARY_KS = [6]                      # declared BEFORE seeing test results
SFS_FINAL_DIR = SFS_RESULTS_DIR / "final"


def verify_engine_separation(split_config, train_df, test_df):
    """Test engines must be the saved test engines and unseen in training."""
    train_ids = set(split_config["train_engine_ids"])
    val_ids = set(split_config["val_engine_ids"])
    test_ids = set(split_config["test_engine_ids"])
    assert set(train_df["unit_id"].unique()) == train_ids, "Train engines changed!"
    assert set(test_df["unit_id"].unique()) == test_ids, "Test engines changed!"
    assert not (test_ids & train_ids), "Test engines overlap with train!"
    assert not (test_ids & val_ids), "Test engines overlap with validation!"
    print("Engine separation confirmed: same test engines as the MI experiment.")


def main():
    for key in ("train", "test"):
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(f"{SPLIT_FILES[key]} not found.")

    choice = load_json(SFS_CHOICE_JSON)
    order = load_json(SFS_ORDER_JSON)["selection_order"]
    split_config = load_json(SPLIT_CONFIG_FILE)
    path_df = pd.read_csv(SFS_PATH_CSV)
    chosen_k = choice["chosen_k"]

    train_df = pd.read_csv(SPLIT_FILES["train"])
    test_df = pd.read_csv(SPLIT_FILES["test"])      # first time it is opened
    verify_engine_separation(split_config, train_df, test_df)

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}, "
          f"Test engines: {test_df['unit_id'].nunique()}")
    print(f"Test warning rows: {int(y_test.sum())} ({y_test.mean():.1%})")

    report_ks = [chosen_k] + [k for k in SECONDARY_KS if k != chosen_k]
    rows = []
    for k in report_ks:
        selected = order[:k]
        x_train, x_test = prepare_subset(train_df, test_df, selected)
        model = SVC(**SVM_PARAMS).fit(x_train, y_train)
        y_pred = model.predict(x_test)

        row = {
            "role": "primary (chosen on validation)" if k == chosen_k
                    else "secondary (pre-declared, descriptive)",
            "k": k,
            "n_features": len(selected),
        }
        row.update(evaluate_predictions(y_test, y_pred))
        row["validation_f1"] = round(
            float(path_df.loc[path_df["n_features"] == k, "f1"].iloc[0]), 4)
        row["selected_features"] = ", ".join(selected)
        rows.append(row)

    results = pd.DataFrame(rows)
    show_cols = ["role", "k", "precision", "recall", "f1",
                 "balanced_accuracy", "tn", "fp", "fn", "tp", "validation_f1"]
    pd.set_option("display.width", 220)
    print("\n===== SFS FINAL TEST RESULTS (test engines, evaluated once) =====")
    print(results[show_cols].round(4).to_string(index=False))

    # ---- Save everything (SFS folder only) ------------------------------
    SFS_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(SFS_FINAL_DIR / "sfs_test_metrics.csv", index=False)
    path_df.to_csv(SFS_FINAL_DIR / "sfs_validation_f1_by_iteration.csv", index=False)

    with open(SFS_FINAL_DIR / "sfs_selected_features.json", "w") as f:
        json.dump(
            {
                "chosen_k": chosen_k,
                "chosen_features": order[:chosen_k],
                "selection_order": order,
                "validation_f1_by_step": path_df["f1"].round(4).tolist(),
            },
            f, indent=2,
        )

    with open(SFS_FINAL_DIR / "sfs_configuration.json", "w") as f:
        json.dump(
            {
                "dataset": "NASA C-MAPSS FD001 (train_FD001 split by engine)",
                "warning_horizon_cycles": 30,
                "split": split_config,
                "sfs_method": "custom greedy forward selection, criterion = "
                              "validation F1, ties -> earlier feature",
                "svm_params": SVM_PARAMS,
                "k_grid": choice["k_grid"],
                "k_selection_rule": f"smallest k within {choice['f1_tolerance']} "
                                    "validation F1 of the best on the grid",
                "margin_above_cutoff": choice["margin_above_cutoff"],
                "secondary_ks": SECONDARY_KS,
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__,
                },
            },
            f, indent=2,
        )
    print(f"\nSaved results to: {SFS_FINAL_DIR}")


if __name__ == "__main__":
    main()