"""
Step 9: Final evaluation on the untouched TEST engines and saving results.

- Reads the k chosen on validation in Step 8 (no re-selection here).
- Trains on training engines only, evaluates on test engines.
- Saves MI ranking, selected features, metrics and configuration.
- No plots are generated.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import SVC

from features import TARGET_COLUMN
from train import SPLIT_FILES, SPLIT_CONFIG_FILE
from MI import MI_RANKED_FEATURES_JSON, MI_RANKING_CSV
from k_selection import load_ranked_features, prepare_subset, select_top_k
from svm_classifier import (
    RESULTS_DIR,
    STEP8_CONFIG_JSON,
    SVM_PARAMS,
    VAL_METRICS_CSV,
    evaluate_predictions,
)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SECONDARY_KS = [10]                 # declared BEFORE seeing test results
FINAL_DIR = RESULTS_DIR / "final"


def load_json(path):
    """Read a JSON file with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier steps first.")
    with open(path) as f:
        return json.load(f)


def verify_engine_separation(split_config):
    """Test engines must not appear in the training or validation sets."""
    train_ids = set(split_config["train_engine_ids"])
    val_ids = set(split_config["val_engine_ids"])
    test_ids = set(split_config["test_engine_ids"])
    assert not (test_ids & train_ids), "Test engines overlap with train!"
    assert not (test_ids & val_ids), "Test engines overlap with validation!"
    print("Engine separation confirmed: test engines unseen in training/validation.")


def main():
    for key in SPLIT_FILES:
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(f"{SPLIT_FILES[key]} not found.")

    step8 = load_json(STEP8_CONFIG_JSON)
    split_config = load_json(SPLIT_CONFIG_FILE)
    chosen_k = step8["chosen_k"]
    ranked = load_ranked_features(MI_RANKED_FEATURES_JSON)
    val_metrics = pd.read_csv(VAL_METRICS_CSV).set_index("k")

    verify_engine_separation(split_config)

    train_df = pd.read_csv(SPLIT_FILES["train"])
    test_df = pd.read_csv(SPLIT_FILES["test"])      # first time it is opened
    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}, "
          f"Test engines: {test_df['unit_id'].nunique()}")
    print(f"Test warning rows: {int(y_test.sum())} ({y_test.mean():.1%})")

    report_ks = [chosen_k] + [k for k in SECONDARY_KS if k != chosen_k]
    rows = []
    for k in report_ks:
        selected = select_top_k(ranked, k)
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
        row["validation_f1"] = round(float(val_metrics.loc[k, "f1"]), 4)
        row["selected_features"] = ", ".join(selected)
        rows.append(row)

    results = pd.DataFrame(rows)
    show_cols = ["role", "k", "precision", "recall", "f1",
                 "balanced_accuracy", "tn", "fp", "fn", "tp", "validation_f1"]
    pd.set_option("display.width", 220)
    print("\n===== FINAL TEST RESULTS (test engines, evaluated once) =====")
    print(results[show_cols].round(4).to_string(index=False))

    # ---- Save everything -------------------------------------------------
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    pd.read_csv(MI_RANKING_CSV).to_csv(FINAL_DIR / "mi_feature_ranking.csv", index=False)
    results.to_csv(FINAL_DIR / "test_metrics.csv", index=False)
    val_metrics.reset_index().to_csv(FINAL_DIR / "validation_metrics_all_k.csv", index=False)

    with open(FINAL_DIR / "selected_features.json", "w") as f:
        json.dump(
            {
                "chosen_k": chosen_k,
                "chosen_features": select_top_k(ranked, chosen_k),
                "features_by_k": {str(k): select_top_k(ranked, k)
                                  for k in step8["k_values"]},
            },
            f, indent=2,
        )

    with open(FINAL_DIR / "configuration.json", "w") as f:
        json.dump(
            {
                "dataset": "NASA C-MAPSS FD001 (train_FD001 split by engine)",
                "warning_horizon_cycles": 30,
                "split": split_config,
                "mi_method": "mutual_info_classif, n_neighbors=3, seed 42, "
                             "fitted on training engines only",
                "svm_params": SVM_PARAMS,
                "k_values_tested": step8["k_values"],
                "k_selection_rule": f"smallest k within {step8['f1_tolerance']} "
                                    "validation F1 of the best",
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
    print(f"\nSaved results to: {FINAL_DIR}")


if __name__ == "__main__":
    main()