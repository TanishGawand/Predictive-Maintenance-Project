"""
SFS Step 2: Sequential Forward Selection loop.

- Candidates are scored by validation F1 of the SAME RBF-SVM used for MI.
- Trains on TRAINING engines, scores on VALIDATION engines.
- Runs to all eligible features, recording the full selection path.
- Does NOT choose k and does NOT open the test partition.
"""

import json
import time

import pandas as pd
from sklearn.svm import SVC

from sfs_prepare import SFS_RESULTS_DIR, load_sfs_inputs
from features import (
    FEATURE_CONFIG_FILE,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import fit_scaler_on_train
from svm_classifier import SVM_PARAMS, evaluate_predictions

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SFS_PATH_CSV = SFS_RESULTS_DIR / "sfs_path.csv"
SFS_CANDIDATES_CSV = SFS_RESULTS_DIR / "sfs_all_candidates.csv"
SFS_ORDER_JSON = SFS_RESULTS_DIR / "sfs_selection_order.json"


def score_subset(x_train, y_train, x_val, y_val, columns):
    """Train the SVM on the given columns; return validation metrics."""
    model = SVC(**SVM_PARAMS)
    model.fit(x_train[:, columns], y_train)
    y_pred = model.predict(x_val[:, columns])
    return evaluate_predictions(y_val, y_pred)


def run_sfs(x_train, y_train, x_val, y_val, feature_columns):
    """
    Greedy forward selection over all features.

    Returns:
        path_df:       one row per iteration (the winner of that round)
        candidates_df: one row per candidate tried in every round
    """
    col_index = {name: i for i, name in enumerate(feature_columns)}
    selected, remaining = [], list(feature_columns)
    path_rows, candidate_rows = [], []

    for step in range(1, len(feature_columns) + 1):
        round_start = time.time()
        best_feature, best_metrics = None, None

        for feature in remaining:
            trial = selected + [feature]
            columns = [col_index[name] for name in trial]
            metrics = score_subset(x_train, y_train, x_val, y_val, columns)
            candidate_rows.append({"step": step, "candidate": feature,
                                   "val_f1": metrics["f1"]})
            # Strict '>' keeps the earlier feature when scores tie.
            if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
                best_feature, best_metrics = feature, metrics

        selected.append(best_feature)
        remaining.remove(best_feature)

        row = {"step": step, "added_feature": best_feature,
               "n_features": len(selected)}
        row.update(best_metrics)
        row["selected_so_far"] = ", ".join(selected)
        path_rows.append(row)

        print(f"Step {step:>2}: added {best_feature:<10} "
              f"val F1 = {best_metrics['f1']:.4f} "
              f"({len(remaining) + 1} candidates, "
              f"{time.time() - round_start:.1f}s)")

    return pd.DataFrame(path_rows), pd.DataFrame(candidate_rows)


def main():
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df, val_df = load_sfs_inputs()       # test partition not opened

    # Scaler fitted on training rows only; validation is only transformed.
    scaler = fit_scaler_on_train(train_df, feature_columns)
    x_train = scaler.transform(train_df[feature_columns])
    x_val = scaler.transform(val_df[feature_columns])
    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_val = val_df[TARGET_COLUMN].to_numpy()

    print(f"Train: {x_train.shape}, Validation: {x_val.shape}")
    print(f"SVM settings: {SVM_PARAMS}\n")

    total_start = time.time()
    path_df, candidates_df = run_sfs(x_train, y_train, x_val, y_val,
                                     feature_columns)
    print(f"\nTotal time: {time.time() - total_start:.0f}s, "
          f"SVM trainings: {len(candidates_df)}")

    assert len(candidates_df) == len(feature_columns) * (len(feature_columns) + 1) // 2
    assert path_df["added_feature"].is_unique, "A feature was selected twice!"

    show_cols = ["step", "added_feature", "precision", "recall", "f1",
                 "balanced_accuracy", "fp", "fn"]
    pd.set_option("display.width", 200)
    print("\n===== SFS path (validation engines) =====")
    print(path_df[show_cols].round(4).to_string(index=False))

    SFS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path_df.to_csv(SFS_PATH_CSV, index=False)
    candidates_df.to_csv(SFS_CANDIDATES_CSV, index=False)
    with open(SFS_ORDER_JSON, "w") as f:
        json.dump(
            {
                "selection_order": path_df["added_feature"].tolist(),
                "validation_f1_by_step": path_df["f1"].round(4).tolist(),
                "criterion": "validation F1, greedy forward, ties -> earlier feature",
                "svm_params": SVM_PARAMS,
            },
            f, indent=2,
        )
    print(f"\nSaved: {SFS_PATH_CSV}\nSaved: {SFS_CANDIDATES_CSV}\nSaved: {SFS_ORDER_JSON}")


if __name__ == "__main__":
    main()