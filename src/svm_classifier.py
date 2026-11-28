"""
Step 8: Train an RBF-SVM for each top-k feature set and evaluate on the
VALIDATION engines only.

- Same classifier configuration for every k.
- Scaler fitted on training rows only (inside prepare_subset).
- Test partition is NOT loaded.
"""

import json
import time

import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC

from load_data import PROJECT_ROOT
from rul_target import PROCESSED_DIR
from features import TARGET_COLUMN
from train import SPLIT_FILES
from MI import MI_RANKED_FEATURES_JSON
from k_selection import (
    K_VALUES,
    load_ranked_features,
    prepare_subset,
    select_top_k,
)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
RANDOM_SEED = 42
SVM_PARAMS = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}
F1_TOLERANCE = 0.01      # prefer smaller k if F1 is within this of the best
RESULTS_DIR = PROJECT_ROOT / "results"
VAL_METRICS_CSV = RESULTS_DIR / "step8_validation_metrics.csv"
STEP8_CONFIG_JSON = RESULTS_DIR / "step8_config.json"


def evaluate_predictions(y_true, y_pred):
    """Return metrics for the warning class (label 1) and the confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_experiment(k, ranked, train_df, val_df):
    """Train and validate one SVM on the top-k features."""
    selected = select_top_k(ranked, k)
    x_train, x_val = prepare_subset(train_df, val_df, selected)
    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_val = val_df[TARGET_COLUMN].to_numpy()

    start = time.time()
    model = SVC(**SVM_PARAMS)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_val)
    elapsed = time.time() - start

    row = {"k": k, "n_features": len(selected)}
    row.update(evaluate_predictions(y_val, y_pred))
    row["seconds"] = round(elapsed, 1)
    row["selected_features"] = ", ".join(selected)
    return row


def choose_k(results):
    """Smallest k whose validation F1 is within F1_TOLERANCE of the best F1."""
    best_f1 = results["f1"].max()
    candidates = results[results["f1"] >= best_f1 - F1_TOLERANCE]
    return int(candidates["k"].min())


def main():
    for key in ("train", "val"):
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(
                f"{SPLIT_FILES[key]} not found. Run step5_split_engines.py first."
            )

    ranked = load_ranked_features(MI_RANKED_FEATURES_JSON)
    train_df = pd.read_csv(SPLIT_FILES["train"])
    val_df = pd.read_csv(SPLIT_FILES["val"])   # test partition is never loaded
    print(f"Train rows: {len(train_df)}, Validation rows: {len(val_df)}")
    print(f"SVM settings: {SVM_PARAMS}")

    rows = []
    for k in K_VALUES:
        print(f"Training SVM with top-{k} features ...")
        rows.append(run_experiment(k, ranked, train_df, val_df))
    results = pd.DataFrame(rows)

    show_cols = ["k", "precision", "recall", "f1", "balanced_accuracy",
                 "tn", "fp", "fn", "tp", "seconds"]
    pd.set_option("display.width", 200)
    print("\n===== Validation results (validation engines only) =====")
    print(results[show_cols].round(4).to_string(index=False))

    chosen_k = choose_k(results)
    print(f"\nBest validation F1: {results['f1'].max():.4f}")
    print(f"Chosen k (smallest within {F1_TOLERANCE} F1 of best): {chosen_k}")
    print(f"Features: {select_top_k(ranked, chosen_k)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(VAL_METRICS_CSV, index=False)
    with open(STEP8_CONFIG_JSON, "w") as f:
        json.dump(
            {
                "svm_params": SVM_PARAMS,
                "k_values": K_VALUES,
                "f1_tolerance": F1_TOLERANCE,
                "chosen_k": chosen_k,
                "chosen_features": select_top_k(ranked, chosen_k),
                "selection_data": "validation engines only",
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {VAL_METRICS_CSV}")
    print(f"Saved: {STEP8_CONFIG_JSON}")


if __name__ == "__main__":
    main()