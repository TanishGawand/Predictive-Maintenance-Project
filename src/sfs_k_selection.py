"""
SFS Step 3: Choose the number of features from the validation path.

- Uses stored validation F1 values only (no retraining, no test data).
- Applies the same tolerance rule as the MI experiment.
- Reports a sensitivity check on the full 1..14 path (diagnostic only).
"""

import json

import pandas as pd

from sfs_prepare import SFS_RESULTS_DIR
from sfs_forward_selection import SFS_ORDER_JSON, SFS_PATH_CSV
from MI_k_selection import K_VALUES
from svm_classifier import F1_TOLERANCE

SFS_CHOICE_JSON = SFS_RESULTS_DIR / "sfs_step3_chosen_k.json"


def choose_k_from_path(path_df, allowed_ks, tolerance):
    """Smallest allowed k whose validation F1 is within `tolerance` of the best."""
    subset = path_df[path_df["n_features"].isin(allowed_ks)]
    best_f1 = subset["f1"].max()
    cutoff = best_f1 - tolerance
    chosen_k = int(subset[subset["f1"] >= cutoff]["n_features"].min())
    return chosen_k, float(best_f1), float(cutoff)


def main():
    for path in (SFS_PATH_CSV, SFS_ORDER_JSON):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run sfs_step2 first.")

    path_df = pd.read_csv(SFS_PATH_CSV)
    with open(SFS_ORDER_JSON) as f:
        order = json.load(f)["selection_order"]

    invalid = [k for k in K_VALUES if k > len(order)]
    if invalid:
        raise ValueError(f"K_VALUES {invalid} exceed the {len(order)} features.")

    show_cols = ["n_features", "precision", "recall", "f1",
                 "balanced_accuracy", "fp", "fn"]
    print("===== Validation results for the configured k values =====")
    print(path_df[path_df["n_features"].isin(K_VALUES)][show_cols]
          .round(4).to_string(index=False))

    chosen_k, best_f1, cutoff = choose_k_from_path(path_df, K_VALUES, F1_TOLERANCE)
    chosen_f1 = float(path_df.loc[path_df["n_features"] == chosen_k, "f1"].iloc[0])
    print(f"\nBest validation F1 on grid: {best_f1:.4f}")
    print(f"Cutoff (best - {F1_TOLERANCE}): {cutoff:.4f}")
    print(f"CHOSEN k = {chosen_k}, validation F1 = {chosen_f1:.4f} "
          f"(margin above cutoff: {chosen_f1 - cutoff:.4f})")
    print(f"Chosen features (in SFS order): {order[:chosen_k]}")

    # Diagnostic only: same rule on every step of the path.
    full_k, full_best, full_cutoff = choose_k_from_path(
        path_df, list(range(1, len(order) + 1)), F1_TOLERANCE)
    print(f"\nSensitivity (full path 1..{len(order)}): best F1 {full_best:.4f}, "
          f"cutoff {full_cutoff:.4f}, rule would pick k = {full_k}")

    SFS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SFS_CHOICE_JSON, "w") as f:
        json.dump(
            {
                "k_grid": K_VALUES,
                "f1_tolerance": F1_TOLERANCE,
                "chosen_k": chosen_k,
                "chosen_features": order[:chosen_k],
                "chosen_validation_f1": round(chosen_f1, 4),
                "margin_above_cutoff": round(chosen_f1 - cutoff, 4),
                "sensitivity_full_path_k": full_k,
                "selection_data": "validation engines only",
            },
            f, indent=2,
        )
    print(f"\nSaved: {SFS_CHOICE_JSON}")


if __name__ == "__main__":
    main()