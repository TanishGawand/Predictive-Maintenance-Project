"""
L1 Step 4: Final evaluation of the L1-selected sensors on the TEST engines.

- Reads the C and sensor set chosen on validation in L1 Step 3
  (no re-selection here).
- Trains the shared RBF-SVM on training engines; evaluates on test engines once.
- Saves selected features, L1 coefficients, counts, C, validation F1,
  test metrics and configuration to results/l1/final/.
- Does NOT compare with MI/SFS and does NOT write to their results.
- No plots are generated.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import SVC

from l1_prepare import C_GRID, L1_PARAMS, L1_RESULTS_DIR, ZERO_TOLERANCE
from l1_fit import L1_COEF_CSV
from l1_c_selection import L1_CHOICE_JSON, L1_VAL_CSV
from sfs_prepare import load_json
from sfs_evaluation import verify_engine_separation
from features import TARGET_COLUMN
from train import SPLIT_CONFIG_FILE, SPLIT_FILES
from k_selection import prepare_subset
from svm_classifier import SVM_PARAMS, evaluate_predictions

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
L1_FINAL_DIR = L1_RESULTS_DIR / "final"
MI_K14_TEST_F1 = 0.7945      # printed MI k=14 result, used only for the duplicate note


def find_best_validation_candidate(val_df):
    """Highest validation F1; ties go to the smaller sensor set."""
    ordered = val_df.sort_values(["f1", "n_features"], ascending=[False, True])
    return ordered.iloc[0]


def coefficients_at_c(coef_df, c_value, feature_columns):
    """Return the training-only L1 coefficients for one C as a dict."""
    match = coef_df[np.isclose(coef_df["C"], c_value)]
    if match.empty:
        raise ValueError(f"C = {c_value} not found in the coefficient table.")
    return {f: float(match.iloc[0][f]) for f in feature_columns}


def evaluate_candidate(role, sensors, c_value, val_f1, train_df, test_df, y_train, y_test):
    """Train the shared SVM on the sensors and score it on the test engines."""
    x_train, x_test = prepare_subset(train_df, test_df, sensors)
    model = SVC(**SVM_PARAMS).fit(x_train, y_train)
    row = {"role": role, "l1_C": c_value, "n_features": len(sensors)}
    row.update(evaluate_predictions(y_test, model.predict(x_test)))
    row["validation_f1"] = round(float(val_f1), 4)
    row["selected_features"] = ", ".join(sensors)
    return row


def main():
    for key in ("train", "test"):
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(f"{SPLIT_FILES[key]} not found.")
    for path in (L1_CHOICE_JSON, L1_VAL_CSV, L1_COEF_CSV):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the earlier L1 steps first.")

    choice = load_json(L1_CHOICE_JSON)
    split_config = load_json(SPLIT_CONFIG_FILE)
    val_table = pd.read_csv(L1_VAL_CSV)
    coef_df = pd.read_csv(L1_COEF_CSV)

    train_df = pd.read_csv(SPLIT_FILES["train"])
    test_df = pd.read_csv(SPLIT_FILES["test"])        # first time it is opened
    verify_engine_separation(split_config, train_df, test_df)

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()
    print(f"Train rows: {len(train_df)}, Test rows: {len(test_df)}, "
          f"Test engines: {test_df['unit_id'].nunique()}")
    print(f"Test warning rows: {int(y_test.sum())} ({y_test.mean():.1%})")

    chosen_sensors = choice["chosen_features"]
    chosen_c = choice["chosen_c"]
    rows = [evaluate_candidate(
        "primary (chosen on validation)", chosen_sensors, chosen_c,
        choice["chosen_validation_f1"], train_df, test_df, y_train, y_test)]

    # Secondary: best validation F1 candidate, if different from the primary.
    best = find_best_validation_candidate(val_table)
    best_sensors = best["selected_features"].split(", ")
    if best_sensors != chosen_sensors:
        rows.append(evaluate_candidate(
            "secondary (best validation F1, descriptive)",
             best_sensors, float(best["c_representative"]),best["f1"], train_df, test_df, y_train, y_test)
            if False else evaluate_candidate(
            "secondary (best validation F1, descriptive)", sensors=best_sensors,
            c_value=float(best["c_representative"]), val_f1=best["f1"],
            train_df=train_df, test_df=test_df, y_train=y_train, y_test=y_test))
    else:
        print("\nPrimary is also the best-validation-F1 candidate: no secondary row.")

    results = pd.DataFrame(rows)
    show_cols = ["role", "l1_C", "n_features", "precision", "recall", "f1",
                 "balanced_accuracy", "tn", "fp", "fn", "tp", "validation_f1"]
    pd.set_option("display.width", 240)
    print("\n===== L1 FINAL TEST RESULTS (test engines, evaluated once) =====")
    print(results[show_cols].round(4).to_string(index=False))

    if len(chosen_sensors) == len(coef_df.columns) - 1:
        print("\nNOTE: the primary uses all eligible sensors, so it is the same "
              f"feature set as MI k=14 (MI test F1 was {MI_K14_TEST_F1}). "
              "Its metrics should match MI k=14 exactly.")

    chosen_coefs = coefficients_at_c(coef_df, chosen_c,
                                     [c for c in coef_df.columns if c != "C"])
    print(f"\nL1 coefficients at C = {chosen_c} (scaled features):")
    for name, value in chosen_coefs.items():
        print(f"  {name:<10} {value:+.4f}")

    # ---- Save everything (L1 folder only) -------------------------------
    L1_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(L1_FINAL_DIR / "l1_test_metrics.csv", index=False)
    val_table.to_csv(L1_FINAL_DIR / "l1_validation_by_c.csv", index=False)
    pd.DataFrame({"feature": list(chosen_coefs), "coefficient": list(chosen_coefs.values())}
                 ).to_csv(L1_FINAL_DIR / "l1_chosen_coefficients.csv", index=False)

    with open(L1_FINAL_DIR / "l1_selected_features.json", "w") as f:
        json.dump({
            "chosen_c": chosen_c,
            "selected_feature_count": len(chosen_sensors),
            "selected_features": chosen_sensors,
            "validation_f1": choice["chosen_validation_f1"],
            "margin_above_cutoff": choice["margin_above_cutoff"],
        }, f, indent=2)

    with open(L1_FINAL_DIR / "l1_configuration.json", "w") as f:
        json.dump({
            "dataset": "NASA C-MAPSS FD001 (train_FD001 split by engine)",
            "warning_horizon_cycles": 30,
            "split": split_config,
            "l1_params": L1_PARAMS,
            "c_grid_main": C_GRID,
            "zero_tolerance": ZERO_TOLERANCE,
            "svm_params": SVM_PARAMS,
            "c_selection_rule": f"smallest sensor set within {choice['f1_tolerance']} "
                                "validation F1 of the best candidate; largest C "
                                "represents each distinct set",
            "extended_grid_note": "C grid extended downward using training-only "
                                  "coefficients before any validation scoring",
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
            },
        }, f, indent=2)
    print(f"\nSaved results to: {L1_FINAL_DIR}")


if __name__ == "__main__":
    main()