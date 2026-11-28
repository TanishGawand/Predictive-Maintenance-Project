"""
L1 Step 2b: Extend the C grid downward to trace the sensor-removal path.

- Reuses fit/flag functions from L1 Step 2.
- Fits on TRAINING engines only (scaler fitted on training rows).
- Does NOT score on validation, open the test partition, or train an SVM.
- Overwrites only the L1 Step 2 files in results/l1/.
"""

import json

import pandas as pd

from l1_prepare import C_GRID, L1_PARAMS, L1_RESULTS_DIR
from l1_fit import (
    EXTRA_C_VALUES,
    L1_COEF_CSV,
    L1_SELECTED_JSON,
    L1_SUMMARY_CSV,
    flag_degenerate,
    run_c_values,
)
from sfs_prepare import load_sfs_inputs
from features import (
    FEATURE_CONFIG_FILE,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import fit_scaler_on_train

# ----------------------------------------------------------------------
# Configuration (fixed before seeing any L1 validation score)
# ----------------------------------------------------------------------
C_EXTENDED = [0.0003, 0.0005, 0.001, 0.002]


def main():
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df, _ = load_sfs_inputs()            # validation unused here

    scaler = fit_scaler_on_train(train_df, feature_columns)
    x_train = scaler.transform(train_df[feature_columns])
    y_train = train_df[TARGET_COLUMN].to_numpy()
    n_features = len(feature_columns)

    c_values = sorted(set(C_GRID + EXTRA_C_VALUES + C_EXTENDED))
    coef_df, summary_df, selected = run_c_values(c_values, x_train, y_train,
                                                 feature_columns)

    pd.set_option("display.width", 200)
    print("===== Full C grid =====")
    print(summary_df[["C", "n_selected", "converged", "n_iter"]].to_string(index=False))
    flag_degenerate(summary_df, n_features)

    print("\n===== Coefficients (0.0000 = removed) =====")
    print(coef_df.set_index("C").T.round(4).to_string())

    # Order in which sensors were removed as C decreases.
    print("\n===== Removal path (as C decreases) =====")
    previous = set(feature_columns)
    for _, row in summary_df.sort_values("C", ascending=False).iterrows():
        current = set(row["selected_features"].split(", ")) \
            if row["selected_features"] else set()
        dropped = [f for f in feature_columns if f in previous and f not in current]
        if dropped:
            print(f"C = {row['C']:<7}: {row['n_selected']:>2} kept, dropped {dropped}")
        previous = current

    L1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    coef_df.to_csv(L1_COEF_CSV, index=False)
    summary_df.to_csv(L1_SUMMARY_CSV, index=False)
    with open(L1_SELECTED_JSON, "w") as f:
        json.dump({"c_values": c_values, "selected_by_c": selected,
                   "fitted_on": "training engines only",
                   "l1_params": L1_PARAMS,
                   "extended_grid_added_before_validation": C_EXTENDED}, f, indent=2)
    print(f"\nSaved: {L1_COEF_CSV}\nSaved: {L1_SUMMARY_CSV}\nSaved: {L1_SELECTED_JSON}")


if __name__ == "__main__":
    main()