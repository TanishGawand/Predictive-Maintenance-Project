"""
L1 Step 2: Fit L1-regularized logistic regression for each C and record
which sensors keep non-zero coefficients.

- Trains on TRAINING engines only (scaler fitted on training rows).
- Does NOT open validation labels for scoring, the test partition, or
  train any SVM. It does NOT choose C.
- Writes only to results/l1/.
"""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from l1_prepare import (
    C_GRID,
    L1_PARAMS,
    L1_RESULTS_DIR,
    ZERO_TOLERANCE,
)
from sfs_prepare import load_sfs_inputs
from features import (
    FEATURE_CONFIG_FILE,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import fit_scaler_on_train

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
EXTRA_C_VALUES = [0.003, 0.03]     # used only if the main grid gives no partial set
L1_COEF_CSV = L1_RESULTS_DIR / "l1_coefficients_by_c.csv"
L1_SUMMARY_CSV = L1_RESULTS_DIR / "l1_c_summary.csv"
L1_SELECTED_JSON = L1_RESULTS_DIR / "l1_selected_features_by_c.json"


def fit_l1_model(x_train, y_train, c_value):
    """
    Fit one L1 logistic regression.
    Returns (model, converged, n_iter). Convergence warnings are captured,
    not hidden: 'converged' is False if one was raised.
    """
    model = LogisticRegression(C=c_value, **L1_PARAMS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x_train, y_train)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged, int(np.max(model.n_iter_))


def run_c_values(c_values, x_train, y_train, feature_columns):
    """Fit one model per C; return coefficient table and summary table."""
    coef_rows, summary_rows, selected_by_c = [], [], {}
    for c_value in c_values:
        model, converged, n_iter = fit_l1_model(x_train, y_train, c_value)
        coefs = model.coef_[0]
        selected = [f for f, w in zip(feature_columns, coefs)
                    if abs(w) > ZERO_TOLERANCE]

        coef_row = {"C": c_value}
        coef_row.update(dict(zip(feature_columns, coefs)))
        coef_rows.append(coef_row)
        summary_rows.append({
            "C": c_value,
            "n_selected": len(selected),
            "converged": converged,
            "n_iter": n_iter,
            "selected_features": ", ".join(selected),
        })
        selected_by_c[str(c_value)] = selected
    return pd.DataFrame(coef_rows), pd.DataFrame(summary_rows), selected_by_c


def flag_degenerate(summary, n_features):
    """Print a warning for every C that selects zero or all features."""
    for _, row in summary.iterrows():
        if row["n_selected"] == 0:
            print(f"  FLAG: C={row['C']} selects NO features (penalty too strong).")
        elif row["n_selected"] == n_features:
            print(f"  FLAG: C={row['C']} keeps ALL {n_features} features "
                  "(penalty too weak to remove anything).")
        if not row["converged"]:
            print(f"  FLAG: C={row['C']} did not converge in "
                  f"{L1_PARAMS['max_iter']} iterations.")


def has_partial_set(summary, n_features):
    """True if at least one C keeps between 1 and n_features-1 sensors."""
    return summary["n_selected"].between(1, n_features - 1).any()


def main():
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df, _ = load_sfs_inputs()            # validation loaded but unused here

    scaler = fit_scaler_on_train(train_df, feature_columns)
    x_train = scaler.transform(train_df[feature_columns])
    y_train = train_df[TARGET_COLUMN].to_numpy()
    n_features = len(feature_columns)
    print(f"Training matrix: {x_train.shape}, warning share {y_train.mean():.1%}")

    c_values = list(C_GRID)
    coef_df, summary_df, selected = run_c_values(c_values, x_train, y_train,
                                                 feature_columns)

    print("\n===== Main grid =====")
    pd.set_option("display.width", 200)
    print(summary_df[["C", "n_selected", "converged", "n_iter"]].to_string(index=False))
    flag_degenerate(summary_df, n_features)

    if not has_partial_set(summary_df, n_features):
        print(f"\nNo C in {C_GRID} gives a partial set. "
              f"Adding extra values {EXTRA_C_VALUES} (investigation, as required).")
        c_values = sorted(set(c_values + EXTRA_C_VALUES))
        coef_df, summary_df, selected = run_c_values(c_values, x_train, y_train,
                                                     feature_columns)
        print(summary_df[["C", "n_selected", "converged", "n_iter"]]
              .to_string(index=False))
        flag_degenerate(summary_df, n_features)

    print("\n===== Coefficients (scaled features; 0.0000 = removed) =====")
    print(coef_df.set_index("C").T.round(4).to_string())

    print("\n===== Selected sensors per C =====")
    for _, row in summary_df.iterrows():
        print(f"C = {row['C']:<6} ({row['n_selected']:>2}): {row['selected_features']}")

    # Diagnostic: weaker penalty should not shrink the selected set.
    counts = summary_df.sort_values("C")["n_selected"].tolist()
    print(f"\nSelected counts in increasing C: {counts} "
          f"(non-decreasing: {counts == sorted(counts)})")

    L1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    coef_df.to_csv(L1_COEF_CSV, index=False)
    summary_df.to_csv(L1_SUMMARY_CSV, index=False)
    with open(L1_SELECTED_JSON, "w") as f:
        json.dump({"c_values": c_values, "selected_by_c": selected,
                   "fitted_on": "training engines only",
                   "l1_params": L1_PARAMS}, f, indent=2)
    print(f"\nSaved: {L1_COEF_CSV}\nSaved: {L1_SUMMARY_CSV}\nSaved: {L1_SELECTED_JSON}")


if __name__ == "__main__":
    main()