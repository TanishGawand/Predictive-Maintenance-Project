"""
L1 Step 1: Verify and reuse the MI/SFS pipeline artifacts for
L1-regularized logistic regression feature selection.

- Confirms the engine split, eligible features and SVM settings are the
  same as in the MI and SFS experiments.
- Does NOT open the test partition.
- Does NOT fit any logistic regression or SVM.
- Writes only to results/l1/ (MI and SFS results are never touched).
"""

import json

import numpy as np

from sfs_prepare import (
    load_json,
    load_sfs_inputs,
    verify_features,
    verify_split,
)
from load_data import PROJECT_ROOT
from features import (
    FEATURE_CONFIG_FILE,
    GROUP_COLUMN,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import SPLIT_CONFIG_FILE, fit_scaler_on_train
from svm_classifier import SVM_PARAMS

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
L1_RESULTS_DIR = PROJECT_ROOT / "results" / "l1"
L1_CHECK_JSON = L1_RESULTS_DIR / "l1_step1_check.json"

RANDOM_SEED = 42
C_GRID = [0.01, 0.1, 1, 10]          # smaller C = stronger L1 penalty
L1_PARAMS = {
    "penalty": "l1",
    "solver": "liblinear",
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": RANDOM_SEED,
}
ZERO_TOLERANCE = 1e-8                # |coefficient| below this counts as zero


def main():
    split_config = load_json(SPLIT_CONFIG_FILE)
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df, val_df = load_sfs_inputs()      # test partition not opened

    print("===== Reused artifacts =====")
    print(f"TRAIN      engines = {train_df[GROUP_COLUMN].nunique()}, "
          f"rows = {len(train_df)}, warning share = {train_df[TARGET_COLUMN].mean():.1%}")
    print(f"VALIDATION engines = {val_df[GROUP_COLUMN].nunique()}, "
          f"rows = {len(val_df)}, warning share = {val_df[TARGET_COLUMN].mean():.1%}")
    print("TEST       not opened in this step")

    print("\n===== Verification =====")
    verify_split(train_df, val_df, split_config)
    verify_features(train_df, val_df, feature_columns)

    # Scaler fitted on TRAINING rows only; validation is only transformed.
    scaler = fit_scaler_on_train(train_df, feature_columns)
    x_train = scaler.transform(train_df[feature_columns])
    x_val = scaler.transform(val_df[feature_columns])
    assert np.abs(x_train.mean(axis=0)).max() < 1e-6, "Train not centred"
    assert np.abs(x_train.std(axis=0) - 1).max() < 1e-6, "Train std not 1"
    print(f"Scaler check passed: train mean about 0, std about 1 "
          f"(validation mean(abs) = {np.abs(x_val.mean(axis=0)).mean():.4f}, "
          "small but nonzero, as it should be).")

    print("\n===== Fixed SVM configuration (imported from MI Step 8) =====")
    for key, value in SVM_PARAMS.items():
        print(f"  {key}: {value}")

    print("\n===== L1 logistic regression configuration (not fitted yet) =====")
    for key, value in L1_PARAMS.items():
        print(f"  {key}: {value}")
    print(f"  C grid: {C_GRID}")
    print(f"  zero tolerance: {ZERO_TOLERANCE}")
    print(f"\nFeatures L1 will search over ({len(feature_columns)}): {feature_columns}")

    L1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(L1_CHECK_JSON, "w") as f:
        json.dump(
            {
                "eligible_features": feature_columns,
                "train_rows": int(len(train_df)),
                "val_rows": int(len(val_df)),
                "split_seed": split_config["random_seed"],
                "svm_params": SVM_PARAMS,
                "l1_params": L1_PARAMS,
                "c_grid": C_GRID,
                "test_partition_opened": False,
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {L1_CHECK_JSON}")


if __name__ == "__main__":
    main()