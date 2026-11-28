"""
SFS Step 1: Verify and reuse the MI pipeline artifacts for Sequential
Forward Selection.

- Confirms the engine split, eligible features and SVM settings are the
  same as in the MI experiment.
- Does NOT open the test partition.
- Does NOT run SFS or train any model.
- Writes only to results/sfs/ (MI results are never touched).
"""

import json

import pandas as pd

from load_data import PROJECT_ROOT
from features import (
    FEATURE_CONFIG_FILE,
    GROUP_COLUMN,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import (
    N_TRAIN_ENGINES,
    N_VAL_ENGINES,
    RANDOM_SEED as SPLIT_SEED,
    SPLIT_CONFIG_FILE,
    SPLIT_FILES,
)
from svm_classifier import SVM_PARAMS

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SFS_RESULTS_DIR = PROJECT_ROOT / "results" / "sfs"
SFS_CHECK_JSON = SFS_RESULTS_DIR / "sfs_step1_check.json"
EXPECTED_N_FEATURES = 14


def load_json(path):
    """Read a JSON file with a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the MI steps first.")
    with open(path) as f:
        return json.load(f)


def load_sfs_inputs():
    """
    Load ONLY the training and validation partitions.
    The test partition is deliberately not read here.
    """
    for key in ("train", "val"):
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(
                f"{SPLIT_FILES[key]} not found. Run step5_split_engines.py first."
            )
    train_df = pd.read_csv(SPLIT_FILES["train"])
    val_df = pd.read_csv(SPLIT_FILES["val"])
    return train_df, val_df


def verify_split(train_df, val_df, split_config):
    """Check that the loaded partitions match the saved MI split exactly."""
    train_ids = set(split_config["train_engine_ids"])
    val_ids = set(split_config["val_engine_ids"])
    test_ids = set(split_config["test_engine_ids"])

    assert set(train_df[GROUP_COLUMN].unique()) == train_ids, \
        "Train file engines differ from the saved split!"
    assert set(val_df[GROUP_COLUMN].unique()) == val_ids, \
        "Validation file engines differ from the saved split!"
    assert not (train_ids & val_ids), "Train/validation engines overlap!"
    assert not (train_ids & test_ids), "Train/test engines overlap!"
    assert not (val_ids & test_ids), "Validation/test engines overlap!"
    assert len(train_ids) == N_TRAIN_ENGINES and len(val_ids) == N_VAL_ENGINES
    assert split_config["random_seed"] == SPLIT_SEED, "Split seed changed!"
    print("Split verified: same engines as the MI experiment, disjoint partitions.")


def verify_features(train_df, val_df, feature_columns):
    """Confirm the eligible sensors exist, are the expected count, and are safe."""
    assert len(feature_columns) == EXPECTED_N_FEATURES, \
        f"Expected {EXPECTED_N_FEATURES} features, found {len(feature_columns)}."
    forbidden = {"unit_id", "cycle", "rul", "warning"}
    assert not forbidden.intersection(feature_columns), "Leakage column in features!"
    assert not any(c.startswith("op_setting") for c in feature_columns), \
        "Operational settings must not be features."
    for name, df in [("train", train_df), ("validation", val_df)]:
        missing = [c for c in feature_columns if c not in df.columns]
        assert not missing, f"{name}: missing columns {missing}"
        assert df[feature_columns].notna().all().all(), f"{name}: NaN values found"
    print(f"Features verified: {len(feature_columns)} eligible sensors, no leakage columns.")


def summarize(name, df):
    """Print engines, rows and warning counts for a partition."""
    print(f"{name:<11} engines = {df[GROUP_COLUMN].nunique():<3} "
          f"rows = {len(df):<6} warning rows = {int(df[TARGET_COLUMN].sum()):<5} "
          f"({df[TARGET_COLUMN].mean():.1%})")


def main():
    split_config = load_json(SPLIT_CONFIG_FILE)
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df, val_df = load_sfs_inputs()

    print("===== Reused artifacts =====")
    summarize("TRAIN", train_df)
    summarize("VALIDATION", val_df)
    print("TEST        not opened in this step")

    print("\n===== Verification =====")
    verify_split(train_df, val_df, split_config)
    verify_features(train_df, val_df, feature_columns)

    print("\n===== Fixed SVM configuration (imported from MI Step 8) =====")
    for key, value in SVM_PARAMS.items():
        print(f"  {key}: {value}")
    print("  decision threshold: default (predict() on the SVM decision function)")
    print("  scaling: StandardScaler fitted on training rows only")

    print(f"\nFeatures SFS will search over ({len(feature_columns)}): {feature_columns}")
    n_fits = len(feature_columns) * (len(feature_columns) + 1) // 2
    print(f"Full SFS to all {len(feature_columns)} features needs {n_fits} SVM trainings.")

    SFS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(SFS_CHECK_JSON, "w") as f:
        json.dump(
            {
                "eligible_features": feature_columns,
                "train_engines": int(train_df[GROUP_COLUMN].nunique()),
                "val_engines": int(val_df[GROUP_COLUMN].nunique()),
                "train_rows": int(len(train_df)),
                "val_rows": int(len(val_df)),
                "split_seed": split_config["random_seed"],
                "svm_params": SVM_PARAMS,
                "test_partition_opened": False,
            },
            f,
            indent=2,
        )
    print(f"\nSaved: {SFS_CHECK_JSON}")


if __name__ == "__main__":
    main()