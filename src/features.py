"""
Step 4: Feature preparation.

Builds a clean model table: [unit_id, cycle] + eligible sensors + warning.
Original sensor values only. No scaling here (it is fitted on training
engines only in Step 5), no splitting, no MI, no modelling.
"""

import json

import numpy as np
import pandas as pd

from rul_target import PROCESSED_DIR
from preprocess import (
    TRAIN_LABELED_FILE,
    TEST_LABELED_FILE,
    load_labeled,
)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
FEATURE_CONFIG_FILE = PROCESSED_DIR / "eligible_features.json"
TRAIN_MODEL_TABLE = PROCESSED_DIR / "train_model_table.csv"
TEST_MODEL_TABLE = PROCESSED_DIR / "test_model_table.csv"

GROUP_COLUMN = "unit_id"
METADATA_COLUMNS = ["unit_id", "cycle"]
TARGET_COLUMN = "warning"


def load_eligible_features(config_file):
    """Read the eligible sensor list saved by Step 3."""
    if not config_file.exists():
        raise FileNotFoundError(
            f"{config_file} not found. Run step3_preprocessing_audit.py first."
        )
    with open(config_file) as f:
        config = json.load(f)
    return config["eligible_features"]


def build_model_table(df, feature_columns):
    """
    Keep only metadata, eligible sensors and the warning target.
    'rul' is deliberately dropped so it can never leak in as a feature.
    """
    missing = [c for c in feature_columns + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing from data: {missing}")
    return df[METADATA_COLUMNS + feature_columns + [TARGET_COLUMN]].copy()


def validate_model_table(name, table, feature_columns):
    """Safety checks: no leakage columns, finite numbers, binary target."""
    forbidden = {"unit_id", "cycle", "rul", "warning"}
    assert not forbidden.intersection(feature_columns), "Leakage column in features!"
    assert not any(c.startswith("op_setting") for c in feature_columns), \
        "Operational settings must not be features."
    assert np.isfinite(table[feature_columns].to_numpy()).all(), \
        f"{name}: non-finite values found"
    assert set(table[TARGET_COLUMN].unique()) <= {0, 1}, f"{name}: target not binary"
    # Rows must be ordered by engine then cycle (needed for time-safe handling).
    is_sorted = table.sort_values(["unit_id", "cycle"]).index.equals(table.index)
    assert is_sorted, f"{name}: rows not sorted by unit_id, cycle"
    print(f"{name}: validation passed")


def main():
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    print(f"Eligible features ({len(feature_columns)}): {feature_columns}")

    train_table = build_model_table(load_labeled(TRAIN_LABELED_FILE), feature_columns)
    test_table = build_model_table(load_labeled(TEST_LABELED_FILE), feature_columns)

    print("\n===== Validation =====")
    validate_model_table("TRAIN", train_table, feature_columns)
    validate_model_table("TEST", test_table, feature_columns)

    print("\n===== Table shapes =====")
    print(f"TRAIN table: {train_table.shape}")
    print(f"TEST  table: {test_table.shape}")
    print(f"Columns: {list(train_table.columns)}")

    # Scale comparison from TRAIN only: shows why the SVM will need scaling.
    ranges = train_table[feature_columns].agg(["mean", "std"]).T.round(3)
    print("\n===== Feature scales (train only) =====")
    print(ranges.to_string())

    print("\nFirst 3 rows of the TRAIN model table:")
    print(train_table.head(3).to_string(index=False))

    train_table.to_csv(TRAIN_MODEL_TABLE, index=False)
    test_table.to_csv(TEST_MODEL_TABLE, index=False)
    print(f"\nSaved model tables to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()