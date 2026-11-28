"""
Step 5: Engine-level split of train_FD001 into train / validation / test.

- Splits by unit_id, never by row.
- Verifies no engine appears in more than one partition.
- Re-audits constant sensors on the TRAINING partition only.
- Demonstrates a StandardScaler fitted on training rows only.

Does NOT compute MI or train any model.
"""

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from rul_target import PROCESSED_DIR
from preprocess import profile_sensors, flag_uninformative
from features import (
    TRAIN_MODEL_TABLE,
    FEATURE_CONFIG_FILE,
    GROUP_COLUMN,
    TARGET_COLUMN,
    load_eligible_features,
)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
RANDOM_SEED = 42
N_TRAIN_ENGINES = 60
N_VAL_ENGINES = 20      # remaining engines (20) become the test partition

SPLIT_FILES = {
    "train": PROCESSED_DIR / "split_train.csv",
    "val": PROCESSED_DIR / "split_val.csv",
    "test": PROCESSED_DIR / "split_test.csv",
}
SPLIT_CONFIG_FILE = PROCESSED_DIR / "split_config.json"


def split_engine_ids(unit_ids, n_train, n_val, seed):
    """Shuffle engine IDs with a fixed seed and cut into three groups."""
    ids = np.array(sorted(unit_ids))    # Shuffle
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    train_ids = sorted(ids[:n_train].tolist())
    val_ids = sorted(ids[n_train:n_train + n_val].tolist())
    test_ids = sorted(ids[n_train + n_val:].tolist())
    return train_ids, val_ids, test_ids


def verify_no_overlap(train_ids, val_ids, test_ids, all_ids):
    """No engine may appear in two partitions, and none may be lost."""
    sets = [set(train_ids), set(val_ids), set(test_ids)]
    assert not (sets[0] & sets[1]), "Train/validation engines overlap!"
    assert not (sets[0] & sets[2]), "Train/test engines overlap!"
    assert not (sets[1] & sets[2]), "Validation/test engines overlap!"
    assert set().union(*sets) == set(all_ids), "Some engines are missing!"
    print("Overlap check passed: partitions are disjoint and complete.")


def select_rows(df, engine_ids):
    """Return all rows belonging to the given engines."""
    return df[df[GROUP_COLUMN].isin(engine_ids)].copy()


def fit_scaler_on_train(train_df, feature_columns):
    """Fit a StandardScaler on TRAINING rows only (reused in later steps)."""
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns])
    return scaler


def summarize_partition(name, df):
    """Print engines, rows and warning share for one partition."""
    n_engines = df[GROUP_COLUMN].nunique()
    warning_share = df[TARGET_COLUMN].mean()
    print(f"{name:<6} engines = {n_engines:<3} rows = {len(df):<6} "
          f"warning share = {warning_share:.1%}")


def main():
    if not TRAIN_MODEL_TABLE.exists():
        raise FileNotFoundError(
            f"{TRAIN_MODEL_TABLE} not found. Run step4_prepare_features.py first."
        )
    table = pd.read_csv(TRAIN_MODEL_TABLE)
    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)

    all_ids = table[GROUP_COLUMN].unique().tolist()
    train_ids, val_ids, test_ids = split_engine_ids(
        all_ids, N_TRAIN_ENGINES, N_VAL_ENGINES, RANDOM_SEED
    )
    print(f"Total engines: {len(all_ids)}")
    verify_no_overlap(train_ids, val_ids, test_ids, all_ids)

    train_df = select_rows(table, train_ids)
    val_df = select_rows(table, val_ids)
    test_df = select_rows(table, test_ids)

    assert len(train_df) + len(val_df) + len(test_df) == len(table), \
        "Row counts do not add up!"

    print("\n===== Partition summary =====")
    summarize_partition("TRAIN", train_df)
    summarize_partition("VAL", val_df)
    summarize_partition("TEST", test_df)

    print("\nValidation engine IDs:", val_ids)
    print("Test engine IDs:      ", test_ids)

    # Re-audit sensors on the TRAINING partition only.
    train_profile = flag_uninformative(profile_sensors(train_df, feature_columns))
    still_bad = train_profile[train_profile["drop_reason"] != ""]["feature"].tolist()
    print("\n===== Re-audit on training engines only =====")
    print(f"Eligible features that would now be dropped: {still_bad}")

    # Demonstrate scaler fitted on training rows only.
    scaler = fit_scaler_on_train(train_df, feature_columns)
    train_scaled = scaler.transform(train_df[feature_columns])
    val_scaled = scaler.transform(val_df[feature_columns])
    print("\n===== Scaler demonstration (fitted on TRAIN only) =====")
    print(f"Train scaled: mean(abs) = {np.abs(train_scaled.mean(axis=0)).mean():.4f}, "
          f"mean std = {train_scaled.std(axis=0).mean():.4f}")
    print(f"Val   scaled: mean(abs) = {np.abs(val_scaled.mean(axis=0)).mean():.4f}, "
          f"mean std = {val_scaled.std(axis=0).mean():.4f}")

    # Save splits (unscaled) and the split configuration.
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df.to_csv(SPLIT_FILES[name], index=False)
    config = {
        "random_seed": RANDOM_SEED,
        "design": "Option A: split train_FD001 by engine into train/val/test",
        "train_engine_ids": train_ids,
        "val_engine_ids": val_ids,
        "test_engine_ids": test_ids,
    }
    with open(SPLIT_CONFIG_FILE, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved split files and config to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()