"""
Step 2: Calculate RUL for train and test trajectories and build the
binary warning target.

Does NOT do preprocessing, MI, or modelling.
"""

from pathlib import Path

import pandas as pd

from load_data import (
    PROJECT_ROOT,
    TRAIN_FILE,
    TEST_FILE,
    RUL_FILE,
    check_files_exist,
    load_engine_data,
    load_rul_file,
)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
WARNING_HORIZON = 30  # warning if RUL <= this many cycles
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def add_train_rul(train_df):
    """RUL for training data = last cycle of the engine - current cycle."""
    df = train_df.copy()
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    return df


def add_test_rul(test_df, rul_df):
    """
    RUL for test data.
    failure_cycle = last observed cycle + true RUL (from RUL_FD001.txt)
    rul = failure_cycle - current cycle
    """
    df = test_df.copy()
    last_cycle = (
        df.groupby("unit_id")["cycle"].max().rename("last_observed_cycle").reset_index()
    )
    df = df.merge(last_cycle, on="unit_id", how="left")
    df = df.merge(rul_df, on="unit_id", how="left")  # adds true_rul column

    if df["true_rul"].isna().any():
        raise ValueError("Some test engines have no matching RUL value.")

    failure_cycle = df["last_observed_cycle"] + df["true_rul"]
    df["rul"] = failure_cycle - df["cycle"]
    return df.drop(columns=["last_observed_cycle", "true_rul"])


def add_warning_label(df, horizon=WARNING_HORIZON):
    """Binary target: 1 = warning (RUL <= horizon), 0 = non-warning."""
    out = df.copy()
    out["warning"] = (out["rul"] <= horizon).astype(int)
    return out


def verify_examples(train_df, test_df, rul_df):
    """Print and assert a few hand-checkable cases."""
    print("\n--- Verification: train engine 1 ---")
    e1 = train_df[train_df["unit_id"] == 1]
    print(f"Cycles: {len(e1)}")
    print(e1[["unit_id", "cycle", "rul", "warning"]].head(2).to_string(index=False))
    print(e1[["unit_id", "cycle", "rul", "warning"]].tail(2).to_string(index=False))
    assert e1["rul"].iloc[-1] == 0, "Last train row must have RUL = 0"
    assert e1["rul"].iloc[0] == len(e1) - 1, "First train row RUL must be length-1"

    print("\n--- Verification: test engine 1 ---")
    t1 = test_df[test_df["unit_id"] == 1]
    true_rul_1 = int(rul_df.loc[rul_df["unit_id"] == 1, "true_rul"].iloc[0])
    print(f"Observed cycles: {len(t1)}, true RUL from file: {true_rul_1}")
    print(t1[["unit_id", "cycle", "rul", "warning"]].head(2).to_string(index=False))
    print(t1[["unit_id", "cycle", "rul", "warning"]].tail(2).to_string(index=False))
    assert t1["rul"].iloc[-1] == true_rul_1, "Last test row RUL must equal file value"

    # Every engine, both sets: RUL must fall by exactly 1 each cycle.
    for name, df in [("train", train_df), ("test", test_df)]:
        steps = df.groupby("unit_id")["rul"].diff().dropna()
        assert (steps == -1).all(), f"{name}: RUL must decrease by 1 per cycle"
    print("\nAll assertions passed (RUL decreases by 1 each cycle; endpoints correct).")


def summarize_labels(name, df):
    """Print class balance for a labelled dataset."""
    counts = df["warning"].value_counts().sort_index()
    total = len(df)
    print(f"\n{name}: rows = {total}")
    print(f"  Non-warning (0): {counts.get(0, 0)} ({counts.get(0, 0) / total:.1%})")
    print(f"  Warning     (1): {counts.get(1, 0)} ({counts.get(1, 0) / total:.1%})")
    print(f"  RUL min/max: {df['rul'].min()} / {df['rul'].max()}")


def main():
    check_files_exist([TRAIN_FILE, TEST_FILE, RUL_FILE])

    train_df = load_engine_data(TRAIN_FILE)
    test_df = load_engine_data(TEST_FILE)
    rul_df = load_rul_file(RUL_FILE)

    train_df = add_warning_label(add_train_rul(train_df))
    test_df = add_warning_label(add_test_rul(test_df, rul_df))

    verify_examples(train_df, test_df, rul_df)

    print(f"\nWarning horizon: RUL <= {WARNING_HORIZON} cycles")
    summarize_labels("TRAIN", train_df)
    summarize_labels("TEST", test_df)

    # Save labelled data so later steps don't repeat this work.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train_labeled.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_labeled.csv", index=False)
    print(f"\nSaved labelled files to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()