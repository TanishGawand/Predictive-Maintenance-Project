"""
Step 1: Load and inspect the NASA C-MAPSS FD001 dataset.

This script only loads data and prints basic information.
It does NOT calculate RUL, MI, or train any model.
"""

from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------
# Configuration (kept separate from logic)
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent    # Finds project folder
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TRAIN_FILE = RAW_DATA_DIR / "train_FD001.txt"
TEST_FILE = RAW_DATA_DIR / "test_FD001.txt"
RUL_FILE = RAW_DATA_DIR / "RUL_FD001.txt"

INDEX_COLUMNS = ["unit_id", "cycle"]
SETTING_COLUMNS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS  # 26 columns


def check_files_exist(file_paths):
    """Raise a clear error if any required file is missing."""
    missing = [str(p) for p in file_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "The following required files were not found:\n  "
            + "\n  ".join(missing)
            + "\nPlease download the C-MAPSS dataset and place the FD001 "
            "files in data/raw/."
        )


def load_engine_data(file_path):
    """Load a train/test FD001 file and assign column names."""
    df = pd.read_csv(file_path, sep=r"\s+", header=None, names=ALL_COLUMNS)   # sep=r"\s+": avoids empty trailing column
    return df


def load_rul_file(file_path):
    """Load RUL_FD001.txt: one true-RUL value per test engine."""
    rul_df = pd.read_csv(file_path, sep=r"\s+", header=None, names=["true_rul"])
    # Row i of this file belongs to test engine i+1.
    rul_df.insert(0, "unit_id", range(1, len(rul_df) + 1))   # Explicit ID creation
    return rul_df


def describe_dataset(name, df):
    """Print shape, engine count, cycle range, and dtypes."""
    print(f"\n===== {name} =====")
    print(f"Shape: {df.shape}")
    print(f"Number of engines: {df['unit_id'].nunique()}")
    cycles_per_engine = df.groupby("unit_id")["cycle"].max()
    print("Max cycle per engine (trajectory length):")
    print(cycles_per_engine.describe().round(1).to_string())
    print(f"Total missing values: {int(df.isna().sum().sum())}")


def show_engine_sample(df, unit_id, n_rows=3):
    """Print the first and last rows of one engine's trajectory."""
    engine = df[df["unit_id"] == unit_id]
    cols = ["unit_id", "cycle", "sensor_2", "sensor_7", "sensor_11", "sensor_15"]
    print(f"\n--- Engine {unit_id}: {len(engine)} cycles ---")
    print("First rows:")
    print(engine[cols].head(n_rows).to_string(index=False))
    print("Last rows:")
    print(engine[cols].tail(n_rows).to_string(index=False))


def main():
    check_files_exist([TRAIN_FILE, TEST_FILE, RUL_FILE])

    train_df = load_engine_data(TRAIN_FILE)
    test_df = load_engine_data(TEST_FILE)
    rul_df = load_rul_file(RUL_FILE)

    describe_dataset("TRAIN (train_FD001)", train_df)
    describe_dataset("TEST (test_FD001)", test_df)

    print("\n===== RUL file (RUL_FD001) =====")
    print(f"Shape: {rul_df.shape}")
    print(rul_df.head().to_string(index=False))

    print("\nColumn names:")
    print(list(train_df.columns))

    print("\nFirst 3 rows of the training data:")
    print(train_df.head(3).to_string(index=False))

    show_engine_sample(train_df, unit_id=1)
    show_engine_sample(train_df, unit_id=2)
    show_engine_sample(test_df, unit_id=1)


if __name__ == "__main__":
    main()