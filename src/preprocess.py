"""
Step 3: Preprocessing audit.

- Check missing values and trajectory integrity.
- Identify constant / near-constant sensors (training data only).
- Build and save the list of eligible sensor features.

Does NOT split data, compute MI, or train any model.
"""

import json

import pandas as pd

from load_data import PROJECT_ROOT, SENSOR_COLUMNS
from rul_target import PROCESSED_DIR

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
TRAIN_LABELED_FILE = PROCESSED_DIR / "train_labeled.csv"
TEST_LABELED_FILE = PROCESSED_DIR / "test_labeled.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

MIN_UNIQUE_VALUES = 3          # fewer distinct values than this -> near-constant
DOMINANT_VALUE_SHARE = 0.99    # one value in >= 99% of rows -> near-constant

ID_COLUMNS = ["unit_id", "cycle"]          # kept for grouping, never predictors
TARGET_COLUMNS = ["rul", "warning"]        # targets, never predictors


def load_labeled(file_path):
    """Load a labelled CSV from Step 2, with a clear error if missing."""
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run step2_rul_target.py first.")
    return pd.read_csv(file_path)


def check_missing(name, df):
    """Print the number of missing values in a dataset."""
    total_missing = int(df.isna().sum().sum())
    print(f"{name}: missing values = {total_missing}")
    return total_missing


def check_cycle_integrity(name, df):
    """Each engine's cycles must run 1, 2, 3, ... with no gaps."""
    ok = True
    for unit_id, engine in df.groupby("unit_id"):
        expected = list(range(1, len(engine) + 1))
        if engine["cycle"].tolist() != expected:
            print(f"  {name}: engine {unit_id} has non-contiguous cycles")
            ok = False
    print(f"{name}: cycles contiguous for every engine = {ok}")
    return ok


def profile_sensors(df, sensor_columns):
    """Return per-sensor statistics used to detect uninformative columns."""
    rows = []
    for col in sensor_columns:
        shares = df[col].value_counts(normalize=True)
        rows.append(
            {
                "feature": col,
                "mean": df[col].mean(),
                "std": df[col].std(),
                "min": df[col].min(),
                "max": df[col].max(),
                "n_unique": df[col].nunique(),
                "top_value_share": shares.iloc[0],
            }
        )
    return pd.DataFrame(rows)


def flag_uninformative(profile):
    """Add a 'drop_reason' column: constant, near-constant, or empty (keep)."""
    def reason(row):
        if row["n_unique"] == 1:
            return "constant"
        if row["n_unique"] < MIN_UNIQUE_VALUES:
            return f"near-constant (only {int(row['n_unique'])} distinct values)"
        if row["top_value_share"] >= DOMINANT_VALUE_SHARE:
            return "near-constant (one value dominates)"
        return ""

    out = profile.copy()
    out["drop_reason"] = out.apply(reason, axis=1)
    return out


def main():
    train_df = load_labeled(TRAIN_LABELED_FILE)
    test_df = load_labeled(TEST_LABELED_FILE)

    print("===== Missing values =====")
    check_missing("TRAIN", train_df)
    check_missing("TEST", test_df)

    print("\n===== Trajectory integrity =====")
    check_cycle_integrity("TRAIN", train_df)
    check_cycle_integrity("TEST", test_df)

    # Sensor statistics come from TRAINING data only.
    profile = flag_uninformative(profile_sensors(train_df, SENSOR_COLUMNS))
    pd.set_option("display.width", 200)
    print("\n===== Sensor profile (train only) =====")
    print(profile.round(4).to_string(index=False))

    dropped = profile[profile["drop_reason"] != ""]
    eligible = profile[profile["drop_reason"] == ""]["feature"].tolist()

    print("\n===== Dropped sensors =====")
    print(dropped[["feature", "drop_reason"]].to_string(index=False))
    print(f"\nEligible sensors ({len(eligible)}): {eligible}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    profile.to_csv(RESULTS_DIR / "step3_sensor_profile.csv", index=False)
    config = {
        "eligible_features": eligible,
        "dropped_features": dropped.set_index("feature")["drop_reason"].to_dict(),
        "excluded_non_sensor_columns": ["op_setting_1", "op_setting_2", "op_setting_3"],
        "id_columns": ID_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "min_unique_values": MIN_UNIQUE_VALUES,
        "dominant_value_share": DOMINANT_VALUE_SHARE,
    }
    with open(PROCESSED_DIR / "eligible_features.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved profile to {RESULTS_DIR} and feature list to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()