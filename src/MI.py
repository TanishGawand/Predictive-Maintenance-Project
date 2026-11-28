"""
Step 6: Mutual Information ranking of eligible sensors.

- Uses the TRAINING engines only.
- Scores each sensor against the binary warning target.
- Saves the ranking table (results/) and the ranked feature list (processed/).

Does NOT select k, validate, or train any model.
"""

import json

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from load_data import PROJECT_ROOT
from rul_target import PROCESSED_DIR
from features import (
    FEATURE_CONFIG_FILE,
    TARGET_COLUMN,
    load_eligible_features,
)
from train import SPLIT_FILES, fit_scaler_on_train

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
RANDOM_SEED = 42
N_NEIGHBORS = 3
STABILITY_SEEDS = [1, 2, 3, 4, 5]     # diagnostic only
RESULTS_DIR = PROJECT_ROOT / "results"
MI_RANKING_CSV = RESULTS_DIR / "step6_mi_ranking.csv"
MI_RANKED_FEATURES_JSON = PROCESSED_DIR / "mi_ranked_features.json"


def compute_mi(features, target, seed):
    """MI (in nats) between each column of `features` and the binary target."""
    return mutual_info_classif(
        features,
        target,
        discrete_features=False,   # sensors are continuous
        n_neighbors=N_NEIGHBORS,
        random_state=seed,
    )


def target_entropy(target):
    """Entropy of the binary target in nats: the upper bound for any MI score."""
    p = np.mean(target)
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))


def build_ranking_table(feature_columns, features, target):
    """Official MI scores (fixed seed) plus a multi-seed stability check."""
    official = compute_mi(features, target, RANDOM_SEED)
    repeats = np.array([compute_mi(features, target, s) for s in STABILITY_SEEDS])

    table = pd.DataFrame(
        {
            "feature": feature_columns,
            "mi_score": official,
            "mi_mean_5_seeds": repeats.mean(axis=0),
            "mi_std_5_seeds": repeats.std(axis=0),
        }
    )
    table["pct_of_max_possible"] = 100 * table["mi_score"] / target_entropy(target)
    table = table.sort_values("mi_score", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", table.index + 1)
    return table


def main():
    if not SPLIT_FILES["train"].exists():
        raise FileNotFoundError(
            f"{SPLIT_FILES['train']} not found. Run step5_split_engines.py first."
        )

    feature_columns = load_eligible_features(FEATURE_CONFIG_FILE)
    train_df = pd.read_csv(SPLIT_FILES["train"])      # TRAIN engines only

    # Scaler is fitted on training rows only (same helper as Step 5).
    scaler = fit_scaler_on_train(train_df, feature_columns)
    train_features = scaler.transform(train_df[feature_columns])
    train_target = train_df[TARGET_COLUMN].to_numpy()

    print(f"Training rows: {len(train_df)}, "
          f"engines: {train_df['unit_id'].nunique()}, "
          f"features: {len(feature_columns)}")
    print(f"Warning share (train): {train_target.mean():.1%}")
    print(f"Target entropy (max possible MI): {target_entropy(train_target):.4f} nats")

    ranking = build_ranking_table(feature_columns, train_features, train_target)

    pd.set_option("display.width", 200)
    print("\n===== Mutual Information ranking (train engines only) =====")
    print(ranking.round(4).to_string(index=False))

    assert (ranking["mi_score"] <= target_entropy(train_target) + 1e-6).all(), \
        "MI exceeds the entropy bound, something is wrong."

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(MI_RANKING_CSV, index=False)
    with open(MI_RANKED_FEATURES_JSON, "w") as f:
        json.dump(
            {
                "ranked_features": ranking["feature"].tolist(),
                "random_seed": RANDOM_SEED,
                "n_neighbors": N_NEIGHBORS,
                "fitted_on": "training engines only",
            },
            f,
            indent=2,
        )
    print(f"\nSaved ranking to {MI_RANKING_CSV}")
    print(f"Saved ranked feature list to {MI_RANKED_FEATURES_JSON}")


if __name__ == "__main__":
    main()