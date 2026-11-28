"""
Step 7: Configurable top-k feature selection from the MI ranking.

- Reads the ranking computed on TRAINING engines (Step 6).
- Builds feature subsets for each k in K_VALUES.
- Prepares scaled train/validation matrices for each subset
  (scaler fitted on training rows only).
- Does NOT load the test partition and does NOT train any model.
"""

import json

import pandas as pd

from load_data import PROJECT_ROOT
from rul_target import PROCESSED_DIR
from features import TARGET_COLUMN
from train import SPLIT_FILES, fit_scaler_on_train
from MI import MI_RANKED_FEATURES_JSON, MI_RANKING_CSV

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
K_VALUES = [3, 5, 8, 10, 12, 14]          # edit freely; 14 = all eligible
RESULTS_DIR = PROJECT_ROOT / "results"
SELECTED_FEATURES_JSON = PROCESSED_DIR / "selected_features_by_k.json"
SELECTED_FEATURES_CSV = RESULTS_DIR / "step7_selected_features.csv"


def load_ranked_features(json_file):
    """Read the MI-ranked feature list (highest MI first) saved by Step 6."""
    if not json_file.exists():
        raise FileNotFoundError(f"{json_file} not found. Run step6 first.")
    with open(json_file) as f:
        return json.load(f)["ranked_features"]


def select_top_k(ranked_features, k):
    """Return the k highest-ranked features. 'k' must be valid."""
    if not 1 <= k <= len(ranked_features):
        raise ValueError(
            f"k={k} is invalid: must be between 1 and {len(ranked_features)}."
        )
    return ranked_features[:k]


def prepare_subset(train_df, val_df, selected_features):
    """
    Scale train and validation data for one feature subset.
    The scaler is fitted on TRAINING rows only.
    """
    scaler = fit_scaler_on_train(train_df, selected_features)
    x_train = scaler.transform(train_df[selected_features])
    x_val = scaler.transform(val_df[selected_features])
    return x_train, x_val


def main():
    for key in ("train", "val"):
        if not SPLIT_FILES[key].exists():
            raise FileNotFoundError(
                f"{SPLIT_FILES[key]} not found. Run step5_split_engines.py first."
            )

    ranked = load_ranked_features(MI_RANKED_FEATURES_JSON)
    mi_scores = pd.read_csv(MI_RANKING_CSV).set_index("feature")["mi_score"]

    # Test partition is intentionally NOT loaded in this step.
    train_df = pd.read_csv(SPLIT_FILES["train"])
    val_df = pd.read_csv(SPLIT_FILES["val"])
    print(f"Train rows: {len(train_df)}, Validation rows: {len(val_df)}")
    print(f"Ranked features available: {len(ranked)}")

    selections = {}
    summary_rows = []
    print("\n===== Selected feature sets =====")
    for k in K_VALUES:
        selected = select_top_k(ranked, k)
        x_train, x_val = prepare_subset(train_df, val_df, selected)

        # Sanity checks
        assert x_train.shape == (len(train_df), k), "Train matrix shape wrong"
        assert x_val.shape == (len(val_df), k), "Validation matrix shape wrong"
        assert abs(x_train.mean(axis=0)).max() < 1e-6, "Train not centred"

        selections[str(k)] = selected
        summary_rows.append(
            {
                "k": k,
                "lowest_mi_included": round(float(mi_scores[selected[-1]]), 4),
                "selected_features": ", ".join(selected),
            }
        )
        print(f"\nk = {k:<2} | lowest MI included = {mi_scores[selected[-1]]:.4f}")
        print(f"  features: {selected}")
        print(f"  train matrix {x_train.shape}, validation matrix {x_val.shape}")

    # Nested check: each smaller set must be a prefix of each larger one.
    ks = sorted(K_VALUES)
    for small, large in zip(ks, ks[1:]):
        assert selections[str(large)][:small] == selections[str(small)], \
            "Feature sets are not nested!"
    print("\nNested-set check passed (each k extends the previous one).")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(SELECTED_FEATURES_CSV, index=False)
    with open(SELECTED_FEATURES_JSON, "w") as f:
        json.dump(
            {
                "k_values": K_VALUES,
                "selected_features_by_k": selections,
                "ranking_source": "MI on training engines only (Step 6)",
            },
            f,
            indent=2,
        )
    print(f"Saved: {SELECTED_FEATURES_CSV}")
    print(f"Saved: {SELECTED_FEATURES_JSON}")


if __name__ == "__main__":
    main()