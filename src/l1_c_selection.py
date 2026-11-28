"""
L1 Step 3: Choose the L1 regularization strength C by validation F1.

- Trains the SAME RBF-SVM (from MI Step 8) on each distinct L1-selected
  sensor set; trains on TRAINING engines, scores on VALIDATION engines.
- Applies the same tolerance rule as MI and SFS.
- Does NOT open the test partition.
- Writes only to results/l1/.
"""

import json

import pandas as pd
from sklearn.svm import SVC

from l1_prepare import L1_RESULTS_DIR
from l1_fit import L1_SELECTED_JSON
from sfs_prepare import load_json, load_sfs_inputs
from features import TARGET_COLUMN
from k_selection import prepare_subset
from svm_classifier import F1_TOLERANCE, SVM_PARAMS, evaluate_predictions

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
L1_VAL_CSV = L1_RESULTS_DIR / "l1_validation_by_c.csv"
L1_CHOICE_JSON = L1_RESULTS_DIR / "l1_step3_chosen_c.json"


def distinct_candidates(selected_by_c):
    """
    Group C values by the sensor set they produce. For each distinct
    non-empty set keep the LARGEST C as its representative.
    Returns a list of dicts sorted by set size (small to large).
    """
    by_set = {}
    for c_text, sensors in selected_by_c.items():
        if not sensors:
            continue                      # empty set: SVM cannot train
        key = tuple(sensors)
        by_set.setdefault(key, []).append(float(c_text))
    candidates = [
        {"sensors": list(key), "c_values": sorted(c_list),
         "c_representative": max(c_list)}
        for key, c_list in by_set.items()
    ]
    return sorted(candidates, key=lambda d: (len(d["sensors"]),
                                              -d["c_representative"]))


def choose_candidate(results, tolerance):
    """Smallest set whose F1 is within tolerance of the best F1."""
    best_f1 = results["f1"].max()
    cutoff = best_f1 - tolerance
    ok = results[results["f1"] >= cutoff].sort_values(
        ["n_features", "c_representative"], ascending=[True, False])
    return ok.iloc[0], float(best_f1), float(cutoff)


def main():
    if not L1_SELECTED_JSON.exists():
        raise FileNotFoundError(f"{L1_SELECTED_JSON} not found. Run L1 step 2b first.")
    selected_by_c = load_json(L1_SELECTED_JSON)["selected_by_c"]
    candidates = distinct_candidates(selected_by_c)

    train_df, val_df = load_sfs_inputs()         # test partition not opened
    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_val = val_df[TARGET_COLUMN].to_numpy()
    print(f"Train rows: {len(train_df)}, Validation rows: {len(val_df)}")
    print(f"Distinct non-empty L1 sensor sets: {len(candidates)}\n")

    rows = []
    for cand in candidates:
        sensors = cand["sensors"]
        x_train, x_val = prepare_subset(train_df, val_df, sensors)
        model = SVC(**SVM_PARAMS).fit(x_train, y_train)
        row = {
            "c_representative": cand["c_representative"],
            "c_values_giving_set": ", ".join(str(c) for c in cand["c_values"]),
            "n_features": len(sensors),
        }
        row.update(evaluate_predictions(y_val, model.predict(x_val)))
        row["selected_features"] = ", ".join(sensors)
        rows.append(row)
    results = pd.DataFrame(rows)

    show_cols = ["c_representative", "n_features", "precision", "recall",
                 "f1", "balanced_accuracy", "tn", "fp", "fn", "tp"]
    pd.set_option("display.width", 200)
    print("===== L1 validation results (validation engines only) =====")
    print(results[show_cols].round(4).to_string(index=False))

    chosen, best_f1, cutoff = choose_candidate(results, F1_TOLERANCE)
    print(f"\nBest validation F1: {best_f1:.4f}, cutoff: {cutoff:.4f}")
    print(f"CHOSEN: C = {chosen['c_representative']}, "
          f"{int(chosen['n_features'])} sensors, validation F1 = {chosen['f1']:.4f} "
          f"(margin above cutoff: {chosen['f1'] - cutoff:.4f})")
    print(f"Sensors: {chosen['selected_features']}")

    L1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(L1_VAL_CSV, index=False)
    chosen_sensors = chosen["selected_features"].split(", ")
    with open(L1_CHOICE_JSON, "w") as f:
        json.dump(
            {
                "chosen_c": float(chosen["c_representative"]),
                "chosen_n_features": int(chosen["n_features"]),
                "chosen_features": chosen_sensors,
                "chosen_validation_f1": round(float(chosen["f1"]), 4),
                "margin_above_cutoff": round(float(chosen["f1"] - cutoff), 4),
                "f1_tolerance": F1_TOLERANCE,
                "candidate_rule": "smallest set within tolerance of best F1; "
                                  "largest C represents each distinct set",
                "selection_data": "validation engines only",
            },
            f, indent=2,
        )
    print(f"\nSaved: {L1_VAL_CSV}\nSaved: {L1_CHOICE_JSON}")


if __name__ == "__main__":
    main()