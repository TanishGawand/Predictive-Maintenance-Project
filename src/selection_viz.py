"""
Visualization Step 3:
  Figure 5: which sensors each method selected (grid).
  Figure 6: test metrics of the three primary models (grouped bars).
Reads saved result files only.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from visualization import (
    METHOD_COLORS,
    RESULT_FILES,
    RESULTS_DIR,
    read_csv_checked,
    read_json_checked,
    save_figure,
)

MI_SELECTED_JSON = RESULTS_DIR / "final" / "selected_features.json"
MI_TEST_CSV = RESULTS_DIR / "final" / "test_metrics.csv"
SFS_SELECTED_JSON = RESULTS_DIR / "sfs" / "final" / "sfs_selected_features.json"
SFS_TEST_CSV = RESULTS_DIR / "sfs" / "final" / "sfs_test_metrics.csv"
L1_SELECTED_JSON = RESULTS_DIR / "l1" / "final" / "l1_selected_features.json"
L1_TEST_CSV = RESULTS_DIR / "l1" / "final" / "l1_test_metrics.csv"

METRICS = [("precision", "Precision"), ("recall", "Recall"),
           ("f1", "F1"), ("balanced_accuracy", "Balanced acc.")]
EMPTY_CELL_COLOR = "#eeeeee"


def load_primary_row(csv_path):
    """Return the 'primary' row (the validation-chosen model) of a test file."""
    table = read_csv_checked(csv_path)
    primary = table[table["role"].str.startswith("primary")]
    if primary.empty:
        raise ValueError(f"No primary row found in {csv_path}.")
    return primary.iloc[0]


def plot_selection_grid():
    """Sensors (rows, ordered by MI rank) against selected sets (columns)."""
    ranking = read_csv_checked(RESULT_FILES["mi_ranking"]).sort_values("rank")
    sensors = ranking["feature"].tolist()

    mi = read_json_checked(MI_SELECTED_JSON)
    sfs = read_json_checked(SFS_SELECTED_JSON)
    l1 = read_json_checked(L1_SELECTED_JSON)
    sfs_order = sfs["selection_order"]

    columns = [
        (f"MI chosen\n({len(mi['chosen_features'])} sensors)",
         mi["chosen_features"], METHOD_COLORS["MI"], 1.0),
        ("MI top-5\n(reference only)",
         mi["features_by_k"]["5"], METHOD_COLORS["MI"], 0.45),
        (f"SFS chosen\n({len(sfs['chosen_features'])} sensors)",
         sfs["chosen_features"], METHOD_COLORS["SFS"], 1.0),
        (f"L1 chosen\n({len(l1['selected_features'])} sensors)",
         l1["selected_features"], METHOD_COLORS["L1"], 1.0),
    ]

    fig, ax = plt.subplots(figsize=(7, 7))
    for col, (_, chosen, color, alpha) in enumerate(columns):
        for row, sensor in enumerate(sensors):
            kept = sensor in chosen
            ax.add_patch(Rectangle((col, row), 1, 1, edgecolor="white",
                                   facecolor=color if kept else EMPTY_CELL_COLOR,
                                   alpha=alpha if kept else 1.0))
            # SFS column: show the step at which the sensor was added.
            if kept and color == METHOD_COLORS["SFS"]:
                ax.text(col + 0.5, row + 0.5, str(sfs_order.index(sensor) + 1),
                        ha="center", va="center", color="white", fontweight="bold")

    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(sensors), 0)                      # rank 1 at the top
    ax.set_xticks([i + 0.5 for i in range(len(columns))])
    ax.set_xticklabels([c[0] for c in columns], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(sensors))])
    ax.set_yticklabels([f"{i + 1}. {s}" for i, s in enumerate(sensors)], fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylabel("Sensor (numbered by MI rank)")
    ax.set_title("Sensors kept by each method\n"
                 "(numbers in the SFS column = step at which the sensor was added)",
                 pad=40)
    save_figure(fig, "fig5_selection_grid.png")


def plot_test_metrics():
    """Grouped bars of test metrics for the three primary models."""
    models = [
        ("MI", load_primary_row(MI_TEST_CSV)),
        ("SFS", load_primary_row(SFS_TEST_CSV)),
        ("L1", load_primary_row(L1_TEST_CSV)),
    ]
    bar_width = 0.25
    positions = range(len(METRICS))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (key, row) in enumerate(models):
        values = [float(row[m]) for m, _ in METRICS]
        offsets = [p + (i - 1) * bar_width for p in positions]
        bars = ax.bar(offsets, values, width=bar_width,
                      color=METHOD_COLORS[key],
                      label=f"{key} ({int(row['n_features'])} sensors)")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004,
                    f"{value:.3f}", ha="center", fontsize=8)

    ax.set_xticks(list(positions))
    ax.set_xticklabels([label for _, label in METRICS])
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("Score on the 20 test engines (warning class)")
    ax.set_title("Test metrics of the validation-chosen models\n"
                 "(y-axis starts at 0.6, so differences look larger than they are)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.08), frameon=False)
    save_figure(fig, "fig6_test_metrics.png")


def main():
    plot_selection_grid()
    plot_test_metrics()


if __name__ == "__main__":
    main()