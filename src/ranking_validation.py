"""
Visualization Step 1:
  Figure 1: MI ranking bar chart (with 5-seed stability error bars).
  Figure 2: Validation F1 vs number of sensors for MI, SFS and L1.
Reads saved result files only.
"""

import matplotlib.pyplot as plt

from visualization import (
    METHOD_COLORS,
    RESULT_FILES,
    read_csv_checked,
    read_json_checked,
    save_figure,
)


def plot_mi_ranking():
    """Horizontal bars of MI score per sensor, highest at the top."""
    ranking = read_csv_checked(RESULT_FILES["mi_ranking"])
    ranking = ranking.sort_values("mi_score", ascending=True)   # top rank at top

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(ranking["feature"], ranking["mi_score"],
            xerr=ranking["mi_std_5_seeds"], color=METHOD_COLORS["MI"],
            alpha=0.85, capsize=3)
    ax.set_xlabel("Mutual information with warning label (nats)")
    ax.set_title("MI ranking of sensors (training engines only)\n"
                 "error bars = std over 5 random seeds")
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "fig1_mi_ranking.png")


def plot_validation_curves():
    """Validation F1 against number of selected sensors for the 3 methods."""
    mi = read_csv_checked(RESULT_FILES["mi_validation"])
    sfs = read_csv_checked(RESULT_FILES["sfs_path"])
    l1 = read_csv_checked(RESULT_FILES["l1_validation"]).sort_values("n_features")

    mi_k = read_json_checked(RESULT_FILES["mi_choice"])["chosen_k"]
    sfs_k = read_json_checked(RESULT_FILES["sfs_choice"])["chosen_k"]
    l1_n = read_json_checked(RESULT_FILES["l1_choice"])["chosen_n_features"]

    series = [
        ("MI (top-k)", "MI", mi, mi_k),
        ("SFS (all 14 steps)", "SFS", sfs, sfs_k),
        ("L1 (distinct C sets)", "L1", l1, l1_n),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, key, df, chosen_n in series:
        color = METHOD_COLORS[key]
        ax.plot(df["n_features"], df["f1"], marker="o", color=color,
                label=label, alpha=0.9)
        chosen_row = df[df["n_features"] == chosen_n].iloc[0]
        ax.scatter([chosen_n], [chosen_row["f1"]], marker="*", s=300,
                   color=color, edgecolor="black", zorder=5)
    ax.scatter([], [], marker="*", s=200, color="white", edgecolor="black",
               label="chosen on validation")

    ax.set_xlabel("Number of selected sensors")
    ax.set_ylabel("Validation F1 (warning class)")
    ax.set_title("Validation F1 vs number of sensors")
    ax.set_xticks(range(0, 15, 2))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    save_figure(fig, "fig2_validation_f1_vs_sensors.png")


def main():
    plot_mi_ranking()
    plot_validation_curves()


if __name__ == "__main__":
    main()