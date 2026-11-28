"""
Visualization Step 2:
  Figure 3: SFS path (validation precision / recall / F1 per step).
  Figure 4: L1 coefficient path against C (log scale).
Reads saved result files only.
"""

import matplotlib.pyplot as plt

from visualization import (
    METHOD_COLORS,
    RESULT_FILES,
    RESULTS_DIR,
    read_csv_checked,
    read_json_checked,
    save_figure,
)

L1_COEF_CSV = RESULTS_DIR / "l1" / "l1_coefficients_by_c.csv"


def short_name(sensor_name):
    """'sensor_11' -> 's11' for compact axis labels."""
    return sensor_name.replace("sensor_", "s")


def plot_sfs_path():
    """Validation precision, recall and F1 after each SFS step."""
    path = read_csv_checked(RESULT_FILES["sfs_path"]).sort_values("step")
    chosen_k = read_json_checked(RESULT_FILES["sfs_choice"])["chosen_k"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(path["step"], path["f1"], marker="o", linewidth=2.5,
            color=METHOD_COLORS["SFS"], label="F1")
    ax.plot(path["step"], path["precision"], marker="s", linestyle="--",
            color="#ff9896", label="Precision")
    ax.plot(path["step"], path["recall"], marker="^", linestyle="--",
            color="#8c564b", label="Recall")
    ax.axvline(chosen_k, color="black", linestyle=":", linewidth=1.5,
               label=f"chosen k = {chosen_k}")

    labels = [f"{step}\n+{short_name(name)}"
              for step, name in zip(path["step"], path["added_feature"])]
    ax.set_xticks(path["step"])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("SFS step and the sensor added (s11 = sensor_11)")
    ax.set_ylabel("Validation score (warning class)")
    ax.set_title("SFS path on validation engines")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", ncol=4,bbox_to_anchor=(0.5, -0.2), frameon=False)
    save_figure(fig, "fig3_sfs_path.png")


def plot_l1_coefficient_path():
    """Each sensor's L1 coefficient against C (log x-axis)."""
    coef = read_csv_checked(L1_COEF_CSV).sort_values("C")
    chosen_c = read_json_checked(RESULT_FILES["l1_choice"])["chosen_c"]
    sensors = [c for c in coef.columns if c != "C"]
    colors = plt.cm.tab20(range(len(sensors)))

    fig, ax = plt.subplots(figsize=(10, 6))
    for sensor, color in zip(sensors, colors):
        ax.plot(coef["C"], coef[sensor], marker="o", markersize=3,
                color=color, label=short_name(sensor))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(chosen_c, color="black", linestyle=":", linewidth=1.5)
    ax.annotate(f"chosen C = {chosen_c:g}", xy=(chosen_c, ax.get_ylim()[1]),
                xytext=(5, -15), textcoords="offset points", fontsize=9)

    ax.set_xscale("log")
    ax.set_xlabel("L1 regularization strength C (log scale; smaller = stronger penalty)")
    ax.set_ylabel("Coefficient (on standardized sensors)")
    ax.set_title("L1 logistic regression coefficient path (training engines only)")
    ax.grid(alpha=0.3)
    ax.legend(title="Sensor", ncol=2, loc="center left",
              bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save_figure(fig, "fig4_l1_coefficient_path.png")


def main():
    plot_sfs_path()
    plot_l1_coefficient_path()


if __name__ == "__main__":
    main()