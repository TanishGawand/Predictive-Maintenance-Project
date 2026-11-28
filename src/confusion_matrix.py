"""
Visualization Step 4:
  Figure 7: test confusion matrices of the three primary models.
Reads saved test-metric files only.
"""

import matplotlib.pyplot as plt
import numpy as np

from visualization import METHOD_COLORS, save_figure
from selection_viz import (
    L1_TEST_CSV,
    MI_TEST_CSV,
    SFS_TEST_CSV,
    load_primary_row,
)

CLASS_LABELS = ["Non-warning", "Warning"]


def build_matrix(row):
    """2x2 array [[tn, fp], [fn, tp]] from a saved test-metrics row."""
    return np.array([[int(row["tn"]), int(row["fp"])],
                     [int(row["fn"]), int(row["tp"])]])


def verify_matrices(matrices):
    """All models must be scored on the same rows with the same true labels."""
    totals = {name: int(m.sum()) for name, m in matrices.items()}
    warnings_ = {name: int(m[1].sum()) for name, m in matrices.items()}
    assert len(set(totals.values())) == 1, f"Row totals differ: {totals}"
    assert len(set(warnings_.values())) == 1, f"Warning counts differ: {warnings_}"
    print(f"Matrices verified: {list(totals.values())[0]} test rows, "
          f"{list(warnings_.values())[0]} true warning rows in each.")


def plot_confusion_matrices():
    """Three side-by-side confusion matrices with a shared colour scale."""
    models = [
        ("MI", load_primary_row(MI_TEST_CSV)),
        ("SFS", load_primary_row(SFS_TEST_CSV)),
        ("L1", load_primary_row(L1_TEST_CSV)),
    ]
    matrices = {name: build_matrix(row) for name, row in models}
    verify_matrices(matrices)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    image = None
    for ax, (name, row) in zip(axes, models):
        counts = matrices[name]
        row_pct = 100 * counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)

        for i in range(2):
            for j in range(2):
                text_color = "white" if row_pct[i, j] > 55 else "black"
                ax.text(j, i, f"{counts[i, j]}\n({row_pct[i, j]:.1f}%)",
                        ha="center", va="center", color=text_color, fontsize=11)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(CLASS_LABELS)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(CLASS_LABELS)
        ax.set_xlabel("Predicted class")
        ax.set_title(f"{name} ({int(row['n_features'])} sensors)\n"
                     f"F1 = {float(row['f1']):.4f}",
                     color=METHOD_COLORS[name], fontweight="bold")
    axes[0].set_ylabel("True class")

    fig.suptitle("Test confusion matrices (20 test engines; "
                 "percentages are per true class)", y=1.03)
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02,
                 label="% of true class")
    save_figure(fig, "fig7_test_confusion_matrices.png")


def main():
    plot_confusion_matrices()


if __name__ == "__main__":
    main()