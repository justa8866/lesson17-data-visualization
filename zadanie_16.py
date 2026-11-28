"""Lekcja 17, zadanie 16: 10-klasowa confusion matrix i diagnostyka (symulacja)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpecFromSubplotSpec


def main():
    rng = np.random.default_rng(seed=42)
    y_true = rng.integers(0, 10, 500)
    y_pred = y_true.copy()
    error_indices = rng.choice(len(y_true), size=50, replace=False)
    offsets = rng.choice([-1, 1, -1, 2], size=len(error_indices))
    y_pred[error_indices] = (y_pred[error_indices] + offsets) % 10

    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_percent = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float),
                           where=row_sums != 0) * 100

    f1_scores = []
    for digit in range(10):
        tp = cm[digit, digit]
        fp = cm[:, digit].sum() - tp
        fn = cm[digit, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1_scores.append(f1)

    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.27)
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_norm = fig.add_subplot(gs[0, 1])
    ax_f1 = fig.add_subplot(gs[1, 0])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", square=True,
                xticklabels=range(10), yticklabels=range(10), ax=ax_raw)
    ax_raw.set(title="Confusion matrix – liczba przypadków",
               xlabel="Przewidywana cyfra", ylabel="Prawdziwa cyfra")
    sns.heatmap(cm_percent, annot=True, fmt=".0f", cmap="Greens", square=True,
                vmin=0, vmax=100, xticklabels=range(10), yticklabels=range(10),
                ax=ax_norm)
    ax_norm.set(title="Confusion matrix – procent na klasę",
                xlabel="Przewidywana cyfra", ylabel="Prawdziwa cyfra")
    bars = ax_f1.bar(range(10), f1_scores, color="steelblue")
    ax_f1.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax_f1.set_xticks(range(10))
    ax_f1.set_ylim(0, 1.12)
    ax_f1.set(title="F1-score dla każdej cyfry", xlabel="Cyfra", ylabel="F1-score")
    ax_f1.grid(axis="y", alpha=0.2)

    # Obrazki są wyłącznie losowymi macierzami 8x8; nie przedstawiają
    # rzeczywistych cyfr. Tytuły odpowiadają wygenerowanym pomyłkom klasyfikatora.
    mini_grid = GridSpecFromSubplotSpec(3, 3, subplot_spec=gs[1, 1],
                                        hspace=0.55, wspace=0.35)
    for i, index in enumerate(error_indices[:9]):
        ax = fig.add_subplot(mini_grid[i // 3, i % 3])
        ax.imshow(rng.random((8, 8)), cmap="gray", interpolation="nearest")
        ax.set_title(f"Prawda: {y_true[index]}, Predykcja: {y_pred[index]}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    accuracy = np.mean(y_true == y_pred)
    fig.suptitle(f"Diagnostyka 10-klasowa (symulacja, accuracy = {accuracy:.1%})",
                 fontsize=16)
    fig.text(0.73, 0.055, "Przykładowe obrazki 8×8 są losowe – ilustracja pomyłek.",
             ha="center", fontsize=9)
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150, bbox_inches="tight")
    print(f"Accuracy: {accuracy:.2%}")
    for digit, f1 in enumerate(f1_scores):
        print(f"Cyfra {digit}: F1 = {f1:.3f}")
    plt.show()


if __name__ == "__main__":
    main()
