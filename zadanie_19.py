"""Lekcja 17, zadanie 19: porównanie pięciu modeli ML bez ich trenowania."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def simulate_learning_curve(train_sizes, train_asymptote, test_asymptote,
                            noise_train, noise_test, convergence_rate,
                            n_folds=5, seed=42):
    """Symulacja train / CV dla rosnącej liczby obserwacji (wg sekcji 6)."""
    rng = np.random.default_rng(seed)
    progress = 1.0 - np.exp(-convergence_rate * train_sizes / train_sizes.max())
    train_mean = train_asymptote - 0.05 * (1 - progress)
    test_mean = test_asymptote * progress + 0.5 * (1 - progress)
    train = train_mean[:, None] + rng.normal(0, noise_train,
                                              size=(len(train_sizes), n_folds))
    test = test_mean[:, None] + rng.normal(0, noise_test,
                                            size=(len(train_sizes), n_folds))
    return train.clip(0, 1), test.clip(0, 1)


def main():
    rng = np.random.default_rng(seed=42)
    model_names = ["Logistic Regression", "Random Forest", "SVM", "KNN", "Gradient Boosting"]
    accuracy_mean = np.array([0.94, 0.96, 0.95, 0.91, 0.97])
    cv_scores = accuracy_mean[:, None] + rng.normal(0, 0.02, size=(5, 10))
    metrics = {
        "Precision": [0.93, 0.96, 0.95, 0.90, 0.97],
        "Recall":    [0.94, 0.95, 0.94, 0.92, 0.96],
        "F1":        [0.935, 0.955, 0.945, 0.91, 0.965],
        "Accuracy":  [0.94, 0.96, 0.95, 0.91, 0.97],
    }

    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.33)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_box = fig.add_subplot(gs[0, 1])
    ax_radar = fig.add_subplot(gs[1, 0], projection="polar")
    ax_curves = fig.add_subplot(gs[1, 1])

    bars = ax_bar.bar(range(5), accuracy_mean, color="steelblue")
    ax_bar.bar_label(bars, fmt="%.3f", padding=4)
    ax_bar.set_xticks(range(5), model_names, rotation=25, ha="right")
    ax_bar.set_ylim(0.85, 1.01)
    ax_bar.set(title="Accuracy – średnie wyniki modeli", ylabel="Accuracy")
    ax_bar.grid(axis="y", alpha=0.2)

    ax_box.boxplot(cv_scores.T, tick_labels=model_names, patch_artist=True)
    ax_box.tick_params(axis="x", labelrotation=25)
    for label in ax_box.get_xticklabels():
        label.set_ha("right")
    ax_box.set(title="Wyniki 10-fold CV", ylabel="Accuracy")
    ax_box.grid(axis="y", alpha=0.2)

    metric_names = list(metrics)
    angles = np.linspace(0, 2 * np.pi, len(metric_names), endpoint=False)
    angles = np.r_[angles, angles[0]]
    for i, name in enumerate(model_names):
        vals = [metrics[key][i] for key in metric_names]
        ax_radar.plot(angles, vals + [vals[0]], "o-", linewidth=1.5, label=name)
    ax_radar.set_xticks(angles[:-1], metric_names)
    ax_radar.set_ylim(0.85, 1.0)
    ax_radar.set_title("Radar – Precision, Recall, F1, Accuracy", pad=22)
    ax_radar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.37),
                    ncol=3, fontsize=8)

    sizes = np.linspace(180, 1800, 10).astype(int)
    params = [
        ("Gradient Boosting", 0.99, 0.97, 0.005, 0.012, 4.0, "#2ca02c"),
        ("KNN", 0.96, 0.91, 0.008, 0.027, 2.2, "#d62728"),
    ]
    for i, (name, tr_as, te_as, n_tr, n_te, rate, color) in enumerate(params):
        train, test = simulate_learning_curve(sizes, tr_as, te_as, n_tr, n_te,
                                               rate, seed=42 + i)
        ax_curves.plot(sizes, train.mean(axis=1), "--", color=color,
                       label=f"{name} – trening")
        ax_curves.plot(sizes, test.mean(axis=1), "o-", color=color,
                       label=f"{name} – CV")
        ax_curves.fill_between(sizes, test.mean(axis=1) - test.std(axis=1),
                               test.mean(axis=1) + test.std(axis=1),
                               alpha=0.15, color=color)
    ax_curves.set(title="Learning curves – najlepszy vs najsłabszy model",
                  xlabel="Liczba próbek treningowych", ylabel="Accuracy")
    ax_curves.set_ylim(0.65, 1.03)
    ax_curves.legend(fontsize=9)
    ax_curves.grid(alpha=0.2)

    fig.suptitle("Porównanie pięciu modeli (wyłącznie dane syntetyczne)", fontsize=17)
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
