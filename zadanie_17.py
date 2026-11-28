"""Lekcja 17, zadanie 17: zaawansowany PairGrid dla syntetycznych win."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def make_synthetic_wine(n_samples=1600, seed=42):
    """Kanoniczny generator Wine Quality z sekcji 8 Lekcji 17."""
    rng = np.random.default_rng(seed)
    alcohol = rng.normal(10.4, 1.1, n_samples).clip(8.4, 14.9)
    volatile_acidity = rng.normal(0.53, 0.18, n_samples).clip(0.12, 1.58)
    sulphates = rng.normal(0.66, 0.17, n_samples).clip(0.33, 2.0)
    citric_acid = rng.normal(0.27, 0.19, n_samples).clip(0.0, 1.0)
    fixed_acidity = rng.normal(8.3, 1.7, n_samples).clip(4.6, 15.9)
    residual_sugar = rng.lognormal(0.8, 0.35, n_samples).clip(0.9, 15.5)
    chlorides = rng.lognormal(-2.3, 0.35, n_samples).clip(0.012, 0.611)
    free_so2 = rng.normal(15.9, 10.5, n_samples).clip(1, 72)
    total_so2 = free_so2 + rng.normal(30, 20, n_samples).clip(5, 150)
    density = rng.normal(0.9968, 0.0019, n_samples).clip(0.99, 1.004)
    p_h = rng.normal(3.31, 0.15, n_samples).clip(2.74, 4.01)
    quality_score = (
        0.6 * (alcohol - 10.4) / 1.1
        - 0.4 * (volatile_acidity - 0.53) / 0.18
        + 0.3 * (sulphates - 0.66) / 0.17
        + rng.normal(0, 0.45, n_samples)
    )
    quality = np.digitize(quality_score, bins=[-1.5, -0.5, 0.2, 0.9, 1.8]) + 3
    quality = quality.clip(3, 8)
    return pd.DataFrame({
        "fixed acidity": fixed_acidity, "volatile acidity": volatile_acidity,
        "citric acid": citric_acid, "residual sugar": residual_sugar,
        "chlorides": chlorides, "free sulfur dioxide": free_so2,
        "total sulfur dioxide": total_so2, "density": density, "pH": p_h,
        "sulphates": sulphates, "alcohol": alcohol, "quality": quality,
    })


def plot_regression(x, y, color=None, **kwargs):
    """Górny trójkąt: punkty i linia regresji osobno dla każdej grupy."""
    sns.regplot(x=x, y=y, color=color, ci=None, truncate=True,
                scatter_kws={"alpha": 0.24, "s": 9},
                line_kws={"linewidth": 2})


def plot_contours(x, y, color=None, **kwargs):
    """Dolny trójkąt: wypełnione kontury KDE 2D dla każdej grupy."""
    sns.kdeplot(x=x, y=y, color=color, levels=8, fill=True,
                thresh=0.10, alpha=0.22, gridsize=32, cut=0, warn_singular=False)


def main():
    wine = make_synthetic_wine(n_samples=1600)
    wine["quality_cat"] = pd.cut(wine["quality"], bins=[2, 5, 6, 8],
                                 labels=["low", "medium", "high"])
    # Wykluczamy samo 'quality' – chcemy pięć NAJWAŻNIEJSZYCH CECH, nie target.
    features = (wine.drop(columns=["quality", "quality_cat"])
                .corrwith(wine["quality"]).abs().nlargest(5).index.tolist())
    print("5 cech o najsilniejszej korelacji z oceną jakości:", ", ".join(features))

    sns.set_theme(style="ticks")
    grid = sns.PairGrid(wine, vars=features, hue="quality_cat", hue_order=["low", "medium", "high"],
                        palette={"low": "#D55E00", "medium": "#0072B2", "high": "#009E73"},
                        diag_sharey=False, height=2.2)
    grid.map_diag(sns.kdeplot, fill=False, warn_singular=False, linewidth=1.8, gridsize=80)
    grid.map_upper(plot_regression)
    grid.map_lower(plot_contours)
    grid.add_legend(title="Jakość wina")
    grid.figure.suptitle("Syntetyczne wina – 5 najważniejszych cech i kategorie jakości",
                         y=1.015, fontsize=16)
    outfile = Path(__file__).with_suffix('.png')
    grid.figure.savefig(outfile, dpi=145, bbox_inches="tight")
    print(f"Zapisano pair plot: {outfile}")
    plt.show()


if __name__ == "__main__":
    main()
