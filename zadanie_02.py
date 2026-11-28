"""Lekcja 17, zadanie 2: histogram 1000 liczb normalnych z KDE."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def main():
    rng = np.random.default_rng(42)
    data = rng.normal(loc=0, scale=1, size=1000)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data, bins=30, kde=True, color="steelblue", alpha=0.7, ax=ax)
    ax.axvline(data.mean(), color="red", linestyle="--", linewidth=2,
               label=f"Średnia = {data.mean():.2f}")
    ax.set(title="Rozkład normalny z KDE", xlabel="Wartość", ylabel="Liczebność")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
