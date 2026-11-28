"""Lekcja 17, zadanie 8: mapa korelacji liczbowych cech Tips."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("tips.csv")
    tips = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("tips")
    correlation = tips.select_dtypes(include="number").corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Macierz korelacji cech numerycznych – Tips")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
