"""Lekcja 17, zadanie 4: zależność sepal_length i petal_length u irysów."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("iris.csv")
    iris = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("iris")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=iris, x="sepal_length", y="petal_length", hue="species",
                    palette="Set1", alpha=0.6, s=75, ax=ax)
    ax.set(title="Iris: długość działki a długość płatka",
           xlabel="Długość działki (cm)", ylabel="Długość płatka (cm)")
    ax.legend(title="Gatunek")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
