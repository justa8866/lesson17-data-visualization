"""Lekcja 17, zadanie 6: wykres kołowy udziału gatunków Iris."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("iris.csv")
    iris = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("iris")
    counts = iris["species"].value_counts()
    max_species = counts.idxmax()  # Przy remisie wybieramy pierwszy gatunek.
    explode = [0.12 if name == max_species else 0.0 for name in counts.index]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", explode=explode,
           startangle=90, colors=["#43AA8B", "#277DA1", "#F9C74F"],
           wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.set_title("Proporcje gatunków w zbiorze Iris")
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
