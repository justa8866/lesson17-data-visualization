"""Lekcja 17, zadanie 5: box plot wieku według klasy i płci."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("titanic.csv")
    titanic = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("titanic")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=titanic, x="pclass", y="age", hue="sex",
                hue_order=["female", "male"], palette="Set2", ax=ax)
    ax.set(title="Titanic: wiek pasażerów według klasy i płci",
           xlabel="Klasa pasażerska", ylabel="Wiek (lata)")
    ax.legend(title="Płeć")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
