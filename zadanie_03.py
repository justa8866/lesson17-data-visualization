"""Lekcja 17, zadanie 3: średnia cena biletu na Titanicu według klasy."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    # Lokalny CSV zapewnia działanie offline. Bez niego użyj Seaborn.
    data_path = Path(__file__).with_name("titanic.csv")
    titanic = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("titanic")

    mean_fares = titanic.groupby("pclass")["fare"].mean().reindex([1, 2, 3])
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(["1. klasa", "2. klasa", "3. klasa"], mean_fares,
                  color=["#277DA1", "#F9C74F", "#F3722C"], width=0.6)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(title="Średnia cena biletu na Titanicu według klasy",
           xlabel="Klasa pasażerska", ylabel="Średnia cena biletu")
    ax.set_ylim(0, mean_fares.max() * 1.18)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
