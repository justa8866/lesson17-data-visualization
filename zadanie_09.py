"""Lekcja 17, zadanie 9: dashboard EDA danych Penguins (4 wykresy)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("penguins.csv")
    penguins = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("penguins")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.histplot(data=penguins, x="body_mass_g", bins=25, kde=True,
                 color="steelblue", ax=axes[0, 0])
    axes[0, 0].set(title="Rozkład masy ciała", xlabel="Masa ciała (g)", ylabel="Liczba")

    sns.scatterplot(data=penguins, x="bill_length_mm", y="bill_depth_mm",
                    hue="species", alpha=0.7, ax=axes[0, 1])
    axes[0, 1].set(title="Wymiary dzioba według gatunku",
                   xlabel="Długość dzioba (mm)", ylabel="Głębokość dzioba (mm)")

    sns.boxplot(data=penguins, x="species", y="flipper_length_mm",
                hue="species", legend=False, palette="Set2", ax=axes[1, 0])
    axes[1, 0].set(title="Długość płetwy według gatunku",
                   xlabel="Gatunek", ylabel="Długość płetwy (mm)")

    count_table = (penguins.dropna(subset=["species", "sex"])
                   .groupby(["species", "sex"]).size().unstack(fill_value=0))
    count_table.plot.bar(ax=axes[1, 1], color=["#F9844A", "#277DA1"])
    axes[1, 1].set(title="Liczebność według gatunku i płci",
                   xlabel="Gatunek", ylabel="Liczba pingwinów")
    axes[1, 1].tick_params(axis="x", rotation=0)
    axes[1, 1].legend(title="Płeć")

    fig.suptitle("EDA: Pingwiny z archipelagu Palmer", fontsize=15)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
