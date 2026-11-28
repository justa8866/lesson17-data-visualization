"""Lekcja 17, zadanie 7: cztery wykresy danych Tips w układzie 2x2."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("tips.csv")
    tips = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("tips")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    sns.histplot(data=tips, x="total_bill", bins=20, color="steelblue", ax=axes[0, 0])
    axes[0, 0].set(title="Histogram rachunków", xlabel="Rachunek ($)", ylabel="Liczba")

    sns.histplot(data=tips, x="tip", bins=20, color="darkorange", ax=axes[0, 1])
    axes[0, 1].set(title="Histogram napiwków", xlabel="Napiwek ($)", ylabel="Liczba")

    sns.scatterplot(data=tips, x="total_bill", y="tip", alpha=0.65, ax=axes[1, 0])
    axes[1, 0].set(title="Rachunek a napiwek", xlabel="Rachunek ($)", ylabel="Napiwek ($)")

    sns.boxplot(data=tips, x="day", y="tip", ax=axes[1, 1], color="#7EBC89")
    axes[1, 1].set(title="Napiwki według dnia tygodnia", xlabel="Dzień", ylabel="Napiwek ($)")

    fig.suptitle("Analiza danych Tips", fontsize=15)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
