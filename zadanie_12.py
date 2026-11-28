"""Lekcja 17, zadanie 12: FacetGrid napiwków według pory i palenia."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main():
    data_path = Path(__file__).with_name("tips.csv")
    tips = pd.read_csv(data_path) if data_path.exists() else sns.load_dataset("tips")

    grid = sns.FacetGrid(tips, col="time", row="smoker", height=3.7, aspect=1.3,
                         margin_titles=True)
    grid.map_dataframe(sns.histplot, x="tip", kde=True, bins=15,
                       color="steelblue", alpha=0.7)
    grid.set_axis_labels("Napiwek ($)", "Liczba obserwacji")
    grid.set_titles(row_template="Palący: {row_name}",
                    col_template="Pora: {col_name}")
    grid.fig.suptitle("Rozkład napiwków – czas posiłku i palenie", fontsize=14)
    grid.fig.tight_layout(rect=(0, 0, 1, 0.96))
    grid.fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
