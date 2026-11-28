"""Lekcja 17, zadanie 10: ceny, MA7, MA21 i obszar między średnimi."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    np.random.seed(42)  # Dane dokładnie według polecenia z materiału.
    dates = pd.date_range("2025-01-01", periods=100)
    price = 100 + np.cumsum(np.random.randn(100))
    df = pd.DataFrame({"date": dates, "price": price})
    df["MA7"] = df["price"].rolling(7).mean()
    df["MA21"] = df["price"].rolling(21).mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["date"], df["price"], label="Cena akcji", linewidth=1.6)
    ax.plot(df["date"], df["MA7"], label="MA7", linewidth=2)
    ax.plot(df["date"], df["MA21"], label="MA21", linewidth=2)
    ax.fill_between(df["date"], df["MA7"], df["MA21"],
                    where=df["MA7"].notna() & df["MA21"].notna(),
                    alpha=0.22, color="purple", label="Między MA7 a MA21")
    ax.set(title="Symulowana cena akcji – średnie kroczące",
           xlabel="Data", ylabel="Cena (jedn.)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
