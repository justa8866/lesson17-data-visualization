"""Lekcja 17, zadanie 1: wykres funkcji kwadratowej y = x^2."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    x = np.linspace(-10, 10, 100)
    y = x ** 2

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, y, linewidth=2, label=r"$y=x^2$")
    ax.set(title="Funkcja kwadratowa", xlabel="X", ylabel="Y")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
