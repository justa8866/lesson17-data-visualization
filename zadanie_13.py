"""Lekcja 17, zadanie 13: pseudo-mapa syntetycznych cen mieszkań w Kalifornii."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_california_housing(n_samples=5000, seed=42):
    """Generator z sekcji 5 lekcji 17 (dane syntetyczne, nie geolokalizacje domów)."""
    rng = np.random.default_rng(seed)
    med_inc = rng.lognormal(mean=1.2, sigma=0.5, size=n_samples).clip(0.5, 15)
    house_age = rng.uniform(1, 52, size=n_samples)
    ave_rooms = rng.normal(5.5, 2.0, size=n_samples).clip(1, 50)
    ave_bedrooms = (ave_rooms / rng.uniform(4, 6, size=n_samples)).clip(0.5, 10)
    population = rng.lognormal(mean=7.0, sigma=0.9, size=n_samples).clip(10, 40000)
    ave_occup = rng.normal(3.0, 1.2, size=n_samples).clip(0.5, 15)
    latitude = rng.uniform(32.5, 42.0, size=n_samples)
    longitude = rng.uniform(-124.5, -114.0, size=n_samples)
    target = (
        0.45 * med_inc + 0.08 * ave_rooms - 0.02 * house_age
        + 0.15 * (latitude - 37.0) - 0.08 * (longitude + 120.0)
        + rng.normal(0, 0.4, size=n_samples)
    ).clip(0.15, 5.0)
    return pd.DataFrame({
        "MedInc": med_inc, "HouseAge": house_age,
        "AveRooms": ave_rooms, "AveBedrms": ave_bedrooms,
        "Population": population, "AveOccup": ave_occup,
        "Latitude": latitude, "Longitude": longitude,
        "MedHouseVal": target,
    })


def main():
    df = make_california_housing(n_samples=5000)
    sizes = 8 + 120 * np.sqrt(df["Population"] / df["Population"].max())

    fig, ax = plt.subplots(figsize=(11, 8))
    points = ax.scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"],
                        s=sizes, cmap="viridis", alpha=0.5, linewidths=0)
    fig.colorbar(points, ax=ax, label="Wartość domu MedHouseVal (j. umowne)")

    # Podział obszaru na siatkę. Etykietujemy trzy pola o najwyższej
    # średniej cenie, każde z >= 25 obserwacjami, aby uniknąć pojedynczych anomalii.
    hotspots = df.copy()
    hotspots["lat_bin"] = pd.cut(df["Latitude"], bins=8)
    hotspots["lon_bin"] = pd.cut(df["Longitude"], bins=8)
    regions = (hotspots.groupby(["lat_bin", "lon_bin"], observed=True)
               .agg(mean_price=("MedHouseVal", "mean"), n=("MedHouseVal", "size"),
                    lat=("Latitude", "mean"), lon=("Longitude", "mean")))
    top = regions.loc[regions["n"] >= 25].nlargest(3, "mean_price")
    for i, (_, region) in enumerate(top.iterrows(), start=1):
        ax.scatter(region["lon"], region["lat"], marker="*", s=230,
                   c="red", edgecolors="white", zorder=5)
        ax.annotate(f"Hotspot {i}: {region['mean_price']:.2f}",
                    xy=(region["lon"], region["lat"]),
                    xytext=(12, 12 if i % 2 else -22), textcoords="offset points",
                    fontsize=9, weight="bold", color="darkred",
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})

    ax.set(title="Pseudo-mapa Kalifornii – syntetyczne ceny i populacja",
           xlabel="Długość geograficzna (Longitude)",
           ylabel="Szerokość geograficzna (Latitude)")
    ax.grid(alpha=0.15)
    fig.text(0.5, 0.012, "Dane syntetyczne; rozmiar kropki odpowiada populacji, a kolory cenie domu.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
