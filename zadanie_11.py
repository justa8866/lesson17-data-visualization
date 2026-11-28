"""Lekcja 17, zadanie 11: interaktywny wykres Gapminder 2007."""

from pathlib import Path

import plotly.express as px


def main():
    df = px.data.gapminder().query("year == 2007")
    fig = px.scatter(
        df, x="gdpPercap", y="lifeExp", size="pop", color="continent",
        hover_name="country", log_x=True, size_max=60,
        title="Gapminder 2007: PKB per capita a długość życia",
        labels={"gdpPercap": "PKB per capita (USD, skala logarytmiczna)",
                "lifeExp": "Oczekiwana długość życia (lata)",
                "continent": "Kontynent", "pop": "Populacja"},
    )
    fig.update_layout(template="plotly_white", height=650)
    outfile = Path(__file__).with_suffix('.html')
    fig.write_html(outfile, include_plotlyjs=True, full_html=True)
    print(f"Zapisano interaktywny wykres: {outfile}")


if __name__ == "__main__":
    main()
