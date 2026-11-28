"""Lekcja 17, zadanie 18: interaktywny sunburst Gapminder 2007."""

from pathlib import Path

import plotly.express as px


def main():
    df = px.data.gapminder().query("year == 2007")
    fig = px.sunburst(
        df, path=["continent", "country"], values="pop", color="lifeExp",
        color_continuous_scale="RdYlGn", custom_data=["gdpPercap"],
        title="Gapminder 2007 – populacja, kontynent, kraj i długość życia",
    )
    fig.update_traces(
        hovertemplate=("<b>%{label}</b><br>Populacja: %{value:,.0f}"
                       "<br>Długość życia: %{color:.1f} lat"
                       "<br>PKB per capita: %{customdata[0]:,.0f} USD<extra></extra>"),
    )
    fig.update_layout(height=820, template="plotly_white",
                      coloraxis_colorbar={"title": "Długość życia"})
    outfile = Path(__file__).with_suffix('.html')
    fig.write_html(outfile, include_plotlyjs=True, full_html=True)
    print(f"Zapisano interaktywny sunburst: {outfile}")


if __name__ == "__main__":
    main()
