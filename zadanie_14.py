"""Lekcja 17, zadanie 14: animowane trajektorie 10 krajów 1952–2007."""

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go


def main():
    countries = [
        "Poland", "Germany", "France", "United Kingdom", "Italy",
        "United States", "Canada", "Japan", "China", "India",
    ]
    df = px.data.gapminder()
    df = df[df["country"].isin(countries)].sort_values(["country", "year"])
    years = sorted(df["year"].unique())
    palette = px.colors.qualitative.Plotly
    country_colors = {name: palette[i % len(palette)] for i, name in enumerate(countries)}

    def traces_for_year(year):
        paths = []
        bubbles = []
        for country in countries:
            path = df.loc[(df["country"] == country) & (df["year"] <= year)]
            current = path.iloc[-1]
            color = country_colors[country]
            # Linie są stopniowo wydłużane: widoczna rzeczywista trajektoria.
            paths.append(go.Scatter(
                x=path["gdpPercap"], y=path["lifeExp"],
                mode="lines", name=country, legendgroup=country,
                line={"color": color, "width": 2.5}, showlegend=True,
                hovertemplate=f"{country}<br>PKB: %{{x:,.0f}} USD<br>Długość życia: %{{y:.1f}}<extra></extra>",
            ))
            bubbles.append(go.Scatter(
                x=[current["gdpPercap"]], y=[current["lifeExp"]],
                mode="markers+text", text=[country], textposition="top center",
                name=country, legendgroup=country, showlegend=False,
                marker={"size": 11, "color": color, "line": {"color": "white", "width": 1}},
                textfont={"size": 9, "color": color},
                hovertemplate=f"{country} ({year})<br>PKB: %{{x:,.0f}} USD<br>Długość życia: %{{y:.1f}}<extra></extra>",
            ))
        return paths + bubbles

    fig = go.Figure(data=traces_for_year(years[0]))
    fig.frames = [go.Frame(name=str(year), data=traces_for_year(year)) for year in years]
    fig.update_layout(
        title="Gapminder: ewolucja PKB i długości życia (1952–2007) – 10 krajów",
        xaxis={"title": "PKB per capita (USD, skala log)", "type": "log", "range": [2.4, 5.0]},
        yaxis={"title": "Oczekiwana długość życia (lata)", "range": [30, 86]},
        template="plotly_white", height=760,
        margin={"l": 65, "r": 35, "b": 135, "t": 75},
        legend={"orientation": "h", "y": -0.25, "x": 0},
        updatemenus=[{
            "type": "buttons", "direction": "left", "x": 0.05, "y": -0.14,
            "buttons": [
                {"label": "▶ Odtwórz", "method": "animate",
                 "args": [None, {"frame": {"duration": 550, "redraw": True},
                                 "transition": {"duration": 0}, "fromcurrent": True}]},
                {"label": "❚❚ Pauza", "method": "animate",
                 "args": [[None], {"frame": {"duration": 0, "redraw": False},
                                     "transition": {"duration": 0}, "mode": "immediate"}]},
            ],
        }],
        sliders=[{
            "active": 0, "y": -0.08, "currentvalue": {"prefix": "Rok: "},
            "steps": [{"label": str(year), "method": "animate",
                       "args": [[str(year)], {"mode": "immediate",
                                               "frame": {"duration": 0, "redraw": True},
                                               "transition": {"duration": 0}}]}
                      for year in years],
        }],
    )
    outfile = Path(__file__).with_suffix('.html')
    fig.write_html(outfile, include_plotlyjs=True, full_html=True)
    print(f"Zapisano animację z trajektoriami: {outfile}")


if __name__ == "__main__":
    main()
