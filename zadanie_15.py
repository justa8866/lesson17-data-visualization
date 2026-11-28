"""Lekcja 17, zadanie 15: interaktywny dashboard OHLCV, RSI i stopy zwrotu."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def generate_ohlcv(n_days=160, seed=42):
    """Spójne dane giełdowe OHLCV; wartości są symulowane, a nie rynkowe."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    close = np.zeros(n_days)
    opens = np.zeros(n_days)
    highs = np.zeros(n_days)
    lows = np.zeros(n_days)
    last_close = 100.0
    for i in range(n_days):
        opens[i] = last_close * np.exp(rng.normal(0, 0.004))
        close[i] = opens[i] * np.exp(rng.normal(0.0005, 0.016))
        highs[i] = max(opens[i], close[i]) * (1 + rng.uniform(0.002, 0.015))
        lows[i] = min(opens[i], close[i]) * (1 - rng.uniform(0.002, 0.015))
        last_close = close[i]
    return pd.DataFrame({"Date": dates, "Open": opens, "High": highs,
                         "Low": lows, "Close": close,
                         "Volume": rng.integers(100000, 900000, n_days)})


def calculate_rsi(close, period=14):
    """RSI Wildera: średni wzrost/spadek wygładzany wykładniczo."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    return rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)


def main():
    df = generate_ohlcv()
    df["RSI14"] = calculate_rsi(df["Close"], 14)
    df["Return"] = df["Close"].pct_change() * 100

    fig = make_subplots(
        rows=4, cols=1, vertical_spacing=0.06,
        row_heights=[0.43, 0.18, 0.20, 0.19],
        subplot_titles=("Świece OHLC", "Wolumen", "RSI (14 dni)",
                        "Rozkład dziennych stóp zwrotu"),
    )
    fig.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Cena"), row=1, col=1)
    volume_colors = np.where(df["Close"] >= df["Open"], "#2ca02c", "#d62728")
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], marker_color=volume_colors,
                         name="Wolumen"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["RSI14"], mode="lines",
                             line={"color": "#9467bd", "width": 2}, name="RSI14"),
                  row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#d62728", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#2ca02c", row=3, col=1)
    fig.add_trace(go.Histogram(x=df["Return"].dropna(), nbinsx=25,
                                marker_color="#1f77b4", name="Stopy zwrotu"),
                  row=4, col=1)
    fig.update_yaxes(title_text="Cena", row=1, col=1)
    fig.update_yaxes(title_text="Szt.", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="Dni", row=4, col=1)
    fig.update_xaxes(title_text="Dzienny zwrot (%)", row=4, col=1)
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    fig.update_layout(
        title="Dashboard finansowy – wyłącznie symulowane dane OHLCV",
        template="plotly_white", height=1050, showlegend=False,
    )
    outfile = Path(__file__).with_suffix('.html')
    fig.write_html(outfile, include_plotlyjs=True, full_html=True)
    print(f"Zapisano dashboard: {outfile}")


if __name__ == "__main__":
    main()
