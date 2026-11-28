"""Lekcja 17, zadanie 20: interaktywny dashboard Titanica do samodzielnego HTML.

Uruchom: python zadanie_20.py
Następnie otwórz plik zadanie_20.html w przeglądarce. Nie wymaga serwera,
Internetu ani uruchamiania Pythona podczas korzystania z dashboardu.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from plotly.offline import get_plotlyjs


HTML_TEMPLATE = r"""<!doctype html>
<html lang="pl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Titanic – dashboard interaktywny | Lekcja 17 / Zadanie 20</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, 'Segoe UI', sans-serif; }
    * { box-sizing: border-box; }
    body { margin: 0; background: #f3f6fa; color: #17233b; }
    header { background: linear-gradient(115deg,#112c46,#1d5575); color: white; padding: 26px max(20px,calc((100vw - 1200px)/2)); }
    header h1 { margin: 0 0 6px; font-size: 1.85rem; }
    header p { margin: 0; color: #d3e6ee; }
    main { max-width: 1240px; margin: 20px auto; padding: 0 20px 28px; }
    .controls, .kpi, .chart, .explanation { background: white; border: 1px solid #e2e8ef; border-radius: 12px; box-shadow: 0 2px 6px #1730490b; }
    .controls { display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-end; padding: 18px 22px; }
    .control { flex: 1 1 210px; }
    .control label { display: block; font-size: 13px; font-weight: 650; color: #30425a; margin-bottom: 7px; }
    select { width: 100%; padding: 10px 12px; border: 1px solid #b9c9d8; border-radius: 8px; background: white; color: #17233b; }
    input[type=range] { width: 100%; accent-color: #246a9b; cursor: pointer; }
    .range-values { display: flex; justify-content: space-between; font-size: 12px; color: #52657c; }
    .kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 18px 0; }
    .kpi { padding: 17px 18px; }
    .kpi .value { font-size: 26px; font-weight: 760; color: #1b597e; font-variant-numeric: tabular-nums; }
    .kpi .name { font-size: 12px; margin-top: 6px; color: #55687d; }
    .chart-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    .chart { min-width: 0; padding: 8px; height: 370px; }
    .explanation { margin-top: 16px; padding: 15px 20px; color: #4a5e73; font-size: 13px; }
    @media (max-width: 840px) { .chart-grid { grid-template-columns: 1fr; } .kpis { grid-template-columns: 1fr 1fr; } }
    @media (max-width: 500px) { .kpis { grid-template-columns: 1fr; } }
  </style>
  <script>__PLOTLY_JS__</script>
</head>
<body>
  <header>
    <h1>Titanic | Interaktywny dashboard</h1>
    <p>Lekcja 17 • Zadanie 20 • Analiza pasażerów z możliwością filtrowania</p>
  </header>
  <main>
    <section class="controls" aria-label="Filtry danych">
      <div class="control">
        <label for="feature">Cecha do analizy</label>
        <select id="feature">
          <option value="pclass">Klasa pasażerska</option>
          <option value="sex">Płeć</option>
          <option value="embarked">Port zaokrętowania</option>
          <option value="alone">Podróżowanie samemu</option>
        </select>
      </div>
      <div class="control">
        <label for="minAge">Minimalny wiek: <output id="minAgeValue">0</output> lat</label>
        <input id="minAge" type="range" min="0" max="__AGE_MAX__" value="0" step="1">
        <div class="range-values"><span>0 lat</span><span>__AGE_MAX__ lat</span></div>
      </div>
      <div class="control">
        <label for="maxAge">Maksymalny wiek: <output id="maxAgeValue">__AGE_MAX__</output> lat</label>
        <input id="maxAge" type="range" min="0" max="__AGE_MAX__" value="__AGE_MAX__" step="1">
        <div class="range-values"><span>0 lat</span><span>__AGE_MAX__ lat</span></div>
      </div>
    </section>

    <section class="kpis" aria-label="Główne statystyki">
      <div class="kpi"><div id="kpiCount" class="value">–</div><div class="name">Pasażerowie (po filtrach)</div></div>
      <div class="kpi"><div id="kpiSurvival" class="value">–</div><div class="name">Odsetek ocalałych</div></div>
      <div class="kpi"><div id="kpiAge" class="value">–</div><div class="name">Mediana wieku</div></div>
      <div class="kpi"><div id="kpiFare" class="value">–</div><div class="name">Średnia cena biletu</div></div>
    </section>

    <section class="chart-grid" aria-label="Wizualizacje">
      <div id="chartSurvival" class="chart"></div>
      <div id="chartCounts" class="chart"></div>
      <div id="chartFares" class="chart"></div>
      <div id="chartAge" class="chart"></div>
    </section>
    <div class="explanation">
      Filtr wieku obejmuje pasażerów ze znanym wiekiem; rekordy z brakującym wiekiem nie są liczone.
      Wszystkie cztery wykresy i statystyki reagują na zmianę cechy lub zakresu wieku.
      Wykresy obsługują zoom, podgląd wartości i eksport do PNG w menu Plotly.
      Zbiór danych zapisany jest wewnątrz tego pliku HTML i działa bez Internetu.
    </div>
  </main>
  <script>
    "use strict";
    const DATA = __DATA_JSON__;
    const MAX_AGE = __AGE_MAX__;
    const PALETTE = ['#1D7298', '#EB8C46', '#56A3A6', '#825FB7', '#B54F6C', '#68843B'];
    const FEATURE_LABELS = {
      pclass: 'Klasa pasażerska', sex: 'Płeć',
      embarked: 'Port zaokrętowania', alone: 'Podróżowanie samemu'
    };
    const $ = id => document.getElementById(id);
    function getGroup(row, feature) {
      switch (feature) {
        case 'pclass': return ['Nieznana', '1. klasa', '2. klasa', '3. klasa'][Number(row.pclass)] || 'Nieznana';
        case 'sex': return row.sex === 'female' ? 'Kobiety' : row.sex === 'male' ? 'Mężczyźni' : 'Brak danych';
        case 'embarked': return ({S:'Southampton', C:'Cherbourg', Q:'Queenstown'})[row.embarked] || 'Brak danych';
        case 'alone': return row.alone === true ? 'Podróżujący sami' : row.alone === false ? 'Z rodziną' : 'Brak danych';
        default: return 'Inne';
      }
    }
    function formatPL(number, digits=1) {
      return Number.isFinite(number) ? number.toLocaleString('pl-PL', {maximumFractionDigits:digits, minimumFractionDigits:digits}) : '–';
    }
    function median(values) {
      if (!values.length) return NaN;
      const sorted = values.slice().sort((a,b) => a-b);
      const half = Math.floor(sorted.length / 2);
      return sorted.length % 2 ? sorted[half] : (sorted[half-1] + sorted[half])/2;
    }
    function makeLayout(title, xTitle, yTitle) {
      return {
        title: {text:title, x:0.03, font:{size:15, color:'#243b52'}},
        margin: {l:58, r:20, t:58, b:64}, height:352,
        paper_bgcolor:'white', plot_bgcolor:'white',
        xaxis: {title:xTitle, gridcolor:'#edf1f5', automargin:true},
        yaxis: {title:yTitle, gridcolor:'#edf1f5', automargin:true},
        font: {family:'Segoe UI, system-ui, sans-serif', size:11},
        legend: {orientation:'h', y:-0.3},
      };
    }
    function update() {
      const feature = $('feature').value;
      const minSlider = $('minAge');
      const maxSlider = $('maxAge');
      let from = Number(minSlider.value);
      let to = Number(maxSlider.value);
      // Oba suwaki zawsze określają poprawny zakres wieku.
      if (from > to) {
        if (document.activeElement === minSlider) { to = from; maxSlider.value = to; }
        else { from = to; minSlider.value = from; }
      }
      $('minAgeValue').textContent = String(from);
      $('maxAgeValue').textContent = String(to);
      const filtered = DATA.filter(r => r.age !== null && Number.isFinite(Number(r.age)) && Number(r.age) >= from && Number(r.age) <= to);
      const n = filtered.length;
      const survived = filtered.reduce((sum,r) => sum + Number(r.survived || 0), 0);
      const ages = filtered.map(r => Number(r.age));
      const fares = filtered.map(r => Number(r.fare)).filter(Number.isFinite);
      $('kpiCount').textContent = n.toLocaleString('pl-PL');
      $('kpiSurvival').textContent = n ? formatPL(100*survived/n) + '%' : '–';
      $('kpiAge').textContent = n ? formatPL(median(ages)) + ' lat' : '–';
      $('kpiFare').textContent = fares.length ? formatPL(fares.reduce((a,b)=>a+b,0)/fares.length, 2) : '–';

      const groups = new Map();
      for (const row of filtered) {
        const label = getGroup(row, feature);
        if (!groups.has(label)) groups.set(label, {n:0, survived:0, fareSum:0, fareN:0, ages:[]});
        const group = groups.get(label);
        group.n++;
        group.survived += Number(row.survived || 0);
        if (row.fare !== null && Number.isFinite(Number(row.fare))) {
          group.fareSum += Number(row.fare);
          group.fareN++;
        }
        group.ages.push(Number(row.age));
      }
      const names = [...groups.keys()].sort((a,b)=>a.localeCompare(b, 'pl', {numeric:true}));
      const colors = names.map((_,i)=>PALETTE[i%PALETTE.length]);
      const survival = names.map(name => 100*groups.get(name).survived/groups.get(name).n);
      const counts = names.map(name => groups.get(name).n);
      const avgFares = names.map(name => groups.get(name).fareN ? groups.get(name).fareSum/groups.get(name).fareN : 0);
      const cfg = {responsive:true, displaylogo:false};

      const plot1 = [{type:'bar', x:names, y:survival, marker:{color:colors},
                      text:survival.map(x=>formatPL(x)+'%'), textposition:'outside', cliponaxis:false,
                      hovertemplate:'%{x}<br>Przeżycie: %{y:.1f}%<extra></extra>'}];
      const layout1 = makeLayout('Wskaźnik przeżycia według kategorii', FEATURE_LABELS[feature], 'Odsetek (%)');
      layout1.yaxis.range = [0, 108];
      Plotly.react('chartSurvival', plot1, layout1, cfg);

      const plot2 = [{type:'bar', x:names, y:counts, marker:{color:colors},
                      text:counts.map(String), textposition:'outside', cliponaxis:false,
                      hovertemplate:'%{x}<br>Pasażerowie: %{y}<extra></extra>'}];
      const layout2 = makeLayout('Liczba pasażerów według kategorii', FEATURE_LABELS[feature], 'Liczba');
      layout2.yaxis.range = [0, Math.max(5, ...counts)*1.15];
      Plotly.react('chartCounts', plot2, layout2, cfg);

      const plot3 = [{type:'bar', x:names, y:avgFares, marker:{color:colors},
                      text:avgFares.map(x=>formatPL(x,2)), textposition:'outside', cliponaxis:false,
                      hovertemplate:'%{x}<br>Średnia cena: %{y:.2f}<extra></extra>'}];
      const layout3 = makeLayout('Średnia cena biletu według kategorii', FEATURE_LABELS[feature], 'Cena');
      layout3.yaxis.range = [0, Math.max(1, ...avgFares)*1.15];
      Plotly.react('chartFares', plot3, layout3, cfg);

      const histTraces = names.map((name,i)=>({
        type:'histogram', name, x:groups.get(name).ages, nbinsx:20,
        opacity:0.60, marker:{color:colors[i]},
        hovertemplate:'Wiek: %{x}<br>Liczba: %{y}<extra>'+name+'</extra>'
      }));
      const layout4 = makeLayout('Rozkład wieku według kategorii', 'Wiek (lata)', 'Liczba');
      layout4.barmode = 'overlay';
      layout4.xaxis.range = [0, MAX_AGE];
      Plotly.react('chartAge', histTraces, layout4, cfg);
    }
    $('feature').addEventListener('change', update);
    $('minAge').addEventListener('input', update);
    $('maxAge').addEventListener('input', update);
    update();
  </script>
</body>
</html>
"""


def main():
    dataset_file = Path(__file__).with_name("titanic.csv")
    titanic = (pd.read_csv(dataset_file) if dataset_file.exists()
               else sns.load_dataset("titanic"))
    if "alone" not in titanic.columns:
        titanic["alone"] = (titanic["sibsp"] + titanic["parch"] == 0)

    cols = ["survived", "pclass", "sex", "age", "fare", "embarked", "alone"]
    df = titanic[cols].copy()
    for col in ["survived", "pclass", "age", "fare"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    max_age = int(np.ceil(df["age"].max()))
    records_json = df.to_json(orient="records", force_ascii=False)

    page = HTML_TEMPLATE.replace("__AGE_MAX__", str(max_age))
    page = page.replace("__DATA_JSON__", records_json)
    page = page.replace("__PLOTLY_JS__", get_plotlyjs())
    output = Path(__file__).with_suffix('.html')
    output.write_text(page, encoding="utf-8")
    print(f"Dashboard zapisany: {output}")
    print("Otwórz plik HTML w dowolnej przeglądarce – działa w pełni offline.")
    print(f"Zapisane rekordy: {len(df)}, znany wiek: {df['age'].notna().sum()}")


if __name__ == "__main__":
    main()
