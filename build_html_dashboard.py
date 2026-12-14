"""Generate a standalone interactive HTML dashboard from bike_rental_app.py logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "租車站每日租借統計_精修版_完整版.csv"
OUTPUT_HTML = BASE_DIR / "bike_rental_dashboard.html"

TARGET_COL = "每日營收"
WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
WEATHER_FEATURES = ["氣溫", "降雨量", "日照率"]
CALENDAR_FEATURES = ["假日", "星期編碼", "月份", "是否週末"]
SAMEDAY_FEATURES = ["租借時數合計", "出借次數合計", "車種分數", "路線分數"]

MODEL_DESCRIPTIONS: dict[str, str] = {
    "LinearRegression": "線性迴歸基準模型，搭配 RobustScaler 抵抗極端值，具備直接線性解釋力。",
    "DecisionTree": "決策樹迴歸（max_depth=6），自動學習氣溫與假日門檻等非線性規則。",
    "RandomForest": "隨機森林（200 棵樹），透過自助抽樣平均大幅降低變異數並抗雜訊。",
    "HistGradientBoosting": "直方圖梯度提升（Notebook 主力模型），序列修正殘差，精度表現最佳。",
    "VotingRegressor": "加權投票混合模型（LR + RF + HGB，權重 1:2:2），平衡線性外推與樹模型。",
    "StackingRegressor": "堆疊元學習模型，以 5-Fold 交叉驗證自動學習三種異質模型的最佳權重。",
}


def load_and_prepare_data(path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load cp950 CSV and engineer calendar + station One-Hot features."""
    df = pd.read_csv(path, encoding="cp950")
    df["租車日期"] = pd.to_datetime(df["租車日期"])
    df["星期編碼"] = df["租車日期"].dt.weekday + 1
    df["月份"] = df["租車日期"].dt.month
    df["是否週末"] = df["星期編碼"].isin([6, 7]).astype(int)

    station_dummies = pd.get_dummies(df["租車站"], prefix="站點", dtype=int)
    df_feat = pd.concat([df, station_dummies], axis=1)
    stations = sorted(df["租車站"].unique().tolist())
    return df_feat, list(station_dummies.columns), stations


def get_model_builders() -> dict[str, Callable[[], object]]:
    """Return the 6 regression and ensemble model builders matching bike_rental_app.py."""
    def build_lr() -> Pipeline:
        return Pipeline([("scaler", RobustScaler()), ("regressor", LinearRegression())])

    def build_dt() -> DecisionTreeRegressor:
        return DecisionTreeRegressor(max_depth=6, min_samples_leaf=15, random_state=42)

    def build_rf() -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1
        )

    def build_hgb() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=42
        )

    def build_voting() -> VotingRegressor:
        return VotingRegressor(
            estimators=[("lr", build_lr()), ("rf", build_rf()), ("hgb", build_hgb())],
            weights=[1, 2, 2],
        )

    def build_stacking() -> StackingRegressor:
        return StackingRegressor(
            estimators=[("lr", build_lr()), ("rf", build_rf()), ("hgb", build_hgb())],
            final_estimator=LinearRegression(),
            cv=5,
            n_jobs=-1,
        )

    return {
        "LinearRegression": build_lr,
        "DecisionTree": build_dt,
        "RandomForest": build_rf,
        "HistGradientBoosting": build_hgb,
        "VotingRegressor": build_voting,
        "StackingRegressor": build_stacking,
    }


def evaluate_scenario(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    stations: list[str],
    station_dummy_cols: list[str],
    compute_forecast_surrogate: bool = False,
) -> dict:
    """Train all 6 models on chronological 80/20 split and return serializable results."""
    unique_dates = df_feat["租車日期"].drop_duplicates().sort_values().to_numpy()
    split_idx = int(len(unique_dates) * 0.8)
    test_start_date = pd.Timestamp(unique_dates[split_idx])

    train_df = df_feat[df_feat["租車日期"] < test_start_date].copy()
    test_df = df_feat[df_feat["租車日期"] >= test_start_date].copy()

    y_train = train_df[TARGET_COL]
    y_test = test_df[TARGET_COL]

    builders = get_model_builders()
    metrics: list[dict] = []
    importance_map: dict[str, list[dict]] = {}
    pred_frame = test_df[["租車站", "租車日期", TARGET_COL]].copy()
    forecast_surrogates: dict[str, dict] = {}

    for name, builder in builders.items():
        model = builder()
        model.fit(train_df[feature_cols], y_train)

        test_pred = np.maximum(model.predict(test_df[feature_cols]), 0)
        pred_frame[name] = np.round(test_pred, 0).astype(int)

        metrics.append({
            "algorithm": name,
            "r2": round(float(r2_score(y_test, test_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, test_pred)), 1),
            "mae": round(float(mean_absolute_error(y_test, test_pred)), 1),
        })

        perm = permutation_importance(
            model,
            test_df[feature_cols],
            y_test,
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
        imp_pairs = sorted(
            zip(feature_cols, np.maximum(perm.importances_mean, 0)),
            key=lambda x: x[1],
            reverse=True,
        )[:8]
        importance_map[name] = [
            {"feature": f, "importance": round(float(val), 4)} for f, val in imp_pairs
        ]

        if compute_forecast_surrogate:
            forecast_surrogates[name] = build_forecast_surrogate(
                model, train_df, feature_cols, stations, station_dummy_cols
            )

    metrics.sort(key=lambda x: x["r2"], reverse=True)

    test_records = []
    for _, row in pred_frame.iterrows():
        rec = {
            "station": row["租車站"],
            "date": row["租車日期"].strftime("%Y-%m-%d"),
            "actual": int(round(row[TARGET_COL])),
        }
        for name in builders:
            rec[name] = int(row[name])
        test_records.append(rec)

    return {
        "metrics": metrics,
        "importance": importance_map,
        "test_pred": test_records,
        "forecast_surrogates": forecast_surrogates,
    }


def build_forecast_surrogate(
    model: object,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    stations: list[str],
    station_dummy_cols: list[str],
) -> dict:
    """Create a fast JS-evaluable surrogate per station for interactive 7-day simulation."""
    rng = np.random.default_rng(42)
    n_samples = 180
    temps = rng.uniform(10.0, 36.0, n_samples)
    rains = rng.choice([0.0, 0.0, 0.0, 2.0, 10.0, 30.0, 60.0], size=n_samples)
    suns = rng.uniform(0.0, 100.0, n_samples)
    weekdays = rng.integers(1, 8, n_samples)
    holidays = np.where(weekdays >= 6, 1, rng.choice([0, 0, 0, 1], size=n_samples))
    months = rng.integers(1, 13, n_samples)
    weekends = (weekdays >= 6).astype(int)

    sim_cols = ["氣溫", "降雨量", "日照率", "假日", "星期編碼", "月份", "是否週末"]
    station_coeffs: dict[str, dict] = {}

    for st_name in stations:
        grid = pd.DataFrame({
            "氣溫": temps,
            "降雨量": rains,
            "日照率": suns,
            "假日": holidays,
            "星期編碼": weekdays,
            "月份": months,
            "是否週末": weekends,
        })
        for scol in station_dummy_cols:
            grid[scol] = 1 if scol == f"站點_{st_name}" else 0

        preds = np.maximum(model.predict(grid[feature_cols]), 0)
        surrogate = LinearRegression()
        surrogate.fit(grid[sim_cols], preds)
        station_coeffs[st_name] = {
            "intercept": round(float(surrogate.intercept_), 2),
            "coef": [round(float(c), 4) for c in surrogate.coef_],
        }

    return {"features": sim_cols, "stations": station_coeffs}


def build_fallback_weather(df_feat: pd.DataFrame, days: int = 7) -> list[dict]:
    """Extract the last N days of average weather as the fallback forecast template."""
    daily = (
        df_feat.groupby("租車日期", as_index=False)[["氣溫", "降雨量", "日照率", "假日"]]
        .mean()
        .sort_values("租車日期")
        .tail(days)
        .reset_index(drop=True)
    )
    records = []
    for _, r in daily.iterrows():
        dt = pd.Timestamp(r["租車日期"])
        records.append({
            "date": dt.strftime("%Y-%m-%d"),
            "weekday": WEEKDAY_ORDER[dt.weekday()],
            "desc": "歷史資料範本",
            "temp": round(float(r["氣溫"]), 1),
            "rain": round(float(r["降雨量"]), 1),
            "sun": round(float(r["日照率"]), 1),
            "holiday": int(round(float(r["假日"]))),
        })
    return records


def build_payload() -> dict:
    """Assemble the complete JSON payload for the standalone HTML dashboard."""
    df_feat, station_dummy_cols, stations = load_and_prepare_data(DATA_PATH)

    scen_a_features = WEATHER_FEATURES + CALENDAR_FEATURES + station_dummy_cols
    scen_b_features = WEATHER_FEATURES + CALENDAR_FEATURES + SAMEDAY_FEATURES + station_dummy_cols

    print("Training Scenario A models...")
    scen_a = evaluate_scenario(
        df_feat, scen_a_features, stations, station_dummy_cols, compute_forecast_surrogate=True
    )
    print("Training Scenario B models...")
    scen_b = evaluate_scenario(
        df_feat, scen_b_features, stations, station_dummy_cols, compute_forecast_surrogate=False
    )

    records = []
    for _, row in df_feat.iterrows():
        records.append({
            "station": row["租車站"],
            "date": row["租車日期"].strftime("%Y-%m-%d"),
            "weekday": row["星期"],
            "temp": round(float(row["氣溫"]), 1),
            "rain": round(float(row["降雨量"]), 1),
            "sun": round(float(row["日照率"]), 1),
            "holiday": int(row["假日"]),
            "weekday_code": int(row["星期編碼"]),
            "month": int(row["月份"]),
            "is_weekend": int(row["是否週末"]),
            "hours": round(float(row["租借時數合計"]), 2),
            "trips": int(row["出借次數合計"]),
            "bike_score": round(float(row["車種分數"]), 2),
            "route_score": round(float(row["路線分數"]), 2),
            "revenue": int(round(float(row[TARGET_COL]))),
        })

    return {
        "stations": stations,
        "min_date": df_feat["租車日期"].min().strftime("%Y-%m-%d"),
        "max_date": df_feat["租車日期"].max().strftime("%Y-%m-%d"),
        "weekday_order": WEEKDAY_ORDER,
        "model_descriptions": MODEL_DESCRIPTIONS,
        "fallback_weather": build_fallback_weather(df_feat, days=7),
        "records": records,
        "scenarios": {
            "A": scen_a,
            "B": scen_b,
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>單車租借營收分析與預測平台</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #f6f8fc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #1d4ed8;
      --primary-light: #eff6ff;
      --accent: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "Microsoft JhengHei", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .layout {
      display: grid;
      grid-template-columns: 290px 1fr;
      min-height: 100vh;
    }
    .sidebar {
      background: #ffffff;
      border-right: 1px solid var(--border);
      padding: 20px 18px;
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
    }
    .sidebar h2 {
      font-size: 1.05rem;
      margin: 16px 0 8px;
      color: var(--text);
    }
    .sidebar h2:first-child { margin-top: 0; }
    .main {
      padding: 22px 26px 40px;
      max-width: 1600px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      margin-bottom: 16px;
    }
    .header-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: flex-end;
      justify-content: space-between;
      margin-bottom: 14px;
    }
    .title-area h1 {
      margin: 0;
      font-size: 1.55rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .title-area p {
      margin: 4px 0 0;
      font-size: 0.86rem;
      color: var(--muted);
    }
    .top-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: flex-end;
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .field label {
      font-size: 0.78rem;
      color: var(--muted);
      font-weight: 600;
    }
    input[type="date"], select, input[type="number"] {
      padding: 7px 10px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      font-size: 0.88rem;
      background: #fff;
      color: var(--text);
    }
    .btn {
      padding: 8px 14px;
      border: none;
      border-radius: 8px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      transition: 0.15s;
    }
    .btn-primary {
      background: var(--primary);
      color: #fff;
    }
    .btn-primary:hover { background: #1e40af; }
    .btn-outline {
      background: #fff;
      border: 1px solid #cbd5e1;
      color: var(--text);
    }
    .btn-outline:hover { background: #f1f5f9; }
    .seg-group {
      display: inline-flex;
      background: #e2e8f0;
      padding: 3px;
      border-radius: 9px;
      gap: 3px;
      flex-wrap: wrap;
    }
    .seg-btn {
      border: none;
      background: transparent;
      padding: 6px 12px;
      border-radius: 7px;
      font-size: 0.84rem;
      cursor: pointer;
      color: #334155;
      font-weight: 600;
    }
    .seg-btn.active {
      background: #ffffff;
      color: var(--primary);
      box-shadow: 0 1px 2px rgba(0,0,0,0.08);
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-bottom: 16px;
    }
    .kpi-card {
      background: #fff;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
    }
    .kpi-label {
      font-size: 0.82rem;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .kpi-value {
      font-size: 1.55rem;
      font-weight: 700;
      color: var(--text);
    }
    .row-2col {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    .card-hdr {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      margin-bottom: 10px;
    }
    .card-hdr h3 {
      margin: 0;
      font-size: 1.05rem;
    }
    .card-hdr p {
      margin: 3px 0 0;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .toggle-lbl {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.8rem;
      color: #334155;
      cursor: pointer;
      white-space: nowrap;
    }
    .model-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .model-item {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 7px 10px;
      border-radius: 8px;
      border: 1px solid var(--border);
      cursor: pointer;
      font-size: 0.84rem;
    }
    .model-item.active {
      background: var(--primary-light);
      border-color: #93c5fd;
      color: #1e3a8a;
      font-weight: 600;
    }
    .info-box {
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      color: #1e3a8a;
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 0.8rem;
      line-height: 1.45;
      margin-top: 10px;
    }
    .table-wrap {
      max-height: 300px;
      overflow: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }
    th, td {
      padding: 7px 10px;
      border-bottom: 1px solid #f1f5f9;
      text-align: left;
    }
    th {
      background: #f8fafc;
      font-weight: 600;
      position: sticky;
      top: 0;
    }
    .forecast-days {
      display: grid;
      grid-template-columns: repeat(7, 1fr);
      gap: 10px;
      margin: 14px 0;
    }
    .day-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      background: #fafcff;
    }
    .day-card h4 { margin: 0; font-size: 0.9rem; }
    .day-card .sub { font-size: 0.75rem; color: var(--muted); margin-bottom: 8px; }
    .day-card .mini-field {
      display: flex;
      flex-direction: column;
      margin-bottom: 6px;
      font-size: 0.74rem;
      color: #475569;
    }
    .day-card input[type="number"] {
      width: 100%;
      padding: 4px 6px;
      font-size: 0.8rem;
    }
    .fc-grid {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 16px;
      align-items: start;
    }
    .portal-link {
      display: inline-block;
      margin-bottom: 10px;
      font-size: 0.82rem;
      color: var(--primary);
      text-decoration: none;
      font-weight: 600;
    }
    .portal-link:hover { text-decoration: underline; }
    @media (max-width: 1180px) {
      .layout { grid-template-columns: 1fr; }
      .sidebar { position: static; height: auto; border-right: none; border-bottom: 1px solid var(--border); }
      .kpi-grid, .row-2col, .fc-grid { grid-template-columns: 1fr; }
      .forecast-days { grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); }
    }
  </style>
</head>
<body>
  <div class="layout">
    <aside class="sidebar">
      <a class="portal-link" href="index.html">&larr; 返回啟動入口頁</a>
      <h2>相關係數方法</h2>
      <div class="seg-group" id="corrMethodGroup">
        <button class="seg-btn active" data-method="pearson">Pearson</button>
        <button class="seg-btn" data-method="kendall">Kendall</button>
        <button class="seg-btn" data-method="spearman">Spearman</button>
      </div>

      <h2>演算法（依 R² 排序）</h2>
      <div class="model-list" id="modelList"></div>
      <div class="info-box" id="modelDescBox"></div>

      <div class="info-box" style="background:#f8fafc;border-color:#e2e8f0;color:#475569;margin-top:14px;">
        <strong>離線互動模式</strong><br/>
        本頁已內嵌完整歷史資料與 6 種機器學習模型評估結果，可直接於瀏覽器篩選與模擬；若需即時重訓模型請使用 Streamlit 版。
      </div>
    </aside>

    <main class="main">
      <div class="header-bar">
        <div class="title-area">
          <h1>🚲 單車租借營收分析與預測平台</h1>
          <p>基於 <code>bike_rental_revenue_ml.ipynb</code> 雙情境機器學習架構與真實租借氣象資料</p>
        </div>
        <div class="top-controls">
          <div class="field">
            <label for="startDate">開始日期</label>
            <input type="date" id="startDate" />
          </div>
          <div class="field">
            <label for="endDate">結束日期</label>
            <input type="date" id="endDate" />
          </div>
          <div class="field">
            <label for="stationFilter">租車站點篩選</label>
            <select id="stationFilter"></select>
          </div>
          <button class="btn btn-primary" id="refreshBtn">▶ 執行預測</button>
        </div>
      </div>

      <div class="card" style="padding:12px 16px;">
        <div style="font-size:0.8rem;color:#64748b;font-weight:600;margin-bottom:6px;">建模情境選擇（避免未來資料洩漏）</div>
        <div class="seg-group" id="scenarioGroup">
          <button class="seg-btn active" data-scen="A">情境 A：事前未來預測（純天氣+日曆+站點）</button>
          <button class="seg-btn" data-scen="B">情境 B：同日營運估算（含同日租借統計）</button>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">篩選期間總營收</div>
          <div class="kpi-value" id="kpiTotal">-</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">平均每日單站營收</div>
          <div class="kpi-value" id="kpiAvg">-</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label" id="kpiR2Label">模型 R²</div>
          <div class="kpi-value" id="kpiR2">-</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">模型 RMSE（誤差基準）</div>
          <div class="kpi-value" id="kpiRmse">-</div>
        </div>
      </div>

      <!-- Row 1 -->
      <div class="row-2col">
        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>相關係數矩陣</h3>
              <p id="corrCaption">使用 Pearson 衡量雙變數與營收相關強度</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togCorr" /> 表格檢視</label>
          </div>
          <div id="corrChartArea" class="row-2col" style="grid-template-columns:1.35fr 1fr;gap:10px;">
            <div id="corrHeatmap" style="height:300px;"></div>
            <div id="corrRankBar" style="height:300px;"></div>
          </div>
          <div id="corrTableArea" class="table-wrap" style="display:none;"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>散佈圖：特徵 vs 每日營收</h3>
              <p>含線性回歸趨勢線與皮爾森相關係數</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togScatter" /> 表格檢視</label>
          </div>
          <div style="margin-bottom:8px;">
            <select id="scatterX"></select>
          </div>
          <div id="scatterChart" style="height:285px;"></div>
          <div id="scatterCaption" style="font-size:0.8rem;color:#64748b;margin-top:4px;"></div>
          <div id="scatterTableArea" class="table-wrap" style="display:none;"></div>
        </div>
      </div>

      <!-- Row 2 -->
      <div class="row-2col">
        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>站點租借模式（站點 × 星期）</h3>
              <p>各站點週間與週末平均每日營收分佈熱力圖</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togPivot" /> 表格檢視</label>
          </div>
          <div id="stationHeatmap" style="height:320px;"></div>
          <div id="pivotTableArea" class="table-wrap" style="display:none;"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>晴天 vs 雨天各站平均營收比較</h3>
              <p>無雨日基準 vs 降雨日（降雨量 &gt; 0mm）平均營收對比</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togRain" /> 表格檢視</label>
          </div>
          <div id="rainChart" style="height:320px;"></div>
          <div id="rainTableArea" class="table-wrap" style="display:none;"></div>
        </div>
      </div>

      <!-- Row 3 -->
      <div class="row-2col">
        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>模型表現與特徵重要性</h3>
              <p id="impCaption">依日期先後 80/20 切分評估</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togImp" /> 完整表格</label>
          </div>
          <div id="metricsTableArea" class="table-wrap" style="max-height:220px;margin-bottom:10px;"></div>
          <div id="impChart" style="height:220px;"></div>
          <div id="impTableArea" class="table-wrap" style="display:none;max-height:220px;"></div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div>
              <h3>實際 vs 預測（測試集時間序）</h3>
              <p id="predCaption">檢視範圍：全部站點</p>
            </div>
            <label class="toggle-lbl"><input type="checkbox" id="togPred" /> 表格檢視</label>
          </div>
          <div id="predChart" style="height:380px;"></div>
          <div id="predTableArea" class="table-wrap" style="display:none;max-height:380px;"></div>
        </div>
      </div>

      <!-- Row 4 -->
      <div class="card">
        <div class="card-hdr">
          <div>
            <h3>☀️ 未來一週營收預測與情境模擬</h3>
            <p>可切換天氣來源並直接調整每日氣象參數，即時重算預測營收與 95% 經驗信賴區間（±1.96×RMSE）</p>
          </div>
          <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
            <div class="seg-group" id="weatherSrcGroup">
              <button class="seg-btn active" data-src="csv">原始資料範本</button>
              <button class="seg-btn" data-src="api">免費公開氣象 API (Open-Meteo)</button>
            </div>
            <button class="btn btn-outline" id="exportCsvBtn">⬇ 匯出報表</button>
          </div>
        </div>

        <div id="forecastNotice" class="info-box" style="display:none;margin-bottom:10px;"></div>
        <div class="forecast-days" id="forecastDaysGrid"></div>

        <div class="fc-grid">
          <div id="forecastChart" style="height:290px;"></div>
          <div id="forecastTableArea" class="table-wrap" style="max-height:290px;"></div>
        </div>
      </div>
    </main>
  </div>

  <script>
    const APP_DATA = __APP_DATA_JSON__;

    const FEATURE_MAP = {
      temp: "氣溫",
      rain: "降雨量",
      sun: "日照率",
      holiday: "假日",
      weekday_code: "星期編碼",
      month: "月份",
      is_weekend: "是否週末",
      hours: "租借時數合計",
      trips: "出借次數合計",
      bike_score: "車種分數",
      route_score: "路線分數"
    };

    const WMO_CODE_MAP = {
      0: "晴朗無雲", 1: "大致晴朗", 2: "多雲時晴", 3: "陰天",
      45: "有霧", 48: "濃霧", 51: "毛毛雨", 53: "小雨", 55: "陣雨",
      61: "短暫小雨", 63: "中雨", 65: "大雨", 80: "局部陣雨",
      81: "較強陣雨", 82: "豪大雨", 95: "雷陣雨"
    };

    const state = {
      scenario: "A",
      corrMethod: "pearson",
      selectedModel: APP_DATA.scenarios.A.metrics[0].algorithm,
      station: "全部站點",
      startDate: APP_DATA.min_date,
      endDate: APP_DATA.max_date,
      scatterKey: "temp",
      weatherSource: "csv",
      forecastDays: JSON.parse(JSON.stringify(APP_DATA.fallback_weather)),
      lastForecastRows: []
    };

    const fmtMoney = (n) => "NT$ " + Math.round(n).toLocaleString("en-US");

    function pearsonCorr(xs, ys) {
      const n = xs.length;
      if (n < 2) return 0;
      let sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
      for (let i = 0; i < n; i++) {
        sx += xs[i]; sy += ys[i];
      }
      const mx = sx / n, my = sy / n;
      for (let i = 0; i < n; i++) {
        const dx = xs[i] - mx, dy = ys[i] - my;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
      const denom = Math.sqrt(sxx * syy);
      return denom === 0 ? 0 : sxy / denom;
    }

    function rankArray(arr) {
      const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
      const ranks = new Array(arr.length);
      let i = 0;
      while (i < indexed.length) {
        let j = i;
        while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
        const avgRank = (i + j) / 2 + 1;
        for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
        i = j + 1;
      }
      return ranks;
    }

    function spearmanCorr(xs, ys) {
      return pearsonCorr(rankArray(xs), rankArray(ys));
    }

    function kendallCorr(xs, ys) {
      const n = xs.length;
      if (n < 2) return 0;
      let concordant = 0, discordant = 0, tx = 0, ty = 0;
      const step = n > 600 ? Math.ceil(n / 600) : 1;
      const sx = [], sy = [];
      for (let i = 0; i < n; i += step) { sx.push(xs[i]); sy.push(ys[i]); }
      const m = sx.length;
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          const dx = sx[i] - sx[j], dy = sy[i] - sy[j];
          const prod = dx * dy;
          if (prod > 0) concordant++;
          else if (prod < 0) discordant++;
          else {
            if (dx === 0 && dy !== 0) ty++;
            else if (dy === 0 && dx !== 0) tx++;
          }
        }
      }
      const denom = Math.sqrt((concordant + discordant + tx) * (concordant + discordant + ty));
      return denom === 0 ? 0 : (concordant - discordant) / denom;
    }

    function computeCorr(xs, ys, method) {
      if (method === "spearman") return spearmanCorr(xs, ys);
      if (method === "kendall") return kendallCorr(xs, ys);
      return pearsonCorr(xs, ys);
    }

    function getFilteredRecords() {
      return APP_DATA.records.filter(r =>
        r.date >= state.startDate &&
        r.date <= state.endDate &&
        (state.station === "全部站點" || r.station === state.station)
      );
    }

    function renderModelSidebar() {
      const scen = APP_DATA.scenarios[state.scenario];
      const validNames = scen.metrics.map(m => m.algorithm);
      if (!validNames.includes(state.selectedModel)) {
        state.selectedModel = validNames[0];
      }
      const listEl = document.getElementById("modelList");
      listEl.innerHTML = "";
      scen.metrics.forEach(m => {
        const div = document.createElement("div");
        div.className = "model-item" + (m.algorithm === state.selectedModel ? " active" : "");
        div.innerHTML = `<input type="radio" name="modelRadio" ${m.algorithm === state.selectedModel ? "checked" : ""} /> <span>${m.algorithm}（R² ${m.r2.toFixed(3)}）</span>`;
        div.onclick = () => {
          state.selectedModel = m.algorithm;
          renderAll();
        };
        listEl.appendChild(div);
      });
      document.getElementById("modelDescBox").textContent = APP_DATA.model_descriptions[state.selectedModel] || "";
    }

    function renderKPIs(filtered) {
      const total = filtered.reduce((acc, r) => acc + r.revenue, 0);
      const avg = filtered.length ? total / filtered.length : 0;
      const scen = APP_DATA.scenarios[state.scenario];
      const row = scen.metrics.find(m => m.algorithm === state.selectedModel) || scen.metrics[0];

      document.getElementById("kpiTotal").textContent = fmtMoney(total);
      document.getElementById("kpiAvg").textContent = fmtMoney(avg);
      document.getElementById("kpiR2Label").textContent = `模型 R²（${state.selectedModel}）`;
      document.getElementById("kpiR2").textContent = row.r2.toFixed(3);
      document.getElementById("kpiRmse").textContent = fmtMoney(row.rmse);
    }

    function renderCorrelation(filtered) {
      const keys = state.scenario === "B"
        ? ["revenue", "temp", "rain", "sun", "holiday", "weekday_code", "month", "is_weekend", "hours", "trips", "bike_score", "route_score"]
        : ["revenue", "temp", "rain", "sun", "holiday", "weekday_code", "month", "is_weekend"];
      const labels = keys.map(k => k === "revenue" ? "每日營收" : FEATURE_MAP[k]);
      const cols = keys.map(k => filtered.map(r => r[k]));

      const mat = keys.map((_, i) => keys.map((__, j) => Number(computeCorr(cols[i], cols[j], state.corrMethod).toFixed(3))));

      document.getElementById("corrCaption").textContent =
        `使用 ${state.corrMethod.charAt(0).toUpperCase() + state.corrMethod.slice(1)} 衡量雙變數與營收相關強度`;

      const showTable = document.getElementById("togCorr").checked;
      document.getElementById("corrChartArea").style.display = showTable ? "none" : "grid";
      document.getElementById("corrTableArea").style.display = showTable ? "block" : "none";

      if (showTable) {
        let html = "<table><thead><tr><th>特徵</th>" + labels.map(l => `<th>${l}</th>`).join("") + "</tr></thead><tbody>";
        labels.forEach((l, i) => {
          html += `<tr><td><strong>${l}</strong></td>` + mat[i].map(v => `<td>${v.toFixed(3)}</td>`).join("") + "</tr>";
        });
        html += "</tbody></table>";
        document.getElementById("corrTableArea").innerHTML = html;
        return;
      }

      Plotly.newPlot("corrHeatmap", [{
        z: mat,
        x: labels,
        y: labels,
        type: "heatmap",
        zmin: -1,
        zmax: 1,
        colorscale: "RdBu",
        reversescale: true,
        text: mat.map(row => row.map(v => v.toFixed(2))),
        texttemplate: "%{text}",
        textfont: { size: 10 },
        hovertemplate: "%{y} vs %{x}: %{z:.3f}<extra></extra>"
      }], {
        margin: { l: 75, r: 10, t: 10, b: 75 },
        xaxis: { tickangle: -35 },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });

      const pairs = keys.slice(1).map((k, idx) => ({
        label: FEATURE_MAP[k],
        val: mat[0][idx + 1]
      })).sort((a, b) => Math.abs(b.val) - Math.abs(a.val));

      Plotly.newPlot("corrRankBar", [{
        x: pairs.map(p => p.val),
        y: pairs.map(p => p.label),
        type: "bar",
        orientation: "h",
        marker: { color: pairs.map(p => p.val >= 0 ? "#ef4444" : "#2563eb") },
        hovertemplate: "%{y}: %{x:.3f}<extra></extra>"
      }], {
        title: { text: "與營收相關性排行", font: { size: 13 } },
        margin: { l: 80, r: 15, t: 32, b: 30 },
        xaxis: { range: [-1, 1] },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });
    }

    function renderScatter(filtered) {
      const selEl = document.getElementById("scatterX");
      const availKeys = state.scenario === "B"
        ? ["temp", "rain", "sun", "holiday", "weekday_code", "month", "is_weekend", "hours", "trips", "bike_score", "route_score"]
        : ["temp", "rain", "sun", "holiday", "weekday_code", "month", "is_weekend"];
      if (!availKeys.includes(state.scatterKey)) state.scatterKey = "temp";

      selEl.innerHTML = availKeys.map(k => `<option value="${k}" ${k === state.scatterKey ? "selected" : ""}>X 軸特徵：${FEATURE_MAP[k]}</option>`).join("");

      const showTable = document.getElementById("togScatter").checked;
      document.getElementById("scatterChart").style.display = showTable ? "none" : "block";
      document.getElementById("scatterTableArea").style.display = showTable ? "block" : "none";

      const xLabel = FEATURE_MAP[state.scatterKey];
      if (showTable) {
        const rows = filtered.slice(0, 200);
        let html = `<table><thead><tr><th>租車站</th><th>日期</th><th>${xLabel}</th><th>每日營收</th></tr></thead><tbody>`;
        rows.forEach(r => {
          html += `<tr><td>${r.station}</td><td>${r.date}</td><td>${r[state.scatterKey]}</td><td>${fmtMoney(r.revenue)}</td></tr>`;
        });
        html += "</tbody></table>";
        document.getElementById("scatterTableArea").innerHTML = html;
        return;
      }

      const step = filtered.length > 1200 ? Math.ceil(filtered.length / 1200) : 1;
      const sample = filtered.filter((_, idx) => idx % step === 0);
      const xs = sample.map(r => r[state.scatterKey]);
      const ys = sample.map(r => r.revenue);

      const n = xs.length;
      const mx = xs.reduce((a, b) => a + b, 0) / (n || 1);
      const my = ys.reduce((a, b) => a + b, 0) / (n || 1);
      let num = 0, den = 0;
      for (let i = 0; i < n; i++) {
        num += (xs[i] - mx) * (ys[i] - my);
        den += (xs[i] - mx) ** 2;
      }
      const slope = den === 0 ? 0 : num / den;
      const intercept = my - slope * mx;
      const minX = Math.min(...xs), maxX = Math.max(...xs);

      Plotly.newPlot("scatterChart", [
        {
          x: xs,
          y: ys,
          mode: "markers",
          type: "scatter",
          name: "觀測值",
          marker: { size: 6, opacity: 0.55, color: "#2563eb" },
          text: sample.map(r => `${r.station} (${r.date})`),
          hovertemplate: "%{text}<br>" + xLabel + ": %{x}<br>營收: NT$ %{y:,.0f}<extra></extra>"
        },
        {
          x: [minX, maxX],
          y: [slope * minX + intercept, slope * maxX + intercept],
          mode: "lines",
          name: "回歸趨勢線",
          line: { color: "#f97316", width: 2.5, dash: "dash" }
        }
      ], {
        margin: { l: 58, r: 15, t: 10, b: 42 },
        xaxis: { title: xLabel },
        yaxis: { title: "每日營收 (元)" },
        showlegend: false,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });

      const rVal = pearsonCorr(filtered.map(r => r[state.scatterKey]), filtered.map(r => r.revenue));
      document.getElementById("scatterCaption").textContent =
        `目前篩選樣本數：${filtered.length.toLocaleString()} 筆 ｜ ${xLabel} 與每日營收相關係數 r = ${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}`;
    }

    function renderStationWeekday(filtered) {
      const stations = [...new Set(filtered.map(r => r.station))];
      const wdays = APP_DATA.weekday_order;
      const stationMeans = {};
      stations.forEach(s => {
        const sub = filtered.filter(r => r.station === s);
        stationMeans[s] = sub.reduce((a, b) => a + b.revenue, 0) / (sub.length || 1);
      });
      stations.sort((a, b) => stationMeans[b] - stationMeans[a]);

      const z = stations.map(s => wdays.map(w => {
        const sub = filtered.filter(r => r.station === s && r.weekday === w);
        return sub.length ? Math.round(sub.reduce((a, b) => a + b.revenue, 0) / sub.length) : null;
      }));

      const showTable = document.getElementById("togPivot").checked;
      document.getElementById("stationHeatmap").style.display = showTable ? "none" : "block";
      document.getElementById("pivotTableArea").style.display = showTable ? "block" : "none";

      if (showTable) {
        let html = "<table><thead><tr><th>租車站</th>" + wdays.map(w => `<th>${w}</th>`).join("") + "</tr></thead><tbody>";
        stations.forEach((s, i) => {
          html += `<tr><td><strong>${s}</strong></td>` + z[i].map(v => `<td>${v === null ? "-" : v.toLocaleString()}</td>`).join("") + "</tr>";
        });
        html += "</tbody></table>";
        document.getElementById("pivotTableArea").innerHTML = html;
        return;
      }

      Plotly.newPlot("stationHeatmap", [{
        z: z,
        x: wdays,
        y: stations,
        type: "heatmap",
        colorscale: "Blues",
        hovertemplate: "%{y} / %{x}<br>平均營收: NT$ %{z:,.0f}<extra></extra>"
      }], {
        margin: { l: 70, r: 15, t: 10, b: 40 },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });
    }

    function renderSunnyRainy(filtered) {
      const stations = [...new Set(filtered.map(r => r.station))];
      const rows = stations.map(s => {
        const sunSub = filtered.filter(r => r.station === s && r.rain <= 0);
        const rainSub = filtered.filter(r => r.station === s && r.rain > 0);
        const sunAvg = sunSub.length ? sunSub.reduce((a, b) => a + b.revenue, 0) / sunSub.length : 0;
        const rainAvg = rainSub.length ? rainSub.reduce((a, b) => a + b.revenue, 0) / rainSub.length : 0;
        return { station: s, sunAvg: Math.round(sunAvg), rainAvg: Math.round(rainAvg), avg: (sunAvg + rainAvg) / 2 };
      }).sort((a, b) => b.avg - a.avg);

      const showTable = document.getElementById("togRain").checked;
      document.getElementById("rainChart").style.display = showTable ? "none" : "block";
      document.getElementById("rainTableArea").style.display = showTable ? "block" : "none";

      if (showTable) {
        let html = "<table><thead><tr><th>租車站</th><th>晴天 (無雨)</th><th>雨天 (降雨>0mm)</th></tr></thead><tbody>";
        rows.forEach(r => {
          html += `<tr><td><strong>${r.station}</strong></td><td>${fmtMoney(r.sunAvg)}</td><td>${fmtMoney(r.rainAvg)}</td></tr>`;
        });
        html += "</tbody></table>";
        document.getElementById("rainTableArea").innerHTML = html;
        return;
      }

      Plotly.newPlot("rainChart", [
        {
          x: rows.map(r => r.station),
          y: rows.map(r => r.sunAvg),
          name: "晴天 (無雨)",
          type: "bar",
          marker: { color: "#1d4ed8" }
        },
        {
          x: rows.map(r => r.station),
          y: rows.map(r => r.rainAvg),
          name: "雨天 (降雨>0mm)",
          type: "bar",
          marker: { color: "#f97316" }
        }
      ], {
        barmode: "group",
        margin: { l: 55, r: 15, t: 30, b: 55 },
        legend: { orientation: "h", y: 1.12 },
        yaxis: { title: "平均每日營收 (元)" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });
    }

    function renderModelMetricsAndImp() {
      const scen = APP_DATA.scenarios[state.scenario];
      document.getElementById("impCaption").textContent = `依日期先後 80/20 切分評估（目前選中：${state.selectedModel}）`;

      let mHtml = "<table><thead><tr><th>演算法</th><th>R²</th><th>RMSE</th><th>MAE</th></tr></thead><tbody>";
      scen.metrics.forEach(m => {
        const bg = m.algorithm === state.selectedModel ? ' style="background:#eff6ff;font-weight:600;"' : "";
        mHtml += `<tr${bg}><td>${m.algorithm}</td><td>${m.r2.toFixed(3)}</td><td>${fmtMoney(m.rmse)}</td><td>${fmtMoney(m.mae)}</td></tr>`;
      });
      mHtml += "</tbody></table>";
      document.getElementById("metricsTableArea").innerHTML = mHtml;

      const imps = scen.importance[state.selectedModel] || [];
      const showTable = document.getElementById("togImp").checked;
      document.getElementById("impChart").style.display = showTable ? "none" : "block";
      document.getElementById("impTableArea").style.display = showTable ? "block" : "none";

      if (showTable) {
        let iHtml = "<table><thead><tr><th>特徵</th><th>Permutation Importance</th></tr></thead><tbody>";
        imps.forEach(item => {
          iHtml += `<tr><td>${item.feature}</td><td>${item.importance.toFixed(4)}</td></tr>`;
        });
        iHtml += "</tbody></table>";
        document.getElementById("impTableArea").innerHTML = iHtml;
        return;
      }

      Plotly.newPlot("impChart", [{
        x: imps.map(i => i.importance),
        y: imps.map(i => i.feature),
        type: "bar",
        orientation: "h",
        marker: { color: "#1d4ed8" },
        hovertemplate: "%{y}: %{x:.4f}<extra></extra>"
      }], {
        title: { text: `${state.selectedModel} 特徵重要性 Top 8`, font: { size: 13 } },
        margin: { l: 105, r: 15, t: 32, b: 36 },
        xaxis: { title: "R² 下降量" },
        yaxis: { autorange: "reversed" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });
    }

    function renderActualVsPred() {
      const scen = APP_DATA.scenarios[state.scenario];
      document.getElementById("predCaption").textContent = `檢視範圍：${state.station} ｜ 模型：${state.selectedModel}`;

      const byDate = {};
      scen.test_pred.forEach(r => {
        if (state.station !== "全部站點" && r.station !== state.station) return;
        if (!byDate[r.date]) byDate[r.date] = { actual: 0, pred: 0 };
        byDate[r.date].actual += r.actual;
        byDate[r.date].pred += r[state.selectedModel];
      });
      const dates = Object.keys(byDate).sort();
      const actuals = dates.map(d => byDate[d].actual);
      const preds = dates.map(d => byDate[d].pred);

      const showTable = document.getElementById("togPred").checked;
      document.getElementById("predChart").style.display = showTable ? "none" : "block";
      document.getElementById("predTableArea").style.display = showTable ? "block" : "none";

      if (showTable) {
        let html = "<table><thead><tr><th>日期</th><th>實際營收</th><th>預測營收</th></tr></thead><tbody>";
        dates.forEach((d, idx) => {
          html += `<tr><td>${d}</td><td>${fmtMoney(actuals[idx])}</td><td>${fmtMoney(preds[idx])}</td></tr>`;
        });
        html += "</tbody></table>";
        document.getElementById("predTableArea").innerHTML = html;
        return;
      }

      Plotly.newPlot("predChart", [
        {
          x: dates,
          y: actuals,
          name: "實際營收",
          mode: "lines+markers",
          line: { color: "#1d4ed8", width: 2.5 }
        },
        {
          x: dates,
          y: preds,
          name: "預測營收",
          mode: "lines+markers",
          line: { color: "#f59e0b", width: 2.5, dash: "dash" }
        }
      ], {
        margin: { l: 58, r: 15, t: 30, b: 40 },
        legend: { orientation: "h", y: 1.1 },
        yaxis: { title: "每日營收 (元)" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });
    }

    function renderForecastCards() {
      const grid = document.getElementById("forecastDaysGrid");
      grid.innerHTML = "";
      state.forecastDays.forEach((d, idx) => {
        const card = document.createElement("div");
        card.className = "day-card";
        const shortDate = d.date.slice(5).replace("-", "/");
        card.innerHTML = `
          <h4>${d.weekday} <span style="font-weight:400;color:#64748b;">${shortDate}</span></h4>
          <div class="sub">${d.desc}</div>
          <div class="mini-field">氣溫(°C) <input type="number" step="0.5" min="5" max="42" value="${d.temp}" data-idx="${idx}" data-field="temp" /></div>
          <div class="mini-field">降雨(mm) <input type="number" step="1" min="0" max="300" value="${d.rain}" data-idx="${idx}" data-field="rain" /></div>
          <div class="mini-field">日照(%) <input type="number" step="5" min="0" max="100" value="${d.sun}" data-idx="${idx}" data-field="sun" /></div>
          <label style="font-size:0.78rem;display:flex;align-items:center;gap:5px;">
            <input type="checkbox" ${d.holiday ? "checked" : ""} data-idx="${idx}" data-field="holiday" /> 假日
          </label>
        `;
        grid.appendChild(card);
      });

      grid.querySelectorAll("input").forEach(inp => {
        inp.addEventListener("change", (e) => {
          const idx = Number(e.target.dataset.idx);
          const field = e.target.dataset.field;
          if (field === "holiday") {
            state.forecastDays[idx].holiday = e.target.checked ? 1 : 0;
          } else {
            state.forecastDays[idx][field] = Number(e.target.value);
          }
          computeAndRenderForecast();
        });
      });
    }

    function computeAndRenderForecast() {
      const scenA = APP_DATA.scenarios.A;
      const noticeEl = document.getElementById("forecastNotice");
      if (state.scenario === "B") {
        noticeEl.style.display = "block";
        noticeEl.textContent = "情境 B 包含當日營業統計量；為避免未來資料洩漏，未來一週預測自動採用「事前特徵（天氣+日曆+站點）」訓練的同演算法模型。";
      } else {
        noticeEl.style.display = "none";
      }

      const surrogate = scenA.forecast_surrogates[state.selectedModel] || scenA.forecast_surrogates[scenA.metrics[0].algorithm];
      const rmseRow = scenA.metrics.find(m => m.algorithm === state.selectedModel) || scenA.metrics[0];
      const targetStations = state.station === "全部站點" ? APP_DATA.stations : [state.station];
      const margin = 1.96 * rmseRow.rmse * Math.sqrt(targetStations.length);

      const fcRows = state.forecastDays.map(d => {
        const dt = new Date(d.date + "T00:00:00");
        const jsDay = dt.getDay();
        const weekdayCode = jsDay === 0 ? 7 : jsDay;
        const month = dt.getMonth() + 1;
        const isWeekend = weekdayCode >= 6 ? 1 : 0;
        const featVec = [d.temp, d.rain, d.sun, d.holiday, weekdayCode, month, isWeekend];

        let totalPred = 0;
        targetStations.forEach(stName => {
          const stModel = surrogate.stations[stName];
          if (!stModel) return;
          let y = stModel.intercept;
          for (let i = 0; i < featVec.length; i++) {
            y += stModel.coef[i] * featVec[i];
          }
          totalPred += Math.max(y, 0);
        });

        const pred = Math.round(totalPred);
        const lower = Math.max(Math.round(totalPred - margin), 0);
        const upper = Math.round(totalPred + margin);
        return {
          date: d.date,
          weekday: d.weekday,
          temp: d.temp,
          rain: d.rain,
          sun: d.sun,
          holiday: d.holiday,
          pred,
          lower,
          upper
        };
      });

      state.lastForecastRows = fcRows;

      Plotly.newPlot("forecastChart", [
        {
          x: fcRows.map(r => r.date),
          y: fcRows.map(r => r.upper),
          mode: "lines",
          line: { width: 0 },
          showlegend: false,
          hoverinfo: "skip"
        },
        {
          x: fcRows.map(r => r.date),
          y: fcRows.map(r => r.lower),
          mode: "lines",
          line: { width: 0 },
          fill: "tonexty",
          fillcolor: "rgba(245, 158, 11, 0.2)",
          name: "95% 信賴區間",
          hoverinfo: "skip"
        },
        {
          x: fcRows.map(r => r.date),
          y: fcRows.map(r => r.pred),
          mode: "lines+markers",
          name: "預估營收",
          line: { color: "#d97706", width: 2.5, dash: "dash" }
        }
      ], {
        margin: { l: 58, r: 15, t: 25, b: 36 },
        legend: { orientation: "h", y: 1.12 },
        yaxis: { title: "預估營收 (元)" },
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent"
      }, { responsive: true, displayModeBar: false });

      let html = "<table><thead><tr><th>日期</th><th>星期</th><th>氣溫</th><th>降雨</th><th>預估營收</th><th>信賴區間</th></tr></thead><tbody>";
      fcRows.forEach(r => {
        html += `<tr><td>${r.date.slice(5)}</td><td>${r.weekday}</td><td>${r.temp.toFixed(1)} °C</td><td>${r.rain.toFixed(1)} mm</td><td><strong>${fmtMoney(r.pred)}</strong></td><td>${fmtMoney(r.lower)} ~ ${fmtMoney(r.upper)}</td></tr>`;
      });
      html += "</tbody></table>";
      document.getElementById("forecastTableArea").innerHTML = html;
    }

    async function loadWeatherSource(src) {
      state.weatherSource = src;
      if (src === "csv") {
        state.forecastDays = JSON.parse(JSON.stringify(APP_DATA.fallback_weather));
        renderForecastCards();
        computeAndRenderForecast();
        return;
      }
      try {
        const url = "https://api.open-meteo.com/v1/forecast?latitude=25.0120&longitude=121.4657&daily=weather_code,temperature_2m_mean,precipitation_sum,sunshine_duration,daylight_duration&timezone=Asia%2FTaipei&forecast_days=7";
        const resp = await fetch(url);
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const data = await resp.json();
        const daily = data.daily;
        state.forecastDays = daily.time.map((dtStr, i) => {
          const dt = new Date(dtStr + "T00:00:00");
          const jsDay = dt.getDay();
          const wdIdx = jsDay === 0 ? 6 : jsDay - 1;
          const sunPct = Math.min(100, Math.max(0, (daily.sunshine_duration[i] / Math.max(daily.daylight_duration[i], 1)) * 100));
          return {
            date: dtStr,
            weekday: APP_DATA.weekday_order[wdIdx],
            desc: WMO_CODE_MAP[daily.weather_code[i]] || "多雲",
            temp: Math.round(daily.temperature_2m_mean[i] * 10) / 10,
            rain: Math.round(daily.precipitation_sum[i] * 10) / 10,
            sun: Math.round(sunPct * 10) / 10,
            holiday: wdIdx >= 5 ? 1 : 0
          };
        });
      } catch (err) {
        alert("Open-Meteo API 暫時無法連線（" + err.message + "），已自動切換為原始資料範本。");
        state.forecastDays = JSON.parse(JSON.stringify(APP_DATA.fallback_weather));
      }
      renderForecastCards();
      computeAndRenderForecast();
    }

    function exportForecastCsv() {
      const header = ["日期", "星期", "氣溫", "降雨量", "日照率", "假日", "預估營收", "下界", "上界"];
      const lines = [header.join(",")].concat(
        state.lastForecastRows.map(r => [r.date, r.weekday, r.temp, r.rain, r.sun, r.holiday, r.pred, r.lower, r.upper].join(","))
      );
      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "bike_rental_7day_forecast.csv";
      a.click();
      URL.revokeObjectURL(url);
    }

    function renderAll() {
      renderModelSidebar();
      const filtered = getFilteredRecords();
      renderKPIs(filtered);
      renderCorrelation(filtered);
      renderScatter(filtered);
      renderStationWeekday(filtered);
      renderSunnyRainy(filtered);
      renderModelMetricsAndImp();
      renderActualVsPred();
      computeAndRenderForecast();
    }

    function init() {
      const startEl = document.getElementById("startDate");
      const endEl = document.getElementById("endDate");
      startEl.min = APP_DATA.min_date;
      startEl.max = APP_DATA.max_date;
      startEl.value = APP_DATA.min_date;
      endEl.min = APP_DATA.min_date;
      endEl.max = APP_DATA.max_date;
      endEl.value = APP_DATA.max_date;

      const stationEl = document.getElementById("stationFilter");
      stationEl.innerHTML = ["全部站點", ...APP_DATA.stations].map(s => `<option value="${s}">${s}</option>`).join("");

      startEl.onchange = () => { state.startDate = startEl.value; renderAll(); };
      endEl.onchange = () => { state.endDate = endEl.value; renderAll(); };
      stationEl.onchange = () => { state.station = stationEl.value; renderAll(); };
      document.getElementById("refreshBtn").onclick = renderAll;

      document.querySelectorAll("#scenarioGroup .seg-btn").forEach(btn => {
        btn.onclick = () => {
          document.querySelectorAll("#scenarioGroup .seg-btn").forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          state.scenario = btn.dataset.scen;
          renderAll();
        };
      });

      document.querySelectorAll("#corrMethodGroup .seg-btn").forEach(btn => {
        btn.onclick = () => {
          document.querySelectorAll("#corrMethodGroup .seg-btn").forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          state.corrMethod = btn.dataset.method;
          renderCorrelation(getFilteredRecords());
        };
      });

      document.querySelectorAll("#weatherSrcGroup .seg-btn").forEach(btn => {
        btn.onclick = () => {
          document.querySelectorAll("#weatherSrcGroup .seg-btn").forEach(b => b.classList.remove("active"));
          btn.classList.add("active");
          loadWeatherSource(btn.dataset.src);
        };
      });

      document.getElementById("scatterX").onchange = (e) => {
        state.scatterKey = e.target.value;
        renderScatter(getFilteredRecords());
      };

      ["togCorr", "togScatter", "togPivot", "togRain", "togImp", "togPred"].forEach(id => {
        document.getElementById(id).onchange = renderAll;
      });

      document.getElementById("exportCsvBtn").onclick = exportForecastCsv;

      renderForecastCards();
      renderAll();
    }

    init();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__APP_DATA_JSON__", payload_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated {OUTPUT_HTML} ({OUTPUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
