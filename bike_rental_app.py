from pathlib import Path
from typing import Callable, cast

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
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

AltairChart = alt.Chart | alt.LayerChart | alt.FacetChart

st.set_page_config(
    page_title="單車租借營收分析與預測平台",
    page_icon=":material/pedal_bike:",
    layout="wide",
)

# 輕量 CSS 微調：延續版面範本的清爽藍白卡片視覺
st.markdown(
    """
    <style>
    .stApp { background-color: #f6f8fc; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; color: #0f172a; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = Path(__file__).parent / "租車站每日租借統計_精修版_完整版.csv"
TARGET_COL = "每日營收"
WEEKDAY_ORDER = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

WEATHER_FEATURES = ["氣溫", "降雨量", "日照率"]
CALENDAR_FEATURES = ["假日", "星期編碼", "月份", "是否週末"]
SAMEDAY_FEATURES = ["租借時數合計", "出借次數合計", "車種分數", "路線分數"]

SCENARIO_OPTIONS = [
    "情境 A：事前未來預測（純天氣+日曆+站點）",
    "情境 B：同日營運估算（含同日租借統計）",
]

MODEL_DESCRIPTIONS: dict[str, str] = {
    "LinearRegression": "線性迴歸基準模型，搭配 RobustScaler 抵抗極端值，具備直接線性解釋力。",
    "DecisionTree": "決策樹迴歸（max_depth=6），自動學習氣溫與假日門檻等非線性規則。",
    "RandomForest": "隨機森林（200 棵樹），透過自助抽樣平均大幅降低變異數並抗雜訊。",
    "HistGradientBoosting": "直方圖梯度提升（Notebook 主力模型），序列修正殘差，精度表現最佳。",
    "VotingRegressor": "加權投票混合模型（LR + RF + HGB，權重 1:2:2），平衡線性外推與樹模型。",
    "StackingRegressor": "堆疊元學習模型，以 5-Fold 交叉驗證自動學習三種異質模型的最佳權重。",
}

WMO_CODE_MAP = {
    0: "晴朗無雲",
    1: "大致晴朗",
    2: "多雲時晴",
    3: "陰天",
    45: "有霧",
    48: "濃霧",
    51: "毛毛雨",
    53: "小雨",
    55: "陣雨",
    61: "短暫小雨",
    63: "中雨",
    65: "大雨",
    80: "局部陣雨",
    81: "較強陣雨",
    82: "豪大雨",
    95: "雷陣雨",
}


@st.cache_data
def load_and_prepare_data(path: Path) -> tuple[pd.DataFrame, list[str], list[str]]:
    """讀取 cp950 編碼的租車站每日資料並建立時間與站點 One-Hot 特徵。"""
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
    """回傳與 bike_rental_revenue_ml.ipynb 一致的 6 種迴歸與混合模型建構器。"""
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


@st.cache_resource
def train_and_evaluate_models(
    _df_feat: pd.DataFrame,
    feature_cols: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, pd.DataFrame]:
    """依日期先後 80/20 切分資料，訓練所有模型並回傳指標表、模型字典與測試集預測結果。"""
    feat_list = list(feature_cols)
    unique_dates = _df_feat["租車日期"].drop_duplicates().sort_values().to_numpy()
    split_idx = int(len(unique_dates) * 0.8)
    test_start_date = pd.Timestamp(unique_dates[split_idx])

    train_df = _df_feat[_df_feat["租車日期"] < test_start_date].copy()
    test_df = _df_feat[_df_feat["租車日期"] >= test_start_date].copy()

    builders = get_model_builders()
    models: dict[str, object] = {}
    rows: list[dict] = []
    pred_frame = test_df[["租車站", "租車日期", TARGET_COL]].copy()

    y_train = train_df[TARGET_COL]
    y_test = test_df[TARGET_COL]

    for name, builder in builders.items():
        model = builder()
        model.fit(train_df[feat_list], y_train)
        models[name] = model

        test_pred = np.maximum(model.predict(test_df[feat_list]), 0)
        pred_frame[name] = test_pred

        rows.append({
            "演算法": name,
            "R²": float(r2_score(y_test, test_pred)),
            "RMSE": float(root_mean_squared_error(y_test, test_pred)),
            "MAE": float(mean_absolute_error(y_test, test_pred)),
        })

    metrics_df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
    return metrics_df, models, pred_frame, test_df


@st.cache_data(ttl=1800)
def fetch_open_meteo_forecast(days: int = 7) -> tuple[pd.DataFrame, str | None]:
    """從 Open-Meteo 免費公開氣象 API 取得新北市未來 7 天每日氣象預報。"""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 25.0120,
        "longitude": 121.4657,
        "daily": [
            "weather_code",
            "temperature_2m_mean",
            "precipitation_sum",
            "sunshine_duration",
            "daylight_duration",
        ],
        "timezone": "Asia/Taipei",
        "forecast_days": days,
    }
    try:
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        daily = resp.json()["daily"]
        dates = pd.to_datetime(daily["time"])
        sunshine_sec = np.array(daily["sunshine_duration"], dtype=float)
        daylight_sec = np.maximum(np.array(daily["daylight_duration"], dtype=float), 1.0)
        sunshine_pct = np.clip((sunshine_sec / daylight_sec) * 100.0, 0.0, 100.0)

        df_api = pd.DataFrame({
            "日期": dates,
            "星期": [WEEKDAY_ORDER[d.weekday()] for d in dates],
            "天氣描述": [WMO_CODE_MAP.get(int(c), "多雲") for c in daily["weather_code"]],
            "氣溫": np.round(daily["temperature_2m_mean"], 1),
            "降雨量": np.round(daily["precipitation_sum"], 1),
            "日照率": np.round(sunshine_pct, 1),
            "假日": [int(d.weekday() >= 5) for d in dates],
        })
        return df_api, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def load_fallback_weather(df_feat: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """從原始資料集擷取最近 N 天的每日平均氣象作為預測範本。"""
    daily = (
        df_feat.groupby("租車日期", as_index=False)[["氣溫", "降雨量", "日照率", "假日"]]
        .mean()
        .sort_values("租車日期")
        .tail(days)
        .reset_index(drop=True)
    )
    dates = daily["租車日期"]
    return pd.DataFrame({
        "日期": dates,
        "星期": [WEEKDAY_ORDER[d.weekday()] for d in dates],
        "天氣描述": "歷史資料範本",
        "氣溫": daily["氣溫"].round(1),
        "降雨量": daily["降雨量"].round(1),
        "日照率": daily["日照率"].round(1),
        "假日": daily["假日"].round().astype(int),
    })


def build_corr_heatmap(corr_df: pd.DataFrame, method: str) -> AltairChart:
    """繪製雙變數相關係數矩陣熱力圖（藍負紅正）。"""
    corr_mat = corr_df.corr(method=method).reset_index().melt(id_vars="index")
    corr_mat.columns = ["特徵A", "特徵B", "相關係數"]

    base = alt.Chart(corr_mat).encode(
        x=alt.X("特徵B:N", title=None, sort=list(corr_df.columns)),
        y=alt.Y("特徵A:N", title=None, sort=list(corr_df.columns)),
    )
    rects = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color(
            "相關係數:Q",
            scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
            legend=alt.Legend(title="相關係數"),
        ),
        tooltip=[
            alt.Tooltip("特徵A:N", title="變數 A"),
            alt.Tooltip("特徵B:N", title="變數 B"),
            alt.Tooltip("相關係數:Q", title="相關係數", format=".3f"),
        ],
    )
    text = base.mark_text(fontSize=11, fontWeight="bold").encode(
        text=alt.Text("相關係數:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.相關係數) > 0.55", alt.value("white"), alt.value("#1e293b")
        ),
    )
    return (rects + text).properties(height=300)


def build_scatter_chart(df: pd.DataFrame, x_col: str) -> AltairChart:
    """繪製特徵 vs 每日營收散佈圖與線性回歸趨勢線。"""
    sample_df = df.sample(min(len(df), 1200), random_state=42)
    points = (
        alt.Chart(sample_df)
        .mark_circle(size=55, opacity=0.55, color="#2563eb")
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_col, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{TARGET_COL}:Q", title="每日營收 (元)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("租車站:N", title="租車站"),
                alt.Tooltip("租車日期:T", title="日期", format="%Y-%m-%d"),
                alt.Tooltip(f"{x_col}:Q", title=x_col, format=".2f"),
                alt.Tooltip(f"{TARGET_COL}:Q", title="每日營收 (元)", format=",.0f"),
            ],
        )
    )
    trend = (
        alt.Chart(sample_df)
        .transform_regression(x_col, TARGET_COL)
        .mark_line(color="#f97316", strokeDash=[6, 4], size=2.5)
        .encode(x=alt.X(f"{x_col}:Q"), y=alt.Y(f"{TARGET_COL}:Q"))
    )
    return (points + trend).properties(height=300).interactive()


def build_station_weekday_heatmap(df: pd.DataFrame) -> AltairChart:
    """繪製租車站 × 星期平均每日營收熱力圖。"""
    pivot_df = (
        df.groupby(["租車站", "星期"], as_index=False)[TARGET_COL]
        .mean()
        .rename(columns={TARGET_COL: "平均營收"})
    )
    station_order = (
        pivot_df.groupby("租車站")["平均營收"].mean().sort_values(ascending=False).index.tolist()
    )
    return (
        alt.Chart(pivot_df)
        .mark_rect(cornerRadius=3)
        .encode(
            x=alt.X("星期:N", sort=WEEKDAY_ORDER, title=None),
            y=alt.Y("租車站:N", sort=station_order, title=None),
            color=alt.Color(
                "平均營收:Q",
                scale=alt.Scale(scheme="blues"),
                legend=alt.Legend(title="平均營收 (元)"),
            ),
            tooltip=[
                alt.Tooltip("租車站:N", title="租車站"),
                alt.Tooltip("星期:N", title="星期"),
                alt.Tooltip("平均營收:Q", title="平均每日營收 (元)", format=",.0f"),
            ],
        )
        .properties(height=320)
    )


def build_sunny_rainy_chart(df: pd.DataFrame) -> AltairChart:
    """比較各站點在晴天（降雨量=0）與雨天（降雨量>0）的平均每日營收。"""
    temp = df.copy()
    temp["天氣型態"] = np.where(temp["降雨量"] > 0, "雨天 (降雨>0mm)", "晴天 (無雨)")
    agg_df = (
        temp.groupby(["租車站", "天氣型態"], as_index=False)[TARGET_COL]
        .mean()
        .rename(columns={TARGET_COL: "平均營收"})
    )
    station_order = (
        agg_df.groupby("租車站")["平均營收"].mean().sort_values(ascending=False).index.tolist()
    )
    return (
        alt.Chart(agg_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("租車站:N", sort=station_order, title=None),
            y=alt.Y("平均營收:Q", title="平均每日營收 (元)"),
            xOffset="天氣型態:N",
            color=alt.Color(
                "天氣型態:N",
                scale=alt.Scale(
                    domain=["晴天 (無雨)", "雨天 (降雨>0mm)"],
                    range=["#1d4ed8", "#f97316"],
                ),
                legend=alt.Legend(title="天氣型態", orient="top"),
            ),
            tooltip=[
                alt.Tooltip("租車站:N", title="租車站"),
                alt.Tooltip("天氣型態:N", title="天氣型態"),
                alt.Tooltip("平均營收:Q", title="平均每日營收 (元)", format=",.0f"),
            ],
        )
        .properties(height=320)
    )


def build_actual_vs_pred_chart(
    pred_frame: pd.DataFrame,
    model_name: str,
    selected_station: str,
) -> tuple[AltairChart, pd.DataFrame]:
    """繪製測試集時間序的實際營收 vs 模型預測營收折線圖。"""
    if selected_station != "全部站點":
        sub = pred_frame[pred_frame["租車站"] == selected_station].copy()
        daily = (
            sub.groupby("租車日期", as_index=False)[[TARGET_COL, model_name]]
            .mean()
            .sort_values("租車日期")
        )
    else:
        daily = (
            pred_frame.groupby("租車日期", as_index=False)[[TARGET_COL, model_name]]
            .sum()
            .sort_values("租車日期")
        )

    daily = daily.rename(columns={TARGET_COL: "實際營收", model_name: "預測營收"})
    melted = daily.melt(id_vars="租車日期", value_vars=["實際營收", "預測營收"], var_name="類別", value_name="營收")

    chart = (
        alt.Chart(melted)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("租車日期:T", title="日期", axis=alt.Axis(format="%m/%d")),
            y=alt.Y("營收:Q", title="每日營收 (元)"),
            color=alt.Color(
                "類別:N",
                scale=alt.Scale(domain=["實際營收", "預測營收"], range=["#1d4ed8", "#f59e0b"]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "類別:N",
                scale=alt.Scale(domain=["實際營收", "預測營收"], range=[[1, 0], [5, 4]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("租車日期:T", title="日期", format="%Y-%m-%d"),
                alt.Tooltip("類別:N", title="數值類型"),
                alt.Tooltip("營收:Q", title="營收 (元)", format=",.0f"),
            ],
        )
        .properties(height=300)
        .interactive()
    )
    return chart, daily


# =========================================================================
# 載入資料與頂部標題列
# =========================================================================
df_feat, station_dummy_cols, all_stations = load_and_prepare_data(DATA_PATH)
min_date = df_feat["租車日期"].min().date()
max_date = df_feat["租車日期"].max().date()

header_cols = st.columns([2.2, 1.1, 0.9, 0.65])
with header_cols[0]:
    st.title(":material/pedal_bike: 單車租借營收分析與預測平台")
    st.caption("基於 `bike_rental_revenue_ml.ipynb` 雙情境機器學習架構與真實租借氣象資料")
with header_cols[1]:
    date_range = st.date_input(
        "資料日期區間",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="date_range",
    )
with header_cols[2]:
    selected_station = st.selectbox(
        "租車站點篩選",
        options=["全部站點"] + all_stations,
        index=0,
        key="station_filter",
    )
with header_cols[3]:
    st.write("")
    run_clicked = st.button(":material/play_arrow: 執行預測", type="primary", width="stretch")
    if run_clicked:
        st.toast("已依目前參數完成模型評估與未來預測更新！", icon=":material/check_circle:")

# 情境切換列（對應 Notebook 雙情境避免資料洩漏設計）
selected_scenario = st.segmented_control(
    "建模情境選擇（避免未來資料洩漏）",
    options=SCENARIO_OPTIONS,
    default=SCENARIO_OPTIONS[0],
    key="scenario_mode",
)
is_sameday_mode = selected_scenario == SCENARIO_OPTIONS[1]

# =========================================================================
# 側邊欄：影響參數、演算法、相關係數方法
# =========================================================================
with st.sidebar:
    st.header(":material/tune: 影響參數")
    btn_cols = st.columns(2)
    if btn_cols[0].button("全選", width="stretch"):
        for f in WEATHER_FEATURES + CALENDAR_FEATURES + SAMEDAY_FEATURES + ["站點 One-Hot"]:
            st.session_state[f"chk_{f}"] = True
    if btn_cols[1].button("清除", width="stretch"):
        for f in WEATHER_FEATURES + CALENDAR_FEATURES + SAMEDAY_FEATURES + ["站點 One-Hot"]:
            st.session_state[f"chk_{f}"] = False

    st.caption("天氣特徵")
    sel_weather = [f for f in WEATHER_FEATURES if st.checkbox(f, value=True, key=f"chk_{f}")]

    st.caption("時間特徵")
    sel_calendar = [f for f in CALENDAR_FEATURES if st.checkbox(f, value=True, key=f"chk_{f}")]

    st.caption("站點特徵")
    use_station_onehot = st.checkbox("站點 One-Hot", value=True, key="chk_站點 One-Hot")

    sel_sameday: list[str] = []
    if is_sameday_mode:
        st.caption("同日營運特徵（情境 B）")
        sel_sameday = [f for f in SAMEDAY_FEATURES if st.checkbox(f, value=True, key=f"chk_{f}")]

    active_model_features = sel_weather + sel_calendar + sel_sameday
    if use_station_onehot:
        active_model_features += station_dummy_cols

    if not active_model_features:
        st.warning("請至少勾選一個影響參數以進行模型訓練。")
        st.stop()

    st.divider()
    st.header(":material/analytics: 相關係數方法")
    corr_method = cast(
        str,
        st.segmented_control(
            "相關係數計算方式",
            options=["pearson", "kendall", "spearman"],
            format_func=lambda m: m.capitalize(),
            default="pearson",
            key="corr_method",
        )
        or "pearson",
    )

# 動態訓練選定特徵的模型（使用 @st.cache_resource 快取）
metrics_df, trained_models, test_pred_frame, test_chrono_df = train_and_evaluate_models(
    df_feat, tuple(active_model_features)
)

with st.sidebar:
    st.divider()
    st.header(":material/memory: 演算法（依 R² 排序）")
    model_names_sorted = metrics_df["演算法"].tolist()
    r2_lookup = dict(zip(metrics_df["演算法"], metrics_df["R²"]))
    selected_model = st.radio(
        "選擇評估模型",
        options=model_names_sorted,
        format_func=lambda m: f"{m}（R² {r2_lookup[m]:.3f}）",
        index=0,
        key="selected_model",
    )
    st.info(MODEL_DESCRIPTIONS.get(selected_model, ""), icon=":material/info:")

# 依頂部日期與站點篩選 EDA 資料
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_dt, end_dt = pd.Timestamp(min_date), pd.Timestamp(max_date)

eda_mask = (df_feat["租車日期"] >= start_dt) & (df_feat["租車日期"] <= end_dt)
if selected_station != "全部站點":
    eda_mask &= df_feat["租車站"] == selected_station
eda_df = df_feat.loc[eda_mask].copy()

if eda_df.empty:
    st.warning("目前的日期或站點篩選條件查無資料，請調整篩選範圍。")
    st.stop()

# =========================================================================
# 頂部 4 張 KPI 指標卡片
# =========================================================================
sel_row = metrics_df[metrics_df["演算法"] == selected_model].iloc[0]
kpi_cols = st.columns(4)
with kpi_cols[0]:
    with st.container(border=True):
        st.metric("篩選期間總營收", f"NT$ {eda_df[TARGET_COL].sum():,.0f}")
with kpi_cols[1]:
    with st.container(border=True):
        st.metric("平均每日單站營收", f"NT$ {eda_df[TARGET_COL].mean():,.0f}")
with kpi_cols[2]:
    with st.container(border=True):
        st.metric(f"模型 R²（{selected_model}）", f"{sel_row['R²']:.3f}")
with kpi_cols[3]:
    with st.container(border=True):
        st.metric("模型 RMSE（誤差基準）", f"NT$ {sel_row['RMSE']:,.0f}")

# =========================================================================
# 第一列：相關係數矩陣 | 散佈圖：特徵 vs 營收
# =========================================================================
numeric_candidates = [c for c in (sel_weather + sel_calendar + sel_sameday) if c in eda_df.columns]
if not numeric_candidates:
    numeric_candidates = WEATHER_FEATURES

row1_cols = st.columns(2)
with row1_cols[0]:
    with st.container(border=True):
        hdr1, tog1 = st.columns([3, 1])
        hdr1.subheader("相關係數矩陣")
        hdr1.caption(f"使用 {corr_method.capitalize()} 衡量雙變數與營收相關強度")
        show_corr_table = tog1.toggle("表格檢視", key="tog_corr")

        corr_input = eda_df[[TARGET_COL] + numeric_candidates]
        if show_corr_table:
            st.dataframe(corr_input.corr(method=corr_method).round(3), width="stretch")
        else:
            c_left, c_right = st.columns([1.45, 1])
            with c_left:
                st.altair_chart(build_corr_heatmap(corr_input, corr_method), width="stretch")
            with c_right:
                st.markdown("**與營收相關性排行**")
                target_corr = (
                    corr_input.corr(method=corr_method)[TARGET_COL]
                    .drop(TARGET_COL)
                    .sort_values(key=abs, ascending=False)
                )
                rank_df = pd.DataFrame({"特徵": target_corr.index, "相關係數": target_corr.values})
                rank_chart = (
                    alt.Chart(rank_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("相關係數:Q", scale=alt.Scale(domain=[-1, 1])),
                        y=alt.Y("特徵:N", sort=list(rank_df["特徵"]), title=None),
                        color=alt.condition(
                            alt.datum.相關係數 >= 0, alt.value("#ef4444"), alt.value("#2563eb")
                        ),
                        tooltip=["特徵", alt.Tooltip("相關係數:Q", format=".3f")],
                    )
                    .properties(height=260)
                )
                st.altair_chart(rank_chart, width="stretch")

with row1_cols[1]:
    with st.container(border=True):
        hdr2, tog2 = st.columns([3, 1])
        hdr2.subheader("散佈圖：特徵 vs 每日營收")
        hdr2.caption("含線性回歸趨勢線與皮爾森相關係數")
        show_scatter_table = tog2.toggle("表格檢視", key="tog_scatter")

        x_feature = st.selectbox("選擇 X 軸特徵", options=numeric_candidates, index=0, key="scatter_x")
        if show_scatter_table:
            st.dataframe(eda_df[["租車站", "租車日期", x_feature, TARGET_COL]].head(200), width="stretch", hide_index=True)
        else:
            st.altair_chart(build_scatter_chart(eda_df, x_feature), width="stretch")
            r_val = float(eda_df[x_feature].corr(eda_df[TARGET_COL]))
            st.caption(f"目前篩選樣本數：{len(eda_df):,} 筆 ｜ **{x_feature}** 與每日營收相關係數 `r = {r_val:+.3f}`")

# =========================================================================
# 第二列：站點租借模式 | 晴天 vs 雨天各站平均營收比較
# =========================================================================
row2_cols = st.columns(2)
with row2_cols[0]:
    with st.container(border=True):
        hdr3, tog3 = st.columns([3, 1])
        hdr3.subheader("站點租借模式（站點 × 星期）")
        hdr3.caption("各站點週間與週末平均每日營收分佈熱力圖")
        show_pivot_table = tog3.toggle("表格檢視", key="tog_pivot")

        if show_pivot_table:
            pv = eda_df.pivot_table(index="租車站", columns="星期", values=TARGET_COL, aggfunc="mean")
            cols_present = [w for w in WEEKDAY_ORDER if w in pv.columns]
            st.dataframe(pv[cols_present].round(0), width="stretch")
        else:
            st.altair_chart(build_station_weekday_heatmap(eda_df), width="stretch")

with row2_cols[1]:
    with st.container(border=True):
        hdr4, tog4 = st.columns([3, 1])
        hdr4.subheader("晴天 vs 雨天各站平均營收比較")
        hdr4.caption("無雨日基準 vs 降雨日（降雨量 > 0mm）平均營收對比")
        show_rain_table = tog4.toggle("表格檢視", key="tog_rain")

        if show_rain_table:
            temp = eda_df.copy()
            temp["天氣型態"] = np.where(temp["降雨量"] > 0, "雨天", "晴天")
            rain_pv = temp.pivot_table(index="租車站", columns="天氣型態", values=TARGET_COL, aggfunc="mean").round(0)
            st.dataframe(rain_pv, width="stretch")
        else:
            st.altair_chart(build_sunny_rainy_chart(eda_df), width="stretch")

# =========================================================================
# 第三列：模型表現與特徵重要性 | 實際 vs 預測
# =========================================================================
row3_cols = st.columns(2)
with row3_cols[0]:
    with st.container(border=True):
        hdr5, tog5 = st.columns([3, 1])
        hdr5.subheader("模型表現與特徵重要性")
        hdr5.caption(f"依日期先後 80/20 切分評估（目前選中：{selected_model}）")
        show_imp_table = tog5.toggle("完整表格", key="tog_imp")

        st.dataframe(
            metrics_df,
            width="stretch",
            hide_index=True,
            column_config={
                "R²": st.column_config.NumberColumn(format="%.3f"),
                "RMSE": st.column_config.NumberColumn(format="NT$ %,.0f"),
                "MAE": st.column_config.NumberColumn(format="NT$ %,.0f"),
            },
        )

        # 計算選定模型的 Permutation Importance
        perm = permutation_importance(
            trained_models[selected_model],
            test_chrono_df[active_model_features],
            test_chrono_df[TARGET_COL],
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
        imp_df = (
            pd.DataFrame({"特徵": active_model_features, "重要性": np.maximum(perm.importances_mean, 0)})
            .sort_values("重要性", ascending=False)
            .head(8)
        )
        if show_imp_table:
            st.dataframe(imp_df, width="stretch", hide_index=True)
        else:
            imp_chart = (
                alt.Chart(imp_df)
                .mark_bar(cornerRadiusEnd=5, color="#1d4ed8")
                .encode(
                    x=alt.X("重要性:Q", title="Permutation Importance (R² 下降量)"),
                    y=alt.Y("特徵:N", sort="-x", title=None),
                    tooltip=["特徵", alt.Tooltip("重要性:Q", format=".4f")],
                )
                .properties(height=210, title=f"{selected_model} 特徵重要性 Top 8")
            )
            st.altair_chart(imp_chart, width="stretch")

with row3_cols[1]:
    with st.container(border=True):
        hdr6, tog6 = st.columns([3, 1])
        hdr6.subheader("實際 vs 預測（測試集時間序）")
        hdr6.caption(f"檢視範圍：{selected_station} ｜ 模型：{selected_model}")
        show_pred_table = tog6.toggle("表格檢視", key="tog_pred")

        ts_chart, ts_df = build_actual_vs_pred_chart(test_pred_frame, selected_model, selected_station)
        if show_pred_table:
            st.dataframe(ts_df, width="stretch", hide_index=True)
        else:
            st.altair_chart(ts_chart, width="stretch")

# =========================================================================
# 第四列（全寬）：未來一週預測（支援 原始資料範本 與 Open-Meteo API 雙模式）
# =========================================================================
with st.container(border=True):
    f_hdr, f_src, f_exp = st.columns([2.2, 1.5, 0.8])
    f_hdr.subheader(":material/wb_sunny: 未來一週營收預測與情境模擬")
    f_hdr.caption("可切換天氣來源並直接調整每日氣象參數，即時重算預測營收與 95% 經驗信賴區間（±1.96×RMSE）")

    weather_source = f_src.segmented_control(
        "預設天氣來源",
        options=["原始資料範本", "免費公開氣象 API (Open-Meteo)"],
        default="原始資料範本",
        key="weather_source",
    )

    if weather_source == "免費公開氣象 API (Open-Meteo)":
        base_weather_df, api_err = fetch_open_meteo_forecast(days=7)
        if api_err or base_weather_df.empty:
            st.warning(f"Open-Meteo API 暫時無法連線（{api_err}），已自動切換為「原始資料範本」。")
            base_weather_df = load_fallback_weather(df_feat, days=7)
    else:
        base_weather_df = load_fallback_weather(df_feat, days=7)

    # 若為情境 B，未來預測自動使用情境 A 模型避免未來資料洩漏
    if is_sameday_mode:
        forecast_features = tuple(
            [f for f in (sel_weather + sel_calendar) if f in df_feat.columns]
            + (station_dummy_cols if use_station_onehot else [])
        )
        if not forecast_features:
            forecast_features = tuple(WEATHER_FEATURES + CALENDAR_FEATURES + station_dummy_cols)
        f_metrics, f_models, _, _ = train_and_evaluate_models(df_feat, forecast_features)
        forecast_model = f_models[selected_model]
        forecast_rmse = float(f_metrics[f_metrics["演算法"] == selected_model]["RMSE"].iloc[0])
        st.info("情境 B 包含當日營業統計量；為避免未來資料洩漏，未來一週預測自動採用「事前特徵（天氣+日曆+站點）」訓練的同演算法模型。", icon=":material/shield:")
    else:
        forecast_features = tuple(active_model_features)
        forecast_model = trained_models[selected_model]
        forecast_rmse = float(sel_row["RMSE"])

    # 7 天互動氣象參數卡片
    day_cols = st.columns(7)
    edited_days: list[dict] = []
    src_tag = "api" if weather_source == "免費公開氣象 API (Open-Meteo)" else "csv"

    for i, col in enumerate(day_cols):
        row_w = base_weather_df.iloc[i]
        dt_val = pd.Timestamp(row_w["日期"])
        with col:
            with st.container(border=True):
                st.markdown(f"**{row_w['星期']}**  \n{dt_val:%m/%d}")
                st.caption(str(row_w["天氣描述"]))
                t_val = st.number_input("氣溫(°C)", min_value=5.0, max_value=42.0, value=float(row_w["氣溫"]), step=0.5, key=f"t_{src_tag}_{i}")
                r_val = st.number_input("降雨(mm)", min_value=0.0, max_value=300.0, value=float(row_w["降雨量"]), step=1.0, key=f"r_{src_tag}_{i}")
                s_val = st.number_input("日照(%)", min_value=0.0, max_value=100.0, value=float(row_w["日照率"]), step=5.0, key=f"s_{src_tag}_{i}")
                h_val = st.checkbox("假日", value=bool(int(row_w["假日"])), key=f"h_{src_tag}_{i}")
                edited_days.append({
                    "日期": dt_val,
                    "星期": row_w["星期"],
                    "氣溫": t_val,
                    "降雨量": r_val,
                    "日照率": s_val,
                    "假日": int(h_val),
                    "星期編碼": dt_val.weekday() + 1,
                    "月份": dt_val.month,
                    "是否週末": int(dt_val.weekday() >= 5),
                })

    # 依選定範圍（全部站點合計 或 單一站點）計算未來 7 天預測
    target_stations = all_stations if selected_station == "全部站點" else [selected_station]
    pred_inputs = []
    for d in edited_days:
        for st_name in target_stations:
            item = dict(d)
            item["租車站"] = st_name
            for scol in station_dummy_cols:
                item[scol] = 1 if scol == f"站點_{st_name}" else 0
            pred_inputs.append(item)

    pred_input_df = pd.DataFrame(pred_inputs)
    pred_input_df["預估營收"] = np.maximum(forecast_model.predict(pred_input_df[list(forecast_features)]), 0)

    daily_forecast = (
        pred_input_df.groupby(["日期", "星期", "氣溫", "降雨量", "日照率", "假日"], as_index=False)["預估營收"]
        .sum()
        .sort_values("日期")
    )
    # 合計多站時以 sqrt(n) * RMSE 估算總體誤差區間
    interval_margin = 1.96 * forecast_rmse * np.sqrt(len(target_stations))
    daily_forecast["下界"] = np.maximum(daily_forecast["預估營收"] - interval_margin, 0).round(0)
    daily_forecast["上界"] = (daily_forecast["預估營收"] + interval_margin).round(0)
    daily_forecast["預估營收"] = daily_forecast["預估營收"].round(0)

    csv_bytes = daily_forecast.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    f_exp.write("")
    f_exp.download_button(
        ":material/download: 匯出報表",
        data=csv_bytes,
        file_name="bike_rental_7day_forecast.csv",
        mime="text/csv",
        width="stretch",
    )

    fc_left, fc_right = st.columns([1.35, 1])
    with fc_left:
        band = (
            alt.Chart(daily_forecast)
            .mark_area(opacity=0.2, color="#f59e0b")
            .encode(
                x=alt.X("日期:T", title="預測日期", axis=alt.Axis(format="%m/%d")),
                y=alt.Y("下界:Q", title="預估營收 (元)"),
                y2="上界:Q",
            )
        )
        line = (
            alt.Chart(daily_forecast)
            .mark_line(point=True, color="#d97706", strokeDash=[5, 4], strokeWidth=2.5)
            .encode(
                x=alt.X("日期:T"),
                y=alt.Y("預估營收:Q"),
                tooltip=[
                    alt.Tooltip("日期:T", title="日期", format="%Y-%m-%d"),
                    alt.Tooltip("星期:N", title="星期"),
                    alt.Tooltip("預估營收:Q", title="預估營收 (元)", format=",.0f"),
                    alt.Tooltip("下界:Q", title="95% 下界", format=",.0f"),
                    alt.Tooltip("上界:Q", title="95% 上界", format=",.0f"),
                ],
            )
        )
        st.altair_chart((band + line).properties(height=270), width="stretch")

    with fc_right:
        disp_fc = daily_forecast.copy()
        disp_fc["日期"] = disp_fc["日期"].dt.strftime("%m/%d")
        disp_fc["信賴區間"] = disp_fc.apply(
            lambda r: f"NT$ {r['下界']:,.0f} ~ {r['上界']:,.0f}", axis=1
        )
        st.dataframe(
            disp_fc[["日期", "星期", "氣溫", "降雨量", "預估營收", "信賴區間"]],
            width="stretch",
            hide_index=True,
            column_config={
                "氣溫": st.column_config.NumberColumn(format="%.1f °C"),
                "降雨量": st.column_config.NumberColumn(format="%.1f mm"),
                "預估營收": st.column_config.NumberColumn(format="NT$ %,.0f"),
            },
        )
