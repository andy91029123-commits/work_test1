#streamlit run bike_rental_app.py
#啟動 Streamlit 應用程式的命令，假設檔案名稱為 `bike_rental_app.py`。

from pathlib import Path
from typing import cast

import altair as alt
import pandas as pd
import streamlit as st

AltairChart = alt.Chart | alt.LayerChart | alt.FacetChart

st.set_page_config(
    page_title="房產特徵 (X) 與標籤 (y) 視覺化比較",
    page_icon=":material/analytics:",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "房產資料集.csv"
FEATURE_COLS = ["建築坪數", "屋齡_年", "行政區域", "捷運距離_公尺"]
NUMERIC_FEATURES = ["建築坪數", "屋齡_年", "捷運距離_公尺"]
LABEL_COL = "房屋總價_萬元"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """載入房產資料集。"""
    return pd.read_csv(path)


def build_numeric_chart(
    df: pd.DataFrame,
    feature: str,
    color_by_district: bool = True,
    show_trendline: bool = True,
    height: int = 340,
) -> AltairChart:
    """建立數值特徵與房屋總價的互動散佈圖，可選依行政區著色與線性趨勢線。"""
    color_encoding = (
        alt.Color("行政區域:N", title="行政區域", scale=alt.Scale(scheme="set2"))
        if color_by_district
        else alt.value("#165bd4")
    )

    points = (
        alt.Chart(df)
        .mark_circle(size=130, opacity=0.88)
        .encode(
            x=alt.X(f"{feature}:Q", title=feature, scale=alt.Scale(zero=False)),
            y=alt.Y(f"{LABEL_COL}:Q", title="房屋總價 (萬元)", scale=alt.Scale(zero=False)),
            color=color_encoding,
            tooltip=[
                alt.Tooltip("行政區域:N", title="行政區域"),
                alt.Tooltip("建築坪數:Q", title="建築坪數 (坪)", format=".1f"),
                alt.Tooltip("屋齡_年:Q", title="屋齡 (年)"),
                alt.Tooltip("捷運距離_公尺:Q", title="捷運距離 (公尺)"),
                alt.Tooltip("房屋總價_萬元:Q", title="房屋總價 (萬元)", format=","),
            ],
        )
    )

    if show_trendline and len(df) >= 2:
        trend = (
            alt.Chart(df)
            .transform_regression(feature, LABEL_COL)
            .mark_line(color="#ef4444", strokeDash=[6, 4], size=2.5)
            .encode(
                x=alt.X(f"{feature}:Q"),
                y=alt.Y(f"{LABEL_COL}:Q"),
            )
        )
        chart = points + trend
    else:
        chart = points

    return chart.properties(
        title=f"{feature} vs {LABEL_COL}",
        height=height,
    ).interactive()


def build_categorical_chart(df: pd.DataFrame, height: int = 340) -> AltairChart:
    """建立類別特徵（行政區域）與房屋總價的互動比較圖（散佈點 + 平均總價長條）。"""
    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.35, cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("行政區域:N", title="行政區域", sort="-y"),
            y=alt.Y(f"mean({LABEL_COL}):Q", title="房屋總價 (萬元)"),
            color=alt.Color("行政區域:N", title="行政區域", scale=alt.Scale(scheme="set2")),
            tooltip=[
                alt.Tooltip("行政區域:N", title="行政區域"),
                alt.Tooltip(f"mean({LABEL_COL}):Q", title="平均總價 (萬元)", format=",.1f"),
                alt.Tooltip("count():Q", title="樣本數"),
            ],
        )
    )

    points = (
        alt.Chart(df)
        .mark_circle(size=110, opacity=0.95)
        .encode(
            x=alt.X("行政區域:N", sort="-y"),
            y=alt.Y(f"{LABEL_COL}:Q"),
            color=alt.Color("行政區域:N", legend=None, scale=alt.Scale(scheme="set2")),
            tooltip=[
                alt.Tooltip("行政區域:N", title="行政區域"),
                alt.Tooltip("建築坪數:Q", title="建築坪數 (坪)", format=".1f"),
                alt.Tooltip("屋齡_年:Q", title="屋齡 (年)"),
                alt.Tooltip("捷運距離_公尺:Q", title="捷運距離 (公尺)"),
                alt.Tooltip("房屋總價_萬元:Q", title="房屋總價 (萬元)", format=","),
            ],
        )
    )

    return (bars + points).properties(
        title=f"行政區域 vs {LABEL_COL}（長條為平均值，圓點為個別樣本）",
        height=height,
    )


raw_df = load_data(DATA_PATH)

st.title(":material/analytics: 房產特徵 (X) 與標籤 (y) 比較儀表板")
st.caption("資料來源：`2026_12_2/數據結構/房產資料集.csv` — 探索各特徵與房屋總價之間的關聯性")

with st.sidebar:
    st.header(":material/filter_alt: 資料篩選")

    all_districts = sorted(raw_df["行政區域"].unique().tolist())
    selected_districts = st.pills(
        "行政區域",
        options=all_districts,
        default=all_districts,
        selection_mode="multi",
        key="district_filter",
    )

    area_series = cast(pd.Series, raw_df["建築坪數"])
    area_min, area_max = float(area_series.min()), float(area_series.max())
    area_range = st.slider(
        "建築坪數範圍 (坪)",
        min_value=area_min,
        max_value=area_max,
        value=(area_min, area_max),
        step=0.5,
        key="area_filter",
    )

    age_series = cast(pd.Series, raw_df["屋齡_年"])
    age_min, age_max = int(age_series.min()), int(age_series.max())
    age_range = st.slider(
        "屋齡範圍 (年)",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
        step=1,
        key="age_filter",
    )

    st.divider()
    st.header(":material/tune: 圖表設定")
    color_by_district = st.toggle("依行政區域著色", value=True, key="color_toggle")
    show_trendline = st.toggle("顯示線性趨勢線", value=True, key="trend_toggle")

mask = (
    cast(pd.Series, raw_df["行政區域"]).isin(selected_districts or [])
    & cast(pd.Series, raw_df["建築坪數"]).between(area_range[0], area_range[1])
    & cast(pd.Series, raw_df["屋齡_年"]).between(age_range[0], age_range[1])
)
filtered_df: pd.DataFrame = cast(pd.DataFrame, raw_df.loc[mask].copy())

if filtered_df.empty:
    st.warning("目前的篩選條件沒有符合的資料，請調整側邊欄篩選範圍。", title="查無資料")
    st.stop()

# 頂部 KPI 指標卡片
kpi_cols = st.columns(4)
with kpi_cols[0]:
    with st.container(border=True):
        st.metric("篩選樣本數", f"{len(filtered_df)} / {len(raw_df)} 筆")
with kpi_cols[1]:
    with st.container(border=True):
        st.metric("平均房屋總價 (y)", f"{filtered_df[LABEL_COL].mean():,.0f} 萬元")
with kpi_cols[2]:
    with st.container(border=True):
        st.metric("平均建築坪數", f"{filtered_df['建築坪數'].mean():.1f} 坪")
with kpi_cols[3]:
    with st.container(border=True):
        avg_unit_price = (filtered_df[LABEL_COL] / filtered_df["建築坪數"]).mean()
        st.metric("平均單價", f"{avg_unit_price:.1f} 萬元/坪")

# 圖表檢視模式切換
view_mode = st.segmented_control(
    "檢視模式",
    options=["單一特徵深入比較", "全特徵總覽 (2×2)"],
    default="單一特徵深入比較",
    key="view_mode",
)

if view_mode == "單一特徵深入比較":
    selected_feature = st.segmented_control(
        "選擇要與房屋總價 (y) 比較的特徵 (X)",
        options=FEATURE_COLS,
        default="建築坪數",
        key="single_feature",
    )
    active_feature = selected_feature or "建築坪數"

    with st.container(border=True):
        if active_feature == "行政區域":
            chart = build_categorical_chart(filtered_df, height=420)
            st.altair_chart(chart, width="stretch", alt="行政區域與房屋總價比較圖")
        else:
            chart = build_numeric_chart(
                filtered_df,
                feature=active_feature,
                color_by_district=color_by_district,
                show_trendline=show_trendline,
                height=420,
            )
            st.altair_chart(chart, width="stretch", alt=f"{active_feature}與房屋總價散佈圖")

            if len(filtered_df) >= 2:
                feat_series = cast(pd.Series, filtered_df[active_feature])
                label_series = cast(pd.Series, filtered_df[LABEL_COL])
                corr = float(feat_series.corr(label_series))
                direction = "正相關" if corr >= 0 else "負相關"
                st.info(
                    f"**{active_feature}** 與 **{LABEL_COL}** 的皮爾森相關係數為 **{corr:.3f}**（{direction}）。",
                    icon=":material/insights:",
                )
else:
    row1_cols = st.columns(2)
    row2_cols = st.columns(2)
    grid_slots = [row1_cols[0], row1_cols[1], row2_cols[0], row2_cols[1]]

    for col_slot, feature in zip(grid_slots, FEATURE_COLS):
        with col_slot:
            with st.container(border=True):
                if feature == "行政區域":
                    chart = build_categorical_chart(filtered_df, height=300)
                    st.altair_chart(chart, width="stretch", alt="行政區域與房屋總價比較圖")
                else:
                    chart = build_numeric_chart(
                        filtered_df,
                        feature=feature,
                        color_by_district=color_by_district,
                        show_trendline=show_trendline,
                        height=300,
                    )
                    st.altair_chart(chart, width="stretch", alt=f"{feature}與房屋總價散佈圖")

# 特徵矩陣 (X) / 標籤向量 (y) 結構與相關係數統計
st.subheader(":material/table_chart: 特徵矩陣 (X) 與標籤向量 (y) 結構解析")
info_cols = st.columns([1.1, 1])

with info_cols[0]:
    with st.container(border=True):
        st.markdown("**相關係數統計（數值特徵 vs 房屋總價_萬元）**")
        if len(filtered_df) >= 2:
            numeric_df = cast(pd.DataFrame, filtered_df[NUMERIC_FEATURES])
            label_series = cast(pd.Series, filtered_df[LABEL_COL])
            corr_series = (
                numeric_df
                .corrwith(label_series)
                .rename("與房屋總價相關係數")
                .reset_index()
                .rename(columns={"index": "特徵名稱 (X)"})
            )
            corr_series["相關方向"] = corr_series["與房屋總價相關係數"].apply(
                lambda v: "正相關" if v >= 0 else "負相關"
            )
            st.dataframe(
                corr_series,
                width="stretch",
                hide_index=True,
                column_config={
                    "與房屋總價相關係數": st.column_config.NumberColumn(format="%.3f"),
                },
                alt="數值特徵與房屋總價相關係數表",
            )
        else:
            st.caption("樣本數不足 2 筆，無法計算相關係數。")

with info_cols[1]:
    with st.container(border=True):
        st.markdown("**X / y 形狀與資料型態**")
        x_df = filtered_df[FEATURE_COLS]
        y_series = filtered_df[LABEL_COL]
        st.write(f"- 特徵矩陣 `X` 形狀：`{x_df.shape}`（樣本數 × 特徵數）")
        st.write(f"- 標籤向量 `y` 形狀：`{y_series.shape}`（樣本數）")
        dtype_df = pd.DataFrame(
            {
                "欄位名稱": FEATURE_COLS + [LABEL_COL],
                "角色": ["特徵 (X)"] * len(FEATURE_COLS) + ["標籤 (y)"],
                "資料型態": [str(raw_df[c].dtype) for c in FEATURE_COLS + [LABEL_COL]],
            }
        )
        st.dataframe(dtype_df, width="stretch", hide_index=True, alt="特徵與標籤資料型態表")

with st.container(border=True):
    st.markdown("**篩選後原始資料預覽**")
    st.dataframe(filtered_df, width="stretch", hide_index=True, alt="房產資料集預覽表")
