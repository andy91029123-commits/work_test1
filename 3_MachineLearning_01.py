"""以站點當日統計特徵估算該站當日營收。

注意：這是使用同日已知租借統計的估算，不是營業開始前的未來營收預測。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# 所有輸入與輸出檔都放在此 Python 程式所在資料夾。
DATA_FILE = "租車站每日租借統計_扣除特殊站_補齊日期與假日.csv"
OUTPUT_FILE = "每日營收_模型預測結果.csv"

# 僅使用使用者指定的五項特徵；不把營收組成欄位放入特徵，以免直接洩漏答案。
FEATURE_COLUMNS = [
    "租借時數合計",
    "出借次數合計",
    "車種分數",
    "路線分數",
    "假日",
]
TARGET_COLUMN = "每日營收"
DATE_COLUMN = "租車日期"
STATION_COLUMN = "租車站"
TEST_DATE_RATIO = 0.2


def load_data(csv_path: Path) -> pd.DataFrame:
    """讀取資料並檢查欄位、日期、數值與站點日期唯一性。"""
    # 目標檔為 Big5/CP950 編碼，讓中文欄位名稱能正確讀取。
    data = pd.read_csv(csv_path, encoding="cp950")

    required_columns = [
        DATE_COLUMN,
        STATION_COLUMN,
        *FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(missing_columns)}")

    # 日期轉換失敗時直接報錯，避免錯誤資料被當成有效日期使用。
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN], errors="raise")

    # 明確轉為數值；若有非數字內容，errors='raise' 會指出資料問題。
    numeric_columns = [*FEATURE_COLUMNS, TARGET_COLUMN]
    data[numeric_columns] = data[numeric_columns].apply(
        pd.to_numeric, errors="raise"
    )
    if data[required_columns].isna().any().any():
        raise ValueError("必要欄位含有空值，請先清理 CSV 後再訓練。")

    # 同一站同一天應只有一筆統計，重複資料會造成評估結果失真。
    duplicate_rows = data.duplicated([STATION_COLUMN, DATE_COLUMN])
    if duplicate_rows.any():
        raise ValueError(
            f"發現 {int(duplicate_rows.sum())} 筆重複的站點與日期資料。"
        )

    # 假日欄位應為二元值，避免將錯誤編碼當成連續數值特徵。
    if not data["假日"].isin([0, 1]).all():
        raise ValueError("「假日」欄位只能包含 0 或 1。")

    if (data[TARGET_COLUMN] < 0).any():
        raise ValueError("「每日營收」不可為負值，請先確認 CSV 資料。")

    return data.sort_values([DATE_COLUMN, STATION_COLUMN]).reset_index(drop=True)


def split_by_date(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """依日期先後切分資料，確保同一天所有站點只會落在同一資料集。"""
    dates = data[DATE_COLUMN].drop_duplicates().sort_values().to_numpy()
    if len(dates) < 2:
        raise ValueError("至少需要兩個不同日期，才能進行訓練與測試切分。")

    # 保留前 80% 日期訓練，最後 20% 日期測試；不隨機打散時間序列。
    split_index = int(len(dates) * (1 - TEST_DATE_RATIO))
    if split_index <= 0 or split_index >= len(dates):
        raise ValueError("資料日期數不足，無法依設定比例切分訓練與測試集。")

    test_start_date = pd.Timestamp(dates[split_index])
    train_data = data[data[DATE_COLUMN] < test_start_date].copy()
    test_data = data[data[DATE_COLUMN] >= test_start_date].copy()
    return train_data, test_data, test_start_date


def evaluate_model(
    name: str,
    model: LinearRegression | HistGradientBoostingRegressor,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> tuple[dict[str, float | str], dict[str, float | str], np.ndarray]:
    """訓練模型並分別回傳訓練集、測試集指標與測試集預測值。"""
    model.fit(train_data[FEATURE_COLUMNS], train_data[TARGET_COLUMN])

    # 營收不會小於零；將模型可能產生的負預測限制在合理範圍。
    train_predictions = np.maximum(
        model.predict(train_data[FEATURE_COLUMNS]), 0
    )
    test_predictions = np.maximum(
        model.predict(test_data[FEATURE_COLUMNS]), 0
    )

    train_metrics: dict[str, float | str] = {
        "模型": name,
        "MAE": float(
            mean_absolute_error(train_data[TARGET_COLUMN], train_predictions)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    train_data[TARGET_COLUMN], train_predictions
                )
            )
        ),
        "R2": float(r2_score(train_data[TARGET_COLUMN], train_predictions)),
    }
    test_metrics: dict[str, float | str] = {
        "模型": name,
        "MAE": float(
            mean_absolute_error(test_data[TARGET_COLUMN], test_predictions)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(test_data[TARGET_COLUMN], test_predictions)
            )
        ),
        "R2": float(r2_score(test_data[TARGET_COLUMN], test_predictions)),
    }
    return train_metrics, test_metrics, test_predictions


def main() -> None:
    """載入資料、比較模型，並輸出測試期間的實際值與預測值。"""
    folder = Path(__file__).resolve().parent
    csv_path = folder / DATA_FILE
    output_path = folder / OUTPUT_FILE

    if not csv_path.exists():
        raise FileNotFoundError(f"找不到目標 CSV：{csv_path}")

    data = load_data(csv_path)
    train_data, test_data, test_start_date = split_by_date(data)

    # 比較線性模型與梯度提升模型；兩者使用完全相同的訓練與測試日期。
    models = [
        ("線性迴歸", LinearRegression()),
        (
            "梯度提升",
            HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                random_state=0,
            ),
        ),
    ]

    train_metrics_rows: list[dict[str, float | str]] = []
    test_metrics_rows: list[dict[str, float | str]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for model_name, model in models:
        train_metrics, test_metrics, predictions = evaluate_model(
            model_name, model, train_data, test_data
        )
        train_metrics_rows.append(train_metrics)
        test_metrics_rows.append(test_metrics)
        predictions_by_model[model_name] = predictions

    # 測試集的每一列都保留站點、日期與假日，方便逐筆核對模型結果。
    results = test_data[
        [STATION_COLUMN, DATE_COLUMN, "假日", TARGET_COLUMN]
    ].rename(columns={TARGET_COLUMN: "實際每日營收"})
    for model_name, predictions in predictions_by_model.items():
        results[f"{model_name}預測營收"] = predictions

    print(f"資料筆數：{len(data):,}")
    print(
        f"訓練筆數：{len(train_data):,}"
        f"（截至 {train_data[DATE_COLUMN].max():%Y-%m-%d}）"
    )
    print(
        f"測試筆數：{len(test_data):,}"
        f"（自 {test_start_date:%Y-%m-%d} 起）"
    )
    print("\n測試集評估結果（營收單位與 CSV 相同）：")
    print(pd.DataFrame(test_metrics_rows).to_string(index=False, float_format="%.2f"))
    print("\n訓練集評估結果（訓練資料內評估，通常較樂觀）：")
    print(pd.DataFrame(train_metrics_rows).to_string(index=False, float_format="%.2f"))

    # UTF-8 BOM 可讓 Excel 正確顯示中文欄位名稱。
    results.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n逐筆預測結果已儲存至：{output_path}")


if __name__ == "__main__":
    main()
