import json
import os
from typing import Tuple

import pandas as pd
from pandas.core.dtypes.common import is_string_dtype, is_numeric_dtype
from tqdm import tqdm


def read(
    dates: Tuple[str, str], data_dir: str, num_cols=None, cat_cols=None
) -> pd.DataFrame:
    """读对应日期的数据"""
    files = sorted(
        [os.path.join(data_dir, f) for f in os.listdir(data_dir) if "label" not in f]
    )
    files = list(
        filter(lambda x: dates[0] <= os.path.basename(x)[:-3] <= dates[1], files)
    )
    data = []
    for f in tqdm(files):
        data_day = pd.read_pickle(f)
        data_day["date"] = os.path.basename(f)[:-3]
        if num_cols is not None:
            data_day = data_day.dropna(subset=num_cols, how="all")
            data_day[num_cols] = data_day[num_cols].fillna(0)
        if cat_cols is not None:
            for col in cat_cols:
                if data_day[col].isna().any():
                    if is_string_dtype(data_day[col]):
                        data_day[col] = data_day[col].fillna("None")
                    if is_numeric_dtype(data_day[col]):
                        data_day[col] = data_day[col].fillna(-1)
                        data_day[col] = data_day[col].astype("int32")
                data_day[col] = data_day[col].astype("string")
        data.append(data_day)
    data = pd.concat(data)
    return data


def get_cols(features_list_name: str = None) -> Tuple[list, list]:
    with open(features_list_name, "r") as f:
        names = f.read()
    names = json.loads(names)
    return names["numerical"], names["categorical"]


def read_label(data_dir: str, label_name: str = None) -> pd.DataFrame:
    label = pd.read_pickle(os.path.join(data_dir, label_name))
    label = label.dropna(how="all", axis=1)
    label_melted = pd.melt(
        label, var_name="date", value_name="label", ignore_index=False
    )
    label_melted["StockID"] = label_melted.index
    return label_melted


def load_train(
    train_dates,
    data_dir="data",
    num_cols=None,
    cat_cols=None,
    label_name=None,
    features_list_name: str = None,
    is_valid=False,
) -> pd.DataFrame:
    """加载训练数据，有 label"""
    print(f'loading {"valid" if is_valid else "train"} data from {data_dir}')
    if num_cols is None or cat_cols is None:
        num_cols, cat_cols = get_cols(features_list_name)
    train = read(train_dates, data_dir, num_cols, cat_cols)
    label = read_label(data_dir, label_name=label_name)
    print("merging train features and label")
    train["StockID"] = train.index
    train = train.merge(label, on=["StockID", "date"], how="inner").dropna(
        subset=["label"]
    )
    print("train data loaded")
    return train


def load_test(
    test_dates,
    data_dir="data",
    num_cols=None,
    cat_cols=None,
    features_list_name: str = None,
) -> pd.DataFrame:
    """加载测试数据，无 label"""
    print(f"loading test data from {data_dir}")
    if num_cols is None or cat_cols is None:
        num_cols, cat_cols = get_cols(features_list_name)
    else:
        num_cols, cat_cols = list(num_cols), list(cat_cols)  # 转为 list
    data = read(test_dates, data_dir, num_cols, cat_cols)
    return data


if __name__ == "__main__":
    print(get_cols("feature_names.json"))
    print(read_label("./data", "label_twap60_5_quantile_normal.pk"))
    print(
        load_train(
            ("2020-10-01", "2020-12-31"),
            features_list_name="feature_names.json",
            label_name="label_twap60_5_quantile_normal.pk",
        )
    )
    print(
        load_test(("2011-01-01", "2020-12-31"), features_list_name="feature_names.json")
    )
