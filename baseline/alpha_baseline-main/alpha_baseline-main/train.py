from datetime import datetime

import catboost
from catboost import Pool

from data_utils import load_train, get_cols

data_dir = "/mnt/NAS/sda/ShareFolder/all/lixuejian_234/alpha_data"
train_start_date, train_end_date = "2011-01-01", "2020-12-31"
valid_start_date, valid_end_date = "2021-01-01", "2021-12-31"
label_name = "label_twap60_5_quantile_normal.pk"
device = "-1"

num_cols, cat_cols = get_cols("feature_names.json")
train_data = load_train(
    (train_start_date, train_end_date),
    data_dir=data_dir,
    label_name=label_name,
    features_list_name="feature_names.json",
)

valid_data = load_train(
    (valid_start_date, valid_end_date),
    data_dir=data_dir,
    label_name=label_name,
    features_list_name="feature_names.json",
)

catboost_ranker_params = {
    "iterations": 1000,
    "learning_rate": 0.05,
    "early_stopping_rounds": 150,
    "depth": 5,
    "verbose": True,
    "task_type": (
        "GPU" if int(device) >= 0 else "CPU"
    ),  # GPU 需要对数据采样，不能一天所有股票输入
    "devices": device,
    "custom_metric": [],
    "eval_metric": "AverageGain:top=100",
    "random_seed": 3401,
    "thread_count": 256,
    "colsample_bylevel": 1,
    "use_best_model": True,
}

model = catboost.CatBoostRanker(**catboost_ranker_params)
train_pool = Pool(
    data=train_data[num_cols + cat_cols],
    label=train_data["label"],
    group_id=train_data["date"],
    cat_features=cat_cols,
    feature_names=num_cols + cat_cols,
)
valid_pool = Pool(
    data=valid_data[num_cols + cat_cols],
    label=valid_data["label"],
    group_id=valid_data["date"],
    cat_features=cat_cols,
    feature_names=num_cols + cat_cols,
)

model.fit(train_pool, eval_set=valid_pool, verbose=catboost_ranker_params["verbose"])

time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
model.save_model(f"catboost_model_{time}.cbm")
