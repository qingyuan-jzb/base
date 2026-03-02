import catboost
import pandas as pd
from catboost import Pool

from data_utils import load_test, get_cols

test_start_date, test_end_date = "2022-01-01", "2023-11-01"

# Load model
model = catboost.CatBoostRanker()
model_name = "catboost_model_2025-09-22 09:14:41.cbm"
model.load_model(model_name)
num_cols, cat_cols = get_cols("feature_names.json")

data_dir = "/mnt/NAS/sda/ShareFolder/all/lixuejian_234/alpha_data"

test_data = load_test(
    (test_start_date, test_end_date),
    data_dir=data_dir,
    features_list_name="feature_names.json",
)
# test 不需要分组
test_pool = Pool(
    data=test_data[num_cols + cat_cols],
    cat_features=cat_cols,
    feature_names=num_cols + cat_cols,
)
print("Data loaded, starting to predict...")
prediction = model.predict(test_pool)

test_data["prediction"] = prediction
test_data["StockID"] = test_data.index
prediction = -pd.pivot(
    test_data, columns=["date"], values=["prediction"], index="StockID"
)["prediction"]
save_path = "catboost_prediction.pk"
prediction.to_pickle(save_path)
print(f"Predict done, prediction saved to {save_path}")
