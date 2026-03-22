import pandas as pd
import xgboost as xgb
import joblib
import logging
from sklearn.model_selection import train_test_split
from config import FEATURES_DIR, MODELS_DIR, XGB_PARAMS, RANDOM_STATE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_xgboost():
    train_data = pd.read_csv(f"{FEATURES_DIR}/train_samples_features.csv")
    feature_cols = [col for col in train_data.columns if col not in ['user_id', 'item_id', 'label']]
    X = train_data[feature_cols]
    y = train_data['label']

    # 划分训练/验证（内部）
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)

    # 保存模型
    model_path = f"{MODELS_DIR}/xgb_rank_model.pkl"
    joblib.dump(model, model_path)
    logging.info(f"模型已保存至 {model_path}")

if __name__ == "__main__":
    train_xgboost()