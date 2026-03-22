import pandas as pd
import logging
from config import RAW_DATA_PATH, PROCESSED_DIR, SAMPLE_FRAC, RANDOM_STATE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def sample_data():
    column_names = ['user_id', 'item_id', 'category_id', 'behavior', 'ts']
    logging.info(f"读取原始数据: {RAW_DATA_PATH}")
    user_behavior = pd.read_csv(RAW_DATA_PATH, header=None, names=column_names)

    logging.info(f"原始数据总行数: {len(user_behavior)}")
    user_behavior_sample = user_behavior.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE)
    logging.info(f"采样后数据行数: {len(user_behavior_sample)}")

    sampled_path = f"{PROCESSED_DIR}/UserBehavior_{int(SAMPLE_FRAC*100)}percent.csv"
    user_behavior_sample.to_csv(sampled_path, index=False)
    logging.info(f"采样数据已保存至: {sampled_path}")

if __name__ == "__main__":
    sample_data()