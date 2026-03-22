import pandas as pd
import logging
from config import PROCESSED_DIR, LOWER_TS, UPPER_TS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def clean_data():
    input_path = f"{PROCESSED_DIR}/UserBehavior_1percent.csv"
    output_path = f"{PROCESSED_DIR}/UserBehavior_clean.csv"

    logging.info(f"读取采样数据: {input_path}")
    df = pd.read_csv(input_path)

    # 过滤时间戳
    before = len(df)
    df = df[(df['ts'] >= LOWER_TS) & (df['ts'] <= UPPER_TS)].copy()
    after = len(df)
    logging.info(f"时间过滤后保留比例: {after/before*100:.2f}%")

    # 转换 datetime
    df['datetime'] = pd.to_datetime(df['ts'], unit='s')
    logging.info(f"时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")

    df.to_csv(output_path, index=False)
    logging.info(f"清洗后数据保存至: {output_path}")

if __name__ == "__main__":
    clean_data()