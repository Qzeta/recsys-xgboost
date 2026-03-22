import pandas as pd
import logging
from config import PROCESSED_DIR, START_DENSE, END_DENSE, FEAT_START, FEAT_END, \
                   LABEL_START, LABEL_END, TRAIN_LABEL_END, VAL_LABEL_START, VAL_LABEL_END

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def split_time_windows():
    clean_path = f"{PROCESSED_DIR}/UserBehavior_clean.csv"
    df = pd.read_csv(clean_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date

    # 提取密集区间
    dense_mask = (df['date'] >= START_DENSE) & (df['date'] <= END_DENSE)
    dense = df[dense_mask].copy()
    logging.info(f"密集区间数据量: {len(dense)}")

    # 特征窗口
    feat_mask = (dense['date'] >= FEAT_START) & (dense['date'] <= FEAT_END)
    feat = dense[feat_mask]
    # 标签窗口
    label_mask = (dense['date'] >= LABEL_START) & (dense['date'] <= LABEL_END)
    label = dense[label_mask]

    # 划分训练/验证标签
    train_label_mask = (label['date'] >= LABEL_START) & (label['date'] <= TRAIN_LABEL_END)
    val_label_mask = (label['date'] >= VAL_LABEL_START) & (label['date'] <= VAL_LABEL_END)

    train_label = label[train_label_mask]
    val_label = label[val_label_mask]

    # 保存
    feat.to_csv(f"{PROCESSED_DIR}/feat_data.csv", index=False)
    train_label.to_csv(f"{PROCESSED_DIR}/label_train.csv", index=False)
    val_label.to_csv(f"{PROCESSED_DIR}/label_val.csv", index=False)

    logging.info(f"特征数据保存至: {PROCESSED_DIR}/feat_data.csv")
    logging.info(f"训练标签保存至: {PROCESSED_DIR}/label_train.csv")
    logging.info(f"验证标签保存至: {PROCESSED_DIR}/label_val.csv")

if __name__ == "__main__":
    split_time_windows()