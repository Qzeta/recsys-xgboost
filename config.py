import os
from datetime import date

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH = os.path.join(BASE_DIR, 'data/raw/UserBehavior.csv')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data/processed')
FEATURES_DIR = os.path.join(BASE_DIR, 'data/features')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# 确保目录存在
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 采样比例
SAMPLE_FRAC = 0.01
RANDOM_STATE = 42

# 时间戳范围（2017-08 ~ 2018-02 有效范围）
LOWER_TS = 1500000000
UPPER_TS = 1520000000

# 密集区间（根据数据分析得到）
START_DENSE = date(2017, 11, 24)
END_DENSE = date(2017, 12, 3)
FEAT_START = date(2017, 11, 24)
FEAT_END = date(2017, 11, 30)
LABEL_START = date(2017, 12, 1)
LABEL_END = date(2017, 12, 3)

# 训练标签截止日期（12月1日-12月2日）
TRAIN_LABEL_END = date(2017, 12, 2)
# 验证标签区间（12月3日）
VAL_LABEL_START = date(2017, 12, 3)
VAL_LABEL_END = date(2017, 12, 3)

# 模型参数
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'eval_metric': 'auc',
    'early_stopping_rounds': 10,
    'use_label_encoder': False
}

# 负采样比例
NEG_RATIO = 1

# 评估指标（此处仅为示例，实际在 evaluate.py 中实现）
EVAL_METRICS = ['auc', 'precision@5', 'recall@5', 'f1@5']

# ItemCF 参数
ITEMCF_TOP_K_ITEMS = 100
ITEMCF_TOP_K_SIMILAR = 20