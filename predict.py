# predict.py
import pandas as pd
import joblib
import argparse
import logging
import sys
from config import FEATURES_DIR, MODELS_DIR, PROCESSED_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_artifacts():
    """加载所有需要的特征文件和模型，失败时抛出详细异常"""
    try:
        # 1. 加载特征列名
        try:
            feature_cols = pd.read_csv(f"{FEATURES_DIR}/feature_columns.csv", header=None)[0].tolist()
            logging.info(f"加载特征列 {len(feature_cols)} 个")
        except FileNotFoundError:
            # 如果没有保存，则从训练数据中读取（可能需要较长时间）
            logging.warning("未找到 feature_columns.csv，尝试从训练数据中读取")
            train_data = pd.read_csv(f"{FEATURES_DIR}/train_samples_features.csv", nrows=0)
            feature_cols = [col for col in train_data.columns if col not in ['user_id', 'item_id', 'label']]
            # 保存一份供下次使用
            pd.Series(feature_cols).to_csv(f"{FEATURES_DIR}/feature_columns.csv", index=False, header=False)
            logging.info("已保存特征列名至 feature_columns.csv")

        # 2. 加载用户特征、物品特征、用户-类目统计
        user_features = pd.read_csv(f"{FEATURES_DIR}/user_features.csv")
        item_features = pd.read_csv(f"{FEATURES_DIR}/item_features.csv")
        user_cat_stats = pd.read_csv(f"{FEATURES_DIR}/user_cat_stats.csv")

        # 3. 加载模型
        model = joblib.load(f"{MODELS_DIR}/xgb_rank_model.pkl")
        logging.info("模型加载成功")

        return user_features, item_features, user_cat_stats, model, feature_cols

    except Exception as e:
        logging.error(f"加载必要文件失败: {e}", exc_info=True)
        raise

def predict(user_id, top_n=10):
    try:
        user_features, item_features, user_cat_stats, model, feature_cols = load_artifacts()
    except Exception as e:
        logging.error("预测失败：无法加载模型或特征")
        return []

    # 获取用户交互过的物品
    try:
        feat_df = pd.read_csv(f"{PROCESSED_DIR}/feat_data.csv")
        all_items = feat_df['item_id'].unique()
        interacted = feat_df[feat_df['user_id'] == user_id]['item_id'].unique()
    except Exception as e:
        logging.error(f"读取特征数据失败: {e}")
        return []

    candidate_items = [i for i in all_items if i not in interacted]
    if not candidate_items:
        logging.warning(f"用户 {user_id} 没有候选物品")
        return []

    # 为每个候选物品构造特征行
    rows = []
    for item_id in candidate_items[:500]:  # 限制候选数量
        row = {'user_id': user_id, 'item_id': item_id}
        rows.append(row)
    samples = pd.DataFrame(rows)

    # 合并特征
    samples = samples.merge(user_features, on='user_id', how='left')
    samples = samples.merge(item_features, on='item_id', how='left')
    samples = samples.merge(user_cat_stats, on=['user_id', 'category_id'], how='left')

    # 填充缺失值
    samples['user_cat_pv'] = samples['user_cat_pv'].fillna(0)
    samples['user_cat_pv_ratio'] = samples['user_cat_pv_ratio'].fillna(0)
    item_feat_cols = ['total_actions', 'total_pv', 'total_cart', 'total_fav', 'total_buy',
                      'unique_users', 'buy_to_pv_ratio', 'cart_to_pv_ratio']
    for col in item_feat_cols:
        if col in samples.columns:
            samples[col] = samples[col].fillna(0)

    # 确保特征列与训练时一致
    missing_cols = set(feature_cols) - set(samples.columns)
    if missing_cols:
        logging.error(f"缺少特征列: {missing_cols}")
        return []
    X = samples[feature_cols]

    # 预测
    scores = model.predict_proba(X)[:, 1]

    samples['score'] = scores
    top_items = samples.sort_values('score', ascending=False).head(top_n)['item_id'].tolist()
    return top_items

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--user_id', type=int, required=True, help='用户ID')
    parser.add_argument('--top_n', type=int, default=10, help='推荐数量')
    args = parser.parse_args()
    recs = predict(args.user_id, args.top_n)
    print(f"为用户 {args.user_id} 推荐的商品ID: {recs}")