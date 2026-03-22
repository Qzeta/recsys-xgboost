import pandas as pd
import numpy as np
import logging
from config import PROCESSED_DIR, FEATURES_DIR, NEG_RATIO, RANDOM_STATE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_neg_samples(user_pos_items, user_id, all_items, neg_ratio):
    pos_items = set(user_pos_items[user_pos_items['user_id'] == user_id]['item_id'])
    candidate_items = set(all_items) - pos_items
    neg_count = min(len(pos_items) * neg_ratio, len(candidate_items))
    if neg_count == 0:
        return pd.DataFrame()
    neg_items = np.random.choice(list(candidate_items), size=neg_count, replace=False)
    return pd.DataFrame({'user_id': [user_id]*neg_count, 'item_id': neg_items, 'label': 0})

def build_samples(label_df, all_items, neg_ratio):
    pos = label_df[label_df['behavior'] == 'buy'][['user_id', 'item_id']].drop_duplicates()
    pos['label'] = 1

    user_ids = pos['user_id'].unique()
    neg_list = []
    for uid in user_ids:
        neg = generate_neg_samples(pos, uid, all_items, neg_ratio)
        if not neg.empty:
            neg_list.append(neg)

    neg = pd.concat(neg_list, ignore_index=True) if neg_list else pd.DataFrame(columns=['user_id','item_id','label'])
    samples = pd.concat([pos, neg], ignore_index=True)
    samples = samples.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return samples

def merge_features(samples, user_features, item_features, user_cat_stats):
    data = samples.merge(user_features, on='user_id', how='left')
    data = data.merge(item_features, on='item_id', how='left')
    data = data.merge(user_cat_stats, on=['user_id', 'category_id'], how='left')
    # 填充缺失
    data['user_cat_pv'] = data['user_cat_pv'].fillna(0)
    data['user_cat_pv_ratio'] = data['user_cat_pv_ratio'].fillna(0)
    item_feat_cols = ['total_actions', 'total_pv', 'total_cart', 'total_fav', 'total_buy',
                      'unique_users', 'buy_to_pv_ratio', 'cart_to_pv_ratio']
    for col in item_feat_cols:
        if col in data.columns:
            data[col] = data[col].fillna(0)
    return data

def main():
    # 加载数据
    feat_df = pd.read_csv(f"{PROCESSED_DIR}/feat_data.csv")
    all_items = feat_df['item_id'].unique()

    label_train = pd.read_csv(f"{PROCESSED_DIR}/label_train.csv")
    label_val = pd.read_csv(f"{PROCESSED_DIR}/label_val.csv")

    user_features = pd.read_csv(f"{FEATURES_DIR}/user_features.csv")
    item_features = pd.read_csv(f"{FEATURES_DIR}/item_features.csv")
    user_cat_stats = pd.read_csv(f"{FEATURES_DIR}/user_cat_stats.csv")

    # 生成训练样本
    train_samples = build_samples(label_train, all_items, NEG_RATIO)
    train_data = merge_features(train_samples, user_features, item_features, user_cat_stats)
    train_data.to_csv(f"{FEATURES_DIR}/train_samples_features.csv", index=False)

    # 验证样本
    val_samples = build_samples(label_val, all_items, NEG_RATIO)
    val_data = merge_features(val_samples, user_features, item_features, user_cat_stats)
    val_data.to_csv(f"{FEATURES_DIR}/val_samples_features.csv", index=False)

    logging.info("训练和验证样本生成完成。")

if __name__ == "__main__":
    main()