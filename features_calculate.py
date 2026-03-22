import pandas as pd
import numpy as np
import logging
from config import PROCESSED_DIR, FEATURES_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def compute_features():
    # 加载特征数据
    feat_df = pd.read_csv(f"{PROCESSED_DIR}/feat_data.csv")
    feat_df['datetime'] = pd.to_datetime(feat_df['datetime'])
    feat_df['date'] = pd.to_datetime(feat_df['date'])
    feat_df['hour'] = feat_df['datetime'].dt.hour

    # 用户基础统计
    def get_mode_hour(hour_series):
        if len(hour_series) == 0:
            return -1
        mode_vals = hour_series.mode()
        return mode_vals[0] if not mode_vals.empty else -1

    user_features = feat_df.groupby('user_id').agg(
        total_actions=('behavior', 'count'),
        total_pv=('behavior', lambda x: (x == 'pv').sum()),
        total_cart=('behavior', lambda x: (x == 'cart').sum()),
        total_fav=('behavior', lambda x: (x == 'fav').sum()),
        total_buy=('behavior', lambda x: (x == 'buy').sum()),
        unique_items=('item_id', 'nunique'),
        unique_categories=('category_id', 'nunique'),
        most_active_hour=('hour', get_mode_hour),
        active_days=('date', 'nunique')
    ).reset_index()

    # 衍生特征
    user_features['buy_to_pv_ratio'] = user_features['total_buy'] / (user_features['total_pv'] + 1)
    user_features['cart_to_pv_ratio'] = user_features['total_cart'] / (user_features['total_pv'] + 1)
    user_features['fav_to_pv_ratio'] = user_features['total_fav'] / (user_features['total_pv'] + 1)
    user_features['actions_per_buy'] = user_features['total_actions'] / (user_features['total_buy'] + 1)

    # 物品基础统计
    item_features = feat_df.groupby('item_id').agg(
        total_actions=('behavior', 'count'),
        total_pv=('behavior', lambda x: (x == 'pv').sum()),
        total_cart=('behavior', lambda x: (x == 'cart').sum()),
        total_fav=('behavior', lambda x: (x == 'fav').sum()),
        total_buy=('behavior', lambda x: (x == 'buy').sum()),
        unique_users=('user_id', 'nunique'),
        category_id=('category_id', 'first')
    ).reset_index()

    item_features['buy_to_pv_ratio'] = item_features['total_buy'] / (item_features['total_pv'] + 1)
    item_features['cart_to_pv_ratio'] = item_features['total_cart'] / (item_features['total_pv'] + 1)

    # 用户-类别交叉特征
    user_cat_stats = feat_df.groupby(['user_id', 'category_id']).agg(
        user_cat_pv=('behavior', lambda x: (x == 'pv').sum()),
        user_cat_cart=('behavior', lambda x: (x == 'cart').sum()),
        user_cat_fav=('behavior', lambda x: (x == 'fav').sum()),
        user_cat_buy=('behavior', lambda x: (x == 'buy').sum())
    ).reset_index()

    user_total_pv = user_features[['user_id', 'total_pv']]
    user_cat_stats = user_cat_stats.merge(user_total_pv, on='user_id', how='left')
    user_cat_stats['user_cat_pv_ratio'] = user_cat_stats['user_cat_pv'] / (user_cat_stats['total_pv'] + 1)
    user_cat_stats = user_cat_stats[['user_id', 'category_id', 'user_cat_pv', 'user_cat_pv_ratio']]
    user_cat_stats.to_csv(f"{FEATURES_DIR}/user_cat_stats.csv", index=False)

    # 时间窗口特征（最近1天、最近3天）
    feat_df = feat_df.sort_values(['user_id', 'datetime'])
    last_date_per_user = feat_df.groupby('user_id')['date'].max().reset_index()
    last_date_per_user.columns = ['user_id', 'last_date']
    feat_df = feat_df.merge(last_date_per_user, on='user_id', how='left')
    feat_df['days_diff'] = (feat_df['last_date'] - feat_df['date']).dt.days

    # 近1天
    df_last1 = feat_df[feat_df['days_diff'] == 0].groupby('user_id').agg(
        actions_last1d=('behavior', 'count'),
        pv_last1d=('behavior', lambda x: (x == 'pv').sum()),
        buy_last1d=('behavior', lambda x: (x == 'buy').sum()),
        cart_last1d=('behavior', lambda x: (x == 'cart').sum()),
        fav_last1d=('behavior', lambda x: (x == 'fav').sum())
    ).reset_index()

    # 近3天
    df_last3 = feat_df[feat_df['days_diff'] <= 2].groupby('user_id').agg(
        actions_last3d=('behavior', 'count'),
        pv_last3d=('behavior', lambda x: (x == 'pv').sum()),
        buy_last3d=('behavior', lambda x: (x == 'buy').sum()),
        cart_last3d=('behavior', lambda x: (x == 'cart').sum()),
        fav_last3d=('behavior', lambda x: (x == 'fav').sum())
    ).reset_index()

    user_window = df_last1.merge(df_last3, on='user_id', how='outer')

    # 合并所有用户特征
    user_features_all = user_features.merge(user_window, on='user_id', how='left')
    fill_cols = ['actions_last1d', 'pv_last1d', 'buy_last1d', 'cart_last1d', 'fav_last1d',
                 'actions_last3d', 'pv_last3d', 'buy_last3d', 'cart_last3d', 'fav_last3d']
    user_features_all[fill_cols] = user_features_all[fill_cols].fillna(0)

    user_features_all.to_csv(f"{FEATURES_DIR}/user_features.csv", index=False)
    item_features.to_csv(f"{FEATURES_DIR}/item_features.csv", index=False)

    logging.info("所有特征计算完成并保存。")

if __name__ == "__main__":
    compute_features()