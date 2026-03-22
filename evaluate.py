# evaluate.py
import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.metrics import roc_auc_score
from collections import defaultdict
from config import FEATURES_DIR, MODELS_DIR, PROCESSED_DIR
from itemcf_baseline import build_similarity_matrix, get_user_candidates

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def precision_recall_at_k(y_true, y_pred, k=5, user_id_col='user_id'):
    """
    计算每个用户的 Precision@K 和 Recall@K
    y_true: DataFrame 包含 user_id, item_id, label (0/1)
    y_pred: DataFrame 包含 user_id, item_id, score (预测概率)
    k: 截断数量
    返回平均 precision, recall, f1
    """
    # 合并真实标签和预测分数
    merged = y_pred.merge(y_true, on=['user_id', 'item_id'], how='left')
    merged['label'] = merged['label'].fillna(0).astype(int)

    # 对每个用户按分数排序，取 top-k
    merged = merged.sort_values(['user_id', 'score'], ascending=[True, False])
    topk = merged.groupby('user_id').head(k)

    # 计算每个用户的命中数
    hits = topk.groupby('user_id')['label'].sum()
    # 每个用户的正样本总数
    pos_counts = merged.groupby('user_id')['label'].sum()

    # 合并
    stats = pd.DataFrame({'hits': hits, 'pos': pos_counts}).fillna(0)
    stats['precision'] = stats['hits'] / k
    stats['recall'] = stats['hits'] / stats['pos'].replace(0, 1)  # 若pos=0，recall=0（无正样本）
    stats['recall'] = stats['recall'].where(stats['pos'] > 0, 0)
    stats['f1'] = 2 * stats['precision'] * stats['recall'] / (stats['precision'] + stats['recall'] + 1e-8)

    return stats['precision'].mean(), stats['recall'].mean(), stats['f1'].mean()

def evaluate_xgboost():
    # 加载验证集特征数据（包含每个用户-物品对及标签）
    val_data = pd.read_csv(f"{FEATURES_DIR}/val_samples_features.csv")
    feature_cols = [col for col in val_data.columns if col not in ['user_id', 'item_id', 'label']]
    X_val = val_data[feature_cols]
    y_val = val_data['label']

    # 加载模型
    model = joblib.load(f"{MODELS_DIR}/xgb_rank_model.pkl")
    y_pred = model.predict_proba(X_val)[:, 1]

    # AUC
    auc = roc_auc_score(y_val, y_pred)
    logging.info(f"XGBoost - AUC: {auc:.4f}")

    # 构造预测结果 DataFrame
    pred_df = val_data[['user_id', 'item_id']].copy()
    pred_df['score'] = y_pred
    true_df = val_data[['user_id', 'item_id', 'label']].copy()

    # 计算 Precision@5, Recall@5, F1@5
    prec, rec, f1 = precision_recall_at_k(true_df, pred_df, k=5)
    logging.info(f"XGBoost - Precision@5: {prec:.4f}, Recall@5: {rec:.4f}, F1@5: {f1:.4f}")

def evaluate_itemcf():
    # 加载特征数据（用于构建相似度）
    feat_df = pd.read_csv(f"{PROCESSED_DIR}/feat_data.csv")
    # 加载验证标签（正样本）
    label_val = pd.read_csv(f"{PROCESSED_DIR}/label_val.csv")

    # 构建物品相似度矩阵
    similarity, user2idx, item2idx, items = build_similarity_matrix(feat_df)
    # 构建用户-物品交互矩阵（用于获取用户历史物品）
    # 需要交互矩阵，可以在 build_similarity_matrix 中返回，或重新构建
    from scipy.sparse import csr_matrix
    # 为了简单，我们直接重新构建一个交互矩阵（基于原始权重）
    df = feat_df.copy()
    df['weight'] = df['behavior'].map({'pv':1, 'fav':2, 'cart':3, 'buy':4}).fillna(1)
    rows = df['user_id'].map(user2idx).values
    cols = df['item_id'].map(item2idx).values
    data = df['weight'].values
    interaction = csr_matrix((data, (rows, cols)), shape=(len(user2idx), len(items)))

    # 获取验证集中所有用户（在标签窗口中有购买行为的用户）
    users = label_val[label_val['behavior'] == 'buy']['user_id'].unique()
    # 对于每个用户，生成推荐候选
    user_recs = {}
    for uid in users:
        cands = get_user_candidates(uid, similarity, user2idx, item2idx, items, interaction,
                                    top_k_similar=20, top_k_items=100)
        user_recs[uid] = cands

    # 评估：对于每个用户，计算推荐的 top-5 中命中购买物品的比例
    # 构建真实购买集合
    true_buy = label_val[label_val['behavior'] == 'buy'][['user_id', 'item_id']].drop_duplicates()
    true_buy = true_buy.groupby('user_id')['item_id'].apply(set).to_dict()

    prec_list, rec_list = [], []
    for uid in users:
        rec_items = user_recs.get(uid, [])
        if not rec_items:
            continue
        hits = sum(1 for i in rec_items[:5] if i in true_buy.get(uid, set()))
        prec = hits / 5
        recall = hits / len(true_buy.get(uid, set())) if len(true_buy.get(uid, set())) > 0 else 0
        prec_list.append(prec)
        rec_list.append(recall)
    avg_prec = np.mean(prec_list) if prec_list else 0
    avg_rec = np.mean(rec_list) if rec_list else 0
    f1 = 2 * avg_prec * avg_rec / (avg_prec + avg_rec + 1e-8)
    logging.info(f"ItemCF - Precision@5: {avg_prec:.4f}, Recall@5: {avg_rec:.4f}, F1@5: {f1:.4f}")

if __name__ == "__main__":
    evaluate_xgboost()
    evaluate_itemcf()