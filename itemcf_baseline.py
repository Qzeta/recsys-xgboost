# itemcf_baseline.py
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, lil_matrix

def build_similarity_matrix(interaction_df, behavior_weight={'pv':1, 'fav':2, 'cart':3, 'buy':4}):
    """
    构建物品-物品相似度矩阵（基于用户行为加权）
    :param interaction_df: DataFrame 包含 user_id, item_id, behavior, 可包含权重
    :param behavior_weight: 各行为的权重，默认点击1，收藏2，加购3，购买4
    :return: similarity (csr_matrix), user2idx (dict), items (list), item2idx (dict)
    """
    # 行为加权
    df = interaction_df.copy()
    df['weight'] = df['behavior'].map(behavior_weight).fillna(1)  # 未知行为默认1

    users = df['user_id'].unique()
    items = df['item_id'].unique()
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {i: j for j, i in enumerate(items)}

    rows = df['user_id'].map(user2idx).values
    cols = df['item_id'].map(item2idx).values
    data = df['weight'].values

    interaction = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))

    # 计算物品共现矩阵（加权）
    item_item = interaction.T.dot(interaction)  # 稀疏矩阵乘法

    # 归一化：使用物品的加权度
    item_norms = np.sqrt(interaction.sum(axis=0).A1)  # 每个物品的加权总次数开方

    # 转换为 coo 格式进行归一化
    item_item_coo = item_item.tocoo()
    row = item_item_coo.row
    col = item_item_coo.col
    data = item_item_coo.data
    # 避免除零
    norm = item_norms[row] * item_norms[col]
    norm[norm == 0] = 1e-10
    data_norm = data / norm
    similarity = csr_matrix((data_norm, (row, col)), shape=item_item.shape)

    return similarity, user2idx, item2idx, items

def get_user_candidates(user_id, similarity, user2idx, item2idx, items, interaction_matrix, top_k_similar=20, top_k_items=100):
    """
    为用户生成候选物品（基于用户历史交互物品的相似物品）
    :param user_id: 用户ID
    :param similarity: 物品相似度矩阵 (csr_matrix)
    :param user2idx: 用户映射字典
    :param item2idx: 物品映射字典
    :param items: 物品列表
    :param interaction_matrix: 用户-物品交互矩阵 (csr_matrix)，用于获取用户交互过的物品
    :param top_k_similar: 每个历史物品取多少个相似物品
    :param top_k_items: 最终返回多少个候选物品
    :return: 候选物品ID列表
    """
    if user_id not in user2idx:
        return []
    user_idx = user2idx[user_id]
    # 获取用户交互过的物品索引
    interacted = interaction_matrix[user_idx].nonzero()[1]  # 列索引
    if len(interacted) == 0:
        return []

    candidate_scores = {}
    for item_idx in interacted:
        # 获取该物品的相似物品
        sim_row = similarity[item_idx].tocoo()
        if sim_row.nnz == 0:
            continue
        # 按相似度排序取前 top_k_similar
        # 将相似物品按分值排序
        sim_indices = np.argsort(sim_row.data)[-top_k_similar:]  # 取最大的几个
        for idx in sim_indices:
            cand_idx = sim_row.col[idx]
            sim_score = sim_row.data[idx]
            if cand_idx != item_idx:  # 排除自身
                candidate_scores[cand_idx] = candidate_scores.get(cand_idx, 0) + sim_score

    # 按得分排序取前 top_k_items
    sorted_cands = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_k_items]
    cand_item_ids = [items[idx] for idx, _ in sorted_cands]
    return cand_item_ids