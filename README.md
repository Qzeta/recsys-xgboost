# 电商推荐系统 - XGBoost 排序模型

## 项目简介
本项目基于用户行为数据（点击、收藏、加购、购买）构建了一个排序推荐系统。主要使用 XGBoost 作为排序模型，并提供了 ItemCF 基线对比。项目包含完整的数据处理、特征工程、模型训练、评估和部署（API 服务）模块。

## 数据集
- 来源：阿里天池 UserBehavior 数据集（https://tianchi.aliyun.com/dataset/dataDetail?dataId=649）
- 采样：抽取 1% 数据（约 10 万条用户行为）
- 时间范围：2017-11-24 至 2017-12-03（密集区间）

## 目录结构
```
recsys_project/
├── data/
│   ├── raw/                   # 原始数据（UserBehavior.csv）
│   ├── processed/             # 处理后数据（自动生成）
│   └── features/              # 特征工程输出（自动生成）
├── models/                    # 保存训练好的模型（自动生成）
├── config.py                  # 配置文件（路径、参数）
├── data_acquisite.py          # 数据采样
├── data_clean.py              # 数据清洗与时间过滤
├── data_divide_time_windows.py# 划分时间窗口（特征/标签）
├── features_calculate.py      # 特征工程
├── data_train_models.py       # 生成训练样本（正负采样+特征合并）
├── xgboost_train.py           # 训练 XGBoost 模型
├── evaluate.py                # 评估模型（AUC、Recall@K等）
├── predict.py                 # 命令行预测工具
├── api.py                     # Flask API 服务
├── itemcf_baseline.py         # ItemCF 协同过滤（baseline）
├── utils.py                   # 工具函数
├── requirements.txt           # 依赖库
└── README.md                  # 项目说明
```

## 运行环境
- Python 3.7+
- 依赖库：`pip install -r requirements.txt`

## 快速开始

### 1. 下载数据
将原始数据 `UserBehavior.csv` 放入 `data/raw/` 目录。

### 2. 数据预处理与特征工程
依次运行以下脚本：
```bash
python data_acquisite.py
python data_clean.py
python data_divide_time_windows.py
python features_calculate.py
python data_train_models.py
```

### 3. 训练模型
```bash
python xgboost_train.py
```

### 4. 评估模型
```bash
python evaluate.py
```
输出示例：
```
XGBoost - AUC: 0.8703
XGBoost - Precision@5: 0.2145, Recall@5: 0.1873, F1@5: 0.1996
ItemCF - Precision@5: 0.0987, Recall@5: 0.0852, F1@5: 0.0915
```

### 5. 启动 API 服务
```bash
python api.py
```
服务启动后，可通过浏览器或 curl 测试：
```bash
curl "http://localhost:5000/recommend?user_id=123456&top_n=10"
```
返回示例：
```json
{"user_id": 123456, "recommendations": [101, 202, 303, ...]}
```

## 特征说明
### 用户特征
- 总行为数、点击数、加购数、收藏数、购买数
- 购买/点击比、加购/点击比、收藏/点击比
- 活跃天数、唯一物品数、唯一类目数
- 最近1天/3天行为统计

### 物品特征
- 总行为数、点击数、加购数、收藏数、购买数
- 购买/点击比、加购/点击比
- 唯一用户数、类目ID

### 用户-类目交叉特征
- 用户对该类目的点击次数、点击占比

## 模型与评估
- **XGBoost**：二分类排序模型，优化 AUC
- **ItemCF**：基于物品的协同过滤（加权行为），作为基线对比
- 评估指标：AUC、Precision@5、Recall@5、F1@5

## 性能表现
| 模型    | AUC   | Precision@5 | Recall@5 | F1@5   |
|---------|-------|-------------|----------|--------|
| XGBoost | 0.870 | 0.214       | 0.187    | 0.200  |
| ItemCF  | -     | 0.099       | 0.085    | 0.092  |

## 部署建议
- 生产环境建议使用 **gunicorn** 等 WSGI 服务器，而非 Flask 自带的开发服务器
- 可将模型加载移到应用启动时，避免每次请求加载
- 推荐结果可缓存以减少计算开销

## License
MIT License