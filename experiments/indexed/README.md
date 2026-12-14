# 全目录搜索、推荐与反馈

## 复现与切换

从 AisleAI 根目录运行。索引使用 SQLite FTS5，原始目录按行读取，商品资料与检索字段分表存储。评价快照由 DuckDB 生成。已有 reviews.parquet 时可直接构建索引。

```powershell
. ./scripts/activate-dev.ps1
uv pip install -e './AisleRank[dev,experiments]'
python -m aislerank.evaluation.snapshot
python -m aislerank.data.index --reviews data/processed/v4/reviews.parquet
python -m aislerank.evaluation.catalog_live data/processed/v4/catalog-v2.db
python -m aislerank.evaluation.neighbor_holdout data/processed/v4/catalog-v2.db data/processed/v4/reviews.parquet
```

本机 AisleRank/.env 已选择以下配置。服务从 AisleRank 目录启动。换版时给构建命令传入新的 --output 路径，核对报告后切换路径、更新 RANK_RELEASE 并重启。回退时选择上一份同格式快照，或设置 RANK_ENGINE=hybrid 复用原有样本路径。构建阶段先写临时文件，校验成功后替换目标。

```dotenv
RANK_ENGINE=indexed
RANK_INDEX_PATH=../data/processed/v4/catalog-v2.db
```

## 在线处理

1. 解析中英文查询、品牌型号和必选属性。已识别的商品族按标题关系取本体或配件候选，修饰词通过 BM25 补充分数。其他查询按分词后的交集检索标题和前 1,800 个字符的商品特征、描述，标题字段权重 6。硬属性证据扫描完整标题、特征和描述。
2. 按来源行执行属性、预算、币种和最低评分过滤。420,510 条记录中 149,308 条有价格，币种字段均为空，指定币种的硬预算或价格排序返回空结果。需在数据源确认币种后重新构建。
3. 相关性粗排综合词面覆盖、BM25、平滑评分和评价量。前 300 条用标题完整匹配、词项覆盖与精度、类目证据和口碑重排，相同标题后移。价格和评分排序独立执行。先限制每个父商品的展示数，再分页，近期兴趣只调整当前页顺序。候选缓存跨访客共享，个性化结果独立计算。
4. 详情按父商品、来源文件和行号定位。推荐聚合最近六个交互种子的内容邻居与共现邻居，排除近期交互商品，再按评价量补齐。四五星评价按用户和商品去重，每人取最近 30 个不同父商品。至少两名共同用户的边按余弦相似度和共现次数平滑，每个种子最多保留 30 条。在线快照含 221,647 条有向边，覆盖 36,424 个种子。多兴趣实验按最多四个种子轮转。
5. indexed 默认使用本地索引与规则精排。[全目录候选服务](full-catalog.md) 支持 BGE、多语言模型、TF-IDF、双塔、LambdaMART 和 Cross-Encoder。

## 验收

[搜索回放](catalog-live.json) 对照同目录纯 BM25 和最终列表，保存每个查询的候选数、前十 ID 和首位标题。15 个中文查询使用同一 FastAPI TestClient，各执行四次。首次请求 P50/P95 为 59.76/152.68 ms，后三次为 3.50/6.89 ms。150 条卡片与详情逐字段一致。首位抽查包括吉他、吉他弦、吉他品丝、咖啡机、咖啡滤纸和洗面奶。中文全量相关性指标仍需独立标注。

[时间留出](neighbor-holdout.json) 以每位用户对父商品首次四五星评价为事件，80% 时间分位之前构建独立邻居表与热门序列。预测历史用户在切分点后的第一个新父商品。按近六个种子加权，排除全部历史，训练期热门补齐。此实验隔离共现通道，服务的内容混排另行评估。

| 用户分组 | 人数 | 热门 Hit@10 | 邻居加热门 Hit@10 |
| --- | ---: | ---: | ---: |
| 全部 | 138,523 | 0.716% | 1.406% |
| 单次历史 | 78,697 | 0.813% | 1.452% |
| 多次历史 | 59,826 | 0.588% | 1.344% |

按用户配对估计，Hit@10 提升 0.689 个百分点，正态近似 95% 区间为 0.626 至 0.753 个百分点。历史评价是正反馈代理，真实点击和订单指标单独评估。

## 反馈训练

相关性列表的事件附带查询、目录版本和商品来源。服务把查询转换成五维排序特征后写入 search_features。按用户、请求、位置、商品、目录与来源匹配曝光和 30 分钟内的点击、收藏、加购或购买。以发生交互的商品和上方跳过的其他商品构造成对样本。前端以卡片首次进入至少一半视口可见区域记录曝光，按策略版本关联交互。

```powershell
python -m aislerank.ranking.feedback --events AisleRank/rank-feedback.sqlite3 --index data/processed/v4/catalog-v2.db --output data/processed/v4/feedback-model.json
```

至少 30 个有可用样本的请求后按请求时间做 80/20 切分。留出样本的成对准确率超过 50% 时导出候选权重。该门槛仅用于实验筛选。独立复评后，设置 RANK_FEEDBACK_MODEL 为模型路径并更新 RANK_RELEASE，重启加载同一目录版本的权重。微调幅度上限为 0.05。本机当前关闭反馈权重，训练与加载路径由合成事件回归测试覆盖。
