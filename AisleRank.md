# 项目 A｜电商搜索与个性化推荐系统 — 完整项目开发文档

| 项目属性 | 内容 |
| --- | --- |
| 项目名称 | E-Commerce Search & Recommendation System |
| 文档版本 | v2.0（完整开发规格 · 2026-12-12） |
| 目标方向 | 搜索、推荐、广告算法工程师；兼顾生成式推荐与语义检索 |
| 开发方式 | 项目驱动、按需学习、可运行版本逐步迭代 |
| 项目关系 | 独立运行，并为项目 B（Shopping Agent）提供商品检索与推荐工具 |
| 初期环境 | Python、普通 CPU、本地开发；GPU 与服务化按需引入 |

> 本文定义的是个人实战项目的需求与验收方案，而非已实现功能或真实企业内部系统。以 Shopee 等电商平台的典型业务为参考，不使用其内部数据，也不声称复现其生产架构。当前未指定硬件、工期和数据规模，以下均为可调整的开发默认值。

**阅读方式：** 第 1–10 节定义业务、首版需求、接口和原有迭代计划；后续章节给出可直接执行的开发任务、JD 对照和最终交付标准。先做 MVP，再按需要查阅后续章节。P0 为当前必做，P1 为核心能力建设，P2 为研究或资源允许时开展的拓展。

---

## 1. 项目背景与目标

电商用户通过关键词搜索、浏览与购买记录发现商品。海量商品无法在每次请求时都使用复杂模型逐一计算，通常需要候选召回、排序、重排等环节。项目从一个可运行的商品搜索程序起步，逐步演进为可评估、可复现、可提供服务的搜索推荐原型。

### 1.1 业务目标

- 根据用户搜索词返回相关商品，并按相关性排序。
- 根据用户历史交互提供个性化推荐，支持冷启动和降级策略。
- 逐步支持多路召回、学习排序、深度推荐、序列推荐及生成式推荐实验。
- 通过量化评估验证每次模型或策略升级，而非单纯增加算法数量。
- 形成稳定的商品搜索、查询及推荐接口，供独立的购物 Agent 调用。

### 1.2 学习与求职目标

掌握从数据处理、特征工程、机器学习、深度学习到推荐算法、检索评估和模型服务化的完整链路。能够在面试中讲清楚：业务问题是什么、为什么选择该模型、数据如何划分、模型如何训练、指标如何计算、实验是否有效，以及系统有哪些局限。

### 1.3 非目标

初期不开发完整电商网站、支付系统、交易系统或复杂前端；不追求亿级商品或生产级高并发，不接入真实用户隐私数据。不将公开评论数据伪装为真实广告曝光日志，不将离线指标提升宣传为真实线上转化率提升。

## 2. 用户场景

| 场景 | 输入 | 预期结果 |
| --- | --- | --- |
| 商品搜索 | `wireless headphones` | 返回按相关性排序的 Top-K 商品及基本信息 |
| 条件筛选 | 关键词、预算、币种 | 只返回满足已知硬性条件的商品；缺失价格时明确提示 |
| 个性化推荐 | 用户 ID、历史交互 | 返回用户可能感兴趣且未交互的商品（可配置） |
| 冷启动 | 新用户或无历史记录 | 返回热门商品或内容相关商品，并标记降级原因 |
| 系统调用 | Agent 发起结构化搜索请求 | 返回机器可读结果、来源与必要警告 |

初期数据以英文商品为主，中文搜索与多语言支持列为后续需求，不预设英文 TF-IDF 能处理中文语义。

## 3. 最小可行产品（MVP / A v0.1）

**第一个交付物是能够运行的商品搜索引擎，不是某个机器学习算法的作业。** 使用真实公开商品数据建立文本索引，输入关键词后返回 Top-K，并通过固定查询集评估效果。

| ID | 优先级 | 功能需求 | 验收标准 |
| --- | --- | --- | --- |
| A-01 | P0 | 商品数据加载与清洗 | 能读取本地 Parquet/CSV；校验必需字段、去重、处理空标题；输出数据统计 |
| A-02 | P0 | 文本检索与基础排序 | 基于商品标题实现 TF-IDF 与余弦相似度；支持可配置 Top-K、固定的并列分数排序规则 |
| A-03 | P0 | 搜索交互 | 提供 CLI 或 Notebook 调用；空查询、非法 Top-K、无匹配结果均有明确处理 |
| A-04 | P0 | 离线评估 | 输出固定验证集上的 NDCG@10、查询数、数据划分及配置；区分候选重排与全库检索 |
| A-05 | P0 | 可复现与测试 | 至少覆盖数据缺失、空查询、Top-K、排序一致性、无匹配、价格未知等关键用例；README 提供运行命令 |
| A-06 | P1 | 商品元数据及预算筛选 | 支持真实或明确标记的演示价格；币种一致且价格已知才可通过硬预算筛选 |
| A-07 | P1 | 搜索服务接口 | 使用第 6 节的共享数据契约，提供本地 API 或函数适配器供项目 B 使用 |

P0 为首版必须完成；P1 在 MVP 稳定后补充；P2 为进阶实验。MVP 不要求训练 GBDT、Stacking 或神经网络，也不要求搭建数据库及完整前端。

**首版完成定义（Definition of Done）：** 能从干净环境运行项目，输入关键词取得结果，运行测试与固定评估脚本，并保留一份基线实验结果。暂不规定模型必须达到某个 NDCG 数值，先建立真实基线，再决定优化目标。

## 4. 数据需求与评估边界

| 数据集 | 主要用途 | 使用约束 |
| --- | --- | --- |
| [Amazon ESCI Shopping Queries](https://github.com/amazon-science/esci-data) | 查询、商品文本、搜索相关性标签；学习排序与检索评估 | 首选英文小版本；以实际发布字段和数据许可为准 |
| [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) | 商品元数据、用户历史评论交互、序列推荐、冷启动 | 评论行为并不等同于曝光或点击；只选少量类别起步 |
| Criteo 公开点击率数据（可选） | CTR 预测、特征交互、DeepFM 等独立实验 | 按真实点击标签评估；不与 Amazon 数据凭 ID 强行拼接 |
| 自建小型演示商品目录 | 接口联调、预算筛选、异常和边界测试 | 明确标记为 synthetic/fixture；不用于宣称真实业务效果 |

### 4.1 首版数据处理

优先使用 ESCI 的商品标题和查询相关性数据。先检查实际字段，再实现数据加载；商品目录和查询标注表分开保存。首批可按完整查询抽取约 1,000 个训练查询和独立验证查询（不足时按实际数量调整），不随机拆散同一个查询下的候选商品。使用官方测试划分时将其保留为最终评估集，开发阶段不反复查看测试分数调参。

相关性标签：E（精确匹配）、S（替代品）、C（互补品）、I（不相关）。若采用项目自定义 NDCG 增益映射 `E=3, S=2, C=1, I=0`，应明确其为教学实验设定，而非官方评价协议；最终报告须记录实际增益映射与指标公式，并保持各模型对比一致。若任务改变为推荐互补商品，不能直接沿用这一相关性等级。

### 4.2 数据治理

- 搜索验证按 query_id 分组；有重复查询文本时考虑按规范化查询进一步分组。监督模型的特征处理与 OOF 生成不得使用该验证样本的标签。
- 推荐实验按时间划分用户历史与未来交互；流行度统计、负采样、特征生成只使用允许的历史信息。未观察到的交互是未知偏好，不自动等同于真实不喜欢。
- 商品索引可以使用明确约定的可检索商品目录，但不能使用测试相关性标签优化模型。记录索引语料范围，区分转导式目录检索和严格训练语料方案。
- 各数据集使用独立 ID 命名空间（例如 `esci:us:<product_id>`）。只有通过验证的映射才能跨数据源关联；不得假设同名或同 ID 就是同一商品。
- 商品价格、库存、币种、URL 若不存在则返回 `null`，不推测、不伪造；不抓取登录后数据，不将原始数据、密钥或大模型权重提交 Git。

## 5. 系统设计与技术架构

### 5.1 目标架构（按需求逐步扩展）

```mermaid
flowchart TD
    Q[搜索词 / 用户历史] --> R[多路召回]
    R --> R1[BM25 / TF-IDF]
    R --> R2[ItemCF / 热门召回]
    R --> R3[双塔 / ANN 向量召回]
    R1 --> F[候选融合与去重]
    R2 --> F
    R3 --> F
    F --> P[排序：LR / GBDT / LightGBM / 深度模型]
    P --> RR[重排：相关性 / 多样性 / 业务约束]
    RR --> O[Top-K 结果与服务 API]
    O --> B[项目 B：Shopping Agent]
    D[数据与特征] --> R
    D --> P
    E[离线评估 / 实验记录] -.-> R
    E -.-> P
    E -.-> RR
```

首版只实现其中的文本检索、基础排序、输出与评估。粗排和精排是否分别建立模型，由后续数据规模和延迟需求决定。

### 5.2 建议技术栈

| 模块 | 起步技术 | 后续按需引入 |
| --- | --- | --- |
| 数据处理 | Python、Pandas、NumPy、PyArrow | SQL、Polars 或 Spark（数据量需要时） |
| 检索 | scikit-learn TF-IDF | BM25、FAISS、HNSW、双塔 Embedding |
| 排序训练 | scikit-learn | LightGBM、XGBoost、PyTorch |
| 实验评估 | 自定义指标、pytest、CSV/JSON | TensorBoard、MLflow（需要管理更多实验时） |
| 服务与部署 | 本地 CLI、Python 函数 | FastAPI、Docker、Redis（有明确需求时） |

## 6. 与项目 B 的共享接口契约

首期可以使用 Python 函数，无须立即部署微服务；服务化后保持同一输入输出约定。接口名和字段为两份项目文档共同约定的 v0.1 契约草案。

| 操作 | 函数 / HTTP 形式 | 说明 |
| --- | --- | --- |
| 商品搜索 | `search_products(query, top_k=10, max_price=None, currency=None)` / `GET /v1/products/search?q=...` | 必须有查询；Top-K 默认为 10，范围 1–50 |
| 商品详情（后续） | `get_product(product_id)` / `GET /v1/products/{product_id}` | 仅返回目录内存在的商品；不存在时给明确错误 |
| 个性化推荐（后续） | `recommend_products(user_id, top_k=10)` / `GET /v1/recommendations?user_id=...` | 未知用户触发可记录的冷启动降级 |

搜索请求若提供 `max_price`，必须同时提供 `currency`，且预算不能为负；不做隐式汇率换算。搜索返回统一 JSON 结构，例如：

```json
{
  "catalog_id": "fixture:v1",
  "query": "wireless headphones",
  "items": [
    {
      "product_id": "fixture:001",
      "title": "Demo wireless headphones",
      "price": 39.99,
      "currency": "USD",
      "score": 0.82,
      "source": {
        "dataset": "synthetic_fixture",
        "record_id": "001",
        "url": null
      }
    }
  ],
  "warnings": []
}
```

示例仅为接口测试数据，商品与分数均非真实市场信息。`score` 表示当前检索/排序得分，不保证为概率，也不跨模型直接比较。无价格约束时允许未知价格商品出现；有硬预算时未知价格商品不得被当作符合条件的商品，必要时在 `warnings` 中说明。无结果返回空数组；请求无效返回明确错误；服务异常不得伪造结果。

## 7. 需求驱动的迭代规划

以下是可选的技术升级 backlog，而不是必须按顺序学完的课程。每次只为一个明确问题引入新技术；先做基线，再比较收益、延迟、复杂度和维护成本。

| Sprint | 实际开发问题与交付 | 按需学习知识 | 验证方式 |
| --- | --- | --- | --- |
| A-S1 | 基础商品搜索可用（MVP） | Pandas、TF-IDF、余弦相似度 | Top-K、NDCG@K、异常测试 |
| A-S2 | 搜索结果相关性不足，升级排序 | BM25、LR、GBDT、LightGBM、Learning to Rank | 同一候选集上的 NDCG；消融实验 |
| A-S3 | 无法利用用户历史个性化推荐 | ItemCF、UserCF、MF、BPR | 时间切分；Recall@K、NDCG@K |
| A-S4 | 排序不能充分学习非线性交互 | PyTorch、MLP、Embedding、FM、DeepFM、DCN；Stacking/OOF 对比 | CTR 实验 AUC/LogLoss（需真实曝光点击）；排序指标 |
| A-S5 | 词面检索覆盖不足或全库扫描变慢 | 双塔、对比学习、负采样、FAISS/ANN | 召回 Recall@K、索引构建时间、延迟 |
| A-S6 | 用户近期兴趣与历史兴趣混合 | Attention、DIN、DIEN | 按历史长度、用户活跃度分组评估 |
| A-S7 | 需要利用交互时间和行为顺序 | Transformer、SASRec | 下一物品预测；对比非序列基线 |
| A-S8 | 需要联合预测点击、转化等多个目标 | MMoE、PLE、ESMM、多任务损失 | 真实多目标标签可用时评估；否则仅独立教学实验 |
| A-S9 | 探索生成式召回方案 | RQ-VAE、Semantic ID、生成式推荐（如 TIGER） | 对比双塔等基线；检查无效 ID 与覆盖率 |
| A-S10 | 策略权衡、接口集成与部署 | 重排、Bandit、离线策略评估、FastAPI、Docker | 任务成功率、P50/P95 延迟、稳定性、降级 |

补充：Stacking 只在基模型存在互补性时实验；搜索任务按查询分组生成 OOF，再使用独立验证集比较融合效果。强化学习/Bandit 必须有合理反馈机制，使用模拟环境或适合的日志做实验，不宣称完成真实线上 A/B Test。Ridge、SVM、PCA、K-Means 等并不强制进入主链路，可在相关需求出现时作为短实验补充。

## 8. 评估、非功能需求与实验验收

| 模块 | 核心指标 | 注意事项 |
| --- | --- | --- |
| 搜索排序 | NDCG@10、MRR（明确相关阈值） | 在同一查询及候选集合上公平比较 |
| 搜索召回 | Recall@K、检索延迟 | ESCI 仅有部分商品判断；只报告已标注相关商品上的召回，不当作全库真值 |
| 个性化推荐 | Recall@K、HitRate@K、NDCG@K | 固定候选范围或明确负采样协议；不可混用不同协议 |
| CTR/CVR 实验 | AUC、LogLoss、校准 | 仅在标签真实可用时计算；报告数据分布 |
| 服务 | P50/P95 延迟、错误率 | 记录硬件、数据规模、并发和测试方法；首版不承诺生产 SLA |

每次优化须记录：实验 ID、Git commit、数据版本/切分、随机种子、模型配置、训练和评估命令、指标及对比结论。没有提升也保留结果，并说明可能原因。根据基线设定优化门槛；测试集只用于最终验收，不用于选择方案。

非功能要求：可复现、模块化、接口稳定、异常可处理、来源可追踪。服务若对外开放再增加鉴权、请求限流及日志脱敏；初期本地运行，不处理真实付款或个人敏感数据。

## 9. 工程交付物与仓库结构

```text
ecommerce-recsys/
├── README.md
├── docs/requirements.md
├── data/                  # 原始数据与索引不入 Git
├── src/
│   ├── data.py
│   ├── retrieval.py
│   └── evaluation.py
├── tests/
├── experiments/
├── configs/
├── requirements.txt
└── .gitignore
```

初版只创建必要模块，后续再拆分 `ranking/`、`models/`、`serving/` 等。最终交付包括源码、可执行说明、模型训练及评估脚本、接口说明、实验记录、数据说明、架构图与项目总结；不提交第三方原始数据或大模型权重。

## 10. 立即开始的开发任务

1. 创建仓库与虚拟环境，安装 `numpy pandas scikit-learn pyarrow pytest`。
2. 下载 ESCI 的商品和查询数据（先确认下载方式、许可及实际字段），或用少量明确标记的 fixture 先把接口跑通。
3. 实现商品数据读取、标题索引及 `search_products` 基础函数。
4. 完成 CLI 搜索、异常处理和 NDCG@10 离线评估，记录第一版基线。
5. 在项目 B 中调用该函数或共享契约下的 mock 适配器，完成第一次联调。

**学习方式：** 先完成业务功能；遇到算法问题再讲解原理、公式和最小编码示例；核心代码由学习者实现，配套 Code Review 和实验复盘。不为了覆盖模型名而无依据地增加复杂度。

**下一步升级条件：** 基础搜索可运行、测试通过、基线可复现，并且明确当前最大问题（如相关性不足、个性化缺失或检索成本高），再从 backlog 中选择下一项。


---

## 11. 详细开发工作包（可直接拆成 GitHub Issues）

以下为完整的开发任务池。优先完成 A-S1；之后从当前系统的失败、评估结果或职业能力缺口中选取下一项。P1 的代表性算法实验建议完成，但不要求全部进入服务主链路。P2 不是首版阻塞项。

| 工作包 / 优先级 | 要做出的功能或实验 | 按需补充的知识 | 验收证据 |
| --- | --- | --- | --- |
| A-W01 / P0 | 商品读取、清洗、目录快照、查询标注表 | Pandas、SQL、数据质量 | schema 检查、缺失率、数据 manifest、测试 |
| A-W02 / P0 | TF-IDF 搜索、稳定 Top-K、CLI | 稀疏矩阵、TF-IDF、向量点积、余弦 | 可执行查询、人工检查结果、基线指标 |
| A-W03 / P0 | 固定开发/测试集、评估器 | NDCG、MRR、Recall、分组划分 | 指标单测、候选集协议、实验记录 |
| A-W04 / P1 | BM25 与文本匹配特征、Query 清洗 | 倒排索引、词频、IDF、文本规范化 | 词面召回对照、典型失败查询 |
| A-W05 / P1 | 学习排序：LR、GBDT/LightGBM、LambdaMART | Sigmoid、交叉熵、负梯度、树分裂、pairwise/listwise | 固定候选集 NDCG 对照、特征消融 |
| A-W06 / P1 | Stacking 排序实验 | Bagging/Boosting、Ridge、OOF、分组 CV | OOF 索引覆盖检查、单模型对照 |
| A-W07 / P1 | 热门、ItemCF、MF/BPR 个性化召回 | 共现、相似度、矩阵分解、隐式反馈 | 时间切分、Recall/NDCG、冷启动评估 |
| A-W08 / P1 | 深度排序与点击预估独立实验 | PyTorch、Embedding、MLP、FM、DeepFM/DCN | 训练循环、AUC/LogLoss 或任务适配的 NDCG |
| A-W09 / P1 | 双塔与 ANN，融合词面召回 | 对比学习、in-batch negatives、hard negatives、FAISS | exact/ANN 检索对照、召回和延迟 |
| A-W10 / P1 | 候选相关兴趣建模与序列推荐 | DIN、Attention、Mask、SASRec | 对比池化/非序列基线，历史长度分桶 |
| A-W11 / P2 | 多任务预估（标签满足时） | CTR/CVR、ESMM、MMoE/PLE、loss 权衡 | 各任务独立指标与负迁移分析 |
| A-W12 / P2 | 商品语义编码与冷启动 | 多模态编码、CLIP 式对比学习、迁移 | 文本/图片融合消融、冷商品分桶 |
| A-W13 / P2 | 生成式召回与推荐 | RQ-VAE、Semantic ID、TIGER、生成约束 | 无效 ID 率、碰撞、Recall/NDCG 与双塔对比 |
| A-W14 / P2 | 推荐基础模型/生成式重排研究 | HSTU、OneRec、OneTrans、统一序列建模 | 阅读对照表与至少一个可复现的小规模实验 |
| A-W15 / P2 | 重排、Bandit、策略评估与广告模拟 | MMR、UCB、Thompson、IPS、因果推断基础、A/B Test | 离线或模拟结果、假设与适用边界 |
| A-W16 / P1 | 搜推服务、日志、与项目 B 联调 | FastAPI、API schema、缓存、Docker、性能测试 | 契约测试、端到端演示、延迟报告 |
| A-W17 / P2 | 高效训练/推理实验 | 向量索引压缩、混合精度、分布式 Embedding、蒸馏/量化 | 单机可测资源开销；有多卡再验证扩展性 |

### 11.1 首个开发任务：A-S1（现在做，不等待其他知识学习完成）

**需求：** 用户输入英文搜索词，在固定商品目录中找到相关商品，并输出商品标题、ID、得分和来源。首个版本只有一个搜索实现和一个评估基线。

建议从仓库根目录执行以下初始化命令（这是实施方案，尚未执行）：

```bash
mkdir ecommerce-recsys
cd ecommerce-recsys
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install numpy pandas scikit-learn pyarrow pytest
```

数据准备：按 ESCI 官方仓库的说明获取商品表、查询样本表；先运行字段检查。若下载受限，用 10–20 条人工构造的商品和查询 fixture 测试程序，然后切换真实公开数据完成实际指标验证。MVP 不需要 GPU、数据库、微服务或前端。

| Issue | 实现内容 | 完成条件 |
| --- | --- | --- |
| A-S1-01 | `load_catalog(path)`：读取商品目录、去重、处理空标题 | 返回唯一 ID、标题、来源；坏文件报明确错误 |
| A-S1-02 | `fit_index(catalog)`：将标题转为 TF-IDF 稀疏向量 | 保存向量器与行号到商品 ID 的对应关系 |
| A-S1-03 | `search_products(...)`：转换查询，计算得分，过滤并排序 | 非空查询，Top-K 1–50，零匹配不返回无关占位商品 |
| A-S1-04 | CLI、共享契约与错误处理 | 能显示结果；无匹配、未知价格、预算过滤测试通过 |
| A-S1-05 | `evaluate(...)`：按固定查询计算 NDCG@10 | 指标可复现；记录语料范围、标签增益与候选协议 |
| A-S1-06 | README、测试、实验报告 | 新环境按说明可重跑；记录未解决的失败案例 |

建议设计的命令行入口（实现后才可运行，不是已交付代码）：

```bash
python -m src.search --query "wireless headphones" --top-k 10
python -m src.evaluation --split dev --k 10
python -m pytest -q
```

首个任务只讲解当前所需的 Pandas、TF-IDF、余弦相似度、Top-K 和指标；Stacking、GBDT 等在 A-W05/06 的排序问题出现时再学习。核心函数由学习者完成，不提供完整现成项目代替练习。

### 11.2 数据与训练模块详细设计

| 逻辑实体 | 最小字段 / 类型 | 用途 |
| --- | --- | --- |
| Catalog | `product_id: str, title: str, description: str?`, `price: decimal?`, `currency: str?`, `source` | 目录索引与工具返回 |
| SearchJudgment | `query_id: str, query: str, product_id: str, label: E/S/C/I, split` | 搜索训练与评估 |
| Interaction | `user_id: str, product_id: str, timestamp, event_type` | 推荐历史；事件类型必须忠实于数据源 |
| Candidate | `query_or_user_id, product_id, retrieval_channel, retrieval_score` | 多路召回、融合、排序输入 |
| RankFeature | `query_or_user_id, product_id, feature_version, features` | 训练/推理共用特征定义 |
| Experiment | `experiment_id, data_version, git_commit, config, metrics` | 对照实验与复现 |

`?` 表示可缺失；实际 schema 由数据适配器映射，不宣称上述字段均来自 ESCI。原始数据、处理数据、特征与模型索引分开管理。每次生成数据保存来源、许可、文件校验和、切分规则和随机种子。

排序实验设计：

- 以词面匹配、标题长度、查询覆盖率、BM25/TF-IDF 得分为首批特征；不使用未来用户行为或标签衍生泄漏特征。
- 二分类 LR 可先选择 E 对非 E 作为独立基线，需解释该标签转换会丢失替代/互补关系；主排序任务优先保留分级相关性。学习排序组内样本必须连续，且 group size 与行顺序一致。
- GBDT/LightGBM 之后，只有出现互补误差时才比较 Stacking。用 `GroupKFold` 或明确按查询分组的 OOF：每条训练记录的基模型预测由未训练过其查询组的模型产生，元模型也不能看到最终测试标签。监督预处理与超参搜索同样受折内边界约束。
- 若首阶段商品数据缺少真实点击，采用排序标签与 NDCG 评估；CTR 使用独立 Criteo 数据实验。实际 CVR、多目标联合建模必须有合适的曝光/点击/转化记录；不以合成转化标签冒充真实标签。

召回实验设计：先验证 ItemCF 和热门基线，再训练双塔；用同一候选范围比较 exact dot-product 与 ANN。负例来源（随机、批内、难负例）及误负例风险必须记录；若目录规模小，ANN 未必更快，不预设结论。多路融合可从 rank-based fusion 起步，避免直接相加不同尺度的分数。

### 11.3 进阶研究：对齐 Shopee 生成式推荐与大规模模型岗位

| 研究题目 | 最小实现 / 对照 | 必须记录的限制 |
| --- | --- | --- |
| 多模态商品表征 | 文本 Embedding 基线；有合法且可关联的图像时增加图像向量，测试拼接或学习融合 | 图片缺失、编码器许可、冷启动分桶；无真实多域日志不宣称全域模型 |
| 冷启动与跨域 | 按商品首次出现时间或指定领域留出；比较内容召回与协同召回，只有身份映射可靠才做跨域 | 真实跨市场用户映射和业务分布不可得时仅做代理实验 |
| Semantic ID | 学习 RQ-VAE 或量化编码器，对 item embedding 生成离散码；建立码到商品映射与合法解码 | codebook utilization、重建误差、碰撞、无效 ID、目录更新问题 |
| TIGER 式生成式检索 | Transformer 自回归预测离散商品码，约束解码；与 SASRec/双塔在同一时间切分对比 | 不把简化复现称为工业版本；明确生成延迟与候选大小 |
| HSTU / OneRec / OneTrans | 阅读论文或官方开源实现，分别整理目标、输入序列、交互结构、训练与推理；选择一项进行缩小版复现或对照实验 | 不要求三者全部实现；注明原版与改造差异、训练规模和许可 |
| 推荐基础模型效率 | 对选定模型测试序列长度、batch size、精度、索引大小对显存、吞吐和延迟的影响 | 单机结果不能外推真实集群；多卡通信、模型并行可作为设计/选修 |
| Bandit、因果与 A/B | 构造含已知反馈的模拟推荐环境；比较 epsilon-greedy/UCB/Thompson；理解 IPS 与探索覆盖 | 无 propensity 不做可靠 IPS；不把模拟结果说成线上实验，不推断真实因果收益 |

## 12. 完整评估协议、测试与发布门槛

### 12.1 关键指标口径

- `NDCG@K = DCG@K / IDCG@K`；使用 `DCG@K = sum((2^rel_i - 1) / log2(i+1))` 时，`rel_i` 是预先声明的等级。若直接使用增益表，则不再进行指数变换。固定 IDCG 候选范围、无相关样本处理及 macro 平均方法。
- `Recall@K = 检索到的已知相关商品数 / 已知相关商品总数`，ESCI 非穷尽标注，必须说明其局限。
- `MRR@K = mean(1 / rank_first_relevant)`，未命中记 0；预先指定相关阈值。
- CTR 的 AUC 衡量排序区分能力，LogLoss 衡量概率误差；另关注校准。不能用回归 MSE 单独代替 CTR 或搜索排序评价。
- P50/P95 以同样的硬件、索引、查询集、并发数及预热协议测量；报告吞吐、内存/显存、失败率。离线验证不等同于真实 GMV/CTR 增长。

### 12.2 测试矩阵

| 测试类型 | 必测案例 |
| --- | --- |
| 数据单测 | 文件缺失、字段缺失、重复 ID、空标题、非法时间与异常标签 |
| 检索单测 | 空词、未登录词（OOV）、单商品、Top-K 越界、分数并列、无匹配 |
| 预算与来源 | 币种缺失、负预算、价格未知、商品超预算、真实/fixture 来源区分 |
| 训练检查 | 同一查询不跨折、OOF 恰好覆盖每条训练行、推荐不使用未来记录、特征列一致 |
| 评估单测 | 手算 NDCG/MRR/Recall 示例、无相关记录、候选去重、结果不足 K |
| 契约测试 | mock 与真实接口 schema 一致，错误与空结果可区分，Agent 能读出来源 |
| 集成与性能 | 固定查询端到端、索引重建、无服务降级、同一模型重复运行的指标与延迟 |

### 12.3 发布门槛

MVP：A-S1 的 P0 测试通过；输出基线及可重跑命令。核心简历版：至少一个学习排序、一个个性化推荐、一个深度召回或排序模型与基线公平比较，并提供独立测试结果、失败案例、接口联调证据。进阶研究版：至少选择一个生成式推荐或基础模型实验，记录成本与负面结果。若候选模型未提升，保留旧方案并记录取舍；不强制用更复杂模型替换基线。

每次实验使用以下记录模板（数字由实际实验填写）：

```markdown
# EXP-A-xxx
- 业务问题 / 假设：
- 数据来源、版本、切分与候选协议：
- 基线与唯一主要变量：
- 训练配置、随机种子、硬件、Git commit：
- 指标（dev / 最终 test 依规则使用）：
- 延迟、内存、失败查询与消融：
- 结论：采用 / 暂缓 / 回滚；原因：
- 未解决问题及复现命令：
```

## 13. Shopee 公开 JD 对照与求职交付

以下为截至 2026-12-12 查阅的 2027 届校招/ASP 公开资料。岗位页面可能关闭，部分有明确 2026 年 11 月截止日期；本节只用作技能目标，不表示目前仍可投递。岗位要点是概括；本项目的任务、优先级和验收属于个人方案，不是 Shopee 内部规范。

| JD 方向 / 来源 | 公开岗位技术重点（摘要） | 项目对应证据 |
| --- | --- | --- |
| 搜广推大模型 [A-JD1] | 搜索、推荐与广告的基础/生成式模型，统一排序、语义 ID、多模态 | A-W04–10 排序和检索；A-W12–14 表征与生成式研究 |
| 生成式推荐 [A-JD2] | 用户和商品语义对齐、离散语义编码、长期兴趣、跨域与冷启动 | A-W10/12/13，冷启动分桶、Semantic ID 实验 |
| 大规模推荐模型 [A-JD3] | HSTU、OneRec、OneTrans；训练与 serving 效率、推荐基础模型 | A-W14/17，论文复现与性能报告 |
| 广告/生成式广告 [A-JD4] | 广告候选、预测和排序、投放策略、因果与实验 | A-W08/11/15，真实 CTR 独立实验与模拟策略评估 |
| 购物 Agent 交叉 [A-JD5] | 多源检索、级联排序、证据与工具接口 | A-W09/16，与项目 B 的联调日志 |

公开来源（可直接打开原文核对）：

- [A-JD1 · 四川大学就业指导中心：搜广推大模型相关岗位](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yK0dSqs3bddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [A-JD2 · 四川大学就业指导中心：生成式推荐算法工程师](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7bOs4bddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [A-JD3 · 四川大学就业指导中心：大规模推荐模型算法岗位](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7bOs3bddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [A-JD4 · 四川大学就业指导中心：广告生成式算法工程师](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7bOsobddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [A-JD5 · 四川大学就业指导中心：购物 Agent 算法工程师](https://jy.scu.edu.cn/index/index/employjobdetail.html?data=MDAwMDAwMDAwMJG6n3_Ed6imi4qQtLh4Y9yKk7a-spzddricp9CWi5qikaeWacSdqLqGfaK2w4iil5C4zNbGiL-E)
- [Shopee AI Star Program 校招公告 · 吉林大学就业网](https://jdjyw.jlu.edu.cn/portal/jyzp/recruit/details?id=a6fc5e8814d24a75be6430f5590f7a4b)
- [Shopee 校招投递入口](https://app.mokahr.com/su/nykvgs)

部分岗位明确要求相关专业硕士或博士，真实大规模系统经验、论文和竞赛等亦可能构成筛选条件。本项目不能替代学历、研究经历、编程面试或真实实习；不能声称达到 JD 的全部要求。

### 13.1 最终简历版工程目录（逐步形成，不是首版脚手架要求）

```text
ecommerce-recsys/
├── README.md
├── docs/                  # 需求、架构、接口与数据字典
├── career/                # JD 链接、技能证据、面试笔记
├── configs/
├── data/                  # 忽略原始数据，仅跟踪小型 fixture 与 manifest
├── src/
│   ├── data/
│   ├── features/
│   ├── retrieval/         # lexical, cf, two_tower, ann
│   ├── ranking/           # linear, tree, deep, ensemble
│   ├── reranking/
│   ├── models/            # sequence / generative experiments
│   ├── evaluation/
│   └── serving/
├── experiments/           # 配置、指标、消融与失败案例
├── tests/
├── scripts/
├── requirements.txt       # 或 pyproject.toml 与锁定依赖
└── .gitignore
```

### 13.2 最终交付清单

- [ ] 可运行的商品搜索与个性化推荐；独立运行或作为 Agent 工具。
- [ ] 数据说明、数据切分脚本、可复现训练/评估和指标基线。
- [ ] 传统模型、深度模型的对照实验；能解释特征、损失、梯度和正则化。
- [ ] 多路召回与排序、冷启动/失败分析、服务接口及性能测试。
- [ ] 生成式推荐或基础模型代表性研究实验（资源不足时清楚标记待完成）。
- [ ] 一份真实结果的项目总结：指标、实验规模、限制、架构取舍及可展示的代码证据。

## 14. 两项目共同的知识覆盖清单与学习规则

这十个方向是检查表，不是必修课顺序。进度由可运行功能、实验和独立解释能力确认，而非看过视频或复制过代码。项目 A 主学搜推；项目 B 主学后训练和 Agent。

| 知识方向 | 本项目的应用与掌握证据 | 另一项目衔接 |
| --- | --- | --- |
| 1. 传统机器学习 | A-W05/06：独立训练 LR/GBDT、理解 OOF 与防泄漏 | 损失函数与基线思维 |
| 2. 深度学习 | A-W08：PyTorch 训练循环、梯度、Embedding | LLM 训练公共基础 |
| 3. 推荐基础 | A-W07：CF/MF/BPR 与离线评估 | 推荐工具 |
| 4. 深度推荐 | A-W08–11：双塔、DeepFM/DIN、适用的多任务实验 | 语义检索、兴趣建模 |
| 5. Transformer | A-W10/13：SASRec 或生成式序列建模 | Mini GPT 与 LLM |
| 6. 大模型基础 | A-W12：预训练编码器表征和推理 | B 的 SFT/LoRA |
| 7. 强化学习 | A-W15：Bandit、模拟策略评估 | B 的策略梯度/RL |
| 8. 大模型后训练 | 排序偏好数据与检索模型优化（可选） | B 主责 DPO、GRPO |
| 9. Agent 开发 | A-W16：可验证商品工具、接口契约 | B 主责 Agent Loop/RAG |
| 10. 前沿综合 | A-W13/14：生成式推荐；A/B 集成 | B 主责 Agentic RL |

每次 Sprint：明确业务问题 → 先尝试最简单实现 → 遇到知识障碍再讲原理和公式 → 自己完成核心代码 → 运行测试和对照实验 → Code Review 与面试复盘 → 提交可复现版本。只在难以通过项目覆盖时补充短练习（如手推 LR 梯度、矩阵运算、SQL/LeetCode），不把这些当成启动项目的门槛。

**当前唯一行动：完成 A-S1-01 数据加载，再接着完成首版搜索。** 在获得基线之前，不进入大模型训练或复杂推荐架构。本项目未开发、未运行数据与模型，所有目标、模块和验收均为计划；实际环境、算力、数据许可及实验结果需要在开发中确认。
