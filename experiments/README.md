# AisleRank 实施与验收记录

对应 [开发指南](../AisleRank.md)。工作区 Windows，CPU 与单卡 CUDA，数据、依赖版本与 SHA-256 见 [inputs.json](inputs.json)。本轮代码基于本地工作树，模型与大型数据产物存放在工作区 data/processed 和 data/raw。

## 全目录服务

[第二轮优化](indexed/optimization.md) 与 [独立验收结果](indexed/optimization.json) 覆盖 A-W04、05、07、16、18、31、34、38、48。

[候选策略验收](indexed/full-catalog.md) 汇总全量索引精度、标注覆盖、推荐效果、HTTP 延迟、版本验证和回退操作。

[全目录运行与验收](indexed/README.md) 覆盖 A-W01、04、07、16、18、22、24、26、30、32。当前本机使用 indexed，以下 hybrid 数据保留为历史基线。

## v4.0 本地验收

[七阶段实测与复现说明](v4/README.md) 汇总本轮数据、模型、接口和集群验收项。以下基线沿用原数据版本。每行状态表示已有证据覆盖的最高环节，最后一列列出剩余工作。

## 初始基线与决策

- ESCI US small 按规范化查询分组，剔除跨原始切分的同名查询，组内按商品 ID 固定顺序。训练 1,000 组，开发和测试各 200 组，共 28,425 对。索引包含所选各组的标题。等级 E/S/C/I 取 3/2/1/0，增益为 2 的等级次幂减 1。Recall 和 MRR 将 E 视为相关。
- [测试结果](search.json) 中 TF-IDF、BM25、RRF 只计有词面命中的标注候选，NDCG@10 分别为 0.71196、0.71314、0.71386。学习排序对全部标注候选打分，LambdaMART 为 0.75682，Stacking 为 0.76296。两组的覆盖条件有差异。线上默认词面融合另含标题覆盖与配件规则，完整链路质量待独立标注。各实验共用测试集，下一轮调参使用开发集。
- [全目录召回对照](channels.json) 用 ESCI 所选 27,739 个商品标题和 200 条开发集查询，未标注的商品按零增益计。词面 RRF 和加入双塔后的 RRF 在前 100 条中的精确匹配召回率分别为 72.39% 和 72.37%，NDCG@10 分别为 0.51016 和 0.45161。在融合结果上直接对前 10、20、50、100 条做 Cross-Encoder 精排，得分依次为 0.40567、0.31255、0.17499、0.09703。保留词面默认配置。此对照跳过业务重排，耗时只计精排调用。
- [推荐对照](recommend.json) 将 4–5 星评价作为正反馈。取全局 80% 分位时间为边界，预测已知用户后续首个新父商品，排除先前正反馈商品。193 个目标用户中美妆 3、家电 101、乐器 89。ItemCF 和混合策略 Hit@10 分别为 40.41% 和 38.34%。网站匿名访客从当前浏览器的点击、收藏与全局统计开始。
- 页面默认 hybrid 为本轮工程选择。用 RANK_ENGINE 切换检索，RANK_ITEMCF_PERCENT 按访客稳定哈希设置 ItemCF 分流百分比，默认 0。模型启用按开发集、端到端结果和延迟分别决定。当前 3,000 条样本缺少币种，硬预算筛选结果为空。
- 真实目录中匹配 coffee maker 的标题多为滤纸与配件。按标题中的商品词和配件词区分，主列表按意图展示本体或配件。只有配件时返回空列表和建议词。未确认的类目仍需抽样标注。硬属性为词典证据，复杂否定与变体冲突需要进一步验证。

## 48 项进度

状态按[开发指南第 9 节](../AisleRank.md#9-验收与发布)登记，代表本行已有证据覆盖的组件。服务接入含可选配置。实验规模、待补组件和下一项交付逐行列出。执行顺序见[七阶段学习路线](../docs/learning-tasks.md)。

按下表逐项查看组件及其证据。真实流量和集群验收单列。

| 工作包 | 证据状态 | 组件与范围 | 已有证据与下一项交付 |
| --- | --- | --- | --- |
| A-W01 | 离线实验 | 目录、评价、变体和 ESCI 加载 | [历史快照](features.json) 含 81,385 条评价与 5,416 个变体。[全量标题索引与评价快照](v4/snapshot.json)，中文人工复核待办 |
| A-W02 | 服务接入 | TF-IDF | [词面基线](search.json)，[开发集标题重复一次与两次的 NDCG@10](ablation.json) 分别为 0.71370 和 0.71608 |
| A-W03 | 离线实验 | 查询切分、时间切分、三项指标 | [搜索](search.json)、[推荐](recommend.json)，[三个切分中缺少精确匹配和零增益的查询数](ablation.json) 均为 0 |
| A-W04 | 服务接入 | BM25 与 Elasticsearch | 本地索引与查询通过，字段加权消融待补 |
| A-W05 | 服务接入 | LR、GBDT 离线，可选 LambdaMART | [全量路径排序模型](indexed/catalog-ltr.json) 与 [原排序指标](search.json)，[开发集 LR 消融](ablation.json) 中仅用 TF-IDF 和 BM25 得到 0.77836，全特征为 0.76978 |
| A-W06 | 离线实验 | 五折 GroupKFold OOF 与 Stacking | 全行有限值检查和独立对照见 [报告](search.json) |
| A-W07 | 服务接入 | 热门、ItemCF、内容混合接入，UserCF、MF/BPR 离线 | [新时间窗分群结果](indexed/segments.json)、[13.85 万用户向量融合](indexed/fusion-holdout.json)、[热门补位对照](indexed/trend-holdout.json)、[邻域和矩阵模型](collaborative.json)，冷启动由 HTTP 测试覆盖 |
| A-W08 | 离线实验 | Linear、FM、MLP、DeepFM、DCN | [Criteo CTR](ctr.json) 取首 60,000 行，前 50,000 训练，测试正例 305，字段哈希每列 512 桶 |
| A-W09 | 服务接入 | 双塔与 FAISS HNSW 可选，训练用批内负例 | [向量检索](neural.json) 中 200 条查询的近邻重合率 99.15%，[双塔补回 27 对，融合前 100 新增 21 对、失去 39 对](channels.json)。[全目录语义对照](v4/semantic.json)，待验证混合通道预算 |
| A-W10 | 离线实验 | DIN、带注意力更新与辅助损失的 DIEN 简化版、SASRec | [序列对照](sequence.json)，174 位单历史、19 位多历史用户 |
| A-W11 | 离线实验 | ESMM、MMoE、单层 PLE | [多任务](multitask.json) 用归因文件前 16 万条，uid 模 5 留一组，预测点击与点击且转化。separate 共用嵌入，独立塔。[转化损失三倍权重](v4/weighted-multitask.json)，对照原权重 |
| A-W12 | 离线实验 | 量化 CLIP 图文消融 | [12 对图文](multimodal.json) 按三个类目提示分类，历史冷启动和跨域留出待补。[48 对图文和按类目留出](v4/multimodal.json)，时间冷启动待测 |
| A-W13 | 离线实验 | RQ-VAE 式三层残差量化与 TIGER 式下一码生成 | [语义编码](generative.json) 仅使用最近商品，枚举合法码打分，同码按目录顺序；1,915 个码，36.17% 冗余，需验证消歧。[本轮同码消歧对照](v4/generative.json)，保留原顺序 |
| A-W14 | 离线实验 | HSTU 缩小实验，OneRec、OneTrans 架构研究 | [架构比较](#架构研究) 与 [结果](sequence.json) |
| A-W15 | 离线实验 | MMR、UCB、Thompson | [重排](diversity.json)、[策略模拟](policy.json) |
| A-W16 | 服务接入 | Go、FastAPI、前端、事件、Prometheus 与可选 OTLP/Redis | [全量候选 HTTP 回放](indexed/http-replay.json)、[本机应用内压测](serving.json)，Redis 替身测试通过，外部收集器与容器待验收。[HTTP 与 gRPC 本机结果对照](../deploy/rpc_check.py)，Go 继续使用 HTTP |
| A-W17 | 离线实验 | 压缩、混合精度、蒸馏 | [精度与存储](efficiency.json)，[师生对照](matching.json)，多卡通信待测 |
| A-W18 | 服务接入 | 词典、纠错、属性筛选与可选多语言模型 | [六组检索](multilingual.json)，初版多语言结果。[500 条模板回归](indexed/chinese.json)，词典抽取品牌与型号，人工复核和复杂属性待补 |
| A-W19 | 离线实验 | SPLADE 式稀疏扩展和 ColBERT 式 MaxSim | [小模型](matching.json) 采用 512 桶和单层上下文编码，在标注候选上打分。全库索引与吞吐待测 |
| A-W20 | 离线实验 | Swing、隐式 ALS、LightGCN | [相同时间切分](collaborative.json)，长尾分桶待补 |
| A-W21 | 服务接入 | 可选单层 Cross-Encoder ，教师软标签蒸馏离线 | [精排](neural.json) 与 [蒸馏](matching.json)，启用后截断前 50 名，[10、20、50、100 条精排对照](channels.json) |
| A-W22 | 离线实验 | InfoNCE、BPR、逐点、成对和列表训练 | [5,004 对负例](sampling.json)，高分负例仅从已标 I 中选取，误标抽检待补 |
| A-W23 | 服务接入 | 贝叶斯平滑参与排序，Platt、Isotonic 离线 | [校准指标](search.json)，平滑先验 20 条 4 星，评分区间待补 |
| A-W24 | 服务接入 | 父商品配额接入，DPP、MMR 离线 | [固定候选开发集](diversity.json) 含零分商品，DPP 降低相似度且 NDCG 下降，多目标权衡待拓展 |
| A-W25 | 离线实验 | IPS、SNIPS、DR、SRM、CUPED | [模拟](policy.json) 含 95% 区间与最小可检测效应，曝光偏差分解待补 |
| A-W26 | 离线实验 | 交互去重、历史时点特征、Parquet | [时间检查](features.json) 违规 0。PostgreSQL/Kafka 导出待联调，流计算与特征平台待接入。[事件重放](v4/windows.json)，外部流水线待联调 |
| A-W27 | 服务接入 | ES 快照、增删、别名回切、MLflow 登记与分桶 | 本地 3,000 → 2,999 → 3,000，服务按目录哈希固定版本。跨服务灰度、影子流量待验证 |
| A-W28 | 离线实验 | 二价竞拍与节奏控制 | [模拟](policy.json) 预算 300，消耗 299.91，赢得 488 场。归因和增量评估待联调。[模拟末次与均分归因](v4/decision.json)，订单归因待验证 |
| A-W29 | 服务接入 | 搜索补全与热门查询 | [前缀命中](v4/chinese.json)，热门度来自当前进程的词表查询计数，待接历史日志 |
| A-W30 | 服务接入 | 商品知识图谱与本体、配件识别 | [关系规则](../src/aislerank/retrieval/relations.py)，标题证据已用于本体和配件筛选，适配型号图待补 |
| A-W31 | 服务接入 | Learning to Retrieve 动态召回配额 | [等预算配额实验](indexed/channel-budget.json)、[列表融合](v4/listwise.json)，另有可选规则配额，学习权重待全目录验证 |
| A-W32 | 服务接入 | 个性化搜索 | [近期行为重排](../src/aislerank/recommendation/profile.py)，长期画像和关联查询标注待补 |
| A-W33 | 离线实验 | Wide & Deep、DCNv2、DLRM 点击预估 | [三种结构与 DeepFM](v4/operations.json)，单机批次耗时 |
| A-W34 | 服务接入 | DSSM、BGE、BERT 与 YouTube DNN 式召回 | [独立查询与扩大分区](indexed/vector-holdout.json)、[全目录向量检查](indexed/catalog-report.json)、[BGE 与 BERT](v4/semantic.json)、[DSSM](v4/listwise.json)、[YouTube DNN 式召回](v4/interests.json)，按任务分别比较 |
| A-W35 | 离线实验 | MIND、ComiRec 多兴趣召回 | [四兴趣缩小实验](v4/interests.json)，服务另用多种子轮转，兴趣数消融待补 |
| A-W36 | 离线实验 | SIM、ETA、SDIM 长序列推荐 | [长度分桶](v4/interests.json)，最长 34，超长历史待测 |
| A-W37 | 离线实验 | GraphSAGE、PinSage 图推荐 | [一层图聚合](v4/interests.json)，新节点留出与属性聚合待补 |
| A-W38 | 离线实验 | ListNet、ListMLE 列表排序 | [固定候选测试与 TreeSHAP](indexed/group-rank.json)、[三种子开发集指标](v4/listwise.json)，并列标签沿用商品 ID 顺序，随机打破并列待测 |
| A-W39 | 离线实验 | 强化学习推荐与长期价值 | [三种子多步模拟](v4/decision.json)，待补 UCB 同环境对照 |
| A-W40 | 离线实验 | Uplift Modeling 增量转化 | [随机处理模拟](v4/decision.json)，报告等预算净增量与区间 |
| A-W41 | 离线实验 | 实时用户画像与窗口特征 | [小时窗口复算](v4/windows.json)，Flink 和 Feast 待联调 |
| A-W42 | 离线实验 | 在线学习与增量 Embedding 更新 | [逐批更新与历史损失](v4/operations.json)，按文件顺序回放，全量重训对照待补 |
| A-W43 | 离线实验 | TorchRec 分布式训练 | [单卡四分片](v4/shards.json) 与 [跨卡开销估算](v4/platform.json)，TorchRec 多机待测 |
| A-W44 | 离线实验 | Triton 与 ONNX Runtime 推理 | [ONNX 推理](v4/operations.json)，Triton 排队与并发待测 |
| A-W45 | 离线实验 | 数据、特征与效果漂移监测 | [分布漂移注入](v4/platform.json)，成熟标签告警待补 |
| A-W46 | 离线实验 | 自动重训练、模型审批与回滚 | [本地审批与指针回滚](v4/platform.json)，自动重训触发及实际服务回切待联调 |
| A-W47 | 服务接入 | 实验平台、流量隔离与冲突管理 | [稳定分桶](v4/platform.json) 与 [CUPED 模拟](policy.json)，真实曝光审计待补 |
| A-W48 | 服务接入 | 容量规划、高可用与服务降级 | [Go 并发控制、灰度回退](../../gateway/internal/gateway/search.go)， [并发压测与超时降级演练](v4/platform.json)，实例退出与扩容待测 |

## 架构研究

[HSTU](https://arxiv.org/abs/2402.17152) 将行为流建模为序列转换，分离门控、值、查询与键。实验保留 SiLU 打分、因果掩码、归一化和门控，采用长度 10、宽度 16 的单层实现，省略相对时间偏置与专用算子。全目录打分按 256 件分块。

[OneRec](https://arxiv.org/abs/2502.18965) 以序列生成统一召回与排序，结合偏好对齐。项目实验按一个商品 3 个码预测下一商品。若扩展为 10 件商品，解码步骤至少为 30，需比较解码延迟、无效码、重复率和列表效用。偏好训练需要同一上下文下可核验的列表比较。

[OneTrans](https://arxiv.org/abs/2510.26104) 统一用户行为序列与非序列特征交互。缩小设计以 10 个历史 token、用户和候选各 1 个 token 做联合打分，对照 DIN 与 SASRec，按候选重复计算和可共享历史计算分别测延迟。标准密集注意力每头 144 个位置对。

规模估算按参数和状态分别计算。1 亿商品、128 维 FP32 单表约 51.2 GB，计入两份 Adam 状态与梯度约 204.8 GB。TorchRec 按行切分可分摊同一大表，按表切分适合多个大小接近的表，均需测跨设备传输和热点倾斜。当前 3,000 商品、64 维 FP32 全量表仅 768,000 字节。FAISS 对照见 efficiency.json。

广告模拟以每次机会的竞争者最高价为成交价，根据当前累计消耗与线性目标决定是否出价。归因评估按 conversion_id 合并多触点，以转化前最后有效点击和窗口内均分为两种对照。增量评估需要随机留出用户组，用两组每人转化差和置信区间估计净增长。当前归因数据实验输出的是联合事件预测。

## 复现

工作区根目录运行。Amazon 元数据与评价位于 data/raw/amazon_reviews_2023，图文实验另读取 data/processed/amazon_reviews_2023/image_sample/manifest.json。fetch.py 校验下载文件，归因 gzip 只取前 16 MiB，读取前 16 万行。

```powershell
. ./scripts/activate-dev.ps1
uv pip install --system-certs -e './AisleRank[dev,experiments,telemetry,platform]'
python scripts/build-search-sample.py
python AisleRank/experiments/fetch.py
python -m aislerank.data.reviews
python -m aislerank.retrieval.multilingual
foreach ($task in "features","search","ablation","neural","channels","sampling","matching","diversity","efficiency","recommend","collaborative","sequence","generative","ctr","multitask","multimodal","policy","serving") {
    python -m "aislerank.evaluation.$task"
    if ($LASTEXITCODE) { throw $task }
}
```

新报告写入 data/processed，search、ablation、channels、sampling、neural 位于 esci 子目录，recommend 位于 search_sample。这里的 JSON 保存本轮结果。运行 python -m aislerank.evaluation.register 将最新生成的报告与本地 ranker.txt 登记到 data/processed/runs.db，模型名 aisle-lambdamart。发布前核对文件哈希和实验报告。固定种子 42 用于随机训练与模拟，HNSW 建图和耗时随运行环境变化。

## 服务发布与回滚

在 AisleRank 目录按 .env.example 配置。默认 hybrid 启用词面融合。RANK_MULTILINGUAL_DIR 加载 MiniLM 或命中标题缓存。RANK_RANKER_PATH 加载 LambdaMART。RANK_NEURAL_DIR 同时加载双塔与 Cross-Encoder。可选模型启动前需生成对应训练文件。每次切换更新 RANK_RELEASE 并重启。Redis 缓存键包含发布版本、引擎、目录 ID 和查询参数，TTL 为 60 秒。

RANK_ENGINE=elastic 时配置 RANK_ELASTIC_URL，执行 python -m aislerank.retrieval.elastic 发布索引。不同版本使用独立索引。Elastic.publish(previous) 先复制此前快照，再提交变化行及删除操作。命令行 --activate 选择已有别名目标。服务查询固定目录哈希对应的物理索引，回滚需同步恢复目录配置和服务进程。测试使用本机 8.17.3 单节点，HTTP 端口 19200。

RANK_METRICS_ENABLED=true 开启 /metrics，RANK_OTLP_ENDPOINT 指向 traces 接收端。RANK_POSTGRES_DSN 和 KAFKA_BOOTSTRAP_SERVERS 配置完成后，运行 python -m aislerank.data.export。导出按事件 ID 写入 PostgreSQL，Kafka 投递成功后标记 sent，消费端以 event_id 去重。外部组件的鉴权、保留周期和容量按部署环境配置。
