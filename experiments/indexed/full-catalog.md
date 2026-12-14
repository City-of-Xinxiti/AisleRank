# 全目录策略对照

本机目录版本 `2f53f73c61d6e9e6fd6e`。当前主服务运行 indexed 规则排序，候选服务通过独立端口加载全量索引。[验收汇总](catalog-report.json) 记录各项检查。

## 搜索

| 环节 | 实测 | 决策 |
| --- | --- | --- |
| [中文查询](chinese.json) | 500 个模板，属性解析错误 0 | 继续收集自然查询 |
| BGE、MiniLM | 各覆盖 420,510 行，IVF 各 650,058,107 字节 | 两路并行召回 |
| 近似检索 | BGE 99.20%，MiniLM 98.93% | 15 个查询选择 nprobe 32 和 64，指标为相对精确向量检索的 Recall@100 |
| TF-IDF、双塔 | 88,681 个标题词项，420,510 个双塔向量 | 作为可选通道 |
| [全量对照](comparison.json) | 512 个查询，每组检查 38,276 条卡片，必选与排除属性违例 0，空结果各 26 个 | 继续并行对照 |
| [ESCI 排序](catalog-ltr.json) | 200 条英文测试查询，标注候选内 BGE NDCG@10 为 0.78733，LambdaMART 为 0.77863，差值 95% 区间为 −0.02190 到 0.00409 | 保留实验开关 |

在线使用英语规范词查询 BGE，原始输入查询多语言模型。四路各取 300 条，以倒数排名加权，对全目录词面和商品族候选补分。耳机、假发等七组商品名支持语义扩召，新增记录须具备标题证据、BGE 命中及至少一路其他命中。属性、价格、币种、评分、来源行约束沿用主路径。显式价格与评分排序跳过模型。粗排前 300 条支持九维 LambdaMART，前 50 条支持 Cross-Encoder，两个开关默认关闭。

`comparison/channels.json` 保存各通道前十行号、父商品、分数、名次和独有候选数量。独有候选的相关性由标注确定。中文标注池由两种策略的前 100 条取并集，共 58,257 对，按规范词哈希划分训练、开发、测试。测试有 9,670 对待确认。按查询和来源行评估，2、3 级计入相关集合。完整正例查询参与 NDCG@10、池内 Recall@100 与 1,000 次配对 Bootstrap。查询模板与人工等级分开统计。

## 推荐

[时间留出](fusion-holdout.json) 使用 138,523 名用户，目标为首次出现在切分点后的新父商品四五星评价。训练期计算邻居与热门序列，内容向量使用目录标题。在线与离线共用融合函数，服务热门补位使用目录评价数，离线使用训练期频次。

| 策略 | Hit@10 | NDCG@10 |
| --- | ---: | ---: |
| 热门 | 0.716% | 0.00356 |
| ItemCF 加热门 | 1.406% | 0.00760 |
| ItemCF 加 BGE | 1.415% | 0.00781 |
| 90 天半衰期热度混排 | 0.996% | 0.00537 |
| 有向共现 | 1.081% | 0.00614 |
| 最近类目热门补位 | 1.356% | 0.00739 |

向量融合相对提升约 0.67%，绝对差值的 95% 区间为 −0.0354 至 0.0520 个百分点。[补位实验](trend-holdout.json) 与向量实验共用时间窗。后续选择策略时增加独立时间窗。当前推荐配置保持原值。

## 服务与发布

[HTTP 回放](http-replay.json) 由 Go 转发到全量候选服务，10 并发，15 个预热查询轮换和同一查询重复各 150 请求，P95 分别为 23.36、17.19 毫秒。应用内 TestClient 混合请求包含首次检索，基线与候选 P95 分别为 893、1,573 毫秒。首查优化继续跟踪 SQL 返回行数、候选数量和编码时间。

网关按 user_id 稳定分桶，匿名请求走主服务。GATEWAY_RANK_CANDIDATE 指向候选地址，GATEWAY_SEARCH_SHADOW 和 GATEWAY_SEARCH_CANARY 分别为影子和灰度百分比，默认均为 0。影子请求最多并行 4 个，跳过热词累计。灰度请求在三分之二超时预算内等待响应头，连接失败、超时或 5xx 时尝试主服务。GATEWAY_SEARCH_CONCURRENCY 限制搜索并发，0 表示关闭。两个比例归零并重启网关即可回退。Prometheus 的 rank_search_strategy_seconds 按策略版本与流量类型统计。

搜索响应的 strategy 通过前端事件的 experiment 回传。前端记录至少一半卡片进入视口的首次曝光。反馈训练按策略、目录、请求、位置和商品来源匹配曝光及其后 30 分钟的交互，输出各位置的点击、收藏、加购、购买和点击率。真实反馈增加后重新评估位置偏差和成对准确率。

## 复现

在工作区根目录使用开发环境。输入为 catalog-v2.db、reviews.parquet、titles.db、ESCI features.parquet、towers.pt、BGE 标题缓存和两个 ONNX 编码器。CUDA 环境需要 torch、numpy、tokenizers 与 onnx。构建采用 8,192 行分片，按标题和模型摘要复用已完成的分片，跨目录版本通过 vector_build.py 的 --previous 指定上一版目录。发布使用独立输出目录。

```powershell
. ./scripts/activate-dev.ps1
./AisleRank/scripts/full-catalog.ps1 -BuildVectors
python -m aislerank.evaluation.catalog_compare --label
python -m aislerank.evaluation.catalog_report
```

首次构建后省略 -BuildVectors 可复用索引。标注命令追加到 labels.jsonl，支持继续上次进度。附加排序对照使用 `python -m aislerank.evaluation.catalog_compare --towers --ltr --cross --out data/processed/v4/rerank`。

在独立终端进入 AisleRank 启动候选服务。主服务和候选服务共用同一目录与反馈库。

```powershell
$env:RANK_ENGINE="indexed"
$env:RANK_INDEX_PATH="../data/processed/v4/catalog-v2.db"
$env:RANK_VECTOR_ROOT="../data/processed/vectors"
$env:RANK_ENCODER_ROOT="../data/raw"
$env:RANK_TOWER_PATH="../data/processed/esci/towers.pt"
$env:RANK_RELEASE="full-v1"
python -m uvicorn aislerank.main:app --port 8003
```

本机验证使用网关候选地址 http://127.0.0.1:8003，灰度比例 100，独立临时反馈库。在工作区根目录执行 `python -m aislerank.evaluation.http_replay`。容器使用 deploy/compose.yaml 叠加 deploy/compose.vectors.yaml，候选为 BGE 与 MiniLM 两路，真实容器及集群运行单列验收。
