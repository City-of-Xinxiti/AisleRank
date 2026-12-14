# 七阶段本地验收

[开发指南](../../AisleRank.md) · [48 项证据表](../README.md) · [部署说明](../../deploy/README.md)

本轮数据存放于工作区 data/processed/v4。报告保留独立的数据范围、实验单位和基线，开发集用于方案选择。[全目录服务](../indexed/full-catalog.md) 使用 420,510 条记录。早期实验使用 3,000 条样本、TF-IDF 与 BM25 的 RRF 融合，评级和价格排序保留用户选择。

## 1. 搜索与商品意图

[原始文件校验和](snapshot.json) 覆盖 420,510 条目录记录与 5,847,572 条评价。titles.db 提供 FTS5 标题检索和来源行号，reviews.parquet 保存散列用户、父商品、变体、评分及时间。全量标题库用于离线抽查。线上商品详情仍来自配置的 JSONL 快照。

[240 条规则生成查询](queries.jsonl) 由 20 个词组、4 种问法和 3 种条件组合产生。[模板回归](chinese.json) 的属性检查错误为零，前缀补全命中 14/20。模板共享词表，衡量规则回归。review_queue.jsonl 保存全量标题库中待复核的候选、来源和行号。人工确认数为 0，真实中文实体 F1、Recall@10、NDCG@10 待标注。

在服务样本上，吉他首位是 Takamine 电箱吉他，洗面奶首位是 Cloud 9 洁面产品，咖啡机返回空列表和“咖啡滤纸”“咖啡机配件”建议。词典匹配品牌和型号。标题规则识别吉他、咖啡机、麦克风和洁面用品的部分商品关系。品牌与型号命中后限制标题，长尾别名与套装需继续抽查。

## 2. 召回与排序

[语义检索](semantic.json) 用 ESCI US 开发集 200 条查询检索 27,739 个商品标题，未标注商品按零增益计。BGE small 英文模型使用 CLS 和查询提示，BERT 使用最后一层隐藏状态掩码均值。BGE 的 Recall@100 为 81.46%，NDCG@10 为 0.58825，BERT 为 34.38% 和 0.17261。[词面 RRF](../channels.json) 为 72.39% 和 0.51016。服务通过 RANK_MULTILINGUAL_DIR 指向对应模型目录选用向量通道。服务有相似度阈值和业务筛选，需重新测量最终列表。

[固定标注池](listwise.json) 使用字符三元组 DSSM、TF-IDF 和 BM25。按查询长度、数字与最高词面覆盖率学习通道权重，训练后 DSSM 平均占比超过 97%，NDCG@10 为 0.76073，等权为 0.78992。ListNet 与 ListMLE 的三种子均值为 0.77655、0.75916。学习权重留在离线。RANK_ADAPTIVE_FUSION 默认关闭，启用后两路词面均命中至少 100 条时向量通道最多取 20 条，其他查询最多取 100 条。

## 3. 推荐与个性化

[CUDA 实验](interests.json) 按用户与父商品保留首次 4–5 星评价。取全局时间 80% 分位为界，候选为训练期热门 12,000 件商品，目标为候选集内首个后续新商品。训练采样 30,000 个序列对，在 49,437 位符合条件的用户中固定种子抽取 1,024 位。ItemCF Hit@10 为 2.73%。旧实验的 193 位用户与 3,000 件商品另表记录。

缩小方案采用 32 维向量、1 轮训练、63 个随机负样本。YouTube DNN 式历史池化、MIND 动态路由与 ComiRec 多头兴趣使用相同候选。SIM 直接取相关历史，ETA 用符号哈希筛选，SDIM 按哈希相似阈值聚合。GraphSAGE 式均值聚合和 PinSage 式两跳加权使用训练图。历史最多取 32 条，测试仅 21 位用户超过 10 条。多兴趣服务策略按最近行为和历史商品取最多四个种子，轮转合并内容和共现候选。RANK_MULTI_INTEREST_PERCENT 默认 0，与 ItemCF 共享互斥层。

## 4. 深度模型与策略

- [点击预估](operations.json) 在 Criteo 相同 50,000 行训练、10,000 行测试上比较 Wide & Deep、低秩 DCNv2、DLRM 式点积和 DeepFM。最高 AUC 为 0.64094，见 DLRM。另比较[联合转化损失三倍权重](weighted-multitask.json)与[原权重](../multitask.json)。
- [图文实验](multimodal.json) 每类 16 件，融合分类准确率 87.5%。按类目留出时仅在其他两类选权重。真实时间冷启动待测。
- [语义码消歧](generative.json) 在同一模型内比较目录序和标题相似度。Hit@10 持平，NDCG@10 从 0.23223 降至 0.21968。
- [模拟决策](decision.json) 用四状态、两动作、20 步会话比较折扣率 0 与 0.9。另在随机处理样本上拟合双模型，比较前 20% 触达的净增量。随机三触点分别做末次和均分归因。

## 5–7. 事件、训练与发布

[小时窗口](windows.json) 按首次到达去重，窗口结束后保留十分钟迟到时间，边界时刻关闭窗口。模拟事件 19,000 条，重复 1,000 条，迟到 759 条，2,000 个窗口与 DuckDB 复算一致。

[单卡四分片](shards.json) 通过 PyTorch 对 65,536 行、64 维表执行五次 SGD，更新值与整表一致。TorchRec 规划按行切分单个大表，多个独立表按访问量分配。1 亿行、128 维 FP32 表与梯度、两份优化器状态共 204.8 GB。8 卡均分每卡 25.6 GB，单批 4,096 个样本、每样本 20 次查表时预估远端向量 36.7 MB。跨卡带宽、热点倾斜与通信重叠待实测。

[推理与更新](operations.json) 使用 Wide & Deep，比较原生与 ONNX 输出，Top-10 一致，最大误差低于 0.000001。按文件顺序每 2,000 行先预测再更新，并回放训练行。更新实验独立于静态测试结果。

[本地演练](platform.json) 包括已知分布偏移、稳定分桶、审批拦截、清单指针回退、向量超时注入与 1/4/8 并发的应用内测试。切换使用同一模型文件与不同索引标识。外部组件、真实流量和集群故障见部署说明。

## 复现

从 AisleAI 工作区根目录运行。首次执行使用本地 Amazon 原始数据。第 2 阶段完整编码标题需要数分钟。Windows GPU 环境单独安装 CUDA 版 PyTorch，省略 --gpu-python 时使用当前解释器。

```powershell
. ./scripts/activate-dev.ps1
uv pip install -e './AisleRank[dev,experiments,operations,telemetry,platform]'
python scripts/build-search-sample.py
python AisleRank/experiments/fetch.py
python -m aislerank.data.reviews
uv venv --python .venv/Scripts/python.exe data/processed/gpu
uv pip install --python data/processed/gpu/Scripts/python.exe torch==2.9.1+cu128 --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install --python data/processed/gpu/Scripts/python.exe numpy pandas pyarrow scikit-learn duckdb
python -m aislerank.evaluation.v4 --gpu-python data/processed/gpu/Scripts/python.exe
```

单阶段追加 --stage 1 至 --stage 7。第 3 阶段读取第 1 阶段的评价快照，第 4 阶段依赖样本评价，第 7 阶段读取第 6 阶段的 ONNX 和原搜索训练生成的 ranker.txt。第 7 阶段登记 MLflow 本地模型版本。更换商品标题或模型时使用新工作区重建向量缓存。
