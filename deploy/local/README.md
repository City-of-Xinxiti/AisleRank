# AisleRank v5 Windows 单机环境

[购物页面](http://127.0.0.1:5185) 通过 [Go 网关](http://127.0.0.1:8095/readyz) 访问 Rank 和现有 Pilot。默认基线处理用户查询，网关为 5% 的访客异步复制搜索请求到候选实例。独立实例使用 8011、8012、8013 端口。原 8001 和 8090 保持原配置。

从 AisleAI 根目录运行。运行库、模型、日志、密码与发布状态位于 `.tools/rank-local`。脚本校验 PID 和创建时间。服务随关机退出。

```powershell
$stack = "./.tools/rank-local/feast-env/Scripts/python.exe"
$manager = "AisleRank/deploy/local/stack.py"
& $stack $manager status
& $stack $manager start
./.venv/Scripts/python.exe -X utf8 AisleRank/deploy/local/verify.py
./.venv/Scripts/python.exe -X utf8 AisleRank/deploy/local/faults.py
```

停止全部本机实例用 `& $stack $manager stop`。操作单项时追加服务名，例如 `& $stack $manager status outbox stream`。

## 请求与反馈

| 服务 | 端口 | 功能 |
| --- | ---: | --- |
| frontend / gateway | 5185 / 8095 | 前端预览、访客签名、限流、灰度与影子流量 |
| rank / replica / candidate | 8011 / 8012 / 8013 | 基线、共享状态验证副本、候选策略 |
| elastic | 19200 | Elasticsearch 8.17.3 按目录版本召回标题与描述，rank-v5-live 指向核验完成的索引 |
| postgres | 15432 | PostgreSQL 16.8 保存列表、事件、画像代次、投递记录与发布审计 |
| redis | 6379 | DB 0 存放 Feast 特征，DB 1 存放画像和搜索缓存 |
| kafka | 9092 | Kafka 3.9.0 传递 aisle-feedback、aisle-hourly，历史导入单独写入 aisle-legacy-feedback |
| flink | 8081 | [Flink 1.20.1 作业](http://127.0.0.1:8081/jobs/overview) 按用户、小时和行为去重计数 |
| feast | 6566 | Feast 0.49.0 服务读取 Redis 中的小时点击与曝光 |
| triton | 8100 | Triton 2.53.1 CPU 执行 rank_query、rank_cross 和 click |

`outbox` 启动前执行 Alembic 迁移。投递按事件 ID 去重，失败指数退避，5 次后转入对应的 .dead 主题。列表有效期 24 小时，每小时清理。Flink 每 30 秒做一次检查点，接受小时结束后 10 分钟内到达的事件，空闲状态保存 8 小时。单机重启从 Kafka 主题起点重建。stream 按秒合并同一小时的更新并写入 Feast。Rank 只使用当前小时的有效特征。

候选策略融合 BGE、多语言、标题 TF-IDF、双塔与 Elasticsearch。硬过滤后粗排，前 300 条精排，Cross-Encoder 处理前 50 条。搜索页面沿用 page_strategy。首屏外部召回或推理异常时切换词面排序，已固定的语义分页返回 503。候选服务不可用时网关转到基线，目录或策略不匹配返回 409。各实例的 /metrics 提供分阶段延迟、通道候选量、策略请求、待投递时长和死信数。

## 数据与发布

```powershell
$env:RANK_POSTGRES_DSN = "postgresql://rank:$(Get-Content .tools/rank-local/pg.secret -Raw)@127.0.0.1:15432/postgres"
$catalog = (Invoke-RestMethod http://127.0.0.1:8011/readyz).catalog
./.venv/Scripts/python.exe -m aislerank.evaluation.feedback_job --catalog $catalog --root .tools/rank-local/training --origin live
./.venv/Scripts/python.exe -X utf8 AisleRank/deploy/local/rollout.py evaluate AisleRank/deploy/local/synthetic.json
```

历史库导入使用 `python -m aislerank.data.worker import --sqlite <文件>`，逐条校验并输出 SHA-256。默认来源为 legacy。模拟库导入时将进程变量 RANK_EVENT_ORIGIN 设为 synthetic。训练按来源和目录建立快照，点击归因窗口 30 分钟，按请求时间划分训练集和验证集。模拟任务将归因时钟前移 1801 秒。至少 30 个可配对请求且验证准确率大于 0.5 时登记 MLflow 模型。数据库位于训练目录下的 runs.db，模型按来源分别登记。

本机操作命令统一以 `./.venv/Scripts/python.exe -X utf8 AisleRank/deploy/local/rollout.py` 开头。

- `stage <训练报告路径>` 核对 live 模型摘要与验证准确率。用 stack.py 停止并启动 candidate 加载候选权重。
- `evaluate <评分文件>` 对同一目录的两套服务执行影子搜索。评分结构见 [synthetic.json](synthetic.json)。
- `promote <独立人工评分文件> <百分比>` 要求 source 为 independent_human，至少 30 个查询，前十覆盖完整，NDCG@10 提高，池内 Recall@10 持平或提高，候选 P95 在 300 毫秒以内。支持 1、5、10、25、50、100。网关逐请求核对签名与候选快照。
- `rollback` 将候选分配设为 0。评估和流量变更记录在 rank_audit。

## 重建环境

安装命令为 `./.venv/Scripts/python.exe AisleRank/deploy/local/install.py`。使用 uv、Python 3.12、curl.exe 和 tar.exe，核对归档 SHA-256，在独立环境安装 JDK 17、Feast 及编译工具。Triton 使用工作区 `data/processed/gpu/Lib/site-packages/torch/lib` 中的 CUDA 12 运行库和独立的 ONNX Runtime 1.20.1。

准备 [全目录产物](../../experiments/indexed/full-catalog.md)、[点击模型](../../experiments/v4/README.md)、向量索引、towers.pt 和 cross.pt。主环境安装 AisleRank 的 dev、experiments、vectors、platform、telemetry、operations 依赖。网关使用工作区 Go，前端使用 Node 和现有依赖。

```powershell
./.venv/Scripts/python.exe AisleRank/deploy/local/install.py
./.venv/Scripts/python.exe -m aislerank.ranking.serve
./.tools/go/bin/go.exe -C gateway build -o ../.tools/rank-local/gateway-v5.exe ./cmd/gateway
npm.cmd --prefix frontend run build
& $stack $manager start redis elastic postgres kafka flink feast triton
./.venv/Scripts/python.exe -m aislerank.data.elastic_snapshot data/processed/v4/catalog-v2.db
& $stack $manager start outbox stream rank replica candidate gateway frontend
```

## 模拟回放

`./.venv/Scripts/python.exe -X utf8 AisleRank/deploy/local/replay.py` 使用独立 SQLite 生成模拟事件并验证导出、聚合与物化。回放使用 search_sample 的样本索引，首次在 AisleRank 目录设 RANK_ELASTIC_URL 为 http://127.0.0.1:19200 后运行 `../.venv/Scripts/python.exe -m aislerank.retrieval.elastic`。

[模型标注](synthetic.json) 按查询和父商品记录基线、原向量策略和 v5 候选前十的并集，共 6 个查询。模型根据商品标题判断，3 表示直接匹配，2 表示可替代或包含目标商品，1 表示附属商品或关键条件证据不足，0 表示商品类型不符。咖啡机将电动整机评为 3，手冲壶和冷萃壶评为 2，单独滤杯评为 1。无线麦克风以标题中的麦克风连接形式为依据。每条查询的分数依次为 NDCG@10、池内 Recall@10，后者以 2 和 3 级为相关。指标取查询均值。

模拟器用固定种子 42 重放 60 个列表，按相关等级和位置抽取点击，按固定频率生成收藏、加购、购买。训练将模拟时钟推进 1,801 秒，按请求时间划分训练和验证。候选权重只写入本轮目录。模拟指标用于回归检查，人工标注和访客反馈单独统计。

[验证结果与测量条件](results.md)
