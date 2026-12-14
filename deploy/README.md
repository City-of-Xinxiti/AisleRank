# AisleRank 部署与联调

## 本机

[Windows 单机部署与模拟回放](local/README.md) 提供 Elasticsearch、PostgreSQL、Kafka、Flink、Feast 和 Triton 的安装、启停与联调命令。

[实验入口](../experiments/v4/README.md) 生成目录、评价快照、事件回放文件与 ONNX。本机 HTTP 与 gRPC 对照使用临时端口和临时生成的 Protobuf 客户端。

```powershell
python AisleRank/deploy/rpc_check.py
python -m aislerank.evaluation.v4 --stage 5
```

## 容器环境

下列命令从 AisleAI 根目录执行。将 RANK_DB_PASSWORD 设为本地 PostgreSQL 连接密码，使用 URL 安全字符。Compose 的端口均绑定本机。先生成 search_sample 目录。

```powershell
docker compose -f AisleRank/deploy/compose.yaml config --quiet
docker compose -f AisleRank/deploy/compose.yaml up -d --build
docker compose -f AisleRank/deploy/compose.yaml logs --tail 20 migrate outbox
docker compose -f AisleRank/deploy/compose.yaml --profile inference up -d triton
```

检查 8001 端口的 /healthz、/readyz 和 /metrics。migrate 执行 Alembic 升级，Rank 将行为与待投递记录写入同一 PostgreSQL 事务，outbox 持续投递 Kafka。Triton 读取第六阶段生成的 click/1/model.onnx，HTTP 端口 8100。Prometheus 使用 9090，Grafana 使用 3000。图表包括服务耗时、零结果率、事件接收延迟和策略请求量。

## 分离部署的任务

| 任务 | 输入与运行方式 | 验收 |
| --- | --- | --- |
| Flink | 在可访问 kafka:9092 的 SQL Client 安装 Kafka SQL 连接器，执行 [flink.sql](flink.sql) | aisle-hourly 按用户、小时与行为输出 upsert，核对重放去重和迟到边界 |
| Spark | 把事件 Parquet 放入 /warehouse/events，运行 spark-submit /jobs/spark_features.py /warehouse/events /warehouse/hourly | 对齐用户、窗口关闭时间和点击/曝光计数 |
| Feast | 将 deploy/features 挂载为 /jobs/features，配置 Redis 和共享仓库，执行 feast apply | 用相同用户和截止时间对比历史检索、物化值和在线读数 |
| Airflow 2 | 将 rank_dag.py 放入 DAG 目录，worker 挂载 /jobs 和 /warehouse，并安装 Spark 与 Feast CLI | 验证小时调度、回填、失败重试及并发写入 |
| Kubernetes | 提供 aislerank:v5 镜像、含 catalog-v2.db 的 rank-catalog 只读共享卷、rank-platform Secret 和资源指标服务，先运行 python -m aislerank.data.worker upgrade，再应用 kubernetes.yaml，单独部署 outbox 进程 | 搜索副本就绪、滚动更新、扩缩容、回滚和实例退出 |

## 真实环境验收清单

- 单独部署流计算、批处理和特征任务。验证 Kafka 到仓库的落盘、窗口状态清理、跨节点画像一致性及数据保留。当前 Kubernetes 清单用于搜索副本，反馈由 PostgreSQL 共享，热词计数保存在实例内。
- 用独立集群压测 Triton 动态批次与排队时间，核对单请求输出。TorchRec 记录实际分片策略、热点流量、每卡峰值与跨卡吞吐。
- 为灰度和影子流量提供可追溯的索引、模型和缓存版本。重放历史请求，记录增删商品、服务实例退出、降级和真实恢复时间。
- 在真实分流前登记主指标、护栏、功效、最小样本量与停止规则。核对分配、曝光、转化和同层互斥。完成告警到重训、审批、回切与生产监控的联调。

本机运行结果见 [v5 验证记录](local/results.md)。
