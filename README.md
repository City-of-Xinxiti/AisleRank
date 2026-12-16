# AisleRank

商品检索、个性化推荐与交互反馈。配置默认值 hybrid 使用 TF-IDF、BM25 和 RRF。本机使用 [indexed 全量目录与反馈训练](experiments/indexed/README.md)。

- [v4.0 开发指南](AisleRank.md) 定义 48 个工作包的输入、依赖、代表方案和验收标准。
- [七阶段学习路线](docs/learning-tasks.md) 从中文搜索案例开始，按阶段安排业务讨论、实验和复盘。
- [48 项验收进度与实验说明](experiments/README.md) 区分离线结果、服务开关和待交付内容。

[七阶段本地实测与统一运行入口](experiments/v4/README.md) · [平台部署与集群验收](deploy/README.md)

## 在 AisleAI 工作区启动

在主仓库根目录加载环境并安装两个本地包（首次执行，以及重建环境后执行）：

```powershell
. ./scripts/activate-dev.ps1
uv pip install --python .venv/Scripts/python.exe --system-certs -e './AisleRank[dev]' -e './AislePilot[dev]'
cd AisleRank
python -m uvicorn aislerank.main:app --host 127.0.0.1 --port 8001 --reload
```

- 健康检查：<http://127.0.0.1:8001/healthz>
- 接口文档：<http://127.0.0.1:8001/docs>
- 查询示例：<http://127.0.0.1:8001/v1/products/search?q=headphones>

健康检查返回 200，不自动加载目录。配置目录后，搜索/详情可用；未配置、目录为空或加载失败返回 503，商品/来源记录不存在返回 404。推荐按访客 ID 读取历史与近期反馈。非法请求返回 422。

## 单独克隆本仓库时

在 AisleRank 目录执行，使用自己的虚拟环境：

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e '.[dev]'
./.venv/Scripts/python.exe -m uvicorn aislerank.main:app --host 127.0.0.1 --port 8001 --reload
```

Linux/macOS 对应解释器路径为 `.venv/bin/python`。Python 要求 3.12 或以上；AisleAI 工作区依赖锁定位于 `environment/requirements.lock`，单仓库安装依赖范围见本仓库 `pyproject.toml`。

## 配置与目录

可将 `.env.example` 复制为本目录的 `.env` 后修改。配置以 `RANK_` 开头；进程环境变量优先于 `.env`。`.env` 按启动时的当前目录读取，因此建议从本仓库目录启动。`RANK_CATALOG_PATH` 指定一个未压缩元数据 JSONL 文件，或使用 `RANK_CATALOG_PATHS` JSON 数组指定多个文件。首次搜索/详情请求加载一次，并缓存不可变目录和索引；更换文件后重启进程。文件名必须不同，以便现有来源格式能区分记录。

工作区根目录运行 `python scripts/build-search-sample.py` 后，可在本目录 `.env` 中设置：

```dotenv
RANK_CATALOG_PATHS=["../data/processed/search_sample/meta_All_Beauty.jsonl","../data/processed/search_sample/meta_Appliances.jsonl","../data/processed/search_sample/meta_Musical_Instruments.jsonl"]
```

脚本默认各取前 1,000 行（共 3,000 行），保留原始字段和行顺序，输出 SHA-256 与上游 revision 清单。这是有明确来源的工程样本，不是随机采样或相关性标注。也可直接配置完整原始文件，但内存、索引耗时尚未做全量性能验证。`RANK_CATALOG_ID` 不设置时从规范化目录内容生成版本标识。

## 运行选择

- 冰箱、洗衣机、烤箱和耳机按标题主体筛选。整机搜索会区分商品、附带物品和适配对象。明确搜索“冰箱滤芯”“洗衣机排水泵”“烤箱加热管”或“耳机支架”时按配件匹配。索引检索还会扩展 refrigerator / fridge、washer / washing machine 和耳机相关同义词，整机特征参与相关性排序。
- Amazon Reviews 2023 的 All Beauty、Appliances 和 Musical Instruments 三份元数据采用 USD 假设。存在价格且缺失币种时，接口返回 `currency="USD"` 和 `currency_assumed=true`。原有 SQLite 索引在查询时应用同一规则。
- 默认 `RANK_ENGINE=hybrid`，使用 TF-IDF、BM25 和按名次融合。可单独选择 tfidf、bm25 或 elastic。中文输入示例有“吉他弦”“麦克风必须无线”。硬属性按词典匹配，预算与币种使用结构化过滤。
- 在工作区根目录执行 `python -m aislerank.data.reviews`，再设置 `RANK_REVIEW_EVENTS=../data/processed/search_sample/events.jsonl`。重启后可通过 `GET /v1/recommendations?user_id=visitor-a` 获取推荐。前端反馈记录到 RANK_FEEDBACK_DB 指定的 SQLite 文件。
- 默认每组 2 条，每页 10 条。指定 group_id 展开，详情通过 source_dataset 和 source_record_id 定位。score 保存召回得分，默认融合后按查询覆盖、配件规则、融合分与平滑评分排序。
- 验证命令为 `python -m pytest -q` 和 `ruff check src tests`。模型、搜索索引和平台配置参见实验说明。
