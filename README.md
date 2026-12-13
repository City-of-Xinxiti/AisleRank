# AisleRank

Product Discovery & Personalization Engine。已实现商品元数据加载、TF-IDF 基线召回、过滤、分组分页和详情。多语言语义检索、评论证据、个性化、学习排序和推荐尚未实现。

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

健康检查返回 200，不自动加载目录。配置目录后，搜索/详情可用；未配置、目录为空或加载失败返回 503，商品/来源记录不存在返回 404。推荐仍返回 501。非法请求返回 422。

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

```text
src/aislerank/
├── main.py / config.py / http.py  # 应用、配置、日志、错误
├── api/                          # HTTP 入口
├── schemas/                      # 请求、商品、来源和返回格式
├── services/                     # 懒加载、过滤、排序选项、分组与详情
├── data/                         # 已实现：Amazon metadata JSONL 读取与基础清洗
├── retrieval/                    # TF-IDF 索引、召回、查询能力边界
├── ranking/                      # TODO：排序和重排
├── recommendation/               # TODO：推荐和冷启动
└── evaluation/                   # Recall@K / NDCG@K；真实标注评估集待建立
```

先阅读 [学习任务](docs/learning-tasks.md)。建议按 `data/catalog.py` → `retrieval/tfidf.py` → `services/products.py` 理解数据、召回与业务规则的分工。原始详细规格见 [AisleRank.md](AisleRank.md)。

`load_catalog(Path(...))` 接收单个未压缩的 Amazon 商品元数据 JSONL 文件，使用 `parent_asin` 作为商品 ID，保留全部有效图片及其尺寸。它不会自动扫描目录，也不接受评论数据。调用示例（工作区根目录）：

```python
from pathlib import Path
from aislerank.data.catalog import load_catalog

products = load_catalog(
    Path("data/raw/amazon_reviews_2023/metadata/meta_All_Beauty.jsonl")
)
```

缺失商品名称时，若有描述、特征、有效图片、价格或平均评分，则使用明确标注“商品名称缺失”的展示文本；无有效 ID 或没有任何可用商品信息的记录跳过并统计。无效价格/币种/链接保留为空，不猜测币种。相同 `parent_asin` 的记录先全部保留，日志统计重复数量；后续建立检索索引和详情查找时需另定聚合规则。`score` 始终为空，平均评分不映射成排序分数。来源暂沿用文件名和原始物理行号，不改写原文件；完整数据版本与追溯设计后续单独完善。

文件不存在、JSON 损坏、行内容不是对象或误传评论记录会明确报错。正常完成后日志记录加载、跳过及清洗统计。商品模型还保留 description、features、average_rating、rating_number；评分不进入词面检索文本。

## 基线搜索行为

TF-IDF 用标题（重复一次提升标题词的影响）、描述、功能特征建立英文词/双词索引，L2 归一化后计算余弦相似度。标题加权只是透明的初始假设，尚未通过相关性评估调优。零分/OOV 查询返回空结果，不用无关商品补满。

- `q` 必填；当前仅支持关键词召回。中日韩查询、明显的 must/without 等硬属性表达和 under 50 等自然语言预算返回 422，避免冒充已理解约束。这里是保守的能力边界检查，不是完整语义解析器；其他自然语言表达也不保证正确理解。多语言转换尚待实现。
- `max_price` 必须带 `currency`。先检查所有正相关候选的预算/币种，再截取结果；未知价格或币种不能通过硬预算。`min_rating` 过滤未知或不足的平均分。
- `sort=relevance` 为默认；`price_asc` 必须指定币种并排除未知价格；`rating_desc` 按原始平均分排序，同时显示评价数。
- `top_k=10` 是每页卡片数（1–50），`page=1`。默认 `per_group_limit=2`，按 parent_asin 对整个默认结果序列限额后分页，优先将其他组补入页面；记录不足时不凑数。同一组剩余记录通过同一查询加 `group_id` 查看，保留原查询及全部过滤条件，使用 page 分页。
- 返回 items、groups（当前页各组的全部匹配数量）、total_matches（限额前）、total_groups、visible_total（默认限额后，或展开组内数量）、page、has_more。展开不会改变默认结果的分页。
- 详情可传 `source_dataset` 与 `source_record_id` 精确定位搜索命中的记录；二者必须一起传。仅按父 ID 查找时返回第一条记录。

`score` 只代表文本相似度，不能用来证明支持某功能、佩戴舒适或商品更好。当前没有评论分析、翻译、完整商品类别识别或 LLM 调用。Recall/NDCG 按父 ID 计分：同 ID 重复卡片占位置，但不会重复得分；无相关标签时返回 0，应单独报告样本情况。

## 验证骨架

在已加载 AisleAI 环境的终端进入本仓库执行：

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

单独虚拟环境使用上述 `.venv` 解释器执行 `-m pytest` / `-m ruff`。测试验证 HTTP 外壳、参数契约、图片结构和基于工程 fixture 的目录清洗，不代表检索算法完成或质量通过。模型、数据库、索引和真实数据均不需要用于启动或运行测试。
