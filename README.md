# AisleRank

Product Discovery & Personalization Engine。当前为学习用服务骨架，检索、排序、推荐和评估核心实现留给学习者完成。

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

健康检查返回 200；合法业务请求当前返回 501，说明对应学习任务尚未实现，不能将它当作无结果搜索。非法请求返回 422。

## 单独克隆本仓库时

在 AisleRank 目录执行，使用自己的虚拟环境：

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e '.[dev]'
./.venv/Scripts/python.exe -m uvicorn aislerank.main:app --host 127.0.0.1 --port 8001 --reload
```

Linux/macOS 对应解释器路径为 `.venv/bin/python`。Python 要求 3.12 或以上；AisleAI 工作区依赖锁定位于 `environment/requirements.lock`，单仓库安装依赖范围见本仓库 `pyproject.toml`。

## 配置与目录

可将 `.env.example` 复制为本目录的 `.env` 后修改。配置以 `RANK_` 开头；进程环境变量优先于 `.env`。`.env` 按启动时的当前目录读取，因此建议从本仓库目录启动。`RANK_CATALOG_PATH` 预留给你生成的处理后目录，当前不会自动读取数据。

```text
src/aislerank/
├── main.py / config.py / http.py  # 应用、配置、日志、错误
├── api/                          # HTTP 入口
├── schemas/                      # 请求、商品、来源和返回格式
├── services/                     # 业务接线位置，当前返回未实现
├── data/                         # TODO：读取、清洗和字段映射
├── retrieval/                    # TODO：索引、召回与搜索
├── ranking/                      # TODO：排序和重排
├── recommendation/               # TODO：推荐和冷启动
└── evaluation/                   # TODO：指标与评估
```

先阅读 [学习任务](docs/learning-tasks.md)，从 `data/catalog.py:load_catalog()` 开始，再做 `retrieval/tfidf.py`，最后接到 `services/products.py`。原始详细规格见 [AisleRank.md](AisleRank.md)。

## 验证骨架

在已加载 AisleAI 环境的终端进入本仓库执行：

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

单独虚拟环境使用上述 `.venv` 解释器执行 `-m pytest` / `-m ruff`。这些检查只验证 HTTP 外壳、参数契约与代码规范，不代表算法完成或检索质量通过。模型、数据库、索引和真实数据均不需要用于启动或运行骨架测试。
