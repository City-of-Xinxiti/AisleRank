# AisleRank 学习任务

本文件的 A-01 等是骨架导航编号，原始完整规格仍保留在 `AisleRank.md`。先完成第一条可运行搜索链路，再扩展实验。

## 已经搭好的部分

- `main.py` / `config.py` / `http.py`：启动、配置、请求日志、健康检查和错误响应。
- `api/routes.py`：搜索、详情、推荐的路由与基础格式校验。
- `schemas/catalog.py`：商品、来源、搜索/推荐请求返回格式。
- `services/products.py`：已接入懒加载、召回、过滤、排序选项、分组分页与精确来源详情；推荐仍未实现。
- `tests/test_rank_shell.py`：只验证服务外壳与契约，不验证任何算法效果。
- `data/catalog.py`：已实现单个商品元数据 JSONL 文件的加载、parent_asin 映射、图片结构、缺失值清洗、缺失名称兜底及加载统计。重复 parent_asin 先保留；评论加载不属于该函数。
- `tests/test_catalog_loading.py` / `tests/test_catalog_images.py`：验证目录清洗和多图片尺寸契约。
- `retrieval/tfidf.py`：已实现词面基线；`tests/test_search.py` 验证召回、预算不漏选、分组补齐与展开；`evaluation/metrics.py` 已实现可手算验证的 Recall/NDCG。

## 第一阶段：实现基础搜索

| 顺序 | 你要实现的文件 | 学习任务 | 完成时应能证明 |
| --- | --- | --- | --- |
| A-01 基础已实现 | `src/aislerank/data/catalog.py` | 已完成读取、映射、基础清洗和重复记录保留；数据版本及图文追溯设计待后续完善 | fixture 测试及三个类别各 100 条真实记录抽样验证通过；尚非全量验证 |
| A-02 已实现基线 | `src/aislerank/retrieval/tfidf.py` | 标题/描述/特征、TF-IDF、余弦得分、无匹配处理 | fixture 验证通过；真实相关性指标待标注集 |
| A-02 接线已完成 | `src/aislerank/services/products.py` | 目录、召回、预算/最低评分、分组分页和排序选项 | HTTP 返回真实样本；未知价格不满足硬预算 |
| A-03 已实现 | `services/products.py:get_product` | 父 ID 加来源精确查详情 | 404 区分于目录失败的 503；不合并多条记录的属性 |
| A-04 公式已实现 | `evaluation/metrics.py` | Recall@K、NDCG@K；标注集及实验划分待完成 | 公式可手算核验，不宣称真实检索质量 |

建议先读 `schemas/catalog.py` 与 `load_catalog()`，了解已确定的映射和清洗规则，再实现检索。加载器保留同一 parent_asin 的多条元数据，后续索引、详情接口需明确如何组织这些记录；不能按商品 ID 删除其所有评论。评论应由独立流程读取。

当前工作区已有 Amazon 元数据和图片样本，但它们不提供完整的查询相关性标注；不能仅凭这些商品记录宣称检索质量提升。按完整规格选择、核验 ESCI 等相关性数据，或者先用明确标记的工程 fixture 验证程序。

## 后续按需求扩展

| 任务 | 位置 | 你要完成的内容 |
| --- | --- | --- |
| A-05 推荐 | `recommendation/recommender.py` | 定义交互数据与划分，建立热门/协同过滤等基线，处理冷启动 |
| A-06 排序 | `ranking/reranker.py` | 在可重复基线之上实现排序/重排与消融 |
| 更复杂召回 | `retrieval/` | 确认需求后再加 BM25、向量、混合召回、双塔或 ANN |

后续实验还未创建训练脚本或预填模型实现。写到哪个阶段，再补对应实现和有意义的测试。

## 目前运行时会发生什么

`GET /healthz` 返回 200，并给出索引是否已加载。配置目录后搜索/详情可用；未配置目录返回 503，推荐仍返回 501。下一阶段重点是多语言查询理解、相关性标注与评估、属性证据及学习排序，不把词面匹配当作功能核实。
