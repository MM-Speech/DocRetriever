# DocRetriever

**DocRetriever：面向多模态文档检索的即插即用框架与综合评测基准**

[![KDD 2026](https://img.shields.io/badge/KDD-2026-blue)](https://kdd2026.kdd.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3770855.3817680-green)](https://doi.org/10.1145/3770855.3817680)
&nbsp;|&nbsp; [English](README.md)

## 简介

DocRetriever 是一个面向多模态文档检索的即插即用框架，针对现有视觉检索流程中的两个核心短板：（1）视觉编码器缺乏布局感知的稀疏词项信号；（2）基于 VLM 的重排序高度受限于上下文示例（in-context demonstration）的质量。框架包含三个模块：

1. **布局感知混合检索（`hybrid_retrieval/`）**：直接从单向量（VisRAG/DSE/VLM2Vec 风格）与后期交互（ColPali/ColQwen 风格）VLM 的 `lm_head` logits 中提取稀疏词项表示，并通过 min-max 归一化与稠密相似度融合（默认 `λ = 0.8`）。
2. **强化 ICL 重排序器（`icl_reranker/`）**：通过三方轮换共识与对比验证构建正负对比示例池，采用查询与文档双对齐打分检索示例，并基于下一个 token 的 `P(Yes) / (P(Yes) + P(No))` 对候选页逐点重排。
3. **MultiDocR 工具包（`multidocr/`）**：提供 IDCG 加权 `nDCG@10` 评测指标实现，以及基于 MMDocIR 构建 MultiDocR（313 份文档、2,581 条查询、五级相关性标注）的三阶段参考流水线。

> **说明与维护状态**
> 本仓库提供 DocRetriever 核心模块、配置结构、评测指标及单元测试的轻量级独立参考实现。本仓库不包含预构建示例池、处理后的 MultiDocR 标注数据及预训练模型权重；使用时请自行接入 HuggingFace/API 多模态模型并从原始发布方获取来源数据集（如 MMDocIR）。本仓库作为研究参考代码发布，处于有限维护状态。

## 环境安装

需要 Python 3.10+ 与 PyTorch 2.0+：

```bash
conda create -n docretriever python=3.10
conda activate docretriever
pip install -r requirements.txt
```

所需 NLTK 资源（`wordnet`、`stopwords`、`averaged_perceptron_tagger_eng`、`punkt_tab`）会在首次调用 `sparsify.py` / `build_benchmark.py` 时按需检查与加载；离线环境下会自动退化为内置停用词/正则分词，不会在 `import` 时阻塞。

运行纯 CPU 单元测试验证安装：

```bash
pytest tests/ -q
```

## 快速上手

### 1. 混合检索（VisRAG 风格）

```python
import yaml
from hybrid_retrieval.encode_visrag import encode_pages_visrag
from hybrid_retrieval.hybrid_search import hybrid_search

config = yaml.safe_load(open("config.yaml"))
# 由用户自行加载任意暴露 .lm_head 与 hidden_states 的单向量 VLM：
dense_reps, sparse_reps = encode_pages_visrag(
    ["page1.png", "page2.png"], model, processor, tokenizer, config
)
results = hybrid_search(
    query_dense, query_sparse, dense_reps, sparse_reps,
    lam=config["hybrid"]["lambda"], top_k=10
)
```

### 2. 强化 ICL 重排序器

```python
import yaml
from icl_reranker.demo_selector import DemoSelector
from icl_reranker.reranker import VLMReranker

config = yaml.safe_load(open("config.yaml"))
# query_embeddings: dict[query_str, Tensor], doc_embeddings: dict[page_path, Tensor]
selector = DemoSelector("path/to/demo_pool.jsonl", query_embeddings, doc_embeddings)
reranker = VLMReranker(model, processor, tokenizer, selector, config)
ranked = reranker.rerank(query, candidate_pages, query_emb, doc_embs)
```

### 3. MultiDocR 加权 nDCG@10 评测

```python
import torch
from multidocr.evaluate import compute_weighted_ndcg

# similarity_scores: [n_queries, n_docs]
# relevance_scores: list[list[int]] 或 Tensor [n_queries, n_docs]，取值 1~5
results = compute_weighted_ndcg(similarity_scores, relevance_scores, k=10)
print(f"加权 nDCG@10: {results['weighted_ndcg']:.4f}")
```

## 代码结构

```text
DocRetriever/
├── README.md                    # 英文说明文档
├── README_zh.md                 # 中文说明文档
├── LICENSE
├── config.yaml                  # 超参数与模型路径配置
├── requirements.txt
├── hybrid_retrieval/            # 贡献一：布局感知稀疏嵌入 + 混合检索
│   ├── encode_visrag.py         # 单向量 VLM 编码（VisRAG/DSE/VLM2Vec 风格）
│   ├── encode_colpali.py        # 后期交互 VLM 编码（ColPali/ColQwen 风格）
│   ├── sparsify.py              # 稀疏嵌入：词形还原 + 过滤 + logit 处理
│   └── hybrid_search.py         # Min-max 归一化分数融合
├── icl_reranker/                # 贡献二：强化 ICL 重排序器
│   ├── demo_builder.py          # 示例池构建：对比验证 + 三方轮换共识
│   ├── demo_selector.py         # 双对齐示例检索（查询相似度 + 文档相似度）
│   └── reranker.py              # 逐点 VLM 打分：P(Yes) / (P(Yes) + P(No))
├── multidocr/                   # 贡献三：MultiDocR 评测工具包
│   ├── evaluate.py              # IDCG 加权 nDCG@10 评测指标
│   ├── build_benchmark.py       # 基于 MMDocIR 构建 MultiDocR 的参考流水线
│   └── README.md                # 数据格式、可用性与评测指南
└── tests/                       # 覆盖各核心模块的纯 CPU 单元测试
```

## 配置说明

所有超参数和模型标识集中在 `config.yaml` 中配置，包括混合融合权重 `lambda = 0.8`、稀疏词项预算 `top_k_sparse = 256`、量化倍率 `scale_factor = 100`、示例构建参数与 `max_demos = 4`。源代码中不硬编码任何模型名称或权重路径。

## 技术细节

### 混合检索（Section 3.2）

- **VisRAG 风格（单向量）**：使用提示词 `"Represent this document in one word:"`，按 `attention_mask` 提取最后一个有效 token 的隐状态作为稠密向量，并通过 `lm_head` 映射得到稀疏词项权重。
- **ColPali 风格（后期交互）**：保留逐 patch 稠密嵌入用于 MaxSim 匹配，并对有效 patch 的 `lm_head` logits 做跨 patch 最大池化导出稀疏权重。
- **稀疏化流程**：依次执行 `log(1 + ReLU(x))`、剥离 SentencePiece（`▁`）与 BPE（`Ġ`）空格前缀、过滤非字母 token 与英文停用词、NLTK WordNet 词形还原（同词元取最大值）、截断保留 top-256 词项，并按 `×100` 量化为整数。
- **分数融合**：`S = λ · sim_norm(稠密) + (1 − λ) · sim_norm(稀疏)`，稠密与稀疏分数各自独立执行 min-max 归一化，默认 `λ = 0.8`。

### 强化 ICL 重排序器（Section 3.3, Appendix A）

- **对比示例池构建**：将每条查询的正例页（`d+`）与困难负例页（`d−`）随机排布为 A/B 对；仅当提议模型正确判定 `d+` 为 `Yes`、`d−` 为 `No`，且轮换验证模型核验推理链与页面图像事实一致时，才收录进示例池。
- **双对齐示例选择**：按 `0.5 · sim(q, q_demo) + 0.5 · sim(d, d_demo)` 检索前 `k = 4` 条对比示例。
- **逐点打分**：基于下一个输出 token 的 logit 计算 `P(Yes) / (P(Yes) + P(No))`，无需微调宿主 VLM。

### MultiDocR 评测基准（Section 3.4, Appendix C）

- **规模**：313 份文档，2,581 条查询，五级细粒度相关性标注（`1 -> 10, 2 -> 5, 3 -> 1, 4 -> 0, 5 -> 0`）。
- **来源**：基于 MMDocIR（Dong et al., EMNLP 2025: https://arxiv.org/abs/2501.08828）扩展构建，详见 [multidocr/README.md](multidocr/README.md)。
- **评测指标**：IDCG 加权平均 `nDCG@10`（`multidocr/evaluate.py`）。

## 局限性（Limitations）

在实际应用或参考本方法时，需注意以下技术与工程边界：

1. **逐点重排序的推理延迟**：带多模态 ICL 示例的逐点 VLM 重排序相比双塔检索或轻量重排器会显著增加单次查询耗时，更适合对精度敏感的离线或批量检索场景，而非严格受限的在线低延迟场景。
2. **稀疏提取的词表与语种假设**：`sparsify.py` 依赖模型 `lm_head` 的词表语义对齐以及英文纯字母过滤、停用词与词形还原；若迁移至中文或其他非英文高密度文档，需相应调整过滤与分词规则。
3. **对分词方式与示例池质量的依赖**：`P(Yes)/(P(Yes)+P(No))` 打分要求所用分词器将 `"Yes"` 和 `"No"` 映射为单个 token，且重排序表现受所选宿主 VLM 能力及对比示例池质量影响。
4. **基准重建结果差异**：`multidocr/build_benchmark.py` 为参考构造脚本，需用户自行接入 VLM API 与候选检索器（`retrieve_candidates`）；不同底层模型和检索栈生成的查询集合与相关性分数会与论文标注版本存在差异。

## 第三方资源与合规说明

本仓库不二次分发任何第三方数据集或模型权重。论文涉及的外部基准（如 MMDocIR）及宿主多模态模型请直接从原发布方获取，并遵守其各自许可协议。

## 引用

```bibtex
@inproceedings{hu2026docretriever,
  title     = {DocRetriever: A Plug-and-Play Framework for Multimodal Document Retrieval with Comprehensive Benchmark},
  author    = {Hu, Ruofan and Zhu, Menghui and Zhu, Jieming and Chen, Bo and Xu, Shengyang and Hong, Minjie and Yang, Xiaoda and Zhou, Sashuai and Tang, Li and Jin, Tao and Zhao, Zhou},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '26)},
  year      = {2026},
  doi       = {10.1145/3770855.3817680}
}
```

## 致谢

感谢 MMDocIR 的作者（Dong et al., EMNLP 2025）公开其评测基准。MultiDocR 在其工作的基础上构建。

## License

MIT（见 [LICENSE](LICENSE)）。
