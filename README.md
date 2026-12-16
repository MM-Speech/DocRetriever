# DocRetriever

**DocRetriever: A Plug-and-Play Framework for Multimodal Document Retrieval with Comprehensive Benchmark**

[![KDD 2026](https://img.shields.io/badge/KDD-2026-blue)](https://kdd2026.kdd.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1145%2F3770855.3817680-green)](https://doi.org/10.1145/3770855.3817680)
&nbsp;|&nbsp; [中文文档](README_zh.md)

## Overview

DocRetriever is a plug-and-play framework for multimodal document retrieval that addresses two gaps in existing visual retrieval pipelines: (1) visual encoders lack layout-aware sparse lexical signals, and (2) VLM-based rerankers depend heavily on the quality of in-context demonstrations. DocRetriever introduces three components:

1. **Layout-aware hybrid retrieval (`hybrid_retrieval/`)**: extracts sparse lexical representations directly from VLM LM-head logits for both single-vector (VisRAG/DSE/VLM2Vec-style) and late-interaction (ColPali/ColQwen-style) encoders, fused with dense similarity via min-max normalization (`λ = 0.8`).
2. **Reinforced ICL reranker (`icl_reranker/`)**: constructs contrastive demonstration pairs verified by rotational tri-party consensus, selects demonstrations via dual-alignment (query + document similarity), and scores candidate pages pointwisely with `P(Yes) / (P(Yes) + P(No))`.
3. **MultiDocR toolkit (`multidocr/`)**: implements the IDCG-weighted `nDCG@10` evaluation metric and the three-stage benchmark construction reference pipeline built on top of MMDocIR (313 documents, 2,581 queries, 5-level relevance).

> **Scope & Maintenance.**
> This repository provides a lightweight, standalone reference implementation of DocRetriever's core modules, configuration schema, evaluation metric, and unit tests. Pre-built demonstration pools, processed MultiDocR annotations, and VLM checkpoints are not distributed in this repository; users plug in their own HuggingFace/API VLMs and source datasets (such as MMDocIR) obtained from the original providers. This codebase is shared as a research reference under limited maintenance.

## Installation

Requires Python 3.10+ and PyTorch 2.0+:

```bash
conda create -n docretriever python=3.10
conda activate docretriever
pip install -r requirements.txt
```

NLTK resources (`wordnet`, `stopwords`, `averaged_perceptron_tagger_eng`, `punkt_tab`) are checked lazily on first use in `sparsify.py` / `build_benchmark.py`, with graceful offline fallbacks if downloads are unavailable.

Verify the installation with the CPU unit test suite:

```bash
pytest tests/ -q
```

## Quick Start

### 1. Hybrid Retrieval (VisRAG-style)

```python
import yaml
from hybrid_retrieval.encode_visrag import encode_pages_visrag
from hybrid_retrieval.hybrid_search import hybrid_search

config = yaml.safe_load(open("config.yaml"))
# Load any single-vector VLM exposing `.lm_head` and hidden states:
dense_reps, sparse_reps = encode_pages_visrag(
    ["page1.png", "page2.png"], model, processor, tokenizer, config
)
results = hybrid_search(
    query_dense, query_sparse, dense_reps, sparse_reps,
    lam=config["hybrid"]["lambda"], top_k=10
)
```

### 2. Reinforced ICL Reranker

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

### 3. MultiDocR Weighted nDCG@10 Evaluation

```python
import torch
from multidocr.evaluate import compute_weighted_ndcg

# similarity_scores: [n_queries, n_docs]
# relevance_scores: list[list[int]] or Tensor [n_queries, n_docs], values in {1..5}
results = compute_weighted_ndcg(similarity_scores, relevance_scores, k=10)
print(f"Weighted nDCG@10: {results['weighted_ndcg']:.4f}")
```

## Repository Structure

```text
DocRetriever/
├── README.md
├── README_zh.md
├── LICENSE
├── config.yaml                  # User-configurable hyperparameters and model names
├── requirements.txt
├── hybrid_retrieval/            # Contribution 1: Layout-aware sparse + hybrid retrieval
│   ├── encode_visrag.py         # Single-vector VLM encoding (VisRAG/DSE/VLM2Vec style)
│   ├── encode_colpali.py        # Late-interaction VLM encoding (ColPali/ColQwen style)
│   ├── sparsify.py              # Sparse embedding: lemmatization + filtering + logit processing
│   └── hybrid_search.py         # Min-max normalized score fusion
├── icl_reranker/                # Contribution 2: Reinforced ICL reranker
│   ├── demo_builder.py          # Demo pool: contrastive verification + rotational consensus
│   ├── demo_selector.py         # Dual-alignment demo retrieval (query + doc similarity)
│   └── reranker.py              # Pointwise VLM scoring: P(Yes) / (P(Yes) + P(No))
├── multidocr/                   # Contribution 3: MultiDocR benchmark toolkit
│   ├── evaluate.py              # IDCG-weighted nDCG@10 metric
│   ├── build_benchmark.py       # Reference pipeline to construct MultiDocR from MMDocIR
│   └── README.md                # Data format, availability, and evaluation guide
└── tests/                       # CPU unit tests for all core modules
```

## Configuration

All hyperparameters and model identifiers are centralized in `config.yaml`, including hybrid fusion weight `lambda = 0.8`, sparse token budget `top_k_sparse = 256`, integer quantization `scale_factor = 100`, demo pool generation parameters, and `max_demos = 4`. No model weights or model IDs are hardcoded in the source files.

## Method Summary

### Hybrid Retrieval (Section 3.2)

- **VisRAG-style (single-vector):** Prompts the VLM (`"Represent this document in one word:"`), extracts the final non-padding token hidden state for dense similarity, and projects it through `lm_head` for sparse lexical weights.
- **ColPali-style (late-interaction):** Retains per-patch dense embeddings for MaxSim scoring and max-pools `lm_head` logits across valid patches for sparse weights.
- **Sparsification:** Applies `log(1 + ReLU(x))`, strips SentencePiece (`▁`) and BPE (`Ġ`) prefixes, filters non-alphabetic tokens and English stopwords, lemmatizes via NLTK WordNet (max aggregation per lemma), retains top-256 terms, and quantizes by `×100`.
- **Fusion:** `S = λ · sim_norm(dense) + (1 − λ) · sim_norm(sparse)` with independent min-max normalization and default `λ = 0.8`.

### Reinforced ICL Reranker (Section 3.3, Appendix A)

- **Contrastive demo pool construction:** Pairs each ground-truth positive page (`d+`) with a hard negative (`d−`) in randomized A/B order; accepts a demonstration only when the proposer labels `d+` as `Yes` and `d−` as `No` and an independent rotating validator approves the reasoning against the image.
- **Dual-alignment demo selection:** Retrieves top-`k` (`k = 4`) demonstrations using `0.5 · sim(q, q_demo) + 0.5 · sim(d, d_demo)`.
- **Pointwise scoring:** Computes `P(Yes) / (P(Yes) + P(No))` over the next-token logits without fine-tuning the host VLM.

### MultiDocR Benchmark (Section 3.4, Appendix C)

- **Scale:** 313 documents, 2,581 queries, 5-level graded relevance annotations (`1 -> 10, 2 -> 5, 3 -> 1, 4 -> 0, 5 -> 0`).
- **Provenance:** Built on top of MMDocIR (Dong et al., EMNLP 2025: https://arxiv.org/abs/2501.08828). See [multidocr/README.md](multidocr/README.md) for data format and construction details.
- **Metric:** IDCG-weighted mean `nDCG@10` (`multidocr/evaluate.py`).

## Limitations

Users adapting or building on DocRetriever should keep the following practical boundaries in mind:

1. **Reranking inference latency:** Pointwise VLM reranking with multimodal ICL demonstrations substantially increases per-query latency compared to bi-encoder retrieval or lightweight rerankers; it is best suited to precision-critical or offline/batch settings rather than tight real-time latency budgets.
2. **Language and tokenizer assumptions in sparse extraction:** `sparsify.py` relies on LM-head vocabulary alignment, alphabetic filtering, and English NLTK lemmatization/stopwords. Non-English or morphologically dense scripts (e.g., CJK) require adapting the filtering and tokenization rules.
3. **Host VLM tokenization and demo pool sensitivity:** Pointwise `P(Yes)/(P(Yes)+P(No))` scoring requires a tokenizer where `"Yes"` and `"No"` map to single tokens, and reranking accuracy depends on the capability of the chosen VLM and the quality of the constructed demonstration pool.
4. **Benchmark construction variance:** Running `multidocr/build_benchmark.py` requires plugging in your own VLM API and retrieval stack (`retrieve_candidates`); regenerated query sets and relevance labels will vary with the underlying models and prompts used.

## Third-Party Resources & Licensing

This repository does not redistribute third-party datasets or model weights. All external datasets and models referenced in the paper—including MMDocIR and any host VLMs—must be obtained directly from their original providers and used in accordance with their respective licenses.

## Citation

```bibtex
@inproceedings{hu2026docretriever,
  title     = {DocRetriever: A Plug-and-Play Framework for Multimodal Document Retrieval with Comprehensive Benchmark},
  author    = {Hu, Ruofan and Zhu, Menghui and Zhu, Jieming and Chen, Bo and Xu, Shengyang and Hong, Minjie and Yang, Xiaoda and Zhou, Sashuai and Tang, Li and Jin, Tao and Zhao, Zhou},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD '26)},
  year      = {2026},
  doi       = {10.1145/3770855.3817680}
}
```

## Acknowledgments

We thank the authors of MMDocIR (Dong et al., EMNLP 2025) for making their benchmark publicly available. MultiDocR is built upon their work.

## License

MIT (see [LICENSE](LICENSE)).
