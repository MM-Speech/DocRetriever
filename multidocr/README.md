# MultiDocR Benchmark

## Overview

MultiDocR is a comprehensive multimodal document retrieval benchmark designed to evaluate retrieval systems across diverse query types and document modalities. The benchmark comprises **313 documents** and **2,581 queries**, annotated with a **5-level relevance scale** (1 = most relevant, 5 = irrelevant). Queries span seven types: numerical, entity, boolean, abstractive, comparison, counting, and visual. MultiDocR is built upon [MMDocIR (Dong et al., EMNLP 2025)](https://arxiv.org/abs/2501.08828).

## Data Availability

The processed MultiDocR annotations are not distributed in this repository due to upstream data licensing constraints.

We provide `build_benchmark.py` as a reference pipeline to construct a MultiDocR-style benchmark from MMDocIR, which is publicly available. Note that `retrieve_candidates` in `build_benchmark.py` is a stub where users should plug in their own retrieval stack, and regenerated splits will vary with the chosen VLM and retriever.

- MMDocIR paper: https://arxiv.org/abs/2501.08828

## Download MMDocIR

MultiDocR is constructed from MMDocIR. To obtain the source data:

1. Visit the MMDocIR paper page: https://arxiv.org/abs/2501.08828
2. Download the dataset from their official repository (link provided in the paper).
3. Ensure the downloaded directory has the following structure:

```
mmDocIR/
├── queries.jsonl
└── pages.jsonl
```

## Reproducing MultiDocR

Once MMDocIR is downloaded, run `build_benchmark.py` to reproduce MultiDocR. You must supply a VLM call function; configure the proposer model in `config.yaml`.

```python
from multidocr.build_benchmark import build_multidocr

def my_vlm_call(prompt, image_path=None):
    # Your VLM API call here
    # Set proposer_model in config.yaml
    ...

build_multidocr(
    mmDocIR_path="path/to/mmDocIR",
    output_path="path/to/output",
    vlm_call_fn=my_vlm_call
)
```

The script will write the reproduced benchmark files to `output_path`.

## Data Format

The benchmark uses three JSONL files:

**queries.jsonl** — one query per line:
```json
{"query_id": "q1", "query": "...", "query_type": "visual"}
```

**pages.jsonl** — one document page per line:
```json
{"page_id": "p1", "page_path": "path/to/page.png", "doc_id": "d1"}
```

**relevance.jsonl** — one relevance annotation per line:
```json
{"query_id": "q1", "page_id": "p1", "relevance": 2}
```

Relevance values range from 1 (most relevant) to 5 (irrelevant).

## Evaluation

Use `evaluate.py` to compute Weighted nDCG against the MultiDocR relevance labels:

```python
from multidocr.evaluate import compute_weighted_ndcg
import torch

# similarity_scores[i, j] = retrieval score for query i, doc j
similarity_scores = torch.tensor(...)
# relevance_scores[i, j] = human relevance label (1-5, 1=most relevant)
relevance_scores = torch.tensor(...)

results = compute_weighted_ndcg(similarity_scores, relevance_scores, k=10)
print(f"Weighted nDCG@10: {results['weighted_ndcg']:.4f}")
```

## Relevance Scale

MultiDocR uses a 5-level graded relevance scale. Levels 4 and 5 receive a score of 0 in the gain function, reflecting that tangentially relevant and irrelevant pages should not contribute to retrieval credit.

| Level | Meaning | Score |
|-------|---------|-------|
| 1 | Directly answers query from visual content | 10 |
| 2 | Highly relevant | 5 |
| 3 | Partially relevant | 1 |
| 4 | Tangentially relevant | 0 |
| 5 | Irrelevant | 0 |

## Acknowledgment

> MultiDocR is built upon MMDocIR (Dong et al., EMNLP 2025). We thank the authors for making their benchmark publicly available.
>
> [MMDocIR Paper](https://arxiv.org/abs/2501.08828)
