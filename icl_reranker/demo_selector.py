"""
Dual-alignment ICL demo selector (paper Section 3.3).

Standard ICL uses only query similarity to select demonstrations. DocRetriever
uses a joint metric of query semantic similarity + document visual similarity,
which outperforms uni-modal approaches (validated in paper Section 4 analysis).

Selection score = 0.5 * query_sim(q, q_demo) + 0.5 * doc_sim(d, d_demo)
Both similarities computed via pre-encoded hybrid embeddings.
"""
from __future__ import annotations

import torch
import json


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """
    Cosine similarity for 1-D (single-vector) or 2-D (multi-vector) tensors.

    For single-vector embeddings: standard cosine similarity.
    For multi-vector (ColPali-style) embeddings: ColBERT MaxSim —
      mean over query patches of max cosine sim across doc patches.
    """
    if a.dim() == 1:
        a = torch.nn.functional.normalize(a.unsqueeze(0), dim=-1)
        b = torch.nn.functional.normalize(b.unsqueeze(0), dim=-1)
        return (a * b).sum().item()
    else:
        # Multi-vector late interaction (MaxSim)
        a = torch.nn.functional.normalize(a, dim=-1)  # [Na, D]
        b = torch.nn.functional.normalize(b, dim=-1)  # [Nb, D]
        return (a @ b.T).max(dim=1).values.mean().item()


class DemoSelector:
    """
    Selects k most similar demonstrations for a target (query, document) pair.

    Usage:
        selector = DemoSelector(demo_pool_path, query_embeddings, doc_embeddings)
        demos = selector.select(query_emb, doc_emb, k=4)
    """

    def __init__(
        self,
        demo_pool_path: str,
        query_embeddings: dict[str, torch.Tensor],
        doc_embeddings: dict[str, torch.Tensor],
    ):
        """
        Args:
            demo_pool_path: path to jsonl file built by demo_builder.py
            query_embeddings: dict mapping query string -> dense Tensor
            doc_embeddings: dict mapping page path -> dense Tensor
        """
        self.demos = []
        with open(demo_pool_path) as f:
            for line in f:
                self.demos.append(json.loads(line))

        self.query_embeddings = query_embeddings
        self.doc_embeddings = doc_embeddings

    def select(
        self,
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        k: int = 4,
    ) -> list[dict]:
        """
        Return k demos with highest joint query+doc similarity to the target pair.

        Args:
            query_emb: dense embedding of target query
            doc_emb: dense embedding of target document page
            k: number of demos to retrieve

        Returns:
            list of k demo dicts (from demo pool jsonl)
        """
        scored = []
        for demo in self.demos:
            q_demo_emb = self.query_embeddings.get(demo['query'])
            d_demo_emb = self.doc_embeddings.get(demo['positive_page'])
            if q_demo_emb is None or d_demo_emb is None:
                continue

            q_sim = _cosine_sim(query_emb, q_demo_emb)
            d_sim = _cosine_sim(doc_emb, d_demo_emb)
            joint_score = 0.5 * q_sim + 0.5 * d_sim
            scored.append((joint_score, demo))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [demo for _, demo in scored[:k]]
