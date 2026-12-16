"""
Hybrid retrieval score fusion (paper Section 3.2, Eq. 2).

S_hybrid(D, Q) = lambda * Sim_norm(dense_D, dense_Q)
               + (1-lambda) * Sim_norm(sparse_D, sparse_Q)

where Sim_norm is min-max normalized similarity.
lambda = 0.8 (paper Section 3.2).
"""
from __future__ import annotations

import torch


def _minmax_normalize(scores: torch.Tensor) -> torch.Tensor:
    """Min-max normalize a score vector to [0, 1]."""
    s_min = scores.min()
    s_max = scores.max()
    denom = (s_max - s_min).clamp(min=1e-9)
    return (scores - s_min) / denom


def sparse_dot_product(query_sparse: dict, doc_sparse: dict) -> float:
    """Dot product between two sparse dicts (integer weights)."""
    score = 0.0
    for token, q_weight in query_sparse.items():
        if token in doc_sparse:
            score += q_weight * doc_sparse[token]
    return score


def hybrid_search(
    query_dense: torch.Tensor,
    query_sparse: dict,
    doc_dense_list: list[torch.Tensor],
    doc_sparse_list: list[dict],
    lam: float = 0.8,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """
    Rank documents by hybrid score.

    For ColPali-style multi-vector dense embeddings, uses max-sim (late interaction):
      sim(Q, D) = mean over query patches of max over doc patches of cosine sim.
    For VisRAG-style single-vector dense embeddings, uses standard cosine similarity.

    Args:
        query_dense: Tensor [hidden_dim] or [num_q_patches, hidden_dim]
        query_sparse: dict {token: int_weight}
        doc_dense_list: list of Tensor per document
        doc_sparse_list: list of dict per document
        lam: dense weight (0.8 per paper)
        top_k: number of results to return

    Returns:
        list of (doc_index, hybrid_score) sorted by score descending
    """
    if len(doc_dense_list) != len(doc_sparse_list):
        raise ValueError(
            f"doc_dense_list ({len(doc_dense_list)}) and doc_sparse_list "
            f"({len(doc_sparse_list)}) must have equal length"
        )
    n_docs = len(doc_dense_list)
    if n_docs == 0:
        return []

    # Dense scores
    dense_scores = torch.zeros(n_docs)
    q = query_dense
    is_multi_vector = q.dim() == 2

    for i, d in enumerate(doc_dense_list):
        if is_multi_vector:
            # Late interaction: mean of max cosine sim across patches
            q_norm = torch.nn.functional.normalize(q, dim=-1)     # [Nq, H]
            d_norm = torch.nn.functional.normalize(d, dim=-1)     # [Nd, H]
            sim_matrix = q_norm @ d_norm.T                        # [Nq, Nd]
            dense_scores[i] = sim_matrix.max(dim=1).values.mean()
        else:
            q_norm = torch.nn.functional.normalize(q.unsqueeze(0), dim=-1)
            d_norm = torch.nn.functional.normalize(d.unsqueeze(0), dim=-1)
            dense_scores[i] = (q_norm * d_norm).sum()

    # Sparse scores
    sparse_scores = torch.tensor(
        [sparse_dot_product(query_sparse, doc_sparse_list[i]) for i in range(n_docs)],
        dtype=torch.float32,
    )

    # Min-max normalize independently
    dense_norm = _minmax_normalize(dense_scores)
    sparse_norm = _minmax_normalize(sparse_scores)

    # Weighted combination (Eq. 2)
    hybrid_scores = lam * dense_norm + (1 - lam) * sparse_norm

    # Top-k
    top_indices = hybrid_scores.topk(min(top_k, n_docs)).indices.tolist()
    return [(idx, hybrid_scores[idx].item()) for idx in top_indices]
