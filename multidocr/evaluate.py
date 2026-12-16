"""
Weighted nDCG@10 evaluation metric for MultiDocR (paper Section 3.4, Appendix C).

Relevance scale (input): 1=most relevant, 5=irrelevant
Internal mapping: {1->10, 2->5, 3->1, 4->0, 5->0}

Weighted mean: each query weighted by its IDCG@k. Queries with more
relevant pages (higher IDCG) count more — they represent harder retrieval
scenarios where system reliability matters most.
"""

from __future__ import annotations

import torch


def compute_weighted_ndcg(
    similarity_scores: torch.Tensor,
    relevance_scores: list[list[int]] | torch.Tensor,
    k: int = 10,
) -> dict:
    """
    Compute weighted mean nDCG@k across all queries.

    Args:
        similarity_scores: Tensor [n_queries, n_docs], higher = more similar
        relevance_scores: list of lists [n_queries, n_docs],
                          values 1-5 (1=most relevant, 5=irrelevant)
        k: cutoff rank (default 10)

    Returns:
        dict with keys:
          'weighted_ndcg': scalar — IDCG-weighted average nDCG@k
          'mean_ndcg': scalar — standard unweighted average nDCG@k
          'per_query_ndcg': Tensor [n_queries]
          'per_query_weights': Tensor [n_queries]
    """
    n, m = similarity_scores.shape
    k = min(k, m)  # cannot rank more docs than exist
    if k == 0 or n == 0:
        zeros = torch.zeros(n, device=similarity_scores.device)
        return {
            'weighted_ndcg': 0.0,
            'mean_ndcg': 0.0,
            'per_query_ndcg': zeros,
            'per_query_weights': zeros,
        }

    # Map relevance scale: 1->10, 2->5, 3->1, 4->0, 5->0
    rel_map = {1: 10, 2: 5, 3: 1, 4: 0, 5: 0}
    rows = relevance_scores.tolist() if isinstance(relevance_scores, torch.Tensor) else relevance_scores
    mapped = [[rel_map[int(s)] for s in row] for row in rows]
    rel_tensor = torch.tensor(mapped, dtype=torch.float32,
                              device=similarity_scores.device)

    # Top-k indices by similarity
    _, topk_indices = torch.topk(similarity_scores, k, dim=1)  # [n, k]

    # Relevance of top-k items
    topk_rel = torch.gather(rel_tensor, 1, topk_indices)  # [n, k]

    # DCG@k
    positions = torch.arange(2, k + 2, dtype=torch.float32,
                             device=similarity_scores.device)
    discounts = torch.log2(positions)
    dcg = (topk_rel / discounts).sum(dim=1)  # [n]

    # IDCG@k (ideal ranking)
    ideal_rel, _ = torch.sort(rel_tensor, dim=1, descending=True)
    idcg = (ideal_rel[:, :k] / discounts).sum(dim=1)  # [n]

    # nDCG@k per query
    ndcg = torch.zeros_like(dcg)
    mask = idcg > 0
    ndcg[mask] = dcg[mask] / idcg[mask]

    # IDCG-based weights (normalized to sum=1 over valid queries)
    weights = torch.zeros_like(idcg)
    if mask.any():
        weights[mask] = idcg[mask] / idcg[mask].sum()

    weighted_mean = (ndcg * weights).sum() if mask.any() else torch.tensor(0.0)
    standard_mean = ndcg[mask].mean() if mask.any() else torch.tensor(0.0)

    return {
        'weighted_ndcg': weighted_mean.item(),
        'mean_ndcg': standard_mean.item(),
        'per_query_ndcg': ndcg,
        'per_query_weights': weights,
    }


if __name__ == "__main__":
    # Minimal usage example
    sim = torch.rand(5, 20)   # 5 queries, 20 candidate docs
    rel = [[1, 3, 5, 5, 2, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]] * 5
    results = compute_weighted_ndcg(sim, rel, k=10)
    print(f"Weighted nDCG@10: {results['weighted_ndcg']:.4f}")
    print(f"Standard nDCG@10: {results['mean_ndcg']:.4f}")
