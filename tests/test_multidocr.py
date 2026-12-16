"""Unit tests for MultiDocR evaluation metric and benchmark helpers."""

import torch

from multidocr.build_benchmark import _jaccard, _yes_response, annotate_relevance, classify_query
from multidocr.evaluate import compute_weighted_ndcg


def test_weighted_ndcg_accepts_list_and_tensor_relevance():
    sim = torch.tensor([
        [0.9, 0.8, 0.1, 0.0],
        [0.1, 0.2, 0.9, 0.8],
    ])
    rel_list = [
        [1, 2, 5, 5],  # perfect ranking -> nDCG = 1.0
        [1, 5, 5, 5],  # worst ranking for top-1 -> low nDCG
    ]
    res_list = compute_weighted_ndcg(sim, rel_list, k=4)
    res_tensor = compute_weighted_ndcg(sim, torch.tensor(rel_list), k=4)

    assert abs(res_list["weighted_ndcg"] - res_tensor["weighted_ndcg"]) < 1e-6
    assert abs(res_list["per_query_ndcg"][0].item() - 1.0) < 1e-6
    assert res_list["per_query_weights"].sum().item() - 1.0 < 1e-6
    # Query 0 has higher IDCG than Query 1, so weighted_ndcg > mean_ndcg
    assert res_list["weighted_ndcg"] > res_list["mean_ndcg"]


def test_weighted_ndcg_handles_empty_or_all_irrelevant():
    sim = torch.tensor([[0.5, 0.2]])
    rel = [[5, 5]]
    res = compute_weighted_ndcg(sim, rel, k=2)
    assert res["weighted_ndcg"] == 0.0
    assert res["mean_ndcg"] == 0.0


def test_build_benchmark_helpers():
    assert _jaccard("revenue growth in 2024", "revenue growth in 2024") == 1.0
    assert _jaccard("alpha beta", "gamma delta") == 0.0
    assert _yes_response("Yes, it does.") is True
    assert _yes_response("No") is False
    assert _yes_response("Unclear") is False
    assert classify_query("How many bars?", lambda p: "counting") == "counting"
    assert annotate_relevance("q", "p.png", lambda p, image_path=None: "Score: 2") == 2
    assert annotate_relevance("q", "p.png", lambda p, image_path=None: "invalid") == 5
