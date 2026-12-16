"""Unit tests for hybrid retrieval (sparsify, VisRAG/ColPali encoding, fusion)."""

from types import SimpleNamespace

from PIL import Image
import torch

from hybrid_retrieval.encode_visrag import encode_pages_visrag
from hybrid_retrieval.hybrid_search import hybrid_search, sparse_dot_product
from hybrid_retrieval.sparsify import sparsify


class MockTokenizer:
    def __init__(self, vocab: dict[str, int]):
        self._vocab = vocab

    def get_vocab(self) -> dict[str, int]:
        return self._vocab


def test_sparsify_handles_bpe_and_sentencepiece_prefixes():
    vocab = {
        "Ġrevenue": 0,   # GPT-2 / Qwen BPE space prefix
        "▁Revenue": 1,   # SentencePiece space prefix (same normalized token)
        "Ġthe": 2,       # stopword
        "123": 3,        # non-alphabetic
        "Ġchart": 4,
    }
    tok = MockTokenizer(vocab)
    logits = torch.tensor([2.5, 4.0, 9.0, 8.0, 1.5])
    sparse = sparsify(logits, tok, top_k=10, scale=100)

    assert "the" not in sparse
    assert "123" not in sparse
    assert "chart" in sparse
    assert "revenue" in sparse
    # Max aggregation keeps the larger score (~log1p(4.0) * 100 = 161)
    assert sparse["revenue"] == int(round(torch.log1p(torch.tensor(4.0)).item() * 100))


def test_hybrid_search_single_and_multi_vector():
    q_dense = torch.tensor([1.0, 0.0, 0.0])
    q_sparse = {"revenue": 200}
    d_dense = [
        torch.tensor([1.0, 0.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0]),
    ]
    d_sparse = [{"revenue": 100}, {"other": 100}]
    ranked = hybrid_search(q_dense, q_sparse, d_dense, d_sparse, lam=0.8, top_k=2)
    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]
    assert sparse_dot_product(q_sparse, d_sparse[0]) == 20000.0

    # Multi-vector (ColPali-style MaxSim)
    q_mv = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d_mv = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        torch.tensor([[-1.0, 0.0], [0.0, -1.0]]),
    ]
    ranked_mv = hybrid_search(q_mv, q_sparse, d_mv, d_sparse, lam=0.8, top_k=2)
    assert ranked_mv[0][0] == 0


def test_encode_visrag_respects_right_padding_and_nested_config(tmp_path):
    img_path = tmp_path / "page.png"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_path)

    class DummyBatch(dict):
        def to(self, device):
            return self

    class DummyProcessor:
        def __call__(self, text, images, return_tensors, padding):
            # Sample 0 ends at index 1 (right-padded), sample 1 ends at index 2
            return DummyBatch(
                input_ids=torch.zeros(len(images), 3, dtype=torch.long),
                attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long),
            )

    class DummyModel:
        device = torch.device("cpu")

        def eval(self):
            return self

        def __call__(self, **kwargs):
            # Distinct hidden vectors at each position so taking the wrong pad index fails
            h = torch.tensor([
                [[1.0, 0.0], [2.0, 0.0], [99.0, 0.0]],
                [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            ])
            return SimpleNamespace(hidden_states=[h])

        def lm_head(self, x):
            return torch.tensor([[3.0, 0.0]] * x.shape[0])

    tok = MockTokenizer({"Ġrevenue": 0, "Ġpad": 1})
    nested_cfg = {"hybrid": {"top_k_sparse": 4, "scale_factor": 100}}
    dense, sparse = encode_pages_visrag(
        [str(img_path), str(img_path)],
        DummyModel(),
        DummyProcessor(),
        tok,
        nested_cfg,
        batch_size=2,
    )
    assert torch.allclose(dense[0], torch.tensor([2.0, 0.0]))  # index 1, not pad index 2
    assert torch.allclose(dense[1], torch.tensor([3.0, 0.0]))  # index 2
    assert len(sparse) == 2 and "revenue" in sparse[0]
