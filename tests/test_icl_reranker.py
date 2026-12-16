"""Unit tests for ICL demo builder, dual-alignment selector, and reranker."""

import json
from types import SimpleNamespace

from PIL import Image
import torch

from icl_reranker.demo_builder import build_demo_pool
from icl_reranker.demo_selector import DemoSelector
from icl_reranker.reranker import VLMReranker, _build_icl_context


def test_build_icl_context_includes_positive_and_negative():
    demos = [{
        "query": "What is Q4 revenue?",
        "reasoning_positive": "Table 2 lists Q4 revenue as $12M.",
        "reasoning_negative": "Only mentions Q1 headcount.",
        "label_positive": "Yes",
        "label_negative": "No",
    }]
    ctx = _build_icl_context(demos)
    assert "Answer: Yes" in ctx
    assert "Answer: No" in ctx
    assert "Table 2 lists Q4 revenue" in ctx
    assert "Only mentions Q1 headcount" in ctx


def test_demo_builder_rotates_models_and_validates(tmp_path):
    pos = tmp_path / "pos.png"
    neg = tmp_path / "neg.png"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(pos)
    Image.new("RGB", (16, 16), color=(0, 0, 255)).save(neg)

    called_models = []

    class FakeClient:
        def chat(self, model, prompt, images_b64, temperature, top_p):
            called_models.append(model)
            if "Audit Task" in prompt:
                return "Approved"
            # Identify which slot received the red (positive) image via bytes size/content
            # Here simply inspect which image matches pos by re-encoding
            import base64
            import io
            buf = io.BytesIO()
            Image.open(pos).convert("RGB").save(buf, format="JPEG")
            pos_b64 = base64.b64encode(buf.getvalue()).decode()
            if images_b64[0] == pos_b64:
                return (
                    "Document A: Yes\nReasoning A: Contains answer.\n"
                    "Document B: No\nReasoning B: Off-topic."
                )
            return (
                "Document A: No\nReasoning A: Off-topic.\n"
                "Document B: Yes\nReasoning B: Contains answer."
            )

    clients = [FakeClient(), FakeClient(), FakeClient()]
    cfg = {"reranker": {"models": ["m0", "m1", "m2"], "temperature": 0.2, "top_p": 0.95}}
    queries = [
        {"query": f"q{i}", "positive_page": str(pos), "negative_page": str(neg)}
        for i in range(3)
    ]
    out_path = tmp_path / "demos.jsonl"
    pool = build_demo_pool(queries, clients, cfg, str(out_path), seed=42)
    assert len(pool) == 3
    assert set(called_models) == {"m0", "m1", "m2"}
    assert all(d["reasoning_positive"] == "Contains answer." for d in pool)
    assert all(d["reasoning_negative"] == "Off-topic." for d in pool)


def test_demo_selector_and_reranker_scoring(tmp_path):
    page = tmp_path / "page.png"
    Image.new("RGB", (16, 16), color=(128, 128, 128)).save(page)

    pool_path = tmp_path / "pool.jsonl"
    demos = [
        {
            "query": "q_match",
            "positive_page": str(page),
            "negative_page": str(page),
            "reasoning_positive": "Direct match.",
            "reasoning_negative": "Irrelevant.",
        },
        {
            "query": "q_far",
            "positive_page": str(page),
            "negative_page": str(page),
            "reasoning_positive": "Unrelated.",
            "reasoning_negative": "Unrelated neg.",
        },
    ]
    pool_path.write_text("\n".join(json.dumps(d) for d in demos) + "\n")

    q_embs = {"q_match": torch.tensor([1.0, 0.0]), "q_far": torch.tensor([0.0, 1.0])}
    d_embs = {str(page): torch.tensor([1.0, 0.0])}
    selector = DemoSelector(str(pool_path), q_embs, d_embs)
    picked = selector.select(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), k=1)
    assert picked[0]["query"] == "q_match"

    class DummyBatch(dict):
        def to(self, device):
            return self

    class DummyProcessor:
        def __call__(self, text, images, return_tensors):
            return DummyBatch(input_ids=torch.zeros(1, 4, dtype=torch.long))

    class DummyTok:
        def encode(self, text, add_special_tokens=False):
            return [1] if text == "Yes" else [2]

    class DummyModel:
        device = torch.device("cpu")

        def eval(self):
            return self

        def __call__(self, **kwargs):
            logits = torch.zeros(1, 4, 5)
            logits[0, -1, 1] = 2.0  # Yes
            logits[0, -1, 2] = 0.0  # No
            return SimpleNamespace(logits=logits)

    reranker = VLMReranker(DummyModel(), DummyProcessor(), DummyTok(), selector, {"reranker": {"max_demos": 1}})
    score = reranker.score("q_target", str(page), torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    expected = torch.sigmoid(torch.tensor(2.0)).item()
    assert abs(score - expected) < 1e-5
