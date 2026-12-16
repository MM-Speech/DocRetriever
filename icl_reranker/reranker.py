"""
Pointwise VLM reranker with reinforced ICL (paper Section 3.3, Eq. 3).

score(q, d) = P(Yes | I_{q,d,s}) / (P(Yes | I_{q,d,s}) + P(No | I_{q,d,s}))

where I_{q,d,s} = instruction + query + document page + k ICL demonstrations.
"""
from __future__ import annotations

import torch
from PIL import Image
from .demo_selector import DemoSelector


RERANKER_SYSTEM_PROMPT = """\
Given a text query and a document screenshot, determine whether the screenshot \
contains sufficient and directly relevant information to fully answer the query. \
Pay close attention to any visible text, tables, or figures within the image.

Answer with exactly one word: Yes or No.
"""


def _build_icl_context(demos: list[dict]) -> str:
    """Format contrastive ICL demonstrations (positive + negative) as context."""
    if not demos:
        return ""
    parts = ["Here are contrastive examples to guide your judgment:\n"]
    for i, demo in enumerate(demos, 1):
        entry = (
            f"Example {i} (Positive):\n"
            f"Query: {demo['query']}\n"
            f"Reasoning: {demo['reasoning_positive']}\n"
            f"Answer: {demo.get('label_positive', 'Yes')}\n"
        )
        if demo.get('reasoning_negative'):
            entry += (
                f"\nExample {i} (Negative):\n"
                f"Query: {demo['query']}\n"
                f"Reasoning: {demo['reasoning_negative']}\n"
                f"Answer: {demo.get('label_negative', 'No')}\n"
            )
        parts.append(entry)
    return "\n".join(parts) + "\n"


class VLMReranker:
    """
    Reranks candidate document pages using a VLM with reinforced ICL.

    The VLM scores each (query, page) pair by computing
    P(Yes) / (P(Yes) + P(No)) from the first output token logits.
    """

    def __init__(self, model, processor, tokenizer, demo_selector: DemoSelector, config: dict):
        """
        Args:
            model: loaded VLM with access to output logits
            processor: VLM processor for image+text inputs
            tokenizer: text tokenizer (to find Yes/No token ids)
            demo_selector: DemoSelector instance
            config: reranker section of config.yaml
        """
        cfg = config.get('reranker', config) if isinstance(config, dict) else {}
        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer
        self.demo_selector = demo_selector
        self.k = cfg.get('max_demos', 4)

        yes_tokens = tokenizer.encode("Yes", add_special_tokens=False)
        no_tokens = tokenizer.encode("No", add_special_tokens=False)
        assert len(yes_tokens) == 1, (
            f"'Yes' tokenized into {len(yes_tokens)} tokens; "
            "this tokenizer is not compatible with single-token Yes/No scoring."
        )
        assert len(no_tokens) == 1, (
            f"'No' tokenized into {len(no_tokens)} tokens; "
            "this tokenizer is not compatible with single-token Yes/No scoring."
        )
        self.yes_id = yes_tokens[0]
        self.no_id = no_tokens[0]

    def score(self, query: str, page_path: str,
              query_emb: torch.Tensor, doc_emb: torch.Tensor) -> float:
        """
        Score a single (query, page) pair.

        Returns:
            float in [0, 1] — higher means more relevant
        """
        demos = self.demo_selector.select(query_emb, doc_emb, k=self.k)
        icl_context = _build_icl_context(demos)

        prompt = RERANKER_SYSTEM_PROMPT + "\n" + icl_context + f"\nQuery: {query}\nAnswer:"
        image = Image.open(page_path).convert("RGB")

        inputs = self.processor(
            text=prompt, images=[image], return_tensors="pt"
        ).to(self.model.device)

        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**inputs, return_dict=True)

        # First generated token logits
        next_token_logits = outputs.logits[0, -1, :]  # [vocab_size]
        yes_logit = next_token_logits[self.yes_id]
        no_logit = next_token_logits[self.no_id]

        # Numerically stable softmax over Yes/No only (Eq. 3)
        yes_prob = torch.softmax(torch.stack([yes_logit, no_logit]), dim=0)[0].item()
        return yes_prob

    def rerank(
        self,
        query: str,
        candidate_pages: list[str],
        query_emb: torch.Tensor,
        doc_embs: list[torch.Tensor],
    ) -> list[tuple[str, float]]:
        """
        Rerank a list of candidate pages.

        Returns:
            list of (page_path, score) sorted by score descending
        """
        scored = []
        for page_path, doc_emb in zip(candidate_pages, doc_embs):
            s = self.score(query, page_path, query_emb, doc_emb)
            scored.append((page_path, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored
