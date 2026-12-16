"""
Sparse + dense encoding for single-vector VLMs (VisRAG, DSE, VLM2Vec).

Key idea (paper Section 3.2, Approach 1):
  Prompt "Represent this document in one word:" forces the model to compress
  global page semantics into the final token's hidden state h. Projecting h
  through the LM head yields a discriminative vocabulary-scale logit
  distribution v for sparse embedding.
"""
from __future__ import annotations

import torch
from PIL import Image
from tqdm import tqdm
from .sparsify import sparsify


COMPRESSION_PROMPT = "Represent this document in one word:"


def encode_pages_visrag(
    image_paths: list[str],
    model,
    processor,
    tokenizer,
    config: dict,
    batch_size: int = 4,
) -> tuple[list[torch.Tensor], list[dict]]:
    """
    Encode document pages into dense + sparse embeddings (VisRAG-style).

    Args:
        image_paths: list of paths to page screenshots
        model: loaded VLM (must expose .lm_head and return hidden_states)
        processor: VLM processor/tokenizer for image+text input
        tokenizer: text tokenizer (for sparsify vocab lookup)
        config: dict with keys 'top_k_sparse' and 'scale_factor'
        batch_size: images per forward pass

    Returns:
        dense_embeddings: list of Tensor [hidden_dim] per page
        sparse_embeddings: list of dict {token: int_weight} per page
    """
    cfg = config.get('hybrid', config) if isinstance(config, dict) else {}
    top_k = cfg.get('top_k_sparse', 256)
    scale = cfg.get('scale_factor', 100)

    dense_embeddings = []
    sparse_embeddings = []

    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Encoding (VisRAG)"):
            batch_paths = image_paths[i: i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]

            inputs = processor(
                text=[COMPRESSION_PROMPT] * len(images),
                images=images,
                return_tensors="pt",
                padding=True,
            ).to(model.device)

            outputs = model(**inputs, output_hidden_states=True, return_dict=True)

            # Dense: last non-padding token hidden state from the final layer.
            # Using attention_mask handles both left-padding and right-padding.
            last_hidden = outputs.hidden_states[-1]  # [B, seq_len, hidden_dim]
            attn_mask = inputs.get("attention_mask")
            if attn_mask is not None:
                positions = torch.arange(
                    attn_mask.shape[1], device=attn_mask.device
                ).unsqueeze(0)
                last_idx = (positions * attn_mask.long()).argmax(dim=1)
                batch_idx = torch.arange(last_hidden.shape[0], device=last_hidden.device)
                final_hidden = last_hidden[batch_idx, last_idx, :]  # [B, hidden_dim]
            else:
                final_hidden = last_hidden[:, -1, :]                # [B, hidden_dim]

            # Sparse: project final hidden state through LM head -> logits [B, vocab]
            logits = model.lm_head(final_hidden)  # [B, vocab_size]

            for b in range(len(images)):
                dense_embeddings.append(final_hidden[b].cpu().float())
                sparse_embeddings.append(
                    sparsify(logits[b].cpu().float(), tokenizer, top_k=top_k, scale=scale)
                )

    return dense_embeddings, sparse_embeddings
