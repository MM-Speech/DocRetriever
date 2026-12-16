"""
Sparse + dense encoding for late-interaction VLMs (ColPali, ColQwen).

Key idea (paper Section 3.2, Approach 2):
  These models encode documents chunk-by-chunk for late interaction. We
  independently project each chunk's final hidden states through the LM head,
  then max-pool across chunks over the vocabulary dimension. This retains the
  most semantically salient lexical feature from the full document.
"""
from __future__ import annotations

import torch
from PIL import Image
from tqdm import tqdm
from .sparsify import sparsify


def encode_pages_colpali(
    image_paths: list[str],
    model,
    processor,
    tokenizer,
    config: dict,
    batch_size: int = 2,
) -> tuple[list[torch.Tensor], list[dict]]:
    """
    Encode document pages into dense + sparse embeddings (ColPali-style).

    Args:
        image_paths: list of paths to page screenshots
        model: ColPali/ColQwen model (returns per-patch embeddings + hidden_states)
        processor: ColPali processor
        tokenizer: text tokenizer (for sparsify vocab lookup)
        config: dict with keys 'top_k_sparse' and 'scale_factor'
        batch_size: images per forward pass (keep low — patch count is large)

    Returns:
        dense_embeddings: list of Tensor [num_patches, hidden_dim] per page
        sparse_embeddings: list of dict {token: int_weight} per page
    """
    cfg = config.get('hybrid', config) if isinstance(config, dict) else {}
    top_k = cfg.get('top_k_sparse', 256)
    scale = cfg.get('scale_factor', 100)

    dense_embeddings = []
    sparse_embeddings = []

    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Encoding (ColPali)"):
            batch_paths = image_paths[i: i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]

            inputs = processor.process_images(images).to(model.device)
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)

            # Dense: multi-vector patch embeddings (ColPali native output)
            patch_embeddings = outputs.last_hidden_state  # [B, num_patches, hidden_dim]

            # Sparse: project each patch's hidden state through LM head, then max-pool
            logits = model.lm_head(patch_embeddings)  # [B, num_patches, vocab_size]
            attn_mask = inputs.get("attention_mask")
            if attn_mask is not None and attn_mask.shape[:2] == logits.shape[:2]:
                logits = logits.masked_fill(attn_mask.unsqueeze(-1) == 0, float("-inf"))
            # Max-pool over valid patches -> [B, vocab_size]
            doc_logits = logits.max(dim=1).values

            for b in range(len(images)):
                dense_embeddings.append(patch_embeddings[b].cpu().float())
                sparse_embeddings.append(
                    sparsify(doc_logits[b].cpu().float(), tokenizer, top_k=top_k, scale=scale)
                )

    return dense_embeddings, sparse_embeddings
