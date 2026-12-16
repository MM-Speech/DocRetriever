from __future__ import annotations

import nltk
import numpy as np
import torch
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_POS_MAP = {'NN': 'n', 'VB': 'v', 'JJ': 'a', 'RB': 'r'}

# Minimal offline fallback stopwords if NLTK corpora cannot be downloaded.
_FALLBACK_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with",
})

_NLTK_READY = False
_lemmatizer: WordNetLemmatizer | None = None
_stopwords: set[str] | None = None
_has_pos_tagger = False


def _ensure_nltk_resources() -> None:
    """Lazily verify/download required NLTK resources on first use."""
    global _NLTK_READY, _lemmatizer, _stopwords, _has_pos_tagger
    if _NLTK_READY:
        return

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

    try:
        _stopwords = set(stopwords.words("english"))
    except LookupError:
        _stopwords = set(_FALLBACK_STOPWORDS)

    try:
        nltk.data.find("corpora/wordnet")
        _lemmatizer = WordNetLemmatizer()
    except LookupError:
        _lemmatizer = None

    _has_pos_tagger = False
    for tagger_path in (
        "taggers/averaged_perceptron_tagger_eng",
        "taggers/averaged_perceptron_tagger",
    ):
        try:
            nltk.data.find(tagger_path)
            _has_pos_tagger = True
            break
        except LookupError:
            continue

    _NLTK_READY = True


def _get_wordnet_pos(treebank_tag: str) -> str:
    for prefix, wn_pos in _POS_MAP.items():
        if treebank_tag.startswith(prefix):
            return wn_pos
    return 'n'


def _lemmatize_token(token: str) -> str:
    if _lemmatizer is None:
        return token
    if _has_pos_tagger:
        try:
            tagged = pos_tag([token])
            wn_pos = _get_wordnet_pos(tagged[0][1])
            return _lemmatizer.lemmatize(token, pos=wn_pos)
        except LookupError:
            pass
    return _lemmatizer.lemmatize(token)


def sparsify(logits: torch.Tensor, tokenizer, top_k: int = 256, scale: int = 100) -> dict:
    """
    Convert raw LM head logit vector to sparse token-weight dict.

    Steps (paper Section 3.2):
      1. Word lemmatization: aggregate inflected forms to base lemma (max value)
      2. Token filtering: remove stopwords and non-alphabetic tokens
      3. Logit processing: ReLU -> log(1+x) -> top-k -> x100 integer quantization

    Args:
        logits: raw vocabulary logits, shape [vocab_size]
        tokenizer: HuggingFace tokenizer (to decode token ids to strings)
        top_k: number of tokens to retain (default 256, paper ablation optimum)
        scale: integer quantization scale (default 100, rank-invariant)

    Returns:
        dict mapping token string -> integer weight (sparse representation)
    """
    _ensure_nltk_resources()
    active_stopwords = _stopwords if _stopwords is not None else _FALLBACK_STOPWORDS

    # Step 3a: ReLU + log-saturation (SPLADE-style, paper Section 3.2)
    processed = torch.log1p(torch.relu(logits))  # shape [vocab_size]

    # Step 2: Filter to valid alphabetic tokens, remove stopwords
    vocab = tokenizer.get_vocab()
    id_to_token = {v: k for k, v in vocab.items()}

    lemma_scores: dict[str, float] = {}

    nonzero_ids = processed.nonzero(as_tuple=True)[0].tolist()
    for token_id in nonzero_ids:
        token_str = id_to_token.get(token_id, '')
        # Strip leading SentencePiece ('▁'), GPT-2/Qwen/LLaMA BPE ('Ġ'), and spaces
        clean = token_str.lstrip('▁Ġ ')
        if not clean.isalpha():
            continue
        clean_lower = clean.lower()
        if clean_lower in active_stopwords:
            continue

        # Step 1: Lemmatization
        lemma = _lemmatize_token(clean_lower)

        score = processed[token_id].item()
        # Aggregate inflected forms by retaining maximum value
        if lemma not in lemma_scores or score > lemma_scores[lemma]:
            lemma_scores[lemma] = score

    # Step 3b: top-k selection
    if len(lemma_scores) > top_k:
        sorted_items = sorted(lemma_scores.items(), key=lambda x: x[1], reverse=True)
        lemma_scores = dict(sorted_items[:top_k])

    # Step 3c: scale to integer
    result = {}
    for token, score in lemma_scores.items():
        q_weight = int(np.rint(score * scale))
        if q_weight > 0:
            result[token] = q_weight
    return result
