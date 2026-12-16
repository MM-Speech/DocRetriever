"""
MultiDocR benchmark construction reference pipeline (KDD '26 paper §3.4).

Starting point: MMDocIR dataset (https://arxiv.org/abs/2501.08828).
Three stages produce the MultiDocR benchmark:
  Stage 1 — Diversity Enhancement  : generate 1,463 new queries across 7 types
  Stage 2 — Data Curation          : filter by visual / grounded / specificity
  Stage 3 — Relevance Annotation   : retrieve candidates and score 1-5

All VLM calls are delegated to `vlm_call_fn(prompt, image_path=None) -> str`.
No model weights are loaded here.
"""

import json
import re
import yaml
import nltk
import random
from pathlib import Path
from tqdm import tqdm

_PUNKT_READY = False


def _ensure_punkt() -> bool:
    """Lazily check/download NLTK punkt tokenizer; returns True if available."""
    global _PUNKT_READY
    if _PUNKT_READY:
        return True
    for path, pkg in (("tokenizers/punkt_tab", "punkt_tab"), ("tokenizers/punkt", "punkt")):
        try:
            nltk.data.find(path)
            _PUNKT_READY = True
            return True
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
                nltk.data.find(path)
                _PUNKT_READY = True
                return True
            except Exception:
                continue
    return False

# ---------------------------------------------------------------------------
# Prompt templates — edit here to tune behaviour without touching logic
# ---------------------------------------------------------------------------

CLASSIFY_PROMPT = (
    "Classify the following query into exactly one of these seven types:\n"
    "numerical, entity, boolean, abstractive, comparison, counting, visual\n\n"
    "Definitions:\n"
    "  numerical  — answer is a number or quantity\n"
    "  entity     — answer is a named entity (person, place, organisation, etc.)\n"
    "  boolean    — answer is yes/no\n"
    "  abstractive— requires summarisation or reasoning across multiple facts\n"
    "  comparison — asks to compare two or more items\n"
    "  counting   — asks how many items satisfy some condition\n"
    "  visual     — requires reading a chart, figure, or image to answer\n\n"
    "Query: {query}\n\n"
    "Reply with one word only (the type)."
)

REPHRASE_PROMPT = (
    "Rephrase the following {query_type} query so that it asks for the same "
    "information but uses completely different wording. "
    "The rephrased query must share fewer than 15% of its words with the original "
    "(Jaccard similarity ≤ 0.15). "
    "Do NOT add new constraints or change the intended answer.\n\n"
    "Original: {query}\n\n"
    "Rephrased query (one sentence, no explanation):"
)

REPHRASE_AGGRESSIVE_PROMPT = (
    "Rewrite the following {query_type} query in a completely different way. "
    "Use synonyms, restructure the sentence, and change the perspective if needed. "
    "The rewrite must share fewer than 15% of its words (Jaccard similarity ≤ 0.15) "
    "with the original. Produce only the rewritten query.\n\n"
    "Original: {query}\n\n"
    "Rewritten query:"
)

GENERATE_QUERY_PROMPT = (
    "You are creating evaluation queries for a multimodal document retrieval benchmark. "
    "Generate one new {query_type} query that could be answered from a document page "
    "containing text, tables, or figures. "
    "The query should be realistic, specific, and require visual or textual evidence.\n\n"
    "Reply with one query sentence only."
)

VISUAL_FILTER_PROMPT = (
    "Does the following query require looking at a visual element "
    "(chart, figure, table, image, diagram) to answer correctly? "
    "Reply with 'yes' or 'no' only.\n\nQuery: {query}"
)

GROUNDED_FILTER_PROMPT = (
    "Can the following query be answered solely from the content of a document "
    "(without needing external world knowledge beyond what a document would contain)? "
    "Reply with 'yes' or 'no' only.\n\nQuery: {query}"
)

SPECIFIC_FILTER_PROMPT = (
    "Is the following query specific and unambiguous enough that a clear, "
    "unique answer exists? Reply with 'yes' or 'no' only.\n\nQuery: {query}"
)

RELEVANCE_PROMPT = (
    "You are a relevance assessor for a document retrieval benchmark.\n\n"
    "Score how relevant the provided document page is to the query on a 1–5 scale:\n"
    "  1 — Directly answers the query using visual or textual content on this page\n"
    "  2 — Highly relevant: page contains key information needed to answer the query\n"
    "  3 — Partially relevant: page contains related but incomplete information\n"
    "  4 — Tangentially relevant: page topic overlaps but does not help answer the query\n"
    "  5 — Irrelevant: page has no useful connection to the query\n\n"
    "Query: {query}\n\n"
    "Reply with a single digit (1, 2, 3, 4, or 5) only."
)

QUERY_TYPES = ["numerical", "entity", "boolean", "abstractive",
               "comparison", "counting", "visual"]


# ---------------------------------------------------------------------------
# Stage 1 helpers
# ---------------------------------------------------------------------------

def _jaccard(a: str, b: str) -> float:
    """Compute word-level Jaccard similarity between two strings."""
    if _ensure_punkt():
        tokens_a = set(nltk.word_tokenize(a.lower()))
        tokens_b = set(nltk.word_tokenize(b.lower()))
    else:
        tokens_a = set(re.findall(r"\w+", a.lower()))
        tokens_b = set(re.findall(r"\w+", b.lower()))
    if not tokens_a and not tokens_b:
        return 1.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def classify_query(query: str, vlm_call_fn) -> str:
    """Classify query into one of 7 types using the VLM."""
    prompt = CLASSIFY_PROMPT.format(query=query)
    response = vlm_call_fn(prompt).strip().lower()
    # Normalise to known types; fall back to 'abstractive'
    for qtype in QUERY_TYPES:
        if qtype in response:
            return qtype
    return "abstractive"


def rephrase_query(query: str, query_type: str, vlm_call_fn) -> str:
    """
    Rephrase query targeting Jaccard similarity ≤ 0.15 vs original.
    Retries up to 5 times with a more aggressive prompt; keeps original on failure.
    """
    for attempt in range(5):
        # Switch to aggressive prompt after the first failed attempt
        template = REPHRASE_AGGRESSIVE_PROMPT if attempt > 0 else REPHRASE_PROMPT
        prompt = template.format(query=query, query_type=query_type)
        candidate = vlm_call_fn(prompt).strip()
        if _jaccard(query, candidate) <= 0.15:
            return candidate
    # All retries exhausted — keep original to preserve data
    return query


def generate_new_queries(vlm_call_fn, n_new: int = 1463) -> list:
    """
    Generate n_new queries spread evenly across 7 query types, then rephrase each.

    Each generated query is a dict with keys: query_id, query, query_type, source.
    Generated IDs follow the pattern 'gen_{i}'.
    """
    new_queries = []
    # Distribute n_new queries round-robin across all 7 types
    type_assignments = [QUERY_TYPES[i % len(QUERY_TYPES)] for i in range(n_new)]
    random.shuffle(type_assignments)

    for i, qtype in enumerate(tqdm(type_assignments, desc="Stage 1: generating queries")):
        prompt = GENERATE_QUERY_PROMPT.format(query_type=qtype)
        raw_query = vlm_call_fn(prompt).strip()
        rephrased = rephrase_query(raw_query, qtype, vlm_call_fn)
        new_queries.append({
            "query_id": f"gen_{i}",
            "query": rephrased,
            "query_type": qtype,
            "source": "generated",
        })

    return new_queries


# ---------------------------------------------------------------------------
# Stage 2 helpers
# ---------------------------------------------------------------------------

def _yes_response(response: str) -> bool:
    """Parse a yes/no VLM response; returns True only on an explicit 'yes' prefix."""
    return response.strip().lower().startswith("yes")


def is_visual_query(query: str, vlm_call_fn) -> bool:
    """Return True if query requires visual understanding (keep)."""
    prompt = VISUAL_FILTER_PROMPT.format(query=query)
    return _yes_response(vlm_call_fn(prompt))


def is_not_external_knowledge(query: str, vlm_call_fn) -> bool:
    """Return True if query is answerable from document content (keep)."""
    prompt = GROUNDED_FILTER_PROMPT.format(query=query)
    return _yes_response(vlm_call_fn(prompt))


def is_specific_enough(query: str, vlm_call_fn) -> bool:
    """Return True if query is specific and unambiguous (keep)."""
    prompt = SPECIFIC_FILTER_PROMPT.format(query=query)
    return _yes_response(vlm_call_fn(prompt))


def filter_queries(queries: list, vlm_call_fn) -> list:
    """Apply all three quality filters; keep only queries passing all three."""
    kept = []
    for q in tqdm(queries, desc="Stage 2: filtering queries"):
        text = q["query"]
        if (is_visual_query(text, vlm_call_fn)
                and is_not_external_knowledge(text, vlm_call_fn)
                and is_specific_enough(text, vlm_call_fn)):
            kept.append(q)
    return kept


# ---------------------------------------------------------------------------
# Stage 3 helpers
# ---------------------------------------------------------------------------

def retrieve_candidates(query: str, doc_corpus: list, top_k: int = 50) -> list:
    """
    Placeholder for hybrid retrieval (paper: ColQwen top-50 → Jina-Reranker top-30).

    In the paper this step uses a ColQwen-based retriever followed by a
    cross-modal reranker; replace this stub with your retrieval stack.
    Returns up to top_k page dicts from doc_corpus.
    """
    # Stub: return the first top_k pages (user should replace with real retrieval)
    return doc_corpus[:top_k]


def annotate_relevance(query: str, page_path: str, vlm_call_fn) -> int:
    """
    Score relevance of a page to a query on a 1–5 scale (1 = most relevant).

    Calls vlm_call_fn with the relevance prompt and the page image.
    Falls back to 5 (irrelevant) if the response cannot be parsed.
    """
    prompt = RELEVANCE_PROMPT.format(query=query)
    response = vlm_call_fn(prompt, image_path=page_path).strip()
    # Extract first digit found in the response
    for char in response:
        if char in "12345":
            return int(char)
    return 5  # Default: irrelevant


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def build_multidocr(
    mmDocIR_path: str,
    output_path: str,
    vlm_call_fn,
) -> None:
    """
    Full MultiDocR benchmark construction pipeline.

    Args:
        mmDocIR_path : directory containing MMDocIR queries.jsonl and pages.jsonl
        output_path  : directory where output JSONL files are written
        vlm_call_fn  : callable(prompt, image_path=None) -> str
    """
    src = Path(mmDocIR_path)
    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    # ---- Load MMDocIR queries -----------------------------------------------
    queries = []
    with open(src / "queries.jsonl") as f:
        for i, line in enumerate(f):
            q = json.loads(line)
            # Normalize MMDocIR field names to our schema
            if "query_id" not in q:
                q["query_id"] = q.get("question_id", f"mmDocIR_{i}")
            if "query" not in q:
                q["query"] = q.get("question", "")
            queries.append(q)
    print(f"Loaded {len(queries)} MMDocIR queries.")

    # ---- Load page corpus ---------------------------------------------------
    pages = []
    with open(src / "pages.jsonl") as f:
        for j, line in enumerate(f):
            p = json.loads(line)
            if "page_id" not in p:
                p["page_id"] = p.get("image_id", p.get("doc_page_id", f"page_{j}"))
            pages.append(p)
    print(f"Loaded {len(pages)} pages.")

    # =========================================================================
    # Stage 1: Diversity Enhancement
    # =========================================================================
    print("\n=== Stage 1: Diversity Enhancement ===")
    new_queries = generate_new_queries(vlm_call_fn, n_new=1463)
    all_queries = queries + new_queries

    stage1_path = out / "queries_stage1.jsonl"
    with open(stage1_path, "w") as f:
        for q in all_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Stage 1 complete: {len(all_queries)} queries → {stage1_path}")

    # =========================================================================
    # Stage 2: Data Curation
    # =========================================================================
    print("\n=== Stage 2: Data Curation ===")
    filtered_queries = filter_queries(all_queries, vlm_call_fn)

    stage2_path = out / "queries_stage2.jsonl"
    with open(stage2_path, "w") as f:
        for q in filtered_queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"Stage 2 complete: {len(filtered_queries)} queries kept → {stage2_path}")

    # =========================================================================
    # Stage 3: Relevance Annotation
    # =========================================================================
    print("\n=== Stage 3: Relevance Annotation ===")
    relevance_path = out / "relevance.jsonl"
    with open(relevance_path, "w") as f_out:
        for q in tqdm(filtered_queries, desc="Stage 3: annotating relevance"):
            query_text = q["query"]
            query_id = q["query_id"]

            # Retrieve candidate pages (top-50 by hybrid retrieval, top-30 after rerank)
            candidates = retrieve_candidates(query_text, pages, top_k=50)

            for page in candidates:
                page_id = page["page_id"]
                page_path = page.get("page_path", "")
                score = annotate_relevance(query_text, page_path, vlm_call_fn)
                record = {"query_id": query_id, "page_id": page_id, "relevance": score}
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Stage 3 complete → {relevance_path}")
    print("\nMultiDocR benchmark construction finished.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import anthropic  # replace with any API client of your choice

    config = yaml.safe_load(open("config.yaml"))
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment

    def vlm_call_fn(prompt: str, image_path: str = None) -> str:
        """
        Example VLM callable using the Anthropic API.
        Replace with your preferred model / API client.
        Set reranker.proposer_model in config.yaml to your model name.
        """
        content = []
        if image_path:
            import base64
            with open(image_path, "rb") as img_file:
                img_data = base64.standard_b64encode(img_file.read()).decode("utf-8")
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": img_data},
            })
        content.append({"type": "text", "text": prompt})

        message = client.messages.create(
            model=config.get("reranker", {}).get("proposer_model", "your-vlm-here"),
            max_tokens=256,
            messages=[{"role": "user", "content": content}],
        )
        return message.content[0].text

    build_multidocr(
        mmDocIR_path="data/MMDocIR",       # directory with queries.jsonl and pages.jsonl
        output_path="data/MultiDocR",      # output directory
        vlm_call_fn=vlm_call_fn,
    )
