"""Semantic embedding helpers for tool-retrieval shortlisting (ranks candidate APIs
by cosine similarity). On failure the batch degrades to a bag-of-words vector to
keep dimensions consistent."""
from __future__ import annotations

import math
import re
import time
from typing import List, Optional

from src.llm.client import LLMClient


def word_bag_vector(text: str, vocab_size: int = 64) -> List[float]:
    """Character-hash-based bag-of-words vector; degraded fallback for embeddings."""
    vec = [0.0] * vocab_size
    for word in re.split(r"\W+", text.lower()):
        if word:
            vec[hash(word) % vocab_size] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine_distance(a: List[float], b: List[float]) -> float:
    """Cosine distance = 1 - cosine_similarity."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (na * nb)


def get_semantic_embeddings(
    texts: List[str],
    client: LLMClient,
    verbose: bool = False,
    max_retries: int = 3,
) -> List[List[float]]:
    """Batch-fetch text embeddings; whole batch falls back to bag-of-words on failure
    so all returned vectors share the same dimension.
    """
    if client.mock_mode or not texts:
        return [word_bag_vector(t) for t in texts]

    try:
        from openai import OpenAI
        from config.settings import _load_yaml_config

        yaml_cfg = _load_yaml_config()
        models_cfg = yaml_cfg.get("models", {})
        embed_cfg = models_cfg.get("text-embedding-3-small", {})

        if embed_cfg:
            api_key = (embed_cfg.get("api_key") or "").strip()
            base_url = (embed_cfg.get("base_url") or "").strip() or None
        else:
            from config.settings import settings
            api_key = (settings.openai_api_key or "").strip()
            base_url = (settings.openai_base_url or "").strip() or None

        api_client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = api_client.embeddings.create(
                    model="text-embedding-3-small",
                    input=texts,
                )
                ordered = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in ordered]
            except Exception as exc:
                last_exc = exc
                if verbose:
                    print(
                        f"[embedding] batch call failed "
                        f"({type(exc).__name__}: {exc}), attempt {attempt}/{max_retries}"
                    )
                if attempt < max_retries:
                    time.sleep(2.0 * attempt)
        if last_exc is not None:
            raise last_exc
    except Exception as exc:
        if verbose:
            print(
                f"[embedding] ultimately failed; batch falls back to bag-of-words "
                f"({type(exc).__name__}: {exc})"
            )
    return [word_bag_vector(t) for t in texts]
