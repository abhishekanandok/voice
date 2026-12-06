"""Shared google-genai client (created once, connections reused across calls)."""

from functools import lru_cache

import numpy as np
from google import genai
from google.genai import types

from .config import get_settings


@lru_cache
def client() -> genai.Client:
    # v1beta: the Gemini Developer API surface that supports TTS speech_config, Live, etc.
    return genai.Client(api_key=get_settings().gemini_api_key, http_options={"api_version": "v1beta"})


async def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts -> L2-normalised float32 matrix (n, dim).

    task_type: RETRIEVAL_DOCUMENT for stored chunks, RETRIEVAL_QUERY for queries.
    """
    s = get_settings()
    out: list[list[float]] = []
    for i in range(0, len(texts), 100):
        resp = await client().aio.models.embed_content(
            model=s.embedding_model,
            contents=texts[i : i + 100],
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=s.embedding_dim),
        )
        out.extend(e.values for e in resp.embeddings)
    m = np.asarray(out, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms
