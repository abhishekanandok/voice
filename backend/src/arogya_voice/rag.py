"""Knowledge-base RAG: ingestion + in-process hybrid retrieval.

Design (latency first)
----------------------
* Chunks + embeddings live in MongoDB (durable), but are loaded into an in-memory
  index at startup and after every ingest. A clinic KB is small (hundreds to a
  few thousand chunks), so a numpy dot-product is < 1 ms -- no network hop to a
  vector DB during the call. Only the query embedding (~100 ms) is remote.
* Hybrid scoring: dense cosine (multilingual Gemini embeddings) + BM25 keyword
  scores, fused with Reciprocal Rank Fusion. BM25 rescues exact terms such as
  doctor names, test names ("HbA1c"), and fees that embeddings can blur.
* Grounding gate: if the best cosine similarity is below RAG_MIN_SCORE the
  search returns found=False and the agent must say it does not know.
"""

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from loguru import logger

from .config import get_settings
from .db import get_db
from .genai import embed
from .models import new_id

_TOKEN_RE = re.compile(r"[\wऀ-ॿ]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, max_words: int = 220) -> list[str]:
    """Structure-aware chunking: split on headings/blank lines, then pack paragraphs.

    FAQ pairs and headed sections stay together; the heading of a section is
    repeated on each chunk so every chunk is self-describing.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    chunks: list[str] = []
    heading = ""
    buf: list[str] = []
    words = 0

    def flush():
        nonlocal buf, words
        if buf:
            body = "\n".join(buf)
            chunks.append(f"{heading}\n{body}".strip() if heading and not body.startswith(heading) else body)
        buf, words = [], 0

    for b in blocks:
        if b.startswith("#"):
            flush()
            heading = b.lstrip("#").strip().split("\n")[0]
            rest = "\n".join(b.split("\n")[1:]).strip()
            if rest:
                buf, words = [rest], len(rest.split())
            continue
        n = len(b.split())
        if words + n > max_words and buf:
            flush()
        buf.append(b)
        words += n
    flush()
    return chunks


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
@dataclass
class _Index:
    ids: list[str] = field(default_factory=list)
    meta: list[dict] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    emb: np.ndarray = field(default_factory=lambda: np.zeros((0, 1), dtype=np.float32))
    tf: list[Counter] = field(default_factory=list)
    df: Counter = field(default_factory=Counter)
    avgdl: float = 1.0

    def bm25(self, q_tokens: list[str], k1: float = 1.4, b: float = 0.75) -> np.ndarray:
        n = len(self.ids)
        scores = np.zeros(n, dtype=np.float32)
        for t in set(q_tokens):
            df = self.df.get(t, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    dl = sum(tf.values())
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return scores


_index = _Index()


async def load_index() -> int:
    global _index
    idx = _Index()
    vecs = []
    async for c in get_db().kb_chunks.find({}):
        idx.ids.append(c["_id"])
        idx.texts.append(c["text"])
        idx.meta.append({"doc_id": c["doc_id"], "title": c["title"], "department": c.get("department", "general")})
        vecs.append(c["embedding"])
        toks = tokenize(c["title"] + " " + c["text"])
        tf = Counter(toks)
        idx.tf.append(tf)
        idx.df.update(tf.keys())
    if vecs:
        idx.emb = np.asarray(vecs, dtype=np.float32)
        idx.avgdl = sum(sum(t.values()) for t in idx.tf) / len(idx.tf)
    _index = idx
    logger.info(f"📚 RAG index loaded: {len(idx.ids)} chunks")
    return len(idx.ids)


async def ingest_document(title: str, text: str, department: str = "general", language: str = "en") -> dict:
    db = get_db()
    doc_id = new_id("doc")
    chunks = chunk_text(text)
    vecs = await embed([f"{title}\n{c}" for c in chunks], "RETRIEVAL_DOCUMENT")
    await db.kb_documents.insert_one(
        {"_id": doc_id, "title": title, "department": department, "language": language, "n_chunks": len(chunks), "text": text}
    )
    await db.kb_chunks.insert_many(
        [
            {
                "_id": f"{doc_id}_{i}",
                "doc_id": doc_id,
                "title": title,
                "department": department,
                "language": language,
                "idx": i,
                "text": c,
                "embedding": vecs[i].tolist(),
            }
            for i, c in enumerate(chunks)
        ]
    )
    await load_index()
    return {"doc_id": doc_id, "chunks": len(chunks)}


async def delete_document(doc_id: str) -> None:
    db = get_db()
    await db.kb_documents.delete_one({"_id": doc_id})
    await db.kb_chunks.delete_many({"doc_id": doc_id})
    await load_index()


async def search(query: str, department: str | None = None, k: int = 4) -> dict:
    """Hybrid search. Returns {"found": bool, "results": [...], "best_score": float, "ms": int}."""
    t0 = time.perf_counter()
    idx = _index
    if not idx.ids:
        return {"found": False, "results": [], "best_score": 0.0, "ms": 0, "reason": "knowledge base empty"}

    q = (await embed([query], "RETRIEVAL_QUERY"))[0]
    cos = idx.emb @ q
    bm = idx.bm25(tokenize(query))

    mask = np.ones(len(idx.ids), dtype=bool)
    if department:
        dep = department.lower()
        dmask = np.array([m["department"].lower() in (dep, "general") for m in idx.meta])
        if dmask.any():
            mask = dmask

    # Reciprocal Rank Fusion over the two rankings
    rrf = np.zeros(len(idx.ids), dtype=np.float32)
    for scores in (cos, bm):
        order = [i for i in np.argsort(-scores) if mask[i]][:20]
        for rank, i in enumerate(order):
            if scores[i] > 0:
                rrf[i] += 1.0 / (60 + rank)

    s = get_settings()
    top = [i for i in np.argsort(-rrf) if mask[i] and rrf[i] > 0][:k]
    best = float(max((cos[i] for i in top), default=0.0))
    # Keep only chunks that are themselves reasonably close (drop fusion noise)
    results = [
        {"id": idx.ids[i], "source": idx.meta[i]["title"], "text": idx.texts[i], "score": round(float(cos[i]), 3)}
        for i in top
        if cos[i] >= s.rag_min_score - 0.07
    ]
    found = best >= s.rag_min_score and bool(results)
    return {
        "found": found,
        "results": results if found else [],
        "best_score": round(best, 3),
        "ms": int((time.perf_counter() - t0) * 1000),
    }
