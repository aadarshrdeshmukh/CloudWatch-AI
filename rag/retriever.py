"""Top-k cosine retrieval over TF-IDF vectors, optional MMR, optional Groq LLM rerank."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from llm import prompts
from llm.client import GroqClient, get_client
from rag.ingest import INDEX_PATH, Chunk, ingest

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self) -> None:
        if not INDEX_PATH.exists():
            ingest()
        idx = joblib.load(INDEX_PATH)
        self.chunks: list[Chunk] = [Chunk(**c) for c in idx["chunks"]]
        self.vec, self.matrix = idx["vectorizer"], idx["matrix"]

    def search(self, query: str, k: int = 3, mmr: bool = False, lambda_: float = 0.7, pool: int = 10) -> list[Hit]:
        q = self.vec.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(-sims)
        if not mmr:
            return [Hit(self.chunks[i], float(sims[i])) for i in order[:k]]
        cand, chosen = list(order[:pool]), []
        while cand and len(chosen) < k:
            def val(i):
                red = max((cosine_similarity(self.matrix[i], self.matrix[j])[0, 0] for j in chosen), default=0.0)
                return lambda_ * sims[i] - (1 - lambda_) * red
            best = max(cand, key=val)
            chosen.append(best); cand.remove(best)
        return [Hit(self.chunks[i], float(sims[i])) for i in chosen]

    def rerank_llm(self, query: str, hits: list[Hit], client: GroqClient | None = None) -> list[Hit]:
        """LLM-based reranking through Groq. Falls back to the original order on any problem."""
        client = client or get_client()
        items = {h.chunk.id: h for h in hits}
        payload = {"question": query, "excerpts": [{"id": h.chunk.id, "text": h.chunk.text[:400]} for h in hits]}
        try:
            res = client.generate(prompts.RERANK_SYSTEM, json.dumps(payload), temperature=0.0, max_tokens=100,
                                  json_mode=True, component="reranker", task="rerank", context={"ids": list(items)})
            m = re.search(r"\{.*\}", res.text, re.S)
            ids = [i for i in json.loads(m.group(0))["ranking"] if i in items]
            seen = set(ids)
            return [items[i] for i in ids] + [h for h in hits if h.chunk.id not in seen]
        except Exception as exc:  # noqa: BLE001 - reranking is best-effort
            log.warning("rerank failed (%s); keeping retrieval order", type(exc).__name__)
            return hits
