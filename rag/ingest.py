"""Load runbooks, chunk them, build a TF-IDF vector index (no embedding model, no downloads)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

import config

log = logging.getLogger(__name__)
INDEX_PATH = config.OUT_DIR / "rag_index.joblib"


@dataclass
class Chunk:
    id: int
    source: str
    section: str
    text: str


def chunk_fixed(text: str, source: str, size: int = 500, overlap: int = 80) -> list[tuple[str, str, str]]:
    out, step, i = [], size - overlap, 0
    while i < len(text):
        out.append((source, "", text[i:i + size]))
        i += step
    return out


def chunk_by_heading(text: str, source: str) -> list[tuple[str, str, str]]:
    title = re.match(r"# (.+)", text)
    title = title.group(1) if title else source
    parts = re.split(r"\n(?=## )", text)
    out = []
    for p in parts:
        h = re.match(r"## (.+)", p)
        if h:
            out.append((source, h.group(1), f"{title} - {p.strip()}"))
    return out


def build_chunks(strategy: str = "heading", **kw) -> list[Chunk]:
    raw: list[tuple[str, str, str]] = []
    for f in sorted(config.RUNBOOK_DIR.glob("*.md")):
        text = f.read_text()
        raw += chunk_by_heading(text, f.name) if strategy == "heading" else chunk_fixed(text, f.name, **kw)
    return [Chunk(i, s, sec, t) for i, (s, sec, t) in enumerate(raw)]


def ingest(strategy: str = "heading") -> dict:
    chunks = build_chunks(strategy)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    matrix = vec.fit_transform([c.text for c in chunks])
    joblib.dump({"chunks": [vars(c) for c in chunks], "vectorizer": vec, "matrix": matrix, "strategy": strategy}, INDEX_PATH)
    log.info("indexed %d chunks (%s), vocab=%d", len(chunks), strategy, len(vec.vocabulary_))
    return {"chunks": len(chunks), "strategy": strategy, "vocab": len(vec.vocabulary_)}


if __name__ == "__main__":
    config.setup_logging()
    print(ingest())
