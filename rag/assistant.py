"""Grounded runbook assistant: retrieve, (optionally rerank via Groq), answer with citations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from llm import prompts
from llm.client import GroqClient, get_client
from rag.retriever import Hit, Retriever
from safety.guardrails import check_untrusted, validate_llm_output

NOT_FOUND = "not found in runbooks"
MIN_SCORE = 0.08  # below this cosine similarity the context is treated as insufficient


@dataclass
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    latency_ms: float = 0.0
    flags: list[str] = field(default_factory=list)
    mode: str = "mock"


class RunbookAssistant:
    def __init__(self, client: GroqClient | None = None, retriever: Retriever | None = None) -> None:
        self.client = client or get_client()
        self.retriever = retriever or Retriever()

    def ask(self, question: str, k: int = 3, rerank: bool = False, mmr: bool = False) -> Answer:
        q, flags = check_untrusted(question)
        if flags:
            return Answer("Request blocked by guardrails (possible prompt injection).", flags=flags, mode=self.client.mode)
        hits = self.retriever.search(q, k=k, mmr=mmr)
        if rerank:
            hits = self.retriever.rerank_llm(q, hits, self.client)
        if not hits or hits[0].score < MIN_SCORE:
            return Answer(NOT_FOUND, hits=hits, mode=self.client.mode)
        ctx = "\n\n".join(f"[{h.chunk.source}] ({h.chunk.section})\n{h.chunk.text}" for h in hits)
        user = f"<context>\n{ctx}\n</context>\nQuestion: {q}"
        res = self.client.generate(prompts.RAG_SYSTEM, user, temperature=0.1, max_tokens=400, component="rag_answer",
                                   task="rag_answer", context={"extractive": _extractive(hits)})
        ok, problems = validate_llm_output(res.text)
        text = res.text.strip() if ok else "Answer withheld by output guardrails."
        srcs = sorted({s for s in re.findall(r"\[([\w\-]+\.md)\]", text)} or {h.chunk.source for h in hits[:1]})
        return Answer(text, srcs, hits, res.latency_ms, problems, res.mode)

    def ask_llm_only(self, question: str) -> Answer:
        res = self.client.generate(prompts.LLM_ONLY_SYSTEM, question, temperature=0.1, max_tokens=300,
                                   component="llm_only", task="llm_only")
        return Answer(res.text.strip(), [], [], res.latency_ms, [], res.mode)


def _extractive(hits: list[Hit]) -> str:
    """Offline answer: the best-matching chunk text, cited. Used only in mock mode."""
    top = hits[0].chunk
    body = re.sub(r"^.*? - ## .+?\n", "", top.text, flags=re.S).strip() or top.text
    return f"{body} [{top.source}]"
