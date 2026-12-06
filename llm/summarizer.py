"""LLM incident summarizer: validated JSON, one retry, rule-based fallback."""
from __future__ import annotations

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from llm import prompts
from llm.client import GroqClient, get_client, rule_based_summary
from safety.guardrails import validate_llm_output

log = logging.getLogger(__name__)


class IncidentReport(BaseModel):
    severity: Literal["low", "medium", "high", "critical"]
    summary: str = Field(max_length=400)
    likely_cause: str
    impacted_metrics: list[str]
    recommended_action: str
    confidence: float = Field(ge=0, le=1)
    source: str = "llm"


def _parse(text: str) -> IncidentReport:
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0) if m else text)
    return IncidentReport(**data)


def summarize_event(event: dict, client: GroqClient | None = None) -> IncidentReport:
    client = client or get_client()
    user = prompts.summarizer_user(event)
    for attempt in range(2):
        try:
            res = client.generate(prompts.SUMMARIZER_SYSTEM, user, temperature=0.1, max_tokens=500, json_mode=True,
                                  component="summarizer", task="summarize", context={"event": event})
            ok, problems = validate_llm_output(res.text)
            if not ok:
                raise ValueError(f"output blocked: {problems}")
            rep = _parse(res.text)
            rep.source = "mock" if res.mode == "mock" else "llm"
            return rep
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            log.warning("Summarizer attempt %d invalid: %s", attempt + 1, type(exc).__name__)
        except RuntimeError as exc:
            log.warning("Summarizer LLM failure: %s", exc)
            break
    return IncidentReport(**rule_based_summary(event), source="fallback")
