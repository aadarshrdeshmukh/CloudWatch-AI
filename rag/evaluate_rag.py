"""Compare LLM-only vs RAG on 15 questions. Retrieval hit-rate and latency are automatic;
correctness/faithfulness are rated MANUALLY (blank columns in the CSV)."""
from __future__ import annotations

import json
import sys

import pandas as pd

import config
from rag.assistant import RunbookAssistant

QFILE = config.DATA_DIR / "eval_questions.json"
CSV = config.OUT_DIR / "rag_evaluation.csv"


def run(k: int = 3, rerank: bool = False) -> pd.DataFrame:
    bot, rows = RunbookAssistant(), []
    for q in json.loads(QFILE.read_text()):
        rag = bot.ask(q["question"], k=k, rerank=rerank)
        llm = bot.ask_llm_only(q["question"])
        hit = q["expected_source"] in [h.chunk.source for h in rag.hits[:k]]
        for system, ans in (("RAG", rag), ("LLM-only", llm)):
            rows.append({"id": q["id"], "question": q["question"], "system": system, "mode": ans.mode,
                         "expected_source": q["expected_source"], f"hit@{k}": hit if system == "RAG" else "",
                         "latency_ms": round(ans.latency_ms, 1), "answer": ans.text, "manual_correctness": "", "manual_faithfulness": ""})
    df = pd.DataFrame(rows)
    df.to_csv(CSV, index=False)
    return df


def charts() -> None:
    """After manual ratings (1-5) are filled in, plot RAG vs LLM-only."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(CSV)
    for c in ("manual_correctness", "manual_faithfulness"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    g = df.groupby("system")[["manual_correctness", "manual_faithfulness"]].mean()
    if g.isna().all().all():
        print("Fill in manual_correctness / manual_faithfulness (1-5) in the CSV first."); return
    g.plot.bar(rot=0, ylim=(0, 5), title="Manual ratings (mean, 1-5)"); plt.tight_layout()
    plt.savefig(config.OUT_DIR / "chart_rag_vs_llm.png", dpi=130)


def hit_rate(df: pd.DataFrame, k: int = 3) -> float:
    r = df[df.system == "RAG"][f"hit@{k}"]
    return float(r.astype(bool).mean())


if __name__ == "__main__":
    config.setup_logging()
    if "--charts" in sys.argv:
        charts()
    else:
        d = run()
        print(f"retrieval hit@3 = {hit_rate(d):.0%}  | mode = {d['mode'].iloc[0]}  | rows = {len(d)}")
        print(d[d.system == "RAG"][["id", "expected_source", "hit@3"]].to_string(index=False))
