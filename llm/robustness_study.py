"""Run one fixed task across temperature/top_p combinations and save a table."""
from __future__ import annotations

import csv
import itertools

import config
from llm.client import get_client

TASK = "Explain binary search in 3 sentences."


def run() -> list[dict]:
    client, rows = get_client(), []
    for temp, top_p in itertools.product([0.0, 0.4, 0.8, 1.2], [0.5, 0.95]):
        outs = []
        for i in range(3):
            r = client.generate("You are a helpful teacher.", TASK, temperature=temp, top_p=top_p, max_tokens=150,
                                component="robustness", task="generic")
            outs.append(r.text.strip())
        distinct = len(set(outs))
        rows.append({"temperature": temp, "top_p": top_p, "distinct_outputs_of_3": distinct,
                     "avg_words": round(sum(len(o.split()) for o in outs) / 3, 1), "sample": outs[0][:160],
                     "mode": client.mode,
                     "note": "MOCK: outputs are canned, so variability is not real" if client.mode == "mock" else ""})
    with open(config.OUT_DIR / "robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    config.setup_logging()
    for r in run():
        print(r)
