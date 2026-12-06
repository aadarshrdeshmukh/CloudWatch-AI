"""Central configuration, constants and fleet-volume calculations."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

SEED = 42
DATA_DIR = ROOT / "data"
RUNBOOK_DIR = DATA_DIR / "runbooks"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
METRICS_CSV = DATA_DIR / "metrics.csv.gz"

METRICS = ["cpu_util", "memory_util", "network_mbps", "storage_util", "response_time_ms", "disk_io_mbps"]

# Production planning numbers
PROD_SERVERS = 5000
PROD_CUSTOMERS = 200
PROD_METRICS_PER_SERVER = 6
SAMPLE_MINUTES = 5

# Demo fleet
DEMO_SERVERS = 50
DEMO_CUSTOMERS = 5
DEMO_DAYS = 30

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
PRICE_IN_PER_M = float(os.getenv("GROQ_PRICE_IN_PER_M", "0.59"))
PRICE_OUT_PER_M = float(os.getenv("GROQ_PRICE_OUT_PER_M", "0.79"))
PROMPT_VERSION = "v1"


def llm_mode() -> str:
    """Return 'live' only if a key exists and LLM_MODE is not forced to mock."""
    forced = os.getenv("LLM_MODE", "").strip().lower()
    if forced == "mock":
        return "mock"
    if GROQ_API_KEY:
        return "live"
    return "mock"


def volume_calculations() -> dict:
    """Fleet data-volume numbers with the working shown as strings."""
    cycles_per_day = (24 * 60) // SAMPLE_MINUTES
    per_cycle = PROD_SERVERS * PROD_METRICS_PER_SERVER
    per_day = per_cycle * cycles_per_day
    return {
        "metrics_per_cycle": per_cycle,
        "cycles_per_server_per_day": cycles_per_day,
        "readings_per_day": per_day,
        "readings_per_server_per_day": PROD_METRICS_PER_SERVER * cycles_per_day,
        "readings_per_year": per_day * 365,
        "servers_per_customer": PROD_SERVERS // PROD_CUSTOMERS,
        "working": {
            "metrics_per_cycle": f"{PROD_SERVERS:,} x {PROD_METRICS_PER_SERVER} = {per_cycle:,}",
            "cycles_per_server_per_day": f"(24 x 60) / {SAMPLE_MINUTES} = {cycles_per_day}",
            "readings_per_day": f"{per_cycle:,} x {cycles_per_day} = {per_day:,}",
            "readings_per_server_per_day": f"{PROD_METRICS_PER_SERVER} x {cycles_per_day} = {PROD_METRICS_PER_SERVER * cycles_per_day:,}",
            "readings_per_year": f"{per_day:,} x 365 = {per_day * 365:,}",
            "servers_per_customer": f"{PROD_SERVERS:,} / {PROD_CUSTOMERS} = {PROD_SERVERS // PROD_CUSTOMERS}",
        },
    }


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


if __name__ == "__main__":
    for k, v in volume_calculations()["working"].items():
        print(f"{k}: {v}")
