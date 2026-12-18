"""Shared run-file format so every experiment can be scored and fused the same way.

A run is {query_id: [doc_id, ...]} ranked best first (top 100), saved as ir/runs/<name>.json.
Optional scores live next to it in ir/runs/<name>.scores.json as {query_id: [score, ...]}.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from filelock import FileLock

from ir.metrics import ndcg_at_k, recall_at_k

RUNS_DIR = Path(__file__).parent / "runs"
GPU_LOCK = Path(__file__).parent / ".gpu.lock"


def save_run(name: str, run: dict[str, list[str]], scores: dict[str, list[float]] | None = None) -> Path:
    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{name}.json"
    path.write_text(json.dumps({q: d[:100] for q, d in run.items()}))
    if scores is not None:
        (RUNS_DIR / f"{name}.scores.json").write_text(
            json.dumps({q: [float(x) for x in s[:100]] for q, s in scores.items()})
        )
    return path


def load_run(name: str) -> dict[str, list[str]]:
    return json.loads((RUNS_DIR / f"{name}.json").read_text())


def list_runs() -> list[str]:
    return sorted(p.stem for p in RUNS_DIR.glob("*.json") if not p.stem.endswith(".scores"))


def score(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    return {
        "nDCG@10": mean(ndcg_at_k(run.get(q, []), qrels[q], 10) for q in qrels),
        "Recall@10": mean(recall_at_k(run.get(q, []), qrels[q], 10) for q in qrels),
        "Recall@100": mean(recall_at_k(run.get(q, []), qrels[q], 100) for q in qrels),
    }


@contextmanager
def gpu():
    """Hold this around any GPU work. The laptop GPU has 4 GB, so only one job may use it at a time."""
    with FileLock(str(GPU_LOCK)):
        yield
