"""Shared helpers for the SciFact maximization experiments.

Selection uses the train split only. Test qrels are loaded by ``score_test``,
which is the only function here that reads them, and every call is appended to
``ir/results/maximize_log.md``.
"""
from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from ir.data import load_qrels, load_queries
from ir.metrics import ndcg_at_k, recall_at_k
from ir.runs import RUNS_DIR, load_run, save_run

SEED = 42
DEV_FRACTION = 0.15
TOP_K = 100
POOL_K = 200

CACHE_DIR = Path(__file__).parent / "cache"
RESULTS_DIR = Path(__file__).parent / "results"
LOG_PATH = RESULTS_DIR / "maximize_log.md"
FUSION_CONFIG_PATH = CACHE_DIR / "max_fusion_config.json"

# Recomputed from the saved runs by the earlier experiments (full precision).
BASE_MINILM = 0.6450816521455776
BASE_BGE = 0.7416215220734408

INV_LOG10 = [1.0 / math.log2(i + 2) for i in range(10)]


def split_ids(query_ids: list[str], seed: int = SEED, dev_fraction: float = DEV_FRACTION) -> tuple[list[str], list[str]]:
    """Hold out ~15% of train queries. Sorted first so dict order cannot move the split."""
    ids = sorted(query_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_dev = max(1, round(len(ids) * dev_fraction))
    dev = sorted(ids[:n_dev])
    fit = sorted(ids[n_dev:])
    return fit, dev


def load_ranking(name: str) -> dict[str, list[str]]:
    return load_run(name)


def load_scores(name: str) -> dict[str, list[float]] | None:
    path = RUNS_DIR / f"{name}.scores.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {qid: [float(value) for value in scores] for qid, scores in raw.items()}


def subset_qrels(qrels: dict[str, dict[str, int]], query_ids: list[str]) -> dict[str, dict[str, int]]:
    return {qid: qrels[qid] for qid in query_ids}


def metrics_on(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], query_ids: list[str]) -> dict[str, float]:
    """Mean nDCG@10, Recall@10, Recall@100. Same definitions as ``ir.runs.score``."""
    ndcg = 0.0
    recall10 = 0.0
    recall100 = 0.0
    n = len(query_ids)
    for qid in query_ids:
        ranked = run.get(qid, [])
        relevant = qrels[qid]
        ndcg += ndcg_at_k(ranked, relevant, 10)
        recall10 += recall_at_k(ranked, relevant, 10)
        recall100 += recall_at_k(ranked, relevant, 100)
    return {
        "nDCG@10": ndcg / n,
        "Recall@10": recall10 / n,
        "Recall@100": recall100 / n,
    }


def fmt_metrics(metrics: dict[str, float]) -> str:
    return (
        f"nDCG@10 {metrics['nDCG@10']:.4f}  "
        f"R@10 {metrics['Recall@10']:.4f}  "
        f"R@100 {metrics['Recall@100']:.4f}"
    )


def rel_gain(value: float, base: float) -> str:
    if base == 0:
        return "n/a"
    return f"{(value - base) / base:+.2%}"


def append_log(text: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        LOG_PATH.write_text(
            "# Maximization log\n\n"
            "Every test-split evaluation of a new run is appended here.\n"
            "Train and dev numbers are selection metrics and are not test looks.\n"
            "Baselines already scored by earlier experiments are not re-counted.\n\n",
            encoding="utf-8",
        )
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def _paired_vs(name: str, run: dict[str, list[str]], qrels: dict[str, dict[str, int]], other: str) -> str:
    """Paired sign-flip test of this run minus ``other`` on test nDCG@10.

    Same estimator as ``ir.analysis.paired_tests`` (10,000 permutations, +1 smoothing).
    The generator is keyed by both run names so it does not reuse the analysis-vs-MiniLM draws.
    """
    import hashlib

    import numpy as np

    from ir.analysis import paired_tests, per_query_ndcg

    query_ids = sorted(qrels)
    deltas = per_query_ndcg(run, qrels, query_ids) - per_query_ndcg(load_run(other), qrels, query_ids)
    digest = hashlib.sha256(f"42:{name}:vs:{other}".encode("utf-8")).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    stats = paired_tests(deltas, np.random.default_rng(words))
    wins = int((deltas > 1e-12).sum())
    losses = int((deltas < -1e-12).sum())
    ties = int(deltas.size - wins - losses)
    p_value = stats["p_value"]
    p_text = "<0.0001" if p_value < 0.0001 else f"{p_value:.4f}"
    return (
        f"- vs `{other}`: delta {stats['observed_mean']:+.4f}, "
        f"95% CI [{stats['ci_low']:+.4f}, {stats['ci_high']:+.4f}], "
        f"p {p_text}, W/T/L {wins}/{ties}/{losses}\n"
    )


def score_test(name: str, run: dict[str, list[str]], note: str, scores: dict[str, list[float]] | None = None) -> dict[str, float]:
    """Save a test run, score it once, and append the result to the log.

    This is the only place these experiments read test qrels.
    """
    save_run(name, run, scores)
    qrels = load_qrels("test")
    metrics = metrics_on(run, qrels, list(qrels))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prior = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else ""
    number = prior.count("## test eval ") + 1
    block = (
        f"\n## test eval {number}, {stamp}\n\n"
        f"- run: `{name}`\n"
        f"- note: {note}\n"
        f"- nDCG@10: {metrics['nDCG@10']:.6f}\n"
        f"- Recall@10: {metrics['Recall@10']:.6f}\n"
        f"- Recall@100: {metrics['Recall@100']:.6f}\n"
        f"- vs dense_minilm ({BASE_MINILM:.4f}): {rel_gain(metrics['nDCG@10'], BASE_MINILM)} "
        f"absolute {metrics['nDCG@10'] - BASE_MINILM:+.4f}\n"
        f"- vs dense_bge_base ({BASE_BGE:.4f}): {rel_gain(metrics['nDCG@10'], BASE_BGE)} "
        f"absolute {metrics['nDCG@10'] - BASE_BGE:+.4f}\n"
        f"{_paired_vs(name, run, qrels, 'dense_bge_base')}"
        f"{_paired_vs(name, run, qrels, 'dense_minilm')}"
    )
    append_log(block)
    print(f"TEST {name}  {fmt_metrics(metrics)}", flush=True)
    return metrics


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def doc_text(doc: dict) -> str:
    title = (doc.get("title") or "").strip()
    body = (doc.get("text") or "").strip()
    return f"{title} {body}".strip()


def test_query_texts() -> dict[str, str]:
    """Test query strings, keyed by the saved dense_bge_base run.

    Uses that run's ids so the test qrels file is not read until ``score_test``.
    """
    from datasets import load_dataset

    qids = set(load_run("dense_bge_base"))
    rows = load_dataset("BeIR/scifact", "queries")["queries"]
    found = {str(row["_id"]): row["text"] for row in rows if str(row["_id"]) in qids}
    if found.keys() != qids:
        missing = len(qids - found.keys())
        raise RuntimeError(f"test query text is missing for {missing} dense_bge_base queries")
    return found


def train_bundle() -> dict:
    """Train queries, train qrels, and the fit/dev split. Does not load the test split."""
    queries = {str(qid): text for qid, text in load_queries("train").items()}
    qrels = {
        str(qid): {str(did): int(grade) for did, grade in rel.items()}
        for qid, rel in load_qrels("train").items()
    }
    if set(queries) != set(qrels):
        raise RuntimeError("train queries and qrels do not cover the same ids")
    fit_ids, dev_ids = split_ids(list(queries))
    return {"queries": queries, "qrels": qrels, "fit_ids": fit_ids, "dev_ids": dev_ids}


def key_present(name: str) -> bool:
    return bool(os.environ.get(name))
