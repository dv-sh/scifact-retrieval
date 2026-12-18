"""Cross-encoder reranking for SciFact.

A bi-encoder embeds the query and each document separately and ranks by
similarity. That is cheap enough to score the whole corpus, but the two texts
never meet token by token. A cross-encoder reads the query and one document
together and emits a relevance score. The score is more accurate and much more
expensive, so it is only applied to the top of a first-stage run. Candidates
past ``depth`` stay in their original order.

Qwen3-Reranker-0.6B is a causal LM. Sentence-transformers loads the model card's
chat template (yes/no judgment plus the default web-search instruction) and
``LogitScore``, which is logit("yes") - logit("no"). That difference ranks the
same as the card's two-class softmax P(yes). Ranking uses the raw difference,
not a sigmoid: a sigmoid collapses large logits onto the same float and can
tie distinct documents.

``rerank_run`` downloads weights before taking the GPU lock, then loads, scores,
and drops the model before releasing the lock. One call is one reranker on one
candidate set.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder, SentenceTransformer
from torch import nn

from ir.data import load_corpus, load_qrels, load_queries
from ir.runs import RUNS_DIR, gpu, load_run, save_run, score

MAX_LENGTH = 512
TOP_K = 100
TRAIN_SUBSET_SEED = 0
TRAIN_SUBSET_SIZE = 200
RRF_K = 60
CACHE_VERSION = 1
DENSE_MODEL = "all-MiniLM-L6-v2"
RESULTS_PATH = Path(__file__).parent / "rerank_results.json"
CACHE_DIR = Path(__file__).parent / "rerank_cache"
QWEN_YES_NO = "Qwen/Qwen3-Reranker-0.6B"

# Batch sizes target a 4 GB laptop GPU that already shares ~1.3 GB with the desktop.
RERANKERS = [
    {"name": "cross-encoder/ms-marco-MiniLM-L-6-v2", "short": "minilm-l6", "batch_size": 64},
    {"name": "cross-encoder/ms-marco-MiniLM-L-12-v2", "short": "minilm-l12", "batch_size": 32},
    {"name": "BAAI/bge-reranker-base", "short": "bge-base", "batch_size": 8},
    {"name": "mixedbread-ai/mxbai-rerank-base-v1", "short": "mxbai-base", "batch_size": 32},
    # 568M and 0.6B are probed on the longest pairs and skipped if they cannot finish in the remaining budget.
    {"name": "BAAI/bge-reranker-v2-m3", "short": "bge-v2-m3", "batch_size": 2, "large": True},
    {"name": QWEN_YES_NO, "short": "qwen3-0.6b", "batch_size": 2, "large": True, "optional": True},
]


class RerankTooSlow(RuntimeError):
    """Projected scoring time does not fit the remaining budget."""


def ensure_cached(model_name: str) -> None:
    """Download a checkpoint without holding the GPU lock.

    On Windows, ``snapshot_download`` probes symlink support from a thread pool.
    That probe can race and then fail with WinError 1314. Checking once on the
    main thread makes later downloads copy files instead of creating symlinks.
    """
    from huggingface_hub.file_download import are_symlinks_supported

    are_symlinks_supported()
    try:
        snapshot_download(model_name)
    except OSError as exc:
        print(f"snapshot_download failed for {model_name}: {exc}; retrying from the local cache", flush=True)
        snapshot_download(model_name, local_files_only=True)


def doc_text(corpus: dict, doc_id: str) -> str:
    doc = corpus.get(str(doc_id))
    if not doc:
        return ""
    return f"{doc.get('title') or ''} {doc.get('text') or ''}".strip()


def run_name(short: str, first_stage: str, depth: int = 100, train: bool = False) -> str:
    depth_bit = "" if depth == 100 else f"_d{depth}"
    name = f"rerank_{short}{depth_bit}__{first_stage}"
    return f"{name}@train" if train else name


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"rows": [], "failures": []}


def save_results(results: dict) -> None:
    write_json(RESULTS_PATH, results)


def upsert_row(results: dict, row: dict) -> None:
    key = (row["job"], row["reranker"], row["first_stage"], row["depth"])
    rows = results["rows"]
    for i, old in enumerate(rows):
        if (old["job"], old["reranker"], old["first_stage"], old["depth"]) == key:
            rows[i] = row
            return
    rows.append(row)


def find_row(results: dict, job: str, reranker: str, first_stage: str, depth: int) -> dict | None:
    for row in results["rows"]:
        if (
            row.get("status") == "ok"
            and row.get("job") == job
            and row.get("reranker") == reranker
            and row.get("first_stage") == first_stage
            and row.get("depth") == depth
        ):
            return row
    return None


def cache_path(short: str, first_stage: str) -> Path:
    safe = first_stage.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{short}__{safe}.json"


def load_cache(short: str, first_stage: str) -> dict:
    path = cache_path(short, first_stage)
    if not path.exists():
        return {"version": CACHE_VERSION, "queries": {}, "gpu_seconds": 0.0}
    payload = json.loads(path.read_text())
    if payload.get("version") != CACHE_VERSION:
        return {"version": CACHE_VERSION, "queries": {}, "gpu_seconds": 0.0}
    return payload


def save_cache(short: str, first_stage: str, payload: dict) -> None:
    write_json(cache_path(short, first_stage), payload)


def cache_entry(cache: dict, first_stage: dict, qid: str, depth: int) -> dict | None:
    entry = cache.get("queries", {}).get(qid)
    head = [str(d) for d in first_stage.get(qid, [])][:depth]
    if not entry or [str(d) for d in entry.get("docs", [])] != head:
        return None
    return entry


def ranking_at_depth(
    first_stage: dict[str, list[str]],
    entries: dict[str, dict],
    qids: list[str],
    depth: int,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Sort each query's original top ``depth`` by cross-encoder score.

    The tail keeps first-stage order. Its saved scores sit strictly below the
    reranked head so sorting the saved scores reproduces that order. Those tail
    numbers are placeholders, not model scores.
    """
    run: dict[str, list[str]] = {}
    scores: dict[str, list[float]] = {}
    for qid in qids:
        docs = [str(d) for d in first_stage.get(qid, [])][:TOP_K]
        head, tail = docs[:depth], docs[depth:]
        entry = entries[qid]
        smap = {str(d): float(s) for d, s in zip(entry["docs"], entry["scores"])}
        missing = [d for d in head if d not in smap]
        if missing:
            raise KeyError(f"{qid} is missing cross-encoder scores for {missing[:3]}")
        order = sorted(range(len(head)), key=lambda i: (-smap[head[i]], i))
        ranked = [head[i] for i in order]
        head_scores = [smap[d] for d in ranked]
        if head_scores:
            floor = min(head_scores)
            tail_scores = [floor - 1.0 - i for i in range(len(tail))]
        else:
            tail_scores = []
        run[qid] = ranked + tail
        scores[qid] = head_scores + tail_scores
    return run, scores


def entries_from_ranked(
    first_stage: dict[str, list[str]],
    run: dict[str, list[str]],
    scores: dict[str, list[float]],
    qids: list[str],
    depth: int,
) -> dict[str, dict]:
    """Cache scores in first-stage order. Only valid when ``depth`` was fully scored."""
    entries: dict[str, dict] = {}
    for qid in qids:
        smap: dict[str, float] = {}
        for doc_id, value in zip(run[qid], scores[qid]):
            smap.setdefault(str(doc_id), float(value))
        head = [str(d) for d in first_stage.get(qid, [])][:depth]
        entries[qid] = {"docs": head, "scores": [smap[d] for d in head]}
    return entries


def reciprocal_rank_fusion(
    runs: list[dict[str, list[str]]],
    k: int = RRF_K,
    depth: int = TOP_K,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    qids: set[str] = set()
    for run in runs:
        qids.update(run)
    fused: dict[str, list[str]] = {}
    scores: dict[str, list[float]] = {}
    for qid in qids:
        acc: dict[str, float] = {}
        for run in runs:
            for rank, doc_id in enumerate(run.get(qid, [])):
                acc[doc_id] = acc.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        ranked = sorted(acc, key=lambda d: (-acc[d], d))[:depth]
        fused[qid] = ranked
        scores[qid] = [acc[d] for d in ranked]
    return fused, scores


def _self_check() -> None:
    entries = {"q": {"docs": ["a", "b", "c", "d"], "scores": [0.1, 0.9, 0.2, 0.8]}}
    first = {"q": ["a", "b", "c", "d"]}
    run, scores = ranking_at_depth(first, entries, ["q"], 2)
    assert run["q"] == ["b", "a", "c", "d"], run
    assert scores["q"][0] > scores["q"][1] > scores["q"][2]
    run100, _ = ranking_at_depth(first, entries, ["q"], 4)
    assert run100["q"] == ["b", "d", "c", "a"], run100
    fused, _ = reciprocal_rank_fusion([{"q": ["a", "b"]}, {"q": ["b", "c"]}])
    assert fused["q"][0] == "b", fused
    assert set(fused["q"]) == {"a", "b", "c"}


def subset_metrics(run: dict[str, list[str]], qrels: dict, qids: list[str]) -> dict[str, float]:
    return score(run, {q: qrels[q] for q in qids})


def same_doc_set(left: dict[str, list[str]], right: dict[str, list[str]], qids: list[str]) -> bool:
    for qid in qids:
        if set(left.get(qid, [])) != set(right.get(qid, [])[:TOP_K]):
            return False
    return True


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cublas_status_alloc_failed" in text


def _predict(model: CrossEncoder, pairs: list[list[str]], batch_size: int) -> tuple[np.ndarray, int]:
    bs = max(1, int(batch_size))
    while True:
        try:
            pred = model.predict(
                pairs,
                batch_size=bs,
                show_progress_bar=len(pairs) >= 256,
                activation_fn=nn.Identity(),
                convert_to_numpy=True,
            )
            arr = np.asarray(pred, dtype=np.float64).reshape(-1)
            if arr.shape[0] != len(pairs) or not np.isfinite(arr).all():
                raise RuntimeError(
                    f"bad scores: n={arr.shape[0]} expected={len(pairs)} "
                    f"nan={int(np.isnan(arr).sum())} inf={int(np.isinf(arr).sum())}"
                )
            return arr, bs
        except RuntimeError as exc:
            if not _is_oom(exc) or bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"CUDA OOM, retrying with batch_size={bs}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_cross_encoder(model_name: str, max_length: int, dtype: torch.dtype) -> CrossEncoder:
    model = CrossEncoder(
        model_name,
        max_length=max_length,
        device="cuda",
        local_files_only=True,
        activation_fn=nn.Identity(),
        model_kwargs={"torch_dtype": dtype, "low_cpu_mem_usage": True},
    )
    model.max_seq_length = max_length
    if model_name == QWEN_YES_NO:
        _check_qwen(model)
    n_params = sum(p.numel() for p in model.parameters())
    alloc = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"loaded {model_name} ({n_params / 1e6:.1f}M params, {dtype}, "
        f"max_length={model.max_seq_length}, {alloc:.2f} GB allocated)",
        flush=True,
    )
    return model


def _check_qwen(model: CrossEncoder) -> None:
    """The model card scores yes vs no after the reranker chat template."""
    prompt_name = model.default_prompt_name
    prompt = (model.prompts or {}).get(prompt_name or "")
    logit = next((module for module in model if module.__class__.__name__ == "LogitScore"), None)
    yes_id = model.tokenizer.convert_tokens_to_ids("yes")
    no_id = model.tokenizer.convert_tokens_to_ids("no")
    if logit is None or logit.false_token_id is None:
        raise RuntimeError("Qwen3-Reranker is missing the yes/no LogitScore head")
    if logit.true_token_id != yes_id or logit.false_token_id != no_id:
        raise RuntimeError(
            f"yes/no ids {yes_id}/{no_id} do not match LogitScore "
            f"{logit.true_token_id}/{logit.false_token_id}"
        )
    if prompt_name != "query" or not prompt:
        raise RuntimeError(f"Qwen3 instruction prompt was not loaded: {model.prompts!r} default={prompt_name!r}")
    print(f"Qwen3 score = logit(yes)-logit(no); instruction: {prompt}", flush=True)


def rerank_run(
    model_name: str,
    queries: dict[str, str],
    first_stage_run: dict[str, list[str]],
    depth: int = 100,
    batch_size: int = 32,
    max_length: int = MAX_LENGTH,
    corpus: dict | None = None,
    time_budget_s: float | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Rerank the top ``depth`` first-stage docs for each query.

    Returns ``(run, scores)`` with the same query ids as ``queries``, best doc
    first. Docs after ``depth`` keep their original order. The GPU lock covers
    load and scoring only; weights are fp16.
    """
    if corpus is None:
        corpus = load_corpus()
    spans: list[tuple[str, list[str], list[str], int, int]] = []
    pairs: list[list[str]] = []
    for qid, query_text in queries.items():
        docs = [str(d) for d in first_stage_run.get(qid, [])][:TOP_K]
        head, tail = docs[:depth], docs[depth:]
        start = len(pairs)
        for doc_id in head:
            pairs.append([query_text, doc_text(corpus, doc_id)])
        spans.append((qid, head, tail, start, len(pairs)))

    rerank_run.last_stats = {
        "gpu_seconds": 0.0,
        "download_seconds": 0.0,
        "batch_size": batch_size,
        "pairs": len(pairs),
        "dtype": "float16",
    }
    if not pairs:
        run, scores = {}, {}
        for qid, head, tail, _, _ in spans:
            docs = head + tail
            run[qid] = docs
            scores[qid] = [float(-i) for i in range(len(docs))]
        return run, scores

    t_dl = time.perf_counter()
    print(f"caching weights for {model_name}", flush=True)
    ensure_cached(model_name)
    rerank_run.last_stats["download_seconds"] = time.perf_counter() - t_dl

    print(f"waiting for GPU lock: {model_name} ({len(pairs)} pairs, depth={depth})", flush=True)
    t_wait = time.perf_counter()
    pred: np.ndarray | None = None
    used_bs = batch_size
    with gpu():
        waited = time.perf_counter() - t_wait
        print(f"acquired GPU lock after {waited:.1f}s", flush=True)
        model: CrossEncoder | None = None
        t0 = time.perf_counter()
        try:
            try:
                model = _load_cross_encoder(model_name, max_length, torch.float16)
                if time_budget_s is not None and len(pairs) > 64:
                    sample_n = 32
                    lengths = [len(pair[0]) + len(pair[1]) for pair in pairs]
                    sample_idx = np.argsort(lengths)[-sample_n:]
                    sample_pairs = [pairs[int(i)] for i in sample_idx]
                    t_probe = time.perf_counter()
                    _, batch_size = _predict(model, sample_pairs, batch_size)
                    probe_s = max(time.perf_counter() - t_probe, 1e-6)
                    eta = probe_s / sample_n * len(pairs)
                    rate = sample_n / probe_s
                    print(
                        f"probe {sample_n} longest pairs in {probe_s:.1f}s "
                        f"({rate:.2f} pairs/s), projected {eta / 60:.1f} min",
                        flush=True,
                    )
                    if eta > time_budget_s:
                        raise RerankTooSlow(
                            f"projected {eta / 60:.0f} min on the longest pairs exceeds "
                            f"the {time_budget_s / 60:.0f} min budget ({rate:.2f} pairs/s)"
                        )
                pred, used_bs = _predict(model, pairs, batch_size)
            except RuntimeError as exc:
                if isinstance(exc, RerankTooSlow):
                    raise
                small = "MiniLM" in model_name
                if model is None or not small or "bad scores" not in str(exc):
                    raise
                print(f"fp16 scores failed ({exc}); reloading {model_name} in fp32", flush=True)
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                model = _load_cross_encoder(model_name, max_length, torch.float32)
                rerank_run.last_stats["dtype"] = "float32"
                pred, used_bs = _predict(model, pairs, batch_size)
        finally:
            rerank_run.last_stats["gpu_seconds"] = time.perf_counter() - t0
            rerank_run.last_stats["batch_size"] = used_bs
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    assert pred is not None
    run, scores = {}, {}
    for qid, head, tail, start, end in spans:
        head_scores = [float(x) for x in pred[start:end]]
        order = sorted(range(len(head)), key=lambda i: (-head_scores[i], i))
        ranked = [head[i] for i in order]
        ranked_scores = [head_scores[i] for i in order]
        if ranked_scores:
            floor = min(ranked_scores)
            tail_scores = [floor - 1.0 - i for i in range(len(tail))]
        else:
            tail_scores = []
        run[qid] = ranked + tail
        scores[qid] = ranked_scores + tail_scores
    rate = len(pairs) / rerank_run.last_stats["gpu_seconds"] if rerank_run.last_stats["gpu_seconds"] else 0.0
    print(
        f"scored {len(pairs)} pairs in {rerank_run.last_stats['gpu_seconds']:.1f}s "
        f"({rate:.1f} pairs/s, batch={used_bs})",
        flush=True,
    )
    return run, scores


rerank_run.last_stats = {}


def _encode(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


def build_dense_minilm(
    query_sets: dict[str, dict[str, str]],
    corpus: dict,
) -> tuple[dict[str, tuple[dict, dict]], float]:
    """Exact cosine top-100 with all-MiniLM-L6-v2 over title + text. One GPU load."""
    doc_ids = list(corpus)
    texts = [doc_text(corpus, doc_id) for doc_id in doc_ids]
    print(f"caching weights for {DENSE_MODEL}", flush=True)
    ensure_cached(f"sentence-transformers/{DENSE_MODEL}")
    print(f"waiting for GPU lock: {DENSE_MODEL} corpus encode ({len(texts)} docs)", flush=True)
    t_wait = time.perf_counter()
    with gpu():
        print(f"acquired GPU lock after {time.perf_counter() - t_wait:.1f}s", flush=True)
        model: SentenceTransformer | None = None
        t0 = time.perf_counter()
        try:
            model = SentenceTransformer(DENSE_MODEL, device="cuda")
            print(f"MiniLM prompts={model.prompts!r} default={model.default_prompt_name!r}", flush=True)
            doc_emb = _encode(model, texts)
            encoded: dict[str, np.ndarray] = {}
            for name, queries in query_sets.items():
                qids = list(queries)
                encoded[name] = (qids, _encode(model, [queries[q] for q in qids]))
        finally:
            gpu_seconds = time.perf_counter() - t0
            model = None
            gc.collect()
            torch.cuda.empty_cache()

    out: dict[str, tuple[dict, dict]] = {}
    for name, (qids, q_emb) in encoded.items():
        sims = q_emb @ doc_emb.T
        k = min(TOP_K, sims.shape[1])
        part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        row = np.arange(len(qids))[:, None]
        order = np.argsort(-sims[row, part], axis=1, kind="mergesort")
        top = part[row, order]
        run, scores = {}, {}
        for i, qid in enumerate(qids):
            ids = [doc_ids[j] for j in top[i]]
            run[qid] = ids
            scores[qid] = [float(sims[i, j]) for j in top[i]]
        out[name] = (run, scores)
    return out, gpu_seconds


def topk_overlap(left: dict[str, list[str]], right: dict[str, list[str]], k: int = 10) -> float:
    qids = sorted(set(left) & set(right))
    if not qids:
        return 0.0
    return sum(len(set(left[q][:k]) & set(right[q][:k])) / k for q in qids) / len(qids)


def ensure_dense_minilm_train(corpus: dict, test_queries: dict, train_queries: dict, test_qrels: dict) -> dict:
    """Create ``dense_minilm@train`` if it is missing, and check test agreement."""
    from filelock import FileLock

    info = {"created": False}
    train_path = RUNS_DIR / "dense_minilm@train.json"
    lock = FileLock(str(Path(__file__).parent / ".dense_minilm_train.lock"))
    with lock:
        if train_path.exists():
            print("dense_minilm@train already exists", flush=True)
            info["created"] = False
            return info
        built, gpu_seconds = build_dense_minilm({"test": test_queries, "train": train_queries}, corpus)
        test_run, _ = built["test"]
        saved = load_run("dense_minilm")
        overlap = topk_overlap(test_run, saved, 10)
        recomputed = score(test_run, test_qrels)
        official = score(saved, test_qrels)
        info.update(
            {
                "created": True,
                "gpu_seconds": gpu_seconds,
                "test_top10_overlap_vs_saved": overlap,
                "recomputed_test": recomputed,
                "saved_test": official,
            }
        )
        print(
            f"dense_minilm recompute nDCG@10={recomputed['nDCG@10']:.4f} "
            f"saved={official['nDCG@10']:.4f} top10 overlap={overlap:.4f}",
            flush=True,
        )
        if overlap < 0.8:
            print(
                "WARNING: recomputed MiniLM test run disagrees with ir/runs/dense_minilm.json. "
                "Train candidates still use this exact-cosine MiniLM run, as requested.",
                flush=True,
            )
        train_run, train_scores = built["train"]
        save_run("dense_minilm@train", train_run, train_scores)
        print(f"saved dense_minilm@train ({len(train_run)} queries)", flush=True)
    return info


def train_subset_ids(train_queries: dict[str, str]) -> list[str]:
    ids = sorted(train_queries)
    if len(ids) < TRAIN_SUBSET_SIZE:
        raise RuntimeError(f"train split has {len(ids)} queries, need {TRAIN_SUBSET_SIZE}")
    rng = random.Random(TRAIN_SUBSET_SEED)
    return sorted(rng.sample(ids, TRAIN_SUBSET_SIZE))


def _row(
    *,
    job: str,
    reranker: str,
    model_name: str,
    first_stage: str,
    depth: int,
    metrics_train_subset: dict | None,
    metrics_test: dict | None,
    metrics_train: dict | None,
    gpu_seconds: float,
    download_seconds: float,
    batch_size: int | None,
    pairs: int | None,
    dtype: str | None,
) -> dict:
    row = {
        "job": job,
        "reranker": reranker,
        "model_name": model_name,
        "first_stage": first_stage,
        "depth": depth,
        "gpu_seconds": gpu_seconds,
        "download_seconds": download_seconds,
        "batch_size": batch_size,
        "pairs": pairs,
        "dtype": dtype,
        "status": "ok",
    }
    if metrics_train_subset is not None:
        row["train_subset_ndcg@10"] = metrics_train_subset["nDCG@10"]
        row["train_subset_recall@10"] = metrics_train_subset["Recall@10"]
        row["train_subset_recall@100"] = metrics_train_subset["Recall@100"]
    if metrics_test is not None:
        row["test_ndcg@10"] = metrics_test["nDCG@10"]
        row["test_recall@10"] = metrics_test["Recall@10"]
        row["test_recall@100"] = metrics_test["Recall@100"]
    if metrics_train is not None:
        row["train_ndcg@10"] = metrics_train["nDCG@10"]
        row["train_recall@10"] = metrics_train["Recall@10"]
        row["train_recall@100"] = metrics_train["Recall@100"]
    return row


def _merge_cache(cache: dict, new_entries: dict[str, dict], gpu_seconds: float) -> None:
    cache.setdefault("queries", {}).update(new_entries)
    cache["gpu_seconds"] = float(cache.get("gpu_seconds", 0.0)) + float(gpu_seconds)
    cache["version"] = CACHE_VERSION


def score_queries_into_cache(
    spec: dict,
    queries: dict[str, str],
    first_stage: dict[str, list[str]],
    corpus: dict,
    cache: dict,
    depth: int = 100,
    time_budget_s: float | None = None,
) -> dict:
    """Score any queries not already in the cache. Returns this call's GPU stats."""
    missing = [qid for qid in queries if cache_entry(cache, first_stage, qid, depth) is None]
    stats = {"gpu_seconds": 0.0, "download_seconds": 0.0, "batch_size": spec["batch_size"], "pairs": 0, "dtype": "float16"}
    if not missing:
        print(f"{spec['short']}: cache hit for {len(queries)} queries", flush=True)
        return stats
    subset_queries = {qid: queries[qid] for qid in missing}
    run, scores = rerank_run(
        spec["name"],
        subset_queries,
        first_stage,
        depth=depth,
        batch_size=spec["batch_size"],
        max_length=MAX_LENGTH,
        corpus=corpus,
        time_budget_s=time_budget_s,
    )
    if not same_doc_set(run, first_stage, missing):
        raise RuntimeError(f"{spec['short']} dropped or added candidates")
    entries = entries_from_ranked(first_stage, run, scores, missing, depth)
    stats = dict(rerank_run.last_stats)
    _merge_cache(cache, entries, stats["gpu_seconds"])
    save_cache(spec["short"], spec.get("cache_stage", "dense_minilm"), cache)
    return stats


def sweep_model(
    spec: dict,
    corpus: dict,
    test_queries: dict,
    train_queries: dict,
    subset_ids: list[str],
    test_fs: dict,
    train_fs: dict,
    test_qrels: dict,
    train_qrels: dict,
    results: dict,
) -> None:
    short = spec["short"]
    if find_row(results, "sweep", short, "dense_minilm", 100) and find_row(results, "sweep", short, "dense_minilm", 50):
        print(f"skip {short}: sweep already recorded", flush=True)
        return
    overlap = set(test_queries) & set(subset_ids)
    if overlap:
        raise RuntimeError(f"train subset overlaps test queries: {len(overlap)}")
    qids = list(test_queries) + subset_ids
    queries = {qid: test_queries[qid] if qid in test_queries else train_queries[qid] for qid in qids}
    first_stage = {qid: test_fs[qid] if qid in test_queries else train_fs[qid] for qid in qids}
    spec = dict(spec)
    spec["cache_stage"] = "dense_minilm"
    cache = load_cache(short, "dense_minilm")
    t0 = time.perf_counter()
    stats = score_queries_into_cache(
        spec,
        queries,
        first_stage,
        corpus,
        cache,
        depth=100,
        time_budget_s=spec.get("time_budget_s"),
    )
    print(f"{short} sweep wall {time.perf_counter() - t0:.1f}s", flush=True)
    entries = {qid: cache_entry(cache, first_stage, qid, 100) for qid in qids}
    for depth in (100, 50):
        run, scores = ranking_at_depth(first_stage, entries, qids, depth)
        test_run = {qid: run[qid] for qid in test_queries}
        test_scores = {qid: scores[qid] for qid in test_queries}
        sub_run = {qid: run[qid] for qid in subset_ids}
        test_m = score(test_run, test_qrels)
        sub_m = subset_metrics(sub_run, train_qrels, subset_ids)
        save_run(run_name(short, "dense_minilm", depth), test_run, test_scores)
        # Depth 50 is a sort of the depth-100 scores, so it costs no extra GPU time.
        gpu_seconds = stats["gpu_seconds"] if depth == 100 else 0.0
        upsert_row(
            results,
            _row(
                job="sweep",
                reranker=short,
                model_name=spec["name"],
                first_stage="dense_minilm",
                depth=depth,
                metrics_train_subset=sub_m,
                metrics_test=test_m,
                metrics_train=None,
                gpu_seconds=gpu_seconds,
                download_seconds=stats["download_seconds"] if depth == 100 else 0.0,
                batch_size=stats.get("batch_size"),
                pairs=stats.get("pairs") if depth == 100 else 0,
                dtype=stats.get("dtype"),
            ),
        )
        print(
            f"{short} depth={depth} train200 nDCG@10={sub_m['nDCG@10']:.4f} "
            f"test nDCG@10={test_m['nDCG@10']:.4f} R@10={test_m['Recall@10']:.4f} "
            f"R@100={test_m['Recall@100']:.4f}",
            flush=True,
        )
    save_results(results)


def full_train_model(
    spec: dict,
    corpus: dict,
    train_queries: dict,
    train_fs: dict,
    train_qrels: dict,
    results: dict,
    depths: list[int],
) -> None:
    short = spec["short"]
    if all(find_row(results, "full-train", short, "dense_minilm", depth) for depth in depths):
        print(f"skip {short}: full train already recorded", flush=True)
        return
    spec = dict(spec)
    spec["cache_stage"] = "dense_minilm"
    cache = load_cache(short, "dense_minilm")
    stats = score_queries_into_cache(spec, train_queries, train_fs, corpus, cache, depth=100)
    qids = list(train_queries)
    entries = {qid: cache_entry(cache, train_fs, qid, 100) for qid in qids}
    for depth in depths:
        run, scores = ranking_at_depth(train_fs, entries, qids, depth)
        metrics = score(run, train_qrels)
        save_run(run_name(short, "dense_minilm", depth, train=True), run, scores)
        upsert_row(
            results,
            _row(
                job="full-train",
                reranker=short,
                model_name=spec["name"],
                first_stage="dense_minilm",
                depth=depth,
                metrics_train_subset=None,
                metrics_test=None,
                metrics_train=metrics,
                gpu_seconds=stats["gpu_seconds"] if depth == max(depths) else 0.0,
                download_seconds=stats["download_seconds"] if depth == max(depths) else 0.0,
                batch_size=stats.get("batch_size"),
                pairs=stats.get("pairs") if depth == max(depths) else 0,
                dtype=stats.get("dtype"),
            ),
        )
        print(
            f"{short} full-train depth={depth} nDCG@10={metrics['nDCG@10']:.4f} "
            f"R@10={metrics['Recall@10']:.4f} R@100={metrics['Recall@100']:.4f}",
            flush=True,
        )
    save_results(results)


def _spec_by_short(short: str) -> dict:
    for spec in RERANKERS:
        if spec["short"] == short:
            return spec
    raise KeyError(short)


def select_from_sweep(results: dict) -> dict:
    rows = [
        row
        for row in results["rows"]
        if row.get("job") == "sweep" and row.get("status") == "ok" and row.get("first_stage") == "dense_minilm"
    ]
    by_model: dict[str, dict[int, dict]] = {}
    for row in rows:
        by_model.setdefault(row["reranker"], {})[row["depth"]] = row
    ranking = []
    for short, depths in by_model.items():
        if 100 not in depths:
            continue
        row = depths[100]
        ranking.append(
            (
                row["train_subset_ndcg@10"],
                row["train_subset_recall@10"],
                row["train_subset_recall@100"],
                short,
            )
        )
    ranking.sort(reverse=True)
    if not ranking:
        raise RuntimeError("no successful sweep rows to select from")
    best = ranking[0][3]
    second = ranking[1][3] if len(ranking) > 1 else None
    d100 = by_model[best][100]["train_subset_ndcg@10"]
    d50_row = by_model[best].get(50)
    d50 = d50_row["train_subset_ndcg@10"] if d50_row else None
    # Train-subset nDCG picks the depth. A tie keeps depth 100.
    chosen_depth = 100
    if d50 is not None and d50 > d100:
        chosen_depth = 50
    selection = {
        "ranked_depth100": [short for _, _, _, short in ranking],
        "best": best,
        "second": second,
        "best_depth": chosen_depth,
        "best_train_subset_ndcg_d100": d100,
        "best_train_subset_ndcg_d50": d50,
    }
    results["selection"] = selection
    save_results(results)
    print(f"selection: {json.dumps(selection)}", flush=True)
    return selection


def first_stage_catalog(train_qrels: dict) -> list[dict]:
    """Score saved first-stage runs that have a full train file. Skip our reranks."""
    catalog = []
    for path in sorted(RUNS_DIR.glob("*@train.json")):
        if path.name.endswith(".scores.json"):
            continue
        name = path.stem[: -len("@train")]
        if name.startswith("rerank_"):
            continue
        test_path = RUNS_DIR / f"{name}.json"
        train_run = load_run(f"{name}@train")
        train_m = score(train_run, train_qrels)
        entry = {
            "name": name,
            "train_ndcg@10": train_m["nDCG@10"],
            "train_recall@10": train_m["Recall@10"],
            "train_recall@100": train_m["Recall@100"],
            "has_test": test_path.exists(),
        }
        catalog.append(entry)
    catalog.sort(key=lambda r: (r["train_ndcg@10"], r["train_recall@100"]), reverse=True)
    return catalog


def choose_first_stage(train_qrels: dict, test_qrels: dict) -> tuple[str, dict, dict]:
    """Pick the first stage with the best train nDCG@10, breaking ties with R@100.

    Also fuse every non-rerank train run with RRF k=60 and keep that fusion if it
    wins on the same train metrics. Returns the name plus test and train runs.
    """
    catalog = first_stage_catalog(train_qrels)
    print("first stages with train runs:", flush=True)
    for entry in catalog:
        print(
            f"  {entry['name']:<40} train nDCG@10={entry['train_ndcg@10']:.4f} "
            f"R@100={entry['train_recall@100']:.4f}",
            flush=True,
        )
    if not catalog:
        raise RuntimeError("no first-stage train runs")
    candidates: list[tuple[tuple[float, float], str, dict, dict]] = []
    runs_test = {}
    runs_train = {}
    for entry in catalog:
        if not entry["has_test"]:
            print(f"  skip {entry['name']}: no test run", flush=True)
            continue
        runs_train[entry["name"]] = load_run(f"{entry['name']}@train")
        runs_test[entry["name"]] = load_run(entry["name"])
        train_m = score(runs_train[entry["name"]], train_qrels)
        candidates.append(((train_m["nDCG@10"], train_m["Recall@100"]), entry["name"], runs_test[entry["name"]], runs_train[entry["name"]]))

    fusible = [name for name in runs_train if not name.startswith("rrf_")]
    if len(fusible) >= 2:
        # Prefer the strongest few so a weak run cannot dominate the name or the fusion.
        fusible = sorted(fusible, key=lambda n: score(runs_train[n], train_qrels)["nDCG@10"], reverse=True)[:4]
        fused_train, fused_train_scores = reciprocal_rank_fusion([runs_train[n] for n in fusible])
        fused_test, fused_test_scores = reciprocal_rank_fusion([runs_test[n] for n in fusible])
        fuse_name = "rrf_k60__" + "+".join(fusible)
        train_m = score(fused_train, train_qrels)
        test_m = score(fused_test, test_qrels)
        print(
            f"  {fuse_name} train nDCG@10={train_m['nDCG@10']:.4f} "
            f"R@100={train_m['Recall@100']:.4f} test nDCG@10={test_m['nDCG@10']:.4f}",
            flush=True,
        )
        if not (RUNS_DIR / f"{fuse_name}.json").exists():
            save_run(fuse_name, fused_test, fused_test_scores)
            save_run(f"{fuse_name}@train", fused_train, fused_train_scores)
        candidates.append(((train_m["nDCG@10"], train_m["Recall@100"]), fuse_name, fused_test, fused_train))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    print(f"best first stage: {best[1]} train nDCG@10={best[0][0]:.4f} R@100={best[0][1]:.4f}", flush=True)
    return best[1], best[2], best[3]


def rerank_first_stage(
    spec: dict,
    first_name: str,
    test_fs: dict,
    train_fs: dict,
    test_queries: dict,
    train_queries: dict,
    test_qrels: dict,
    train_qrels: dict,
    corpus: dict,
    results: dict,
    depth: int,
) -> None:
    short = spec["short"]
    if first_name == "dense_minilm":
        print("best first stage is dense_minilm; sweep runs already cover it", flush=True)
        return
    if find_row(results, "first-stage", short, first_name, depth):
        print(f"skip rerank {short} on {first_name}", flush=True)
        return
    spec = dict(spec)
    spec["cache_stage"] = first_name
    cache = load_cache(short, first_name)
    # One lock for test and train together.
    combined_q = dict(test_queries)
    combined_q.update(train_queries)
    combined_fs = {qid: test_fs[qid] for qid in test_queries}
    combined_fs.update({qid: train_fs[qid] for qid in train_queries})
    stats = score_queries_into_cache(spec, combined_q, combined_fs, corpus, cache, depth=100)
    entries_test = {qid: cache_entry(cache, test_fs, qid, 100) for qid in test_queries}
    entries_train = {qid: cache_entry(cache, train_fs, qid, 100) for qid in train_queries}
    for use_depth in sorted({100, depth}):
        test_run, test_scores = ranking_at_depth(test_fs, entries_test, list(test_queries), use_depth)
        train_run, train_scores = ranking_at_depth(train_fs, entries_train, list(train_queries), use_depth)
        test_m = score(test_run, test_qrels)
        train_m = score(train_run, train_qrels)
        save_run(run_name(short, first_name, use_depth), test_run, test_scores)
        save_run(run_name(short, first_name, use_depth, train=True), train_run, train_scores)
        upsert_row(
            results,
            _row(
                job="first-stage",
                reranker=short,
                model_name=spec["name"],
                first_stage=first_name,
                depth=use_depth,
                metrics_train_subset=None,
                metrics_test=test_m,
                metrics_train=train_m,
                gpu_seconds=stats["gpu_seconds"] if use_depth == 100 else 0.0,
                download_seconds=stats["download_seconds"] if use_depth == 100 else 0.0,
                batch_size=stats.get("batch_size"),
                pairs=stats.get("pairs") if use_depth == 100 else 0,
                dtype=stats.get("dtype"),
            ),
        )
        print(
            f"{short} on {first_name} depth={use_depth} train nDCG@10={train_m['nDCG@10']:.4f} "
            f"test nDCG@10={test_m['nDCG@10']:.4f} R@10={test_m['Recall@10']:.4f} "
            f"R@100={test_m['Recall@100']:.4f}",
            flush=True,
        )
    save_results(results)


def print_report(results: dict) -> None:
    print("\n=== rerank sweep (train subset selects; test is reported) ===", flush=True)
    header = (
        f"{'reranker':<14}{'first_stage':<32}{'depth':>6}{'tr200':>9}"
        f"{'nDCG':>9}{'R@10':>8}{'R@100':>8}{'sec':>8}"
    )
    print(header, flush=True)
    for row in results["rows"]:
        if row.get("status") != "ok" or row.get("job") not in {"sweep", "baseline"}:
            continue
        tr = row.get("train_subset_ndcg@10")
        print(
            f"{row['reranker']:<14}{row['first_stage']:<32}{row['depth']:>6}"
            f"{(tr if tr is not None else float('nan')):>9.4f}"
            f"{row['test_ndcg@10']:>9.4f}{row['test_recall@10']:>8.4f}"
            f"{row['test_recall@100']:>8.4f}{row['gpu_seconds']:>8.1f}",
            flush=True,
        )
    print("\n=== full train (top rerankers / chosen first stage) ===", flush=True)
    print(f"{'reranker':<14}{'first_stage':<32}{'depth':>6}{'job':<14}{'tr nDCG':>9}{'tr R@10':>9}{'te nDCG':>9}{'sec':>8}", flush=True)
    for row in results["rows"]:
        if row.get("job") not in {"full-train", "first-stage"} or row.get("status") != "ok":
            continue
        train_v = row.get("train_ndcg@10")
        test_v = row.get("test_ndcg@10")
        train_r = row.get("train_recall@10")
        print(
            f"{row['reranker']:<14}{row['first_stage']:<32}{row['depth']:>6}{row['job']:<14}"
            f"{(train_v if train_v is not None else float('nan')):>9.4f}"
            f"{(train_r if train_r is not None else float('nan')):>9.4f}"
            f"{(test_v if test_v is not None else float('nan')):>9.4f}"
            f"{row['gpu_seconds']:>8.1f}",
            flush=True,
        )
    if results.get("failures"):
        print("\n=== failures ===", flush=True)
        for failure in results["failures"]:
            print(f"  {failure['reranker']}: {failure['error']}", flush=True)
    if results.get("selection"):
        print("\nselection " + json.dumps(results["selection"]), flush=True)


def record_baseline(results: dict, test_fs, train_fs, test_qrels, train_qrels, subset_ids) -> None:
    if find_row(results, "baseline", "-", "dense_minilm", 100):
        return
    test_m = score(test_fs, test_qrels)
    sub_m = subset_metrics(train_fs, train_qrels, subset_ids)
    upsert_row(
        results,
        _row(
            job="baseline",
            reranker="-",
            model_name=DENSE_MODEL,
            first_stage="dense_minilm",
            depth=100,
            metrics_train_subset=sub_m,
            metrics_test=test_m,
            metrics_train=None,
            gpu_seconds=0.0,
            download_seconds=0.0,
            batch_size=None,
            pairs=None,
            dtype=None,
        ),
    )
    save_results(results)
    print(
        f"baseline dense_minilm train200 nDCG@10={sub_m['nDCG@10']:.4f} "
        f"test nDCG@10={test_m['nDCG@10']:.4f} R@100={test_m['Recall@100']:.4f}",
        flush=True,
    )


def smoke(corpus, test_queries, train_queries, test_qrels) -> None:
    _self_check()
    info = ensure_dense_minilm_train(corpus, test_queries, train_queries, test_qrels)
    print("dense check:", json.dumps(info), flush=True)
    qids = list(test_queries)[:4]
    queries = {qid: test_queries[qid] for qid in qids}
    first = load_run("dense_minilm")
    run, scores = rerank_run(
        RERANKERS[0]["name"],
        queries,
        first,
        depth=100,
        batch_size=RERANKERS[0]["batch_size"],
        corpus=corpus,
    )
    for qid in qids:
        print(qid, list(zip(run[qid][:5], [round(s, 4) for s in scores[qid][:5]])), flush=True)
    print("smoke ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep cross-encoder rerankers on SciFact.")
    parser.add_argument("--smoke", action="store_true", help="Encode the train run if needed and rerank 4 queries.")
    parser.add_argument("--only", default="", help="Comma-separated short reranker names to run.")
    parser.add_argument("--skip-fuse", action="store_true")
    args = parser.parse_args()

    _self_check()
    started = time.perf_counter()
    print("loading SciFact corpus, queries, qrels", flush=True)
    corpus = load_corpus()
    test_queries = load_queries("test")
    train_queries = load_queries("train")
    test_qrels = load_qrels("test")
    train_qrels = load_qrels("train")
    shared_ids = set(test_queries) & set(train_queries)
    if shared_ids:
        raise RuntimeError(f"train and test query ids overlap ({len(shared_ids)})")
    print(f"corpus={len(corpus)} test={len(test_queries)} train={len(train_queries)}", flush=True)
    if args.smoke:
        smoke(corpus, test_queries, train_queries, test_qrels)
        return

    results = load_results()
    results["train_subset"] = {
        "seed": TRAIN_SUBSET_SEED,
        "size": TRAIN_SUBSET_SIZE,
        "query_ids": train_subset_ids(train_queries),
    }
    subset_ids = results["train_subset"]["query_ids"]
    save_results(results)

    dense_info = ensure_dense_minilm_train(corpus, test_queries, train_queries, test_qrels)
    results["dense_minilm_check"] = dense_info
    save_results(results)

    test_fs = load_run("dense_minilm")
    train_fs = load_run("dense_minilm@train")
    record_baseline(results, test_fs, train_fs, test_qrels, train_qrels, subset_ids)

    only = {part.strip() for part in args.only.split(",") if part.strip()}
    for spec in RERANKERS:
        if only and spec["short"] not in only:
            continue
        elapsed = time.perf_counter() - started
        spec = dict(spec)
        if spec.get("large"):
            # Leave a few minutes for the full-train rescore of the winners.
            spec["time_budget_s"] = max(600.0, 75 * 60 - elapsed)
        if spec.get("optional") and elapsed > 70 * 60:
            message = f"skipped: {elapsed / 60:.0f} min already used; leaving the GPU for the final runs"
            print(f"{spec['short']}: {message}", flush=True)
            results["failures"].append({"reranker": spec["short"], "model": spec["name"], "error": message})
            save_results(results)
            continue
        try:
            sweep_model(
                spec,
                corpus,
                test_queries,
                train_queries,
                subset_ids,
                test_fs,
                train_fs,
                test_qrels,
                train_qrels,
                results,
            )
        except Exception as exc:
            traceback.print_exc()
            results["failures"].append(
                {"reranker": spec["short"], "model": spec["name"], "error": f"{type(exc).__name__}: {exc}"}
            )
            save_results(results)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        selection = select_from_sweep(results)
    except RuntimeError as exc:
        print(f"cannot select: {exc}", flush=True)
        print_report(results)
        return

    finalists = [selection["best"]]
    if selection["second"]:
        finalists.append(selection["second"])
    # Full train is scored at depth 100; depth 50 is a free re-sort of those scores.
    for short in finalists:
        try:
            full_train_model(
                _spec_by_short(short),
                corpus,
                train_queries,
                train_fs,
                train_qrels,
                results,
                depths=[100, 50],
            )
        except Exception as exc:
            traceback.print_exc()
            results["failures"].append({"reranker": short, "model": short, "error": f"full-train {type(exc).__name__}: {exc}"})
            save_results(results)

    if not args.skip_fuse:
        try:
            first_name, first_test, first_train = choose_first_stage(train_qrels, test_qrels)
            results["best_first_stage"] = first_name
            save_results(results)
            rerank_first_stage(
                _spec_by_short(selection["best"]),
                first_name,
                first_test,
                first_train,
                test_queries,
                train_queries,
                test_qrels,
                train_qrels,
                corpus,
                results,
                depth=selection["best_depth"],
            )
        except Exception as exc:
            traceback.print_exc()
            results["failures"].append({"reranker": selection["best"], "model": "first-stage", "error": f"{type(exc).__name__}: {exc}"})
            save_results(results)

    print_report(results)
    print(f"total wall {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
