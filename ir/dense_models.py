"""Off-the-shelf dense retrievers for SciFact.

``encode_corpus`` caches L2-normalized document embeddings in ``ir/cache/``.
``dense_run`` returns the top 100 docs per query by cosine similarity, best first.

Document text is the title, a space, and the body. Prefixes follow the model
cards: e5 uses ``query: `` / ``passage: ``; BGE v1.5 and Arctic Embed v1.5 put
``Represent this sentence for searching relevant passages: `` on the query only;
nomic uses ``search_query: `` / ``search_document: ``; gte-base-en-v1.5 uses
none; Qwen3-Embedding uses its stored query prompt (``Instruct: ...\\nQuery:``)
and no document prompt. A SciFact-specific Qwen instruction is also scored on
the train split, and the saved Qwen run is whichever instruction wins there.
"""
from __future__ import annotations

import gc
import json
import os
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import torch

from ir.runs import RUNS_DIR, gpu, save_run, score

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
RESULTS_PATH = os.path.join(CACHE_DIR, "dense_models_results.json")
MAX_SEQ_LENGTH = 512
TOP_K = 100

BGE_QUERY = "Represent this sentence for searching relevant passages: "
# config_sentence_transformers.json prompt named "query" on Qwen3-Embedding-0.6B.
QWEN_QUERY = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
# Same Instruct/Query template with the MTEB SciFact task instruction (no document prefix).
QWEN_SCIFACT_QUERY = (
    "Instruct: Given a scientific claim, retrieve documents that support or refute the claim\nQuery:"
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    short: str
    query_prefix: str
    doc_prefix: str
    batch_size: int
    trust_remote_code: bool = False
    revision: str | None = None
    left_pad: bool = False
    # float32 for models whose RoPE breaks under model.half() (gte v1.5 on this stack).
    dtype: str = "float16"
    # Extra query prefixes. The sweep keeps the one with the higher train nDCG@10.
    query_alts: tuple[str, ...] = field(default_factory=tuple)


# Order is the sweep order: smaller models first, then the ones more likely to OOM.
CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("BAAI/bge-small-en-v1.5", "bge_small", BGE_QUERY, "", 64),
    ModelSpec("BAAI/bge-base-en-v1.5", "bge_base", BGE_QUERY, "", 32),
    ModelSpec("intfloat/e5-base-v2", "e5_base", "query: ", "passage: ", 32),
    ModelSpec(
        "Snowflake/snowflake-arctic-embed-m-v1.5",
        "arctic_m",
        BGE_QUERY,
        "",
        32,
    ),
    ModelSpec(
        "nomic-ai/nomic-embed-text-v1.5",
        "nomic",
        "search_query: ",
        "search_document: ",
        16,
        trust_remote_code=True,
    ),
    ModelSpec(
        "Alibaba-NLP/gte-base-en-v1.5",
        "gte_base",
        "",
        "",
        8,
        trust_remote_code=True,
        # transformers 5.3 has no GteModel; the model card says to pin this revision.
        # fp16 + half() collapses this checkpoint (RoPE); fp32 embeddings are fine.
        revision="a829fd0",
        dtype="float32",
    ),
    ModelSpec("BAAI/bge-large-en-v1.5", "bge_large", BGE_QUERY, "", 8),
    ModelSpec(
        "Qwen/Qwen3-Embedding-0.6B",
        "qwen3",
        QWEN_QUERY,
        "",
        4,
        left_pad=True,
        query_alts=(QWEN_SCIFACT_QUERY,),
    ),
)
BY_NAME: dict[str, ModelSpec] = {spec.name: spec for spec in CATALOG}


def _spec_for(model_name: str) -> ModelSpec:
    if model_name in BY_NAME:
        return BY_NAME[model_name]
    short = model_name.replace("/", "_").replace("-", "_")
    return ModelSpec(model_name, short, "", "", 16)


def _safe(model_name: str) -> str:
    return model_name.replace("/", "__")


def _cache_paths(spec: ModelSpec) -> tuple[str, str, str]:
    stem = os.path.join(CACHE_DIR, _safe(spec.name))
    return stem + ".npy", stem + ".ids.json", stem + ".meta.json"


def _doc_text(doc: dict) -> str:
    return f"{doc['title']} {doc['text']}"


def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)
    embeddings /= norms
    return embeddings


def _read_cache(spec: ModelSpec) -> tuple[list[str], np.ndarray, dict] | None:
    npy_path, ids_path, meta_path = _cache_paths(spec)
    if not (os.path.exists(npy_path) and os.path.exists(ids_path) and os.path.exists(meta_path)):
        return None
    meta = json.loads(open(meta_path, encoding="utf-8").read())
    if (
        meta.get("model") != spec.name
        or meta.get("doc_prefix") != spec.doc_prefix
        or meta.get("revision") != spec.revision
        or meta.get("max_seq_length") != MAX_SEQ_LENGTH
        or meta.get("normalized") is not True
        or meta.get("dtype", "float16") != spec.dtype
    ):
        return None
    doc_ids = json.loads(open(ids_path, encoding="utf-8").read())
    embeddings = np.load(npy_path)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(doc_ids):
        return None
    return doc_ids, embeddings, meta


def _write_cache(spec: ModelSpec, doc_ids: list[str], embeddings: np.ndarray, meta: dict) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    npy_path, ids_path, meta_path = _cache_paths(spec)
    np.save(npy_path, embeddings)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _load_model(spec: ModelSpec):
    from sentence_transformers import SentenceTransformer

    torch_dtype = torch.float32 if spec.dtype == "float32" else torch.float16
    model = SentenceTransformer(
        spec.name,
        device="cuda" if torch.cuda.is_available() else "cpu",
        trust_remote_code=spec.trust_remote_code,
        revision=spec.revision,
        model_kwargs={"torch_dtype": torch_dtype},
    )
    model.max_seq_length = MAX_SEQ_LENGTH
    # Prompts are applied by the caller. An explicit empty prompt blocks a model-card default.
    if getattr(model, "default_prompt_name", None):
        model.default_prompt_name = None
    if spec.left_pad:
        model.tokenizer.padding_side = "left"
    if spec.dtype != "float32":
        try:
            model.half()
        except Exception as exc:
            print(f"  half() skipped for {spec.short}: {exc}", flush=True)
    model.eval()
    return model


def _encode_with_model(model, texts: list[str], batch_size: int) -> np.ndarray:
    """Encode one list, halving the batch if the GPU runs out of memory."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    batch = batch_size
    while True:
        try:
            embeddings = model.encode(
                texts,
                batch_size=batch,
                # Prefixes are already on the strings. "" stops a second prefix.
                prompt="",
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=True,
            )
            return _l2_normalize(embeddings)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch == 1:
                raise
            print(f"  CUDA OOM at batch_size={batch}, retrying at {max(1, batch // 2)}", flush=True)
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)


def _gpu_encode(spec: ModelSpec, groups: list[list[str]]) -> tuple[list[np.ndarray], list[float]]:
    """Load once, encode each group, then free the GPU before releasing the lock.

    Returns the embeddings and the wall seconds of each group (the first group
    includes model-load time).
    """
    timings: list[float] = []
    encoded: list[np.ndarray] = []
    print(f"  waiting for GPU lock ({spec.short})", flush=True)
    with gpu():
        print(f"  acquired GPU lock ({spec.short})", flush=True)
        model = None
        try:
            started = time.perf_counter()
            model = _load_model(spec)
            load_s = time.perf_counter() - started
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / (1024**3)
                print(f"  loaded {spec.short} ({alloc:.2f} GB allocated)", flush=True)
            for index, texts in enumerate(groups):
                started = time.perf_counter()
                encoded.append(_encode_with_model(model, texts, spec.batch_size))
                elapsed = time.perf_counter() - started
                if index == 0:
                    elapsed += load_s
                timings.append(elapsed)
                print(f"  encoded {len(texts)} texts in {elapsed:.1f}s", flush=True)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return encoded, timings


def _rank(
    query_ids: list[str],
    query_embs: np.ndarray,
    doc_ids: list[str],
    doc_embs: np.ndarray,
    k: int = TOP_K,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    if len(query_ids) == 0:
        return {}, {}
    scores_matrix = query_embs @ doc_embs.T
    n_docs = scores_matrix.shape[1]
    k = min(k, n_docs)
    # The k largest cosine scores sit in the tail of an argpartition.
    cut = n_docs - k
    partial = np.argpartition(scores_matrix, cut, axis=1)[:, cut:]
    rows = np.arange(scores_matrix.shape[0])[:, None]
    partial_scores = scores_matrix[rows, partial]
    order = np.argsort(-partial_scores, axis=1)
    top = partial[rows, order]
    top_scores = scores_matrix[rows, top]
    run: dict[str, list[str]] = {}
    score_map: dict[str, list[float]] = {}
    for i, query_id in enumerate(query_ids):
        run[query_id] = [doc_ids[j] for j in top[i]]
        score_map[query_id] = [float(value) for value in top_scores[i]]
    return run, score_map


def _check_rank() -> None:
    docs = np.eye(4, dtype=np.float32)
    queries = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    run, scores = _rank(["q0", "q1"], queries, ["d0", "d1", "d2", "d3"], docs, k=2)
    assert run["q0"] == ["d1", "d0"] or run["q0"][0] == "d1"
    assert run["q1"][0] == "d3"
    assert abs(scores["q0"][0] - 1.0) < 1e-5


def encode_corpus(model_name: str) -> tuple[list[str], np.ndarray]:
    """Return document ids and cached L2-normalized embeddings for ``model_name``."""
    from ir.data import load_corpus

    spec = _spec_for(model_name)
    corpus = load_corpus()
    cached = _read_cache(spec)
    if cached is not None and len(cached[0]) == len(corpus):
        return cached[0], cached[1]

    doc_ids = list(corpus)
    texts = [spec.doc_prefix + _doc_text(corpus[doc_id]) for doc_id in doc_ids]
    (embeddings,), (elapsed,) = _gpu_encode(spec, [texts])
    _write_cache(
        spec,
        doc_ids,
        embeddings,
        {
            "model": spec.name,
            "doc_prefix": spec.doc_prefix,
            "revision": spec.revision,
            "max_seq_length": MAX_SEQ_LENGTH,
            "normalized": True,
            "dtype": spec.dtype,
            "corpus_encode_s": elapsed,
            "dim": int(embeddings.shape[1]),
        },
    )
    return doc_ids, embeddings


def dense_run(
    model_name: str,
    queries: dict[str, str],
    query_prefix: str | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Rank ``queries`` against the cached corpus. ``queries`` maps id to text."""
    spec = _spec_for(model_name)
    prefix = spec.query_prefix if query_prefix is None else query_prefix
    doc_ids, doc_embs = encode_corpus(model_name)
    query_ids = list(queries)
    texts = [prefix + queries[query_id] for query_id in query_ids]
    (query_embs,), _ = _gpu_encode(spec, [texts])
    return _rank(query_ids, query_embs, doc_ids, doc_embs)


def _run_names(spec: ModelSpec) -> tuple[str, str]:
    return f"dense_{spec.short}", f"dense_{spec.short}@train"


def _load_results() -> dict:
    if not os.path.exists(RESULTS_PATH):
        return {"models": []}
    return json.loads(open(RESULTS_PATH, encoding="utf-8").read())


def _save_result(record: dict) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    payload = _load_results()
    payload["models"] = [row for row in payload["models"] if row.get("model") != record["model"]]
    payload["models"].append(record)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _already_saved(spec: ModelSpec) -> bool:
    test_name, train_name = _run_names(spec)
    return (RUNS_DIR / f"{test_name}.json").exists() and (RUNS_DIR / f"{train_name}.json").exists()


def evaluate_model(
    spec: ModelSpec,
    corpus: dict[str, dict],
    train_queries: dict[str, str],
    test_queries: dict[str, str],
    train_qrels: dict,
    test_qrels: dict,
    force: bool = False,
) -> dict:
    """Encode, score train and test, and save both runs. Skips a finished model unless ``force``."""
    from ir.runs import load_run

    test_name, train_name = _run_names(spec)
    if not force and _already_saved(spec):
        train_metrics = score(load_run(train_name), train_qrels)
        test_metrics = score(load_run(test_name), test_qrels)
        previous = next((row for row in _load_results()["models"] if row.get("model") == spec.name), {})
        record = {
            "model": spec.name,
            "short": spec.short,
            "query_prefix": previous.get("query_prefix", spec.query_prefix),
            "doc_prefix": spec.doc_prefix,
            "train": train_metrics,
            "test": test_metrics,
            "corpus_encode_s": previous.get("corpus_encode_s"),
            "query_encode_s": previous.get("query_encode_s"),
            "encode_s": previous.get("encode_s"),
            "error": None,
            "skipped": True,
        }
        _save_result(record)
        return record

    cached = _read_cache(spec)
    if cached is not None and len(cached[0]) != len(corpus):
        cached = None

    train_ids = list(train_queries)
    test_ids = list(test_queries)
    prefixes = (spec.query_prefix, *spec.query_alts)
    groups: list[list[str]] = []
    if cached is None:
        doc_ids = list(corpus)
        groups.append([spec.doc_prefix + _doc_text(corpus[doc_id]) for doc_id in doc_ids])
    else:
        doc_ids, doc_embs, cache_meta = cached
    for prefix in prefixes:
        groups.append([prefix + train_queries[query_id] for query_id in train_ids])
        groups.append([prefix + test_queries[query_id] for query_id in test_ids])

    encoded, timings = _gpu_encode(spec, groups)
    cursor = 0
    if cached is None:
        doc_embs = encoded[0]
        corpus_s = timings[0]
        cursor = 1
        _write_cache(
            spec,
            doc_ids,
            doc_embs,
            {
                "model": spec.name,
                "doc_prefix": spec.doc_prefix,
                "revision": spec.revision,
                "max_seq_length": MAX_SEQ_LENGTH,
                "normalized": True,
                "dtype": spec.dtype,
                "corpus_encode_s": corpus_s,
                "dim": int(doc_embs.shape[1]),
            },
        )
    else:
        corpus_s = float(cache_meta.get("corpus_encode_s")) if cache_meta.get("corpus_encode_s") is not None else None

    candidates = []
    query_s = 0.0
    for prefix in prefixes:
        train_embs = encoded[cursor]
        test_embs = encoded[cursor + 1]
        query_s += timings[cursor] + timings[cursor + 1]
        cursor += 2
        train_run, train_scores = _rank(train_ids, train_embs, doc_ids, doc_embs)
        train_metrics = score(train_run, train_qrels)
        candidates.append((train_metrics["nDCG@10"], prefix, train_run, train_scores, train_metrics, test_embs))
        print(
            f"  prefix train nDCG@10 {train_metrics['nDCG@10']:.4f}  {prefix!r}",
            flush=True,
        )

    # max() keeps the earliest prefix when train nDCG ties, which is the model-card prompt.
    _, prefix, train_run, train_scores, train_metrics, test_embs = max(candidates, key=lambda item: item[0])
    test_run, test_scores = _rank(test_ids, test_embs, doc_ids, doc_embs)
    test_metrics = score(test_run, test_qrels)
    save_run(train_name, train_run, train_scores)
    save_run(test_name, test_run, test_scores)

    encode_s = None if corpus_s is None else corpus_s + query_s
    record = {
        "model": spec.name,
        "short": spec.short,
        "query_prefix": prefix,
        "doc_prefix": spec.doc_prefix,
        "train": train_metrics,
        "test": test_metrics,
        "train_by_prefix": {item[1]: item[4]["nDCG@10"] for item in candidates},
        "corpus_encode_s": corpus_s,
        "query_encode_s": query_s,
        "encode_s": encode_s,
        "error": None,
        "skipped": False,
    }
    _save_result(record)
    return record


def prefetch(spec: ModelSpec) -> None:
    """Download weights outside the GPU lock so other jobs can use the device."""
    from huggingface_hub import snapshot_download

    if spec.trust_remote_code and "nomic" in spec.name:
        try:
            import einops  # noqa: F401
        except ImportError:
            import subprocess
            import sys

            subprocess.check_call([sys.executable, "-m", "pip", "install", "einops"])
    print(f"downloading {spec.name}", flush=True)
    snapshot_download(spec.name, revision=spec.revision)


def _print_table(rows: list[dict]) -> None:
    print()
    header = (
        f"{'model':<42}{'train nDCG':>11}{'test nDCG':>11}"
        f"{'R@10':>8}{'R@100':>8}{'encode s':>10}  note"
    )
    print(header)
    print("-" * len(header))
    ok = []
    for row in rows:
        if row.get("error"):
            print(f"{row['short']:<42}{'-':>11}{'-':>11}{'-':>8}{'-':>8}{'-':>10}  {row['error']}")
            continue
        train = row["train"]["nDCG@10"]
        test = row["test"]
        encode_s = row.get("encode_s")
        encode = f"{encode_s:.1f}" if isinstance(encode_s, (int, float)) else "n/a"
        print(
            f"{row['short']:<42}{train:11.4f}{test['nDCG@10']:11.4f}"
            f"{test['Recall@10']:8.4f}{test['Recall@100']:8.4f}{encode:>10}  {row.get('query_prefix', '')[:40]}"
        )
        ok.append(row)
    if ok:
        best = max(ok, key=lambda row: row["train"]["nDCG@10"])
        print()
        print(
            f"best on train: {best['short']}  train nDCG@10 {best['train']['nDCG@10']:.4f}  "
            f"test nDCG@10 {best['test']['nDCG@10']:.4f}"
        )


def main(argv: list[str] | None = None) -> None:
    import sys

    from ir.data import load_corpus, load_qrels, load_queries

    _check_rank()
    args = list(sys.argv[1:] if argv is None else argv)
    force = "--force" in args
    only = [arg for arg in args if not arg.startswith("--")]
    specs = [spec for spec in CATALOG if not only or spec.name in only or spec.short in only]
    if only and not specs:
        raise SystemExit(f"no matching model in {only}")

    print("loading SciFact splits", flush=True)
    corpus = load_corpus()
    train_queries = load_queries("train")
    test_queries = load_queries("test")
    train_qrels = load_qrels("train")
    test_qrels = load_qrels("test")
    print(
        f"corpus {len(corpus)}  train {len(train_queries)}  test {len(test_queries)}",
        flush=True,
    )

    rows: list[dict] = []
    for spec in specs:
        print(f"\n=== {spec.name} ===", flush=True)
        if force or not _already_saved(spec):
            try:
                prefetch(spec)
            except Exception as exc:
                print(f"  download failed for {spec.name}: {type(exc).__name__}: {exc}", flush=True)
        try:
            record = evaluate_model(
                spec, corpus, train_queries, test_queries, train_qrels, test_qrels, force=force
            )
        except Exception as exc:
            traceback.print_exc()
            record = {
                "model": spec.name,
                "short": spec.short,
                "query_prefix": spec.query_prefix,
                "doc_prefix": spec.doc_prefix,
                "error": f"{type(exc).__name__}: {exc}",
            }
            _save_result(record)
            # The lock is released inside _gpu_encode. Drop anything a failed load left behind.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append(record)
        if record.get("error"):
            print(f"FAILED {spec.short}: {record['error']}", flush=True)
        else:
            print(
                f"RESULT {spec.short} train={record['train']['nDCG@10']:.4f} "
                f"test={record['test']['nDCG@10']:.4f} "
                f"R@10={record['test']['Recall@10']:.4f} "
                f"R@100={record['test']['Recall@100']:.4f} "
                f"encode_s={record.get('encode_s')}",
                flush=True,
            )
    _print_table(rows)


if __name__ == "__main__":
    main()
