"""BM25 lexical retrieval for SciFact.

BM25 scores a document by summing, over the query terms that appear in it,
an inverse-document-frequency weight times a saturated term frequency:

    score(t, d) = IDF(t) * tf / (tf + k1 * (1 - b + b * |d| / avg|d|))

with Lucene's IDF, log(1 + (N - df + 0.5) / (df + 0.5)). Multiplying by the
constant (k1 + 1) gives the textbook Lucene BM25 score; that factor does not
change the ranking. `bm25s` (method="lucene") is the implementation used here.

k1 controls term-frequency saturation. A small k1 (near 0.6) treats a second
occurrence of a word as almost redundant. A large k1 (near 1.5) keeps
rewarding repeats. Anserini, which produced the published BEIR SciFact BM25
number, uses k1 = 0.9. The `bm25s` constructor default is 1.5.

b controls length normalization. b = 0 ignores document length. b = 1 fully
penalizes documents longer than the corpus average. Abstracts vary in length,
so b is worth tuning. Anserini uses b = 0.4. The `bm25s` constructor default
is 0.75.

Each paper is indexed as its title plus its abstract. English stopwords are
removed and the Snowball English stemmer (PyStemmer) is applied to documents
and queries with the same tokenizer. Repeating the title (`title_repeats`)
raises the term frequency of title words, which is a one-field stand-in for
a separate title field. `title_repeats=1` is the plain title-plus-abstract text.

Hyperparameters are chosen only on the train split:

    python -m ir.bm25 tune     # train grid, prints the winner, does not touch test
    python -m ir.bm25 save     # frozen configs, one test evaluation each

`save` writes `bm25` / `bm25@train` for the train-selected config (k1=1.2,
b=0.9, title repeated 3 times) and `bm25_default` / `bm25_default@train` for
Anserini's untuned defaults (k1=0.9, b=0.4, title once).
"""

from __future__ import annotations

import argparse
import logging
import os
import time

# Set before Hugging Face is imported via ir.data.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import Stemmer
import bm25s

from ir.data import load_corpus, load_qrels, load_queries
from ir.runs import save_run, score

logging.getLogger("bm25s").setLevel(logging.WARNING)

# Anserini / BEIR defaults. Saved as the ablation run `bm25_default`.
# bm25s's own constructor defaults are k1=1.5, b=0.75, which is one cell of the grid.
DEFAULT_K1 = 0.9
DEFAULT_B = 0.4
DEFAULT_TITLE_REPEATS = 1

# Selected by train nDCG@10 on GRID_* below (interior point: neighbors were worse).
K1 = 1.2
B = 0.9
TITLE_REPEATS = 3

# Train grid. b=0.4 is the Anserini default; b=1 is full length normalization.
GRID_K1 = (0.6, 0.9, 1.2, 1.5)
GRID_B = (0.4, 0.5, 0.75, 0.9, 1.0)
GRID_TITLE_REPEATS = (1, 2, 3, 4, 5)

TOP_K = 100
_STEMMER = Stemmer.Stemmer("english")
_INDEX_CACHE: dict[tuple[float, float, int], tuple[bm25s.BM25, list[str]]] = {}


def document_text(doc: dict, title_repeats: int) -> str:
    """Title repeated `title_repeats` times, followed by the abstract."""
    title = (doc.get("title") or "").strip()
    abstract = (doc.get("text") or "").strip()
    titled = " ".join([title] * title_repeats) if title else ""
    return f"{titled} {abstract}".strip()


def tokenize(texts: list[str]) -> list[list[str]]:
    """Lowercase, drop English stopwords, Snowball-stem. Same settings for docs and queries."""
    tokens = bm25s.tokenize(
        texts,
        stopwords="english",
        stemmer=_STEMMER,
        return_ids=False,
        show_progress=False,
    )
    return tokens


def _params(
    k1: float | None,
    b: float | None,
    title_repeats: int | None,
) -> tuple[float, float, int]:
    if k1 is None:
        k1 = K1
    if b is None:
        b = B
    if title_repeats is None:
        title_repeats = TITLE_REPEATS
    if k1 is None or b is None or title_repeats is None:
        raise RuntimeError(
            "BM25 hyperparameters are not set. Run `python -m ir.bm25 tune` "
            "and copy the winning k1, b, and title_repeats into K1, B, and TITLE_REPEATS."
        )
    return float(k1), float(b), int(title_repeats)


def build_index(doc_tokens: list[list[str]], k1: float, b: float) -> bm25s.BM25:
    """Index already-tokenized documents. bm25s bakes k1 and b into the index."""
    retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
    retriever.index(doc_tokens, show_progress=False)
    return retriever


def retrieve(
    retriever: bm25s.BM25,
    doc_ids: list[str],
    queries: dict[str, str],
    k: int = TOP_K,
    query_tokens: list[list[str]] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Return ranked doc ids and aligned BM25 scores, best first."""
    qids = list(queries)
    if query_tokens is None:
        query_tokens = tokenize([queries[q] for q in qids])
    if len(query_tokens) != len(qids):
        raise RuntimeError("query tokenization does not line up with query ids")

    documents, scores = retriever.retrieve(
        query_tokens,
        corpus=doc_ids,
        k=k,
        sorted=True,
        show_progress=False,
        n_threads=0,
    )
    run: dict[str, list[str]] = {}
    score_map: dict[str, list[float]] = {}
    for i, qid in enumerate(qids):
        ranked = [str(doc_id) for doc_id in documents[i]]
        ranked_scores = [float(value) for value in scores[i]]
        if len(ranked) != len(ranked_scores):
            raise RuntimeError(f"scores and documents diverged for query {qid}")
        run[qid] = ranked
        score_map[qid] = ranked_scores
    return run, score_map


def _corpus() -> tuple[dict[str, dict], list[str]]:
    corpus = load_corpus()
    doc_ids = [str(doc_id) for doc_id in corpus]
    if len(doc_ids) != 5183:
        raise SystemExit(f"expected 5183 SciFact documents, loaded {len(doc_ids)}")
    return corpus, doc_ids


def _doc_tokens(corpus: dict[str, dict], doc_ids: list[str], title_repeats: int) -> list[list[str]]:
    texts = [document_text(corpus[doc_id], title_repeats) for doc_id in doc_ids]
    return tokenize(texts)


def _cached_index(k1: float, b: float, title_repeats: int) -> tuple[bm25s.BM25, list[str]]:
    key = (k1, b, title_repeats)
    cached = _INDEX_CACHE.get(key)
    if cached is None:
        corpus, doc_ids = _corpus()
        retriever = build_index(_doc_tokens(corpus, doc_ids, title_repeats), k1, b)
        cached = (retriever, doc_ids)
        _INDEX_CACHE[key] = cached
    return cached


def bm25_search_scored(
    queries: dict[str, str],
    k: int = TOP_K,
    *,
    k1: float | None = None,
    b: float | None = None,
    title_repeats: int | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Same ranking as `bm25_search`, plus per-query BM25 scores (best first)."""
    k1, b, title_repeats = _params(k1, b, title_repeats)
    retriever, doc_ids = _cached_index(k1, b, title_repeats)
    return retrieve(retriever, doc_ids, queries, k=k)


def bm25_search(
    queries: dict[str, str],
    k: int = 100,
) -> dict[str, list[str]]:
    """Rank the SciFact corpus for each query. Best document id first, top `k`.

    Uses the train-selected K1, B, and TITLE_REPEATS.
    """
    ranked, _scores = bm25_search_scored(queries, k=k)
    return ranked


def _print_metrics(prefix: str, metrics: dict[str, float]) -> None:
    print(
        f"{prefix:<22} nDCG@10 {metrics['nDCG@10']:.4f}  "
        f"R@10 {metrics['Recall@10']:.4f}  R@100 {metrics['Recall@100']:.4f}",
        flush=True,
    )


def tune() -> None:
    """Grid-search k1, b, and title repeats on the train split only."""
    corpus, doc_ids = _corpus()
    queries = load_queries("train")
    qrels = load_qrels("train")
    if len(queries) != 809 or set(queries) != set(qrels):
        raise SystemExit(f"expected 809 train queries aligned with qrels, got {len(queries)}")

    qids = list(queries)
    query_tokens = tokenize([queries[qid] for qid in qids])
    rows: list[dict] = []
    started = time.perf_counter()

    print(
        f"{'k1':>4} {'b':>5} {'title':>5} {'nDCG@10':>8} {'R@10':>7} {'R@100':>7} {'sec':>6}",
        flush=True,
    )
    for title_repeats in GRID_TITLE_REPEATS:
        doc_tokens = _doc_tokens(corpus, doc_ids, title_repeats)
        for k1 in GRID_K1:
            for b in GRID_B:
                t0 = time.perf_counter()
                retriever = build_index(doc_tokens, k1, b)
                run, _scores = retrieve(
                    retriever, doc_ids, queries, k=TOP_K, query_tokens=query_tokens
                )
                metrics = score(run, qrels)
                elapsed = time.perf_counter() - t0
                row = {
                    "k1": k1,
                    "b": b,
                    "title_repeats": title_repeats,
                    **metrics,
                    "seconds": elapsed,
                }
                rows.append(row)
                print(
                    f"{k1:4.1f} {b:5.2f} {title_repeats:5d} "
                    f"{metrics['nDCG@10']:8.4f} {metrics['Recall@10']:7.4f} "
                    f"{metrics['Recall@100']:7.4f} {elapsed:6.1f}",
                    flush=True,
                )
                del retriever

    ranked = sorted(rows, key=lambda r: (r["nDCG@10"], -r["title_repeats"]), reverse=True)
    best = ranked[0]
    print(f"\ntrain configs: {len(rows)}  elapsed {time.perf_counter() - started:.1f}s", flush=True)
    print("top 8 by train nDCG@10 (tie-break: fewer title repeats)", flush=True)
    for row in ranked[:8]:
        print(
            f"  k1={row['k1']:.1f} b={row['b']:.2f} title={row['title_repeats']}  "
            f"nDCG@10={row['nDCG@10']:.6f} R@10={row['Recall@10']:.4f} "
            f"R@100={row['Recall@100']:.4f}",
            flush=True,
        )
    default = next(
        row
        for row in rows
        if row["k1"] == DEFAULT_K1
        and row["b"] == DEFAULT_B
        and row["title_repeats"] == DEFAULT_TITLE_REPEATS
    )
    print(
        f"anserini default on train: k1={default['k1']:.1f} b={default['b']:.2f} "
        f"title={default['title_repeats']} nDCG@10={default['nDCG@10']:.6f} "
        f"R@10={default['Recall@10']:.4f} R@100={default['Recall@100']:.4f}",
        flush=True,
    )
    print(
        f"WINNER k1={best['k1']} b={best['b']} title_repeats={best['title_repeats']} "
        f"train_nDCG@10={best['nDCG@10']:.6f}",
        flush=True,
    )
    print("test was not loaded", flush=True)


def _save_one(name: str, k1: float, b: float, title_repeats: int) -> None:
    """Build one frozen config and score it once on train and once on test."""
    print(
        f"\nsaving {name}: k1={k1} b={b} title_repeats={title_repeats}",
        flush=True,
    )
    retriever, doc_ids = _cached_index(k1, b, title_repeats)
    for split, run_name in (("train", f"{name}@train"), ("test", name)):
        queries = load_queries(split)
        expected = 809 if split == "train" else 300
        if len(queries) != expected:
            raise SystemExit(f"expected {expected} {split} queries, got {len(queries)}")
        qrels = load_qrels(split)
        run, scores = retrieve(retriever, doc_ids, queries, k=TOP_K)
        if set(run) != set(queries):
            raise SystemExit(f"{run_name} is missing queries")
        for qid, ranked_scores in scores.items():
            for left, right in zip(ranked_scores, ranked_scores[1:]):
                if left < right - 1e-5:
                    raise SystemExit(f"{run_name} scores are not sorted for {qid}")
        path = save_run(run_name, run, scores)
        metrics = score(run, qrels)
        _print_metrics(f"{split} {run_name}", metrics)
        print(f"  wrote {path}", flush=True)


def save() -> None:
    """Evaluate the selected config and the Anserini default once on test."""
    k1, b, title_repeats = _params(None, None, None)
    _save_one("bm25", k1, b, title_repeats)
    _save_one("bm25_default", DEFAULT_K1, DEFAULT_B, DEFAULT_TITLE_REPEATS)


def main() -> None:
    parser = argparse.ArgumentParser(description="SciFact BM25: tune on train, then save runs.")
    parser.add_argument("command", choices=("tune", "save"), nargs="?", default="tune")
    args = parser.parse_args()
    if args.command == "tune":
        tune()
    else:
        save()


if __name__ == "__main__":
    main()
