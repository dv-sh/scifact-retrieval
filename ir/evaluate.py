"""Build the baseline runs, then score every saved run in ir/runs/ as one table.

python -m ir.evaluate            # build baseline runs (dense, Postgres FTS, RRF) and print the table
python -m ir.evaluate --table    # only print the table for runs already saved
"""
from __future__ import annotations

import argparse

from sentence_transformers import SentenceTransformer

from ir.data import load_qrels, load_queries
from ir.load import MODEL_NAME
from ir.retrievers import dense_search, lexical_search, reciprocal_rank_fusion
from ir.runs import gpu, list_runs, load_run, save_run, score

BASELINE = "dense_minilm"


def build_baselines() -> None:
    queries = load_queries("test")
    with gpu():
        dense = dense_search(queries, model=SentenceTransformer(MODEL_NAME))
    save_run(BASELINE, dense)
    lexical = lexical_search(queries)
    save_run("pg_fts", lexical)
    save_run("rrf_dense_minilm+pg_fts", reciprocal_rank_fusion(dense, lexical, queries=queries))


def print_table() -> None:
    qrels = load_qrels("test")
    rows = [(name, score(load_run(name), qrels)) for name in list_runs() if "@train" not in name]
    rows.sort(key=lambda r: r[1]["nDCG@10"])
    base = dict(rows).get(BASELINE, {}).get("nDCG@10")
    print(f"{'run':<45}{'nDCG@10':>9}{'R@10':>8}{'R@100':>8}{'vs base':>9}")
    for name, m in rows:
        rel = f"{m['nDCG@10'] / base:.3f}x" if base else ""
        print(f"{name:<45}{m['nDCG@10']:>9.4f}{m['Recall@10']:>8.4f}{m['Recall@100']:>8.4f}{rel:>9}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    if not args.table:
        build_baselines()
    print_table()
