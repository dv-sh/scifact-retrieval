"""Compare every SciFact test run with the dense MiniLM baseline.

Usage, from the repository root:

    python -m ir.analysis

CPU only. Reads whatever test runs are in ir/runs/ when it starts, scores them
with the project's own nDCG, and writes:

    ir/results/analysis.md
    ir/results/ceilings.md

Train-split runs are those whose names contain "@train". A file that shares
fewer than half of its query ids with the test qrels is skipped and listed,
so a partial or mislabeled file cannot appear as a real test result.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np

from ir.data import load_qrels
from ir.metrics import ndcg_at_k
from ir.runs import list_runs, load_run, score

BASELINE = "dense_minilm"
MASTER_SEED = 42
N_PERM = 10_000
N_BOOT = 10_000
TIE_TOL = 1e-12
K = 10
POOL = 100
RESULTS_DIR = Path(__file__).parent / "results"

# Figures read from the cited pages on 2026-12-17. They are not measured
# in this repository. Search-snippet numbers whose tables were not opened
# are intentionally absent.
PUBLISHED = [
    {
        "system": "BM25 (Anserini, title and passage indexed as separate fields)",
        "ndcg": 0.665,
        "detail": (
            "Thakur et al., BEIR, Table 2 (nDCG@10). The same SciFact row gives "
            "ColBERT 0.671 and BM25 + a MiniLM cross-encoder (BM25+CE) 0.688. "
            "Recall@100 for that BM25 run, Table 9, is 0.908."
        ),
        "url": "https://arxiv.org/html/2104.08663",
        "verified": "yes, HTML table row read directly",
    },
    {
        "system": "BM25 + MiniLM cross-encoder, reranking the top 100",
        "ndcg": 0.688,
        "detail": "BEIR Table 2, column BM25+CE. Zero-shot reranker in that paper.",
        "url": "https://arxiv.org/html/2104.08663",
        "verified": "yes, same SciFact row as BM25 0.665",
    },
    {
        "system": "monoT5-3B reranking BM25's top 1000",
        "ndcg": 0.7773,
        "detail": (
            "Rosa et al., arXiv:2206.02873, Table 1. SciFact entry under monoT5 "
            "with the 3B parameter header. The table caption states nDCG@10, "
            "zero-shot outside MS MARCO. Neighbouring cells on that row: "
            "monoT5-220M 0.7356, MiniLM-22M 0.6812, their BM25 0.6789 "
            "(a flat index, different from the BEIR multifield 0.665)."
        ),
        "url": "https://ar5iv.labs.arxiv.org/html/2206.02873",
        "verified": "yes, HTML table header and SciFact row read directly",
    },
    {
        "system": "BGE-base-en-v1.5 (Pyserini flat Faiss)",
        "ndcg": 0.741,
        "detail": (
            "Pyserini BEIR table, SciFact nDCG@10, with Recall@100 0.967 in the "
            "paired column. The same table's BM25 multifield cell is 0.665, "
            "matching the BEIR paper."
        ),
        "url": "https://castorini.github.io/pyserini/2cr/beir.html",
        "verified": "yes, page table read directly",
    },
    {
        "system": "BAAI/bge-large-en-v1.5",
        "ndcg": 0.7464,
        "detail": (
            "MTEB SciFact leaderboard prints 74.64. The page's main metric is "
            "nDCG@10 and the displayed scores are ×100: all-MiniLM-L6-v2 is "
            "listed as 64.51. Zero-shot flag on this row: True."
        ),
        "url": "https://leaderboard.mteb.org/tasks/SciFact",
        "verified": "yes, leaderboard page retrieved 2026-12-17",
    },
    {
        "system": "nvidia/NV-Embed-v2",
        "ndcg": 0.8011,
        "detail": (
            "Same MTEB page, printed as 80.11. Zero-shot flag: True. "
            "Scale checked against all-MiniLM-L6-v2 at 64.51."
        ),
        "url": "https://leaderboard.mteb.org/tasks/SciFact",
        "verified": "yes, same page retrieval",
    },
    {
        "system": "Salesforce/SFR-Embedding-2_R",
        "ndcg": 0.8591,
        "detail": (
            "Same MTEB page, printed as 85.91. Zero-shot flag: True. Highest "
            "row on that page whose zero-shot flag was True at retrieval time. "
            "Two higher rows were flagged or marked NA (unknown), so 0.8591 is "
            "not a claim that nothing unpublished scores higher."
        ),
        "url": "https://leaderboard.mteb.org/tasks/SciFact",
        "verified": "yes, same page retrieval",
    },
    {
        "system": "MajdiA/SANAD-Qmine (highest listed score on that page)",
        "ndcg": 0.8728,
        "detail": (
            "Printed as 87.28. The zero-shot column is a warning flag, not True. "
            "Listed so the argument uses the highest number actually on the page. "
            "It is not a confirmed zero-shot SciFact result."
        ),
        "url": "https://leaderboard.mteb.org/tasks/SciFact",
        "verified": "yes, score read on the page; the flag means it is a weak SOTA citation",
    },
]


def rng_for(run_name: str) -> np.random.Generator:
    """Generator keyed by the run name so one new run cannot move another's p-value."""
    digest = hashlib.sha256(f"{MASTER_SEED}:{run_name}".encode("utf-8")).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 16, 4)]
    return np.random.default_rng(words)


def paired_tests(deltas: np.ndarray, rng: np.random.Generator) -> dict:
    """Two-sided sign-flip test and a percentile bootstrap CI for the mean delta.

    Under the null, the two systems are exchangeable on each query, so the sign
    of each per-query nDCG difference is fair to flip. The p-value is
    (#{|mean*| >= |observed|} + 1) / (N + 1), which counts the observed sample
    and therefore cannot be zero.

    The interval resamples queries with replacement and takes the 2.5 and 97.5
    percentiles of the resampled mean (NumPy's linear quantile). Draws are the
    permutations first, then the bootstrap, from `rng`.
    """
    observed = float(deltas.mean())
    n = int(deltas.shape[0])
    signs = rng.integers(0, 2, size=(N_PERM, n), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
    perm_means = (signs * deltas).mean(axis=1)
    n_extreme = int(np.count_nonzero(np.abs(perm_means) >= abs(observed) - 1e-12))
    p_value = (n_extreme + 1) / (N_PERM + 1)

    sample_ix = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = deltas[sample_ix].mean(axis=1)
    ci_low, ci_high = (float(x) for x in np.quantile(boot_means, [0.025, 0.975], method="linear"))
    return {
        "observed_mean": observed,
        "p_value": float(p_value),
        "n_extreme": n_extreme,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def oracle_order(ranked: list[str], relevant: dict[str, int], pool: int = POOL) -> list[str]:
    """Relevant documents in the top `pool`, highest grade first, then the rest.

    Unjudged documents stay grade 0, which is the BEIR scoring convention.
    Order among equal grades follows the original ranking.
    """
    seen: set[str] = set()
    kept: list[str] = []
    for doc_id in ranked[:pool]:
        if doc_id not in seen:
            seen.add(doc_id)
            kept.append(doc_id)
    relevant_in_pool = [(relevant[doc_id], index, doc_id) for index, doc_id in enumerate(kept) if relevant.get(doc_id, 0) > 0]
    relevant_in_pool.sort(key=lambda item: (-item[0], item[1]))
    relevant_ids = {doc_id for _, _, doc_id in relevant_in_pool}
    head = [doc_id for _, _, doc_id in relevant_in_pool]
    tail = [doc_id for doc_id in kept if doc_id not in relevant_ids]
    return head + tail


def per_query_ndcg(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], query_ids: list[str]) -> np.ndarray:
    return np.array(
        [ndcg_at_k(run.get(query_id, []), qrels[query_id], K) for query_id in query_ids],
        dtype=np.float64,
    )


def per_query_oracle(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], query_ids: list[str]) -> np.ndarray:
    values = []
    for query_id in query_ids:
        ordered = oracle_order(run.get(query_id, []), qrels[query_id])
        values.append(ndcg_at_k(ordered, qrels[query_id], K))
    return np.array(values, dtype=np.float64)


def failure_count(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], query_ids: list[str]) -> int:
    """Queries whose top 10 contain no positively graded document."""
    misses = 0
    for query_id in query_ids:
        top = set(run.get(query_id, [])[:K])
        relevant = qrels[query_id]
        if not any(grade > 0 and doc_id in top for doc_id, grade in relevant.items()):
            misses += 1
    return misses


def run_role(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("rerank"):
        return "reranker"
    if lowered.startswith("rrf") or lowered.startswith("fusion"):
        return "first-stage fusion"
    if lowered.startswith("hyde"):
        return "first-stage hyde"
    if lowered.startswith("ft_") or lowered.startswith("ft-"):
        return "first-stage fine-tuned"
    return "first-stage"


def is_first_stage(name: str) -> bool:
    return not name.lower().startswith("rerank")


def load_run_retry(name: str) -> dict[str, list[str]] | None:
    last_error: Exception | None = None
    for _ in range(3):
        try:
            return load_run(name)
        except (json.JSONDecodeError, OSError) as exc:
            last_error = exc
            time.sleep(0.5)
    print(f"warning: skipping {name} after a read error: {last_error}")
    return None


def corpus_rows() -> int | None:
    try:
        from datasets import load_dataset

        return int(load_dataset("BeIR/scifact", "corpus")["corpus"].num_rows)
    except Exception as exc:
        print(f"warning: corpus size was not counted locally ({exc}).")
        return None


def qrel_report(qrels: dict[str, dict[str, int]]) -> dict:
    positive_counts = []
    grade_counts: Counter[int] = Counter()
    for relevant in qrels.values():
        positive_counts.append(sum(1 for grade in relevant.values() if grade > 0))
        grade_counts.update(relevant.values())
    n_queries = len(qrels)
    n_positive = int(sum(positive_counts))
    return {
        "n_queries": n_queries,
        "n_positive": n_positive,
        "mean_positive": (n_positive / n_queries) if n_queries else float("nan"),
        "min_positive": min(positive_counts) if positive_counts else 0,
        "max_positive": max(positive_counts) if positive_counts else 0,
        "histogram": dict(sorted(Counter(positive_counts).items())),
        "grade_counts": dict(sorted(grade_counts.items())),
        "queries_with_no_positive": int(sum(1 for count in positive_counts if count == 0)),
    }


def fmt_p(p_value: float) -> str:
    if p_value < 0.0001:
        return "<0.0001"
    return f"{p_value:.4f}"


def fmt_ci(low: float, high: float) -> str:
    return f"[{low:+.4f}, {high:+.4f}]"


def exact(value: float) -> str:
    return format(value, ".16g")


def md_cell(value: str) -> str:
    return value.replace("|", "\\|")


def self_test() -> None:
    zeros = np.zeros(16, dtype=np.float64)
    zero_result = paired_tests(zeros, np.random.default_rng(0))
    if zero_result["p_value"] != 1.0 or zero_result["ci_low"] != 0.0 or zero_result["ci_high"] != 0.0:
        raise AssertionError(f"zero-delta test failed: {zero_result}")

    constant = np.full(40, 0.25, dtype=np.float64)
    constant_result = paired_tests(constant, np.random.default_rng(1))
    if constant_result["p_value"] != 1 / (N_PERM + 1):
        raise AssertionError(f"constant-delta p-value was {constant_result['p_value']}")
    if abs(constant_result["ci_low"] - 0.25) > 1e-12 or abs(constant_result["ci_high"] - 0.25) > 1e-12:
        raise AssertionError(f"constant-delta CI was {constant_result['ci_low']}, {constant_result['ci_high']}")

    relevant = {"a": 1, "b": 2}
    ranked = ["z"] * 50 + ["a", "b"] + ["y"] * 48
    ordered = oracle_order(ranked, relevant)
    if ordered[0] != "b" or ordered[1] != "a":
        raise AssertionError(f"oracle order put grades in {ordered[:3]}")
    if ndcg_at_k(ordered, relevant, K) != 1.0:
        raise AssertionError("oracle of a complete pool should score 1")

    missing = oracle_order(["b"] + ["z"] * 99, relevant)
    if missing[0] != "b":
        raise AssertionError("missing-doc oracle dropped the retrieved relevant doc")
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    if abs(ndcg_at_k(missing, relevant, K) - (2 / idcg)) > 1e-12:
        raise AssertionError("oracle nDCG does not match the one-relevant-missing case")

    diff = np.array([0.2, 0.0, -0.1, 1e-15])
    wins = int(np.sum(diff > TIE_TOL))
    losses = int(np.sum(diff < -TIE_TOL))
    ties = int(diff.shape[0] - wins - losses)
    if (wins, ties, losses) != (1, 2, 1):
        raise AssertionError(f"win/tie/loss counts were {(wins, ties, losses)}")
    print("self-test passed")


def analyze() -> dict:
    self_test()
    qrels = load_qrels("test")
    query_ids = sorted(qrels)
    labels = qrel_report(qrels)
    n_docs = corpus_rows()

    names = [name for name in list_runs() if "@train" not in name]
    if BASELINE not in names:
        raise SystemExit(f"missing baseline run {BASELINE!r} in ir/runs/")

    loaded: dict[str, dict[str, list[str]]] = {}
    skipped: list[tuple[str, str]] = []
    for name in names:
        run = load_run_retry(name)
        if run is None:
            skipped.append((name, "file could not be read"))
            continue
        overlap = sum(1 for query_id in query_ids if query_id in run)
        if overlap < 0.5 * len(query_ids):
            skipped.append((name, f"{overlap}/{len(query_ids)} test query ids present"))
            continue
        loaded[name] = run

    if BASELINE not in loaded:
        raise SystemExit(f"baseline run {BASELINE!r} was skipped; see warnings above")

    base_run = loaded[BASELINE]
    base_metrics = score(base_run, qrels)
    base_vec = per_query_ndcg(base_run, qrels, query_ids)
    base_ndcg = float(base_metrics["nDCG@10"])
    if abs(float(base_vec.mean()) - base_ndcg) > 1e-9:
        raise AssertionError(f"baseline mean mismatch: vector {base_vec.mean()} vs score() {base_ndcg}")

    rows = []
    for name in sorted(loaded):
        run = loaded[name]
        metrics = score(run, qrels)
        vec = per_query_ndcg(run, qrels, query_ids)
        official = float(metrics["nDCG@10"])
        if abs(float(vec.mean()) - official) > 1e-9:
            raise AssertionError(f"{name} mean mismatch: vector {vec.mean()} vs score() {official}")
        deltas = vec - base_vec
        tests = paired_tests(deltas, rng_for(name))
        wins = int(np.sum(deltas > TIE_TOL))
        losses = int(np.sum(deltas < -TIE_TOL))
        ties = int(deltas.shape[0] - wins - losses)
        oracle_vec = per_query_oracle(run, qrels, query_ids)
        misses = failure_count(run, qrels, query_ids)
        present = sum(1 for query_id in query_ids if query_id in run)
        rows.append(
            {
                "name": name,
                "role": run_role(name),
                "first_stage": is_first_stage(name),
                "ndcg": official,
                "recall_100": float(metrics["Recall@100"]),
                "recall_10": float(metrics["Recall@10"]),
                "abs_delta": official - base_ndcg,
                "rel_delta": (official - base_ndcg) / base_ndcg if base_ndcg else float("nan"),
                "times": official / base_ndcg if base_ndcg else float("nan"),
                "p_value": tests["p_value"],
                "n_extreme": tests["n_extreme"],
                "ci_low": tests["ci_low"],
                "ci_high": tests["ci_high"],
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "oracle_ndcg": float(mean(float(value) for value in oracle_vec)),
                "failures": misses,
                "failure_rate": misses / len(query_ids),
                "present": present,
                "n_queries": len(query_ids),
            }
        )

    reference = next(row for row in rows if row["name"] == BASELINE)
    if reference["wins"] != 0 or reference["losses"] != 0 or reference["ties"] != len(query_ids):
        raise AssertionError("baseline versus itself did not tie on every query")
    if abs(reference["abs_delta"]) > 1e-12 or abs(reference["p_value"] - 1.0) > 1e-12:
        raise AssertionError("baseline versus itself was not a zero difference with p = 1")

    ideal = []
    for query_id in query_ids:
        relevant = qrels[query_id]
        ordering = [doc_id for doc_id, _grade in sorted(relevant.items(), key=lambda item: -item[1])]
        ideal.append(ndcg_at_k(ordering, relevant, K))
    ideal_mean = float(mean(ideal)) if ideal else float("nan")

    ranked = sorted(rows, key=lambda row: (-row["ndcg"], -row["recall_100"], row["name"]))
    best = ranked[0]
    first_stage_rows = [row for row in rows if row["first_stage"]]
    best_oracle = max(first_stage_rows, key=lambda row: (row["oracle_ndcg"], row["name"]))
    lowest_failure = min(rows, key=lambda row: (row["failures"], -row["ndcg"], row["name"]))

    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "labels": labels,
        "n_docs": n_docs,
        "rows": ranked,
        "skipped": skipped,
        "baseline": reference,
        "best": best,
        "best_oracle": best_oracle,
        "lowest_failure": lowest_failure,
        "ideal_mean": ideal_mean,
        "max_gain": ideal_mean / base_ndcg,
        "n_queries": len(query_ids),
    }


def analysis_markdown(report: dict) -> str:
    baseline = report["baseline"]
    lines = [
        "# Test runs versus dense MiniLM",
        "",
        f"Generated {report['generated']} by `python -m ir.analysis`.",
        f"Split: SciFact test, {report['n_queries']} queries. "
        f"Baseline `{BASELINE}` nDCG@10 = {baseline['ndcg']:.4f} "
        f"(full precision {exact(baseline['ndcg'])}).",
        "",
        "Each row is that run minus the baseline, on per-query nDCG@10. "
        "Absolute delta is the difference of means. "
        "Relative delta is that difference divided by the baseline. "
        "`times baseline` is the run's mean divided by the baseline mean. "
        f"The p-value is a two-sided paired sign-flip test with {N_PERM:,} permutations. "
        f"The interval is a paired percentile bootstrap with {N_BOOT:,} resamples. "
        f"Seed {MASTER_SEED}, one generator per run name (SHA-256), permutations drawn before the bootstrap. "
        f"A query is a tie when the two nDCG@10 values differ by at most {TIE_TOL:g}. "
        "p-values are one comparison at a time, with no multiple-comparison adjustment "
        f"({max(len(report['rows']) - 1, 0)} runs against the baseline in this execution). "
        "The smallest p-value this test can return is "
        f"1/{N_PERM + 1} ≈ {1 / (N_PERM + 1):.4g}, printed as `<0.0001`.",
        "",
        "| run | nDCG@10 | abs delta | rel delta | times baseline | p | 95% CI | CI excludes 0 | W/T/L |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for row in report["rows"]:
        excludes = "yes" if row["ci_low"] > 0 or row["ci_high"] < 0 else "no"
        p_text = "-" if row["name"] == BASELINE else fmt_p(row["p_value"])
        ci_text = "-" if row["name"] == BASELINE else fmt_ci(row["ci_low"], row["ci_high"])
        lines.append(
            "| {name} | {ndcg:.4f} | {abs_delta:+.4f} | {rel_delta:+.2%} | {times:.3f}× | {p} | {ci} | {excludes} | {w}/{t}/{l} |".format(
                name=md_cell(row["name"]),
                ndcg=row["ndcg"],
                abs_delta=row["abs_delta"],
                rel_delta=row["rel_delta"],
                times=row["times"],
                p=p_text,
                ci=ci_text,
                excludes="-" if row["name"] == BASELINE else excludes,
                w=row["wins"],
                t=row["ties"],
                l=row["losses"],
            )
        )
    lines.extend(
        [
            "",
            f"The `{BASELINE}` row is the reference: the delta is zero on every query, so the test is not a finding. "
            "W/T/L counts queries on which the run's nDCG@10 is higher, equal, or lower.",
            "",
            "Missing query ids inside an included run are scored as empty rankings, the same rule as `ir.runs.score`. "
            "Coverage:",
            "",
        ]
    )
    for row in report["rows"]:
        lines.append(f"- `{row['name']}`: {row['present']}/{row['n_queries']} test queries present in the run file.")
    if report["skipped"]:
        lines.extend(["", "Skipped, and not part of the table:", ""])
        for name, reason in report["skipped"]:
            lines.append(f"- `{name}`: {reason}.")
    else:
        lines.extend(["", "No run files were skipped."])
    lines.extend(
        [
            "",
            "Means are the values from `ir.runs.score` (nDCG@10 over the test qrels). "
            "Per-query vectors used for the test are sorted by query id; their mean matches `score()` within 1e-9.",
            "",
        ]
    )
    return "\n".join(lines)


def ceilings_markdown(report: dict) -> str:
    baseline = report["baseline"]
    best = report["best"]
    labels = report["labels"]
    lines = [
        "# Ceilings for SciFact test nDCG@10",
        "",
        f"Generated {report['generated']} by `python -m ir.analysis`. "
        "Every ceiling below is computed from the local qrels and run files, except the published table, which is quoted from the linked pages.",
        "",
        "## Metric bound",
        "",
        "nDCG@10 of one query is in [0, 1] whenever the query has a positive judgment, "
        "because it divides DCG by the ideal DCG. "
        f"The mean of the ideal rankings on this test split is {exact(report['ideal_mean'])}.",
        "",
        f"Baseline `{BASELINE}` mean nDCG@10 = {exact(baseline['ndcg'])}.",
        "",
        "The largest multiplicative gain a score on this split can show is",
        "",
        f"`{exact(report['ideal_mean'])} / {exact(baseline['ndcg'])} = {exact(report['max_gain'])}`.",
        "",
        f"Rounded for reading: a perfect {report['ideal_mean']:.4f} is {report['max_gain']:.4f}× the baseline {baseline['ndcg']:.4f}.",
        "",
        "## Labels",
        "",
        f"Test queries: {labels['n_queries']}.",
        f"Positively graded query–document pairs: {labels['n_positive']}.",
        f"Mean labeled relevant documents per query: {labels['n_positive']}/{labels['n_queries']} = {labels['mean_positive']:.6f}.",
        f"Min {labels['min_positive']}, max {labels['max_positive']}. "
        f"Queries with no positive label: {labels['queries_with_no_positive']}.",
        f"Grade histogram (grade → number of pairs): {labels['grade_counts']}.",
        f"Histogram of positive labels per query (count → queries): {labels['histogram']}.",
        "",
    ]
    if report["n_docs"] is None:
        lines.append(
            "Corpus size was not counted in this run. "
            "The MTEB SciFact page, retrieved 2026-12-17, lists 5,183 documents; that figure was not re-derived here."
        )
    else:
        lines.append(
            f"Corpus documents, counted locally from `BeIR/scifact` corpus: {report['n_docs']}. "
            f"Positive labels per document, as a density: {labels['n_positive']}/{report['n_docs']} "
            f"= {labels['n_positive'] / report['n_docs']:.6f}."
        )
    lines.extend(
        [
            "",
            "Unjudged documents are treated as grade 0. That is the BEIR convention and the behaviour of `ir.metrics`. "
            "A relevant abstract that nobody labeled cannot increase nDCG.",
            "",
            "## Oracle rerank of each run's top 100",
            "",
            "For each query the top 100 document ids are reordered so positively graded documents come first, "
            "higher grades before lower grades. nDCG@10 of that list is the score a perfect reranker would get "
            "without being allowed to fetch anything the first stage missed. "
            "Recall@100 is the fraction of positively labeled documents that appear anywhere in those 100; "
            "the oracle is the corresponding nDCG, which also depends on grades and on how many relevant documents a query has.",
            "",
            "First-stage runs (everything that is not a `rerank*` file), including the baseline:",
            "",
            "| run | role | nDCG@10 | Recall@100 | oracle nDCG@10 | oracle / baseline | oracle − run |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    first = [row for row in report["rows"] if row["first_stage"]]
    rest = [row for row in report["rows"] if not row["first_stage"]]
    for row in sorted(first, key=lambda item: -item["oracle_ndcg"]):
        lines.append(
            "| {name} | {role} | {ndcg:.4f} | {recall:.4f} | {oracle:.4f} | {times:.3f}× | {room:+.4f} |".format(
                name=md_cell(row["name"]),
                role=md_cell(row["role"]),
                ndcg=row["ndcg"],
                recall=row["recall_100"],
                oracle=row["oracle_ndcg"],
                times=row["oracle_ndcg"] / baseline["ndcg"],
                room=row["oracle_ndcg"] - row["ndcg"],
            )
        )
    if rest:
        lines.extend(
            [
                "",
                "Rerankers, same definition applied to the top 100 they kept. "
                "If a reranker dropped a relevant document, its oracle can sit below the first stage it started from.",
                "",
                "| run | role | nDCG@10 | Recall@100 | oracle nDCG@10 | oracle / baseline | oracle − run |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sorted(rest, key=lambda item: -item["oracle_ndcg"]):
            lines.append(
                "| {name} | {role} | {ndcg:.4f} | {recall:.4f} | {oracle:.4f} | {times:.3f}× | {room:+.4f} |".format(
                    name=md_cell(row["name"]),
                    role=md_cell(row["role"]),
                    ndcg=row["ndcg"],
                    recall=row["recall_100"],
                    oracle=row["oracle_ndcg"],
                    times=row["oracle_ndcg"] / baseline["ndcg"],
                    room=row["oracle_ndcg"] - row["ndcg"],
                )
            )
    best_oracle = report["best_oracle"]
    lines.extend(
        [
            "",
            f"Highest first-stage oracle: `{best_oracle['name']}` at {best_oracle['oracle_ndcg']:.4f} "
            f"({best_oracle['oracle_ndcg'] / baseline['ndcg']:.3f}× the baseline).",
            "",
            "## Failure rate",
            "",
            "Failure rate = fraction of test queries with no positively graded document in the top 10. "
            "This rate can, in principle, fall by a large factor, which is why it is reported next to a bounded metric.",
            "",
            "| run | failures | rate | baseline rate / this rate |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(report["rows"], key=lambda item: (item["failures"], -item["ndcg"], item["name"])):
        if row["failure_rate"] == 0:
            ratio_text = "undefined (zero failures)" if baseline["failure_rate"] else "0"
        else:
            ratio_text = f"{baseline['failure_rate'] / row['failure_rate']:.3f}"
        lines.append(
            f"| {md_cell(row['name'])} | {row['failures']}/{row['n_queries']} | {row['failure_rate']:.4f} | {ratio_text} |"
        )
    base_rate = baseline["failure_rate"]
    best_rate = best["failure_rate"]
    lines.extend(["", f"Baseline `{BASELINE}`: {baseline['failures']}/{baseline['n_queries']} = {base_rate:.4f}.", f"Best nDCG run `{best['name']}`: {best['failures']}/{best['n_queries']} = {best_rate:.4f}."])
    if best_rate == 0 and base_rate == 0:
        lines.append("Both rates are zero, so the ratio is 1.")
    elif best_rate == 0:
        lines.append(
            "The best nDCG run has zero top-10 failures, so the baseline/best ratio is unbounded on this finite sample."
        )
    else:
        lines.append(
            f"Ratio of failure rates, baseline divided by the best nDCG run: {base_rate / best_rate:.6f}."
        )
    lowest = report["lowest_failure"]
    if lowest["name"] != best["name"]:
        lines.append(
            f"The lowest failure count belongs to `{lowest['name']}` "
            f"({lowest['failures']}/{lowest['n_queries']}), which is a different run from the nDCG leader."
        )
    lines.extend(["", "## Published SciFact nDCG@10", ""])
    lines.append("Retrieved and read on 2026-12-17. These numbers were not recomputed in this repository.")
    lines.append("")
    lines.append("| system | nDCG@10 | verified | source |")
    lines.append("| --- | ---: | --- | --- |")
    for item in PUBLISHED:
        lines.append(
            f"| {md_cell(item['system'])} | {item['ndcg']:.4f} | {md_cell(item['verified'])} | [{md_cell(item['url'])}]({item['url']}) |"
        )
    lines.append("")
    for item in PUBLISHED:
        lines.append(f"- **{item['system']}** ({item['ndcg']:.4f}): {item['detail']}")
    lines.extend(
        [
            "",
            "Not used: reranker leaderboard snippets (for example ProRank figures on secondary leaderboard sites) "
            "appeared in search results, and those tables were not opened. They are not cited.",
            "",
        ]
    )
    return "\n".join(lines)


def local_vs_published(report: dict) -> str:
    """Keep a local run and a published number apart when both exist."""
    by_name = {row["name"]: row for row in report["rows"]}
    notes = []
    if "bm25" in by_name:
        notes.append(
            f"The run named `bm25` in this repository scores {by_name['bm25']['ndcg']:.4f} nDCG@10. "
            "The BEIR paper's 0.665 is Anserini with the title and the passage indexed as separate fields. "
            "These are different BM25 systems, so the local score and the published score are both kept and are not required to match."
        )
    if "dense_bge_base" in by_name:
        notes.append(
            f"The saved run `dense_bge_base` scores {by_name['dense_bge_base']['ndcg']:.4f}. "
            "Pyserini's published BGE-base-en-v1.5 figure on SciFact is 0.741. "
            "The two are close at three decimals; this note does not treat them as the same run."
        )
    if not notes:
        return "No saved run in this execution shares a name with the BM25 or BGE-base citations above."
    return " ".join(notes)


def write_reports(report: dict) -> list[Path]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payloads = {
        RESULTS_DIR / "analysis.md": analysis_markdown(report),
        RESULTS_DIR / "ceilings.md": ceilings_markdown(report),
    }
    for path, text in payloads.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    return list(payloads)


def print_report(report: dict) -> None:
    baseline = report["baseline"]
    print(f"baseline {BASELINE} nDCG@10 {baseline['ndcg']:.4f}  max gain {report['max_gain']:.4f}x")
    header = f"{'run':<42}{'nDCG':>8}{'abs':>9}{'rel':>8}{'x':>8}{'p':>10}{'95% CI':>22}{'W/T/L':>14}"
    print(header)
    for row in report["rows"]:
        p_text = "ref" if row["name"] == BASELINE else fmt_p(row["p_value"])
        ci_text = "-" if row["name"] == BASELINE else fmt_ci(row["ci_low"], row["ci_high"])
        print(
            f"{row['name']:<42}{row['ndcg']:>8.4f}{row['abs_delta']:>+9.4f}{row['rel_delta']:>+8.1%}{row['times']:>8.3f}"
            f"{p_text:>10}{ci_text:>22}{row['wins']:>6}/{row['ties']}/{row['losses']}"
        )
    print("oracle ceilings (first stage):")
    for row in sorted((item for item in report["rows"] if item["first_stage"]), key=lambda item: -item["oracle_ndcg"]):
        print(f"  {row['name']:<42} R@100 {row['recall_100']:.4f}  oracle {row['oracle_ndcg']:.4f}")
    best = report["best"]
    print(
        f"failure rate baseline {report['baseline']['failures']}/{report['n_queries']} "
        f"best {best['name']} {best['failures']}/{report['n_queries']}"
    )
    labels = report["labels"]
    print(
        f"qrels positive {labels['n_positive']}/{labels['n_queries']} = {labels['mean_positive']:.6f} "
        f"corpus {report['n_docs']}"
    )
    if report["skipped"]:
        print("skipped:")
        for name, reason in report["skipped"]:
            print(f"  {name}: {reason}")


def main() -> None:
    report = analyze()
    paths = write_reports(report)
    print_report(report)
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
