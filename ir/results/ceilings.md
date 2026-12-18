# Ceilings for SciFact test nDCG@10

Generated 2026-12-17T21:08:35 by `python -m ir.analysis`. Every ceiling below is computed from the local qrels and run files, except the published table, which is quoted from the linked pages.

## Metric bound

nDCG@10 of one query is in [0, 1] whenever the query has a positive judgment, because it divides DCG by the ideal DCG. The mean of the ideal rankings on this test split is 1.

Baseline `dense_minilm` mean nDCG@10 = 0.6450816521455776.

The largest multiplicative gain a score on this split can show is

`1 / 0.6450816521455776 = 1.550191354340872`.

Rounded for reading: a perfect 1.0000 is 1.5502× the baseline 0.6451.

## Labels

Test queries: 300.
Positively graded query–document pairs: 339.
Mean labeled relevant documents per query: 339/300 = 1.130000.
Min 1, max 5. Queries with no positive label: 0.
Grade histogram (grade → number of pairs): {1: 339}.
Histogram of positive labels per query (count → queries): {1: 277, 2: 14, 3: 4, 4: 3, 5: 2}.

Corpus documents, counted locally from `BeIR/scifact` corpus: 5183. Positive labels per document, as a density: 339/5183 = 0.065406.

Unjudged documents are treated as grade 0. That is the BEIR convention and the behaviour of `ir.metrics`. A relevant abstract that nobody labeled cannot increase nDCG.

## Oracle rerank of each run's top 100

For each query the top 100 document ids are reordered so positively graded documents come first, higher grades before lower grades. nDCG@10 of that list is the score a perfect reranker would get without being allowed to fetch anything the first stage missed. Recall@100 is the fraction of positively labeled documents that appear anywhere in those 100; the oracle is the corresponding nDCG, which also depends on grades and on how many relevant documents a query has.

First-stage runs (everything that is not a `rerank*` file), including the baseline:

| run | role | nDCG@10 | Recall@100 | oracle nDCG@10 | oracle / baseline | oracle − run |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fused_sel | first-stage | 0.7685 | 0.9700 | 0.9700 | 1.504× | +0.2015 |
| dense_bge_base | first-stage | 0.7416 | 0.9667 | 0.9667 | 1.499× | +0.2250 |
| dense_e5_base | first-stage | 0.7196 | 0.9627 | 0.9629 | 1.493× | +0.2433 |
| ft_minilm | first-stage fine-tuned | 0.7397 | 0.9587 | 0.9591 | 1.487× | +0.2194 |
| dense_qwen3 | first-stage | 0.7003 | 0.9533 | 0.9533 | 1.478× | +0.2531 |
| dense_bge_large | first-stage | 0.7461 | 0.9483 | 0.9487 | 1.471× | +0.2026 |
| rrf_dense_minilm+pg_fts | first-stage fusion | 0.5951 | 0.9450 | 0.9461 | 1.467× | +0.3510 |
| dense_arctic_m | first-stage | 0.7159 | 0.9433 | 0.9433 | 1.462× | +0.2275 |
| dense_bge_small | first-stage | 0.7127 | 0.9417 | 0.9420 | 1.460× | +0.2293 |
| dense_nomic | first-stage | 0.7032 | 0.9283 | 0.9287 | 1.440× | +0.2256 |
| dense_minilm | first-stage | 0.6451 | 0.9250 | 0.9254 | 1.435× | +0.2803 |
| bm25 | first-stage | 0.6935 | 0.9127 | 0.9137 | 1.416× | +0.2202 |
| bm25_default | first-stage | 0.6762 | 0.9127 | 0.9137 | 1.416× | +0.2375 |
| pg_fts | first-stage | 0.3745 | 0.7847 | 0.7870 | 1.220× | +0.4126 |

Rerankers, same definition applied to the top 100 they kept. If a reranker dropped a relevant document, its oracle can sit below the first stage it started from.

| run | role | nDCG@10 | Recall@100 | oracle nDCG@10 | oracle / baseline | oracle − run |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| rerank_bge-base__dense_minilm | reranker | 0.7063 | 0.9250 | 0.9254 | 1.435× | +0.2191 |
| rerank_bge-base_d50__dense_minilm | reranker | 0.7049 | 0.9250 | 0.9254 | 1.435× | +0.2204 |
| rerank_minilm-l6_d50__dense_minilm | reranker | 0.6936 | 0.9250 | 0.9254 | 1.435× | +0.2318 |
| rerank_minilm-l12_d50__dense_minilm | reranker | 0.6901 | 0.9250 | 0.9254 | 1.435× | +0.2353 |
| rerank_minilm-l12__dense_minilm | reranker | 0.6893 | 0.9250 | 0.9254 | 1.435× | +0.2361 |
| rerank_minilm-l6__dense_minilm | reranker | 0.6892 | 0.9250 | 0.9254 | 1.435× | +0.2362 |

Highest first-stage oracle: `fused_sel` at 0.9700 (1.504× the baseline).

## Failure rate

Failure rate = fraction of test queries with no positively graded document in the top 10. This rate can, in principle, fall by a large factor, which is why it is reported next to a bounded metric.

| run | failures | rate | baseline rate / this rate |
| --- | ---: | ---: | ---: |
| fused_sel | 27/300 | 0.0900 | 2.296 |
| ft_minilm | 34/300 | 0.1133 | 1.824 |
| dense_bge_base | 35/300 | 0.1167 | 1.771 |
| dense_bge_large | 36/300 | 0.1200 | 1.722 |
| dense_e5_base | 42/300 | 0.1400 | 1.476 |
| dense_arctic_m | 43/300 | 0.1433 | 1.442 |
| dense_nomic | 44/300 | 0.1467 | 1.409 |
| dense_bge_small | 46/300 | 0.1533 | 1.348 |
| bm25 | 47/300 | 0.1567 | 1.319 |
| rerank_bge-base_d50__dense_minilm | 49/300 | 0.1633 | 1.265 |
| rerank_minilm-l6_d50__dense_minilm | 49/300 | 0.1633 | 1.265 |
| rerank_bge-base__dense_minilm | 50/300 | 0.1667 | 1.240 |
| dense_qwen3 | 51/300 | 0.1700 | 1.216 |
| rerank_minilm-l6__dense_minilm | 52/300 | 0.1733 | 1.192 |
| rerank_minilm-l12_d50__dense_minilm | 53/300 | 0.1767 | 1.170 |
| rerank_minilm-l12__dense_minilm | 53/300 | 0.1767 | 1.170 |
| bm25_default | 54/300 | 0.1800 | 1.148 |
| dense_minilm | 62/300 | 0.2067 | 1.000 |
| rrf_dense_minilm+pg_fts | 76/300 | 0.2533 | 0.816 |
| pg_fts | 138/300 | 0.4600 | 0.449 |

Baseline `dense_minilm`: 62/300 = 0.2067.
Best nDCG run `fused_sel`: 27/300 = 0.0900.
Ratio of failure rates, baseline divided by the best nDCG run: 2.296296.

## Published SciFact nDCG@10

Retrieved and read on 2026-12-17. These numbers were not recomputed in this repository.

| system | nDCG@10 | verified | source |
| --- | ---: | --- | --- |
| BM25 (Anserini, title and passage indexed as separate fields) | 0.6650 | yes, HTML table row read directly | [https://arxiv.org/html/2104.08663](https://arxiv.org/html/2104.08663) |
| BM25 + MiniLM cross-encoder, reranking the top 100 | 0.6880 | yes, same SciFact row as BM25 0.665 | [https://arxiv.org/html/2104.08663](https://arxiv.org/html/2104.08663) |
| monoT5-3B reranking BM25's top 1000 | 0.7773 | yes, HTML table header and SciFact row read directly | [https://ar5iv.labs.arxiv.org/html/2206.02873](https://ar5iv.labs.arxiv.org/html/2206.02873) |
| BGE-base-en-v1.5 (Pyserini flat Faiss) | 0.7410 | yes, page table read directly | [https://castorini.github.io/pyserini/2cr/beir.html](https://castorini.github.io/pyserini/2cr/beir.html) |
| BAAI/bge-large-en-v1.5 | 0.7464 | yes, leaderboard page retrieved 2026-12-17 | [https://leaderboard.mteb.org/tasks/SciFact](https://leaderboard.mteb.org/tasks/SciFact) |
| nvidia/NV-Embed-v2 | 0.8011 | yes, same page retrieval | [https://leaderboard.mteb.org/tasks/SciFact](https://leaderboard.mteb.org/tasks/SciFact) |
| Salesforce/SFR-Embedding-2_R | 0.8591 | yes, same page retrieval | [https://leaderboard.mteb.org/tasks/SciFact](https://leaderboard.mteb.org/tasks/SciFact) |
| MajdiA/SANAD-Qmine (highest listed score on that page) | 0.8728 | yes, score read on the page; the flag means it is a weak SOTA citation | [https://leaderboard.mteb.org/tasks/SciFact](https://leaderboard.mteb.org/tasks/SciFact) |

- **BM25 (Anserini, title and passage indexed as separate fields)** (0.6650): Thakur et al., BEIR, Table 2 (nDCG@10). The same SciFact row gives ColBERT 0.671 and BM25 + a MiniLM cross-encoder (BM25+CE) 0.688. Recall@100 for that BM25 run, Table 9, is 0.908.
- **BM25 + MiniLM cross-encoder, reranking the top 100** (0.6880): BEIR Table 2, column BM25+CE. Zero-shot reranker in that paper.
- **monoT5-3B reranking BM25's top 1000** (0.7773): Rosa et al., arXiv:2206.02873, Table 1. SciFact entry under monoT5 with the 3B parameter header. The table caption states nDCG@10, zero-shot outside MS MARCO. Neighbouring cells on that row: monoT5-220M 0.7356, MiniLM-22M 0.6812, their BM25 0.6789 (a flat index, different from the BEIR multifield 0.665).
- **BGE-base-en-v1.5 (Pyserini flat Faiss)** (0.7410): Pyserini BEIR table, SciFact nDCG@10, with Recall@100 0.967 in the paired column. The same table's BM25 multifield cell is 0.665, matching the BEIR paper.
- **BAAI/bge-large-en-v1.5** (0.7464): MTEB SciFact leaderboard prints 74.64. The page's main metric is nDCG@10 and the displayed scores are ×100: all-MiniLM-L6-v2 is listed as 64.51. Zero-shot flag on this row: True.
- **nvidia/NV-Embed-v2** (0.8011): Same MTEB page, printed as 80.11. Zero-shot flag: True. Scale checked against all-MiniLM-L6-v2 at 64.51.
- **Salesforce/SFR-Embedding-2_R** (0.8591): Same MTEB page, printed as 85.91. Zero-shot flag: True. Highest row on that page whose zero-shot flag was True at retrieval time. Two higher rows were flagged or marked NA (unknown), so 0.8591 is not a claim that nothing unpublished scores higher.
- **MajdiA/SANAD-Qmine (highest listed score on that page)** (0.8728): Printed as 87.28. The zero-shot column is a warning flag, not True. Listed so the argument uses the highest number actually on the page. It is not a confirmed zero-shot SciFact result.

Not used: reranker leaderboard snippets (for example ProRank figures on secondary leaderboard sites) appeared in search results, and those tables were not opened. They are not cited.

