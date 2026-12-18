# Is 0.928 nDCG@10 achievable on SciFact?

Generated 2026-12-17T14:56:46Z by `python -m ir.label_audit`.
Split: BEIR SciFact test, 300 queries, 339 positively graded pairs, corpus of 5,183 abstracts.
Run under study: `dense_bge_large`, the highest test nDCG@10 on disk, ignoring `dense_gte_base`.
Local numbers are computed from the qrels and the run files. Published numbers are copied from the linked pages. No judge labelled any abstract in this run of the audit.

## Short answer

`dense_bge_large` scores 0.7461 nDCG@10. A perfect reordering of its top 100 scores 0.9487. The highest oracle among the saved test runs is `dense_bge_base` at 0.9667. 0.928 is below that oracle, so the target is mathematically reachable by reordering a saved top-100 list. The target can lose only 21.6 points in total. This run loses 76.1779 points across 121 imperfect queries, including 36 queries at 0 (loss 36.0000) and 85 partial queries (loss 40.1779). Each of those two groups is already over 21.6, so both have to be improved. At least 65 imperfect queries have to become perfect if the worst losses are cleared first and the others stay as they are. The highest MTEB row with zero-shot marked True, read on 2026-12-17, is 0.8591. The highest number on that page is 0.8728, with a warning flag. Both are below 0.928. No label-corrected score was computed: the Anthropic account could not run the judge, and this note does not invent one.

## What was not measured

ANTHROPIC_API_KEY is set. A one-token probe to claude-sonnet-4-6 was rejected because the account credit balance is too low. OPENAI_API_KEY is not set. No abstract was judged.

The full suspicious set on `dense_bge_large` is 304 unlabelled abstracts across 121 imperfect queries, at most 3 per query. A stratified sample of 40 of those queries, one pair each, is in `ir/results/label_audit_sample.md`. The label-corrected nDCG@10, the judge's precision, and the fraction of false false-positives are pending that human review. This note does not fill those cells with a guess.

## What nDCG@10 is doing here

For one query, nDCG@10 divides the discounted gain of the ranking by the discounted gain of the best order of the labelled documents. With these grades the ratio is between 0 and 1, and a perfect ordering of the labelled documents scores 1. The reported score is the mean over 300 queries. An unlabelled abstract contributes gain 0. That is the BEIR convention, and it is what `ir.metrics.ndcg_at_k` implements.

`dense_bge_large` scores 0.7461 (full precision 0.7460738146810753). Recall@10 is 0.8732. Recall@100 is 0.9483. The run file contains 300 of the 300 test queries. The sum of the 300 per-query scores is 223.8221 (full precision 223.82214440432256).

Wadden et al. (2020, https://arxiv.org/html/2004.14974v6) built SciFact by rewriting citation sentences into claims and annotating the cited abstracts. A Supports or Refutes label requires a rationale: sentences in the abstract that a domain expert could read as implying the claim. They report evidence in 63% of cited abstracts, and Cohen's κ = 0.75 on 232 doubly annotated pairs. Abstracts that were not cited for that claim were not judged. BEIR still scores them as 0. That is why an unlabelled abstract ranked above the cited one can be a real evidence abstract and a metric error at the same time. The size of that effect on this run is the measurement that is pending.

## Proven bounds

These statements follow from the metric and the saved rankings.

1. The maximum mean on the original labels is 1. Reordering `dense_bge_large`'s top 100 so that labelled documents come first scores 0.9487 (full precision 0.9487104906425515). The target 0.928 is below this oracle, so there exists a reordering of this top-100 list that scores at least 0.928 on the original labels. The oracle sits 0.2026 above the current score. The target sits 0.1819 above the current score, which is 89.8% of that headroom.
2. Across every saved test run except `dense_gte_base`, the highest such oracle is `dense_bge_base` at 0.9667 (full precision 0.9666666666666667). That is the best score available by reordering one saved top-100 list, the list from `dense_bge_base`. A reranker of `dense_bge_large` is capped by that run's own oracle, 0.9487. Pooling the saved lists into one candidate set was not scored. 0.928 is below that best oracle, so the target is inside the rerank ceiling of the saved runs. It still requires a reranker that captures most of the remaining headroom, and on `dense_bge_large` that fraction is 89.8% of the gap from the current score up to its own oracle.
3. The stated target 0.928 has decimal mass 0.928 × 300 = 278.400. The loss budget is 300 − 278.400 = 21.600 points, summed across queries.
4. 1.25 times the measured mean of `dense_bge_large` is 0.932592 (full precision 0.7460738146810753 × 1.25). The question's 0.928 was described as 0.7416 × 1.25. In decimal arithmetic, 0.7416 × 1.25 = 0.9270. The saved `dense_bge_base` mean is 0.7416 (full precision 0.7416215220734408); 1.25 times that value is 0.927027. This note keeps the stated target 0.928, whose mass is 278.4. The exact 1.25× product of `dense_bge_large` differs from 0.928 by 0.004592.
5. 36 queries score 0, a combined loss of 36.0000. The budget is 21.6. These misses exceed the budget by 14.4000 points. At most 21 queries may score 0, so at least 15 of these misses have to score above 0, even if every other query scores 1.
6. The other 85 imperfect queries, which already place a labelled document in the top 10, lose 40.1779 points. That group alone is 18.5779 points over the budget. Making every zero-scoring query perfect would still leave the partial queries over the line. The target needs gains from both groups.
7. If the worst current losses are the ones removed, and a removed loss means that query scores 1 while every other imperfect query keeps its current score, at least 65 of the 121 imperfect queries have to become perfect. After that repair the remaining loss is 21.1480. If instead the smallest losses are the ones allowed to remain, at most 56 imperfect queries fit in the budget.

## Error taxonomy

`dense_bge_large` scores 1 on 179 queries and below 1 on 121 queries. Those imperfect queries hold the whole loss of 76.1779 points. Their mean loss is 0.6296.

100 of the imperfect queries have one labelled document. 21 have more than one. The first labelled document is inside the top 10 but not at rank 1 on 72 queries, at rank 11–100 on 21 queries, and absent from the top 100 on 15 queries. 36 queries have no labelled document in the top 10, and each of those scores 0.

| first labelled rank | queries | total loss | mean loss |
| --- | ---: | ---: | ---: |
| 1 | 13 | 1.8308 | 0.1408 |
| 2 | 22 | 8.1732 | 0.3715 |
| 3 | 10 | 5.0000 | 0.5000 |
| 4 | 11 | 6.1550 | 0.5595 |
| 5 | 6 | 3.6789 | 0.6131 |
| 6 | 9 | 5.7941 | 0.6438 |
| 7 | 8 | 5.3978 | 0.6747 |
| 8 | 4 | 2.7381 | 0.6845 |
| 9 | 1 | 0.6990 | 0.6990 |
| 10 | 1 | 0.7109 | 0.7109 |
| >10 | 21 | 21.0000 | 1.0000 |
| >100 | 15 | 15.0000 | 1.0000 |

On a query with one labelled document, the score is 1 / log2(rank + 1) when that document is at `rank` ≤ 10, and 0 when it is outside the top 10. Rank 2 scores 0.6309, a loss of 0.3691. A total miss loses 1. The formula matches this run on 100 single-label imperfect queries and mismatches 0.

Every document id ranked above the first labelled hit is stored in `ir/results/error_taxonomy.json`, with the top-10 titles. The longest list of documents above the first labelled hit has 100 ids. When the labelled document is outside the top 100, that list is the retrieved top 100.

## Saved runs

nDCG@10 is the official score. The oracle is that run's top 100 with labelled documents moved to the front. A reranker cannot pass its own oracle. `dense_gte_base` is omitted.

| run | nDCG@10 | Recall@100 | oracle nDCG@10 |
| --- | ---: | ---: | ---: |
| dense_bge_large | 0.7461 | 0.9483 | 0.9487 |
| dense_bge_base | 0.7416 | 0.9667 | 0.9667 |
| ft_minilm | 0.7397 | 0.9587 | 0.9591 |
| dense_e5_base | 0.7196 | 0.9627 | 0.9629 |
| dense_arctic_m | 0.7159 | 0.9433 | 0.9433 |
| dense_bge_small | 0.7127 | 0.9417 | 0.9420 |
| rerank_bge-base__dense_minilm | 0.7063 | 0.9250 | 0.9254 |
| rerank_bge-base_d50__dense_minilm | 0.7049 | 0.9250 | 0.9254 |
| dense_nomic | 0.7032 | 0.9283 | 0.9287 |
| rerank_minilm-l6_d50__dense_minilm | 0.6936 | 0.9250 | 0.9254 |
| bm25 | 0.6935 | 0.9127 | 0.9137 |
| rerank_minilm-l12_d50__dense_minilm | 0.6901 | 0.9250 | 0.9254 |
| rerank_minilm-l12__dense_minilm | 0.6893 | 0.9250 | 0.9254 |
| rerank_minilm-l6__dense_minilm | 0.6892 | 0.9250 | 0.9254 |
| bm25_default | 0.6762 | 0.9127 | 0.9137 |
| dense_minilm | 0.6451 | 0.9250 | 0.9254 |
| rrf_dense_minilm+pg_fts | 0.5951 | 0.9450 | 0.9461 |
| pg_fts | 0.3745 | 0.7847 | 0.7870 |

## Arithmetic of 0.928

Target mass 278.400. Current mass 223.8221. The run is short of the target by 54.5779 points, and short of a perfect 300 by 76.1779 points.

The budget of 21.600 points limits how many queries may stay imperfect:

| if each imperfect query loses this much | imperfect queries that still fit |
| --- | ---: |
| 1.0, a total miss | 21 |
| 0.3691, one labelled document at rank 2 | 58 |
| 0.40 | 54 |
| 0.6296, the mean loss of this run's imperfect queries | 34 |

The current loss is 76.1779 and the budget is 21.6. Clearing the largest losses first, 65 imperfect queries have to reach nDCG 1 if the rest keep the scores they have now.

The current imperfect count is 121. The budget fits 21 total misses, or 58 rank-2 misses, or 34 copies of this run's average imperfect query.

## Published SciFact nDCG@10

Read from the linked pages on 2026-12-17, except the Pyserini row, whose verification cell says where it comes from. Several tables print a 0–100 figure. Those are divided by 100 here. The MTEB page's metric is nDCG@10. It prints all-MiniLM-L6-v2 as 64.51. The local `dense_minilm` mean is 0.6451, so the page's scale and this evaluation meet at four decimals when the local mean is rounded to four decimals.

| system | nDCG@10 | verification | source |
| --- | ---: | --- | --- |
| BM25 (Anserini, title and passage as separate fields) | 0.665 | yes, SciFact row of Table 2 read from the HTML | https://arxiv.org/html/2104.08663 |
| ColBERT (BEIR Table 2) | 0.671 | yes, same SciFact row, column ColBERT | https://arxiv.org/html/2104.08663 |
| BM25 + MiniLM cross-encoder, top 100 | 0.688 | yes, same SciFact row, column BM25+CE | https://arxiv.org/html/2104.08663 |
| BM25 Recall@100, same BEIR run (not nDCG) | 0.908 | yes, Table 9, SciFact, first column, caption says Recall@100 | https://arxiv.org/html/2104.08663 |
| monoT5-3B reranking BM25 top 1000 | 0.7773 | yes, Table 1 SciFact cell under the monoT5 3B header; caption nDCG@10; header 'Reranking top 1000 docs from BM25' | https://ar5iv.labs.arxiv.org/html/2206.02873 |
| monoT5-3B in the RankGPT paper's table (rerank BM25 top 100) | 0.7657 | yes, Table 1 prints 76.57 under monoT5 (3B), SciFact column; caption nDCG@10 | https://arxiv.org/html/2304.09542v3 |
| RankGPT gpt-3.5-turbo | 0.7043 | yes, same table prints 70.43; reranks BM25 top 100 | https://arxiv.org/html/2304.09542v3 |
| RankGPT GPT-4 | 0.7495 | yes, same table prints 74.95; footnote: GPT-4 reranks the top 30 already reranked by gpt-3.5-turbo | https://arxiv.org/html/2304.09542v3 |
| Cohere Rerank-v2 (RankGPT Table 1) | 0.7444 | yes, same table prints 74.44 on the SciFact column | https://arxiv.org/html/2304.09542v3 |
| ColBERTv2 | 0.693 | yes, table prints 69.3 under ColBERTv2; section header says nDCG@10; scale matches BEIR ColBERT 67.1 = 0.671 | https://arxiv.org/html/2112.01488v3 |
| SPLADEv2 (same ColBERTv2 table) | 0.693 | yes, same row prints 69.3 under SPLADEv2 | https://arxiv.org/html/2112.01488v3 |
| BGE-base-en-v1.5, MTEB leaderboard | 0.7434 | yes, page prints 74.34, zero-shot True, retrieved 2026-12-17 | https://leaderboard.mteb.org/tasks/SciFact |
| BAAI/bge-large-en-v1.5 | 0.7464 | yes, page prints 74.64, zero-shot True | https://leaderboard.mteb.org/tasks/SciFact |
| nvidia/NV-Embed-v2 | 0.8011 | yes, page prints 80.11, zero-shot True | https://leaderboard.mteb.org/tasks/SciFact |
| TencentBAC/Conan-embedding-v2 | 0.8427 | yes, page prints 84.27, zero-shot True | https://leaderboard.mteb.org/tasks/SciFact |
| Salesforce/SFR-Embedding-2_R | 0.8591 | yes, page prints 85.91, zero-shot True; highest row whose zero-shot cell was True | https://leaderboard.mteb.org/tasks/SciFact |
| openbmb/MiniCPM-Embedding | 0.8660 | yes, page prints 86.60; zero-shot cell is NA, so this is not a confirmed zero-shot score | https://leaderboard.mteb.org/tasks/SciFact |
| MajdiA/SANAD-Qmine (highest listed score) | 0.8728 | yes, page prints 87.28; zero-shot cell is a warning flag, not True | https://leaderboard.mteb.org/tasks/SciFact |
| BGE-base-en-v1.5, Pyserini flat Faiss | 0.741 | recorded in ir/results/ceilings.md as a direct read on 2026-12-17; this audit did not re-open the page | https://castorini.github.io/pyserini/2cr/beir.html |

The BEIR SciFact row is BM25 0.665, ColBERT 0.671, and BM25 plus a MiniLM cross-encoder 0.688. Recall@100 for that BM25 run is 0.908. The monoT5 scaling table reports monoT5-3B at 0.7773 for a rerank of BM25's top 1000. The RankGPT paper's table, which reranks the top 100, prints monoT5-3B as 76.57 (0.7657) and GPT-4 as 74.95 (0.7495). GPT-4 there reranks 30 passages that gpt-3.5-turbo already reranked. The two monoT5 numbers are different protocols, so both are kept. RankGPT's GPT-4 score is in the same band as a strong first-stage embedding model, below the MTEB rows above 0.80.

A secondary page quoted a GPT-4 SciFact figure of 77.61. That page was not used. The figure is not the one in the RankGPT table that was read.

On the MTEB SciFact leaderboard retrieved 2026-12-17, the top of the table was MajdiA/SANAD-Qmine at 87.28 with a warning flag, papr-ai/papr-embed-code-1-4b at 86.79 with a warning flag, openbmb/MiniCPM-Embedding at 86.60 with zero-shot marked NA, and Salesforce/SFR-Embedding-2_R at 85.91 with zero-shot marked True. 0.8591 is the highest score on that page whose zero-shot cell was True. 0.8728 is the highest number printed on the page. None of the verified figures is 0.928 or higher.

The local run `dense_bge_base` can be compared with two published BGE-base figures that were not produced by this repository: MTEB prints 74.34 (0.7434), and the Pyserini page was recorded earlier the same day at 0.741. Those are different indexes from the local run. They are cited as published context, not as a check that the local file reproduces them exactly.

## What is proven, and what is still open

Proven:

- Maximum mean nDCG@10 is 1. `dense_bge_large` scores 0.7461. Its top-100 oracle scores 0.9487. The best oracle on disk is `dense_bge_base` at 0.9667.
- 0.928 requires mass of at least 278.4 and total loss of at most 21.6. Current mass is 223.8221. Current loss is 76.1779.
- 36 queries at 0 lose 36.0000. 85 partial queries lose 40.1779. Each sum is greater than 21.6.
- At least 65 of 121 imperfect queries must score 1 if every other imperfect query keeps its current score and the worst losses are removed first.
- The highest verified zero-shot MTEB row read on 2026-12-17 is 0.8591. The highest number on that page is 0.8728 with a warning flag. Both are below 0.928.

Open, because no judgments were collected:

- The fraction of unlabelled abstracts, among those ranked above a labelled one, that actually support or refute the claim.
- The judge's agreement with the 339 positive labels, and its rate on unlabelled controls.
- A label-corrected nDCG@10.
- How many queries are unwinnable because the labelled abstract itself fails the SciFact definition.

Best-supported picture of the maximum, with those holes left empty:

Layer 1, proven: the mean cannot exceed 1.
Layer 2, proven for these files: a reranker of a saved top 100 cannot exceed 0.9667, the oracle of `dense_bge_base`.
Layer 3, published evidence that was read: confirmed zero-shot systems on the MTEB page reach 0.8591 (Salesforce/SFR-Embedding-2_R). The highest printed score is 0.8728 (MajdiA/SANAD-Qmine), and its zero-shot cell is a warning flag. monoT5-3B, the strong 2022 reranker in the scaling table, is 0.7773. RankGPT with GPT-4 is 0.7495.

0.928 sits above layer 3 and, on the current files, inside layer 2. Reaching it on the original labels means closing most of the gap between a strong retriever and a near-perfect arrangement of a thin label set: `dense_bge_large` would have to gain 0.1819 points, out of 0.2026 points of oracle headroom. Nothing verified in the sources above has done that. The further question, whether unlabelled evidence makes even the oracle hard for a model that follows SciFact's definition, is exactly the audit that is waiting on `ir/results/label_audit_sample.md`.

## API use

OpenAI key set: False. Anthropic key set: True. Key values were not printed or written.
Judgments requested: 0. Input tokens: 0. Output tokens: 0. List-price cost: $0.
The price that would have applied to Claude Sonnet 4.6 is $3 per million input tokens and $15 per million output tokens (https://platform.claude.com/docs/en/about-claude/pricing, read 2026-12-17). It was not charged, because no judgment call succeeded.

## Files

- `ir/label_audit.py`: this analysis. The judge path is implemented and was not run to completion.
- `ir/results/ceiling_0928.md`: this note.
- `ir/results/error_taxonomy.json`: one record per imperfect test query.
- `ir/results/label_audit_summary.json`: the numbers in this note.
- `ir/results/label_audit_sample.md`: 40 unjudged pairs for a person to label.

