# SciFact retrieval

This project retrieves evidence abstracts for scientific claims on [BEIR SciFact](https://arxiv.org/abs/2104.08663) (Wadden et al., 2020; the BEIR release). The local corpus has 5,183 abstracts. The official test split has 300 claims and 339 positively labeled claim–abstract pairs, all grade 1 (mean 1.13 relevant abstracts per claim; 277 claims have exactly one). The headline system is `fused_sel`: a weighted blend of BM25 and five bi-encoders, with weights chosen on the train split and applied once to the test split. On that single test look it scores **nDCG@10 0.7685**, **Recall@10 0.9009**, **Recall@100 0.9700**. That is +0.1234 above `all-MiniLM-L6-v2` at 0.6451 (1.191× the baseline; paired permutation p < 0.0001) and +0.0224 above BGE-large at 0.7461 (p = 0.0147).

The number to defend is 0.7685 on the untouched test split. The dev score, 0.8174, was used for selection and is not the result.

## Setup

Run commands from the repository root in PowerShell. Install dependencies with `pip install -r requirements.txt`. The first call to `ir.data` downloads Hugging Face datasets `BeIR/scifact` (corpus and queries) and `BeIR/scifact-qrels`.

Postgres with pgvector is `todo_api/docker-compose.yml` (image `pgvector/pgvector:pg16`, user/password/database `todo`, port 5432). From that directory, Compose names the container `todo_api-db-1`:

```powershell
Set-Location todo_api
docker compose up -d db
Set-Location ..
```

The connection string is hardcoded in `ir/load.py`:

```text
postgresql://todo:todo@localhost:5432/todo
```

`python -m ir.load` creates extension `vector`, builds table `scifact` (`id`, `title`, `body`, `embedding vector(384)`), and encodes each abstract with `all-MiniLM-L6-v2`. The full-text column and GIN index are added later by `ensure_fts_index` in `ir/retrievers.py`, on the first lexical search.

| Command | What it does |
| --- | --- |
| `python -m ir.evaluate --table` | Rescore every saved test run in `ir/runs/` and print nDCG@10, Recall@10, Recall@100. CPU only. Does not load a model. This README's table is that output. |
| `python -m ir.evaluate` | Rebuild the three baselines (`dense_minilm`, `pg_fts`, `rrf_dense_minilm+pg_fts`) against Postgres, then print the same table. Encodes queries. |
| `python -m ir.bm25 tune` | BM25 grid on the train split only. |
| `python -m ir.bm25 save` | Write `bm25` and `bm25_default` (train and test). |
| `python -m ir.dense_models` | Off-the-shelf bi-encoders. Optional positional filter by short name. |
| `python -m ir.rerank_models` | Cross-encoders on the MiniLM top 100. |
| `python -m ir.finetune` | Hard-negative fine-tune. `--dry-run` prints counts and exits. |
| `python -m ir.hyde` | HyDE. Alpha is chosen on a 200-query train subset. |
| `python -m ir.max_fusion tune` | Fusion weights on the train fit split. Writes `ir/cache/max_fusion_config.json`. Does not read test labels. |
| `python -m ir.max_fusion test` | Apply the frozen config once. Saves `fused_sel`. |
| `python -m ir.maximize fusion-tune` | Same tune stage, via the stage-separated entry point. |
| `python -m ir.maximize fusion-test` | Same one-shot test. |
| `python -m ir.analysis` | CPU. Writes `ir/results/analysis.md` and `ceilings.md`. |
| `python -m ir.metrics` | Tiny assertions on Recall and nDCG. |

A run file is `ir/runs/<name>.json`: `{query_id: [doc_id, ...]}`, best first, truncated to 100. Optional raw scores sit in `<name>.scores.json`. Names containing `@train` are train-split rankings. `score` in `ir/runs.py` averages `ir/metrics.py` over the test qrels; a missing query is an empty ranking.

Encoding, reranking, and fine-tuning take the file lock `ir/.gpu.lock` (`gpu()` in `ir/runs.py`). The comment there records a 4 GB laptop GPU, so one job holds it at a time. Rescoring and `ir.analysis` do not take that lock.

## Results

Test split only, 300 claims, rescored with `python -m ir.evaluate --table` on 17 December 2026. Rows whose names contain `@train` are excluded (the command does this). No HyDE run appears, because the only HyDE files are `hyde_minilm@train200` and `hyde_bge@train200`. `dense_gte_base` is absent because those files were deleted after the fp16 collapse below. Every reranker listed here reranks `dense_minilm`. Within each group, higher nDCG@10 is first.

### Lexical

| Run | System | nDCG@10 | R@10 | R@100 |
| --- | --- | ---: | ---: | ---: |
| `bm25` | `bm25s` Lucene BM25, train-chosen k1=1.2, b=0.9, title repeated 3 times | 0.6935 | 0.8245 | 0.9127 |
| `bm25_default` | Same code, Anserini defaults k1=0.9, b=0.4, title once | 0.6762 | 0.8013 | 0.9127 |
| `pg_fts` | Postgres FTS, OR query, `ts_rank_cd` | 0.3745 | 0.5200 | 0.7847 |

### Dense bi-encoders

Document text is title, a space, then abstract. Retrieval is cosine over the full corpus (pgvector `<=>` for MiniLM; in-memory cosine for the others). Prefixes follow the model cards and were fixed, or chosen, on train.

| Run | Model | nDCG@10 | R@10 | R@100 |
| --- | --- | ---: | ---: | ---: |
| `dense_bge_large` | `BAAI/bge-large-en-v1.5` | 0.7461 | 0.8732 | 0.9483 |
| `dense_bge_base` | `BAAI/bge-base-en-v1.5` | 0.7416 | 0.8742 | 0.9667 |
| `dense_e5_base` | `intfloat/e5-base-v2` | 0.7196 | 0.8465 | 0.9627 |
| `dense_arctic_m` | `Snowflake/snowflake-arctic-embed-m-v1.5` | 0.7159 | 0.8459 | 0.9433 |
| `dense_bge_small` | `BAAI/bge-small-en-v1.5` | 0.7127 | 0.8362 | 0.9417 |
| `dense_nomic` | `nomic-ai/nomic-embed-text-v1.5` | 0.7032 | 0.8436 | 0.9283 |
| `dense_qwen3` | `Qwen/Qwen3-Embedding-0.6B` | 0.7003 | 0.8206 | 0.9533 |
| `dense_minilm` | `all-MiniLM-L6-v2` (baseline) | 0.6451 | 0.7833 | 0.9250 |

BGE and Arctic put `Represent this sentence for searching relevant passages: ` on the query only. E5 uses `query: ` / `passage: `. Nomic uses `search_query: ` / `search_document: `. MiniLM uses no prefix. For Qwen3 the saved run is the card's web-search instruction (train nDCG@10 0.7376). A SciFact-specific instruction scored 0.7357 on train and was not saved.

The best single model is BGE-large at 0.7461. BGE-base is close at 0.7416 and has higher Recall@100 (0.9667 vs 0.9483). Published figures read the same day are in the same band: MTEB prints BGE-large as 74.64 and MiniLM as 64.51; Pyserini prints BGE-base as 0.741. Those are other indexes. They are context, not a claim that these files reproduce them byte for byte. The local MiniLM mean rounds to the same four decimals as the MTEB row.

### Cross-encoder rerank

Each model reorders the MiniLM candidate list. A `_d50` name reranks the top 50 and leaves ranks 51–100 in the first-stage order. Recall@100 stays 0.9250 for every row, the same as `dense_minilm`, because a reranker cannot introduce a document the first stage missed.

| Run | Model | Depth | nDCG@10 | R@10 | R@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| `rerank_bge-base__dense_minilm` | `BAAI/bge-reranker-base` | 100 | 0.7063 | 0.8178 | 0.9250 |
| `rerank_bge-base_d50__dense_minilm` | `BAAI/bge-reranker-base` | 50 | 0.7049 | 0.8218 | 0.9250 |
| `rerank_minilm-l6_d50__dense_minilm` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 50 | 0.6936 | 0.8222 | 0.9250 |
| `rerank_minilm-l12_d50__dense_minilm` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 50 | 0.6901 | 0.8056 | 0.9250 |
| `rerank_minilm-l12__dense_minilm` | `cross-encoder/ms-marco-MiniLM-L-12-v2` | 100 | 0.6893 | 0.8072 | 0.9250 |
| `rerank_minilm-l6__dense_minilm` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 100 | 0.6892 | 0.8139 | 0.9250 |

The best rerank of MiniLM, 0.7063, beats MiniLM (0.6451) and loses to every BGE bi-encoder above. Reordering a weak top 100 does not catch a stronger first stage.

### Fine-tune

| Run | System | nDCG@10 | R@10 | R@100 |
| --- | --- | ---: | ---: | ---: |
| `ft_minilm` | MiniLM, 3 epochs, learning rate 5e-5, batch 64, bf16, hard-negative MNRL | 0.7397 | 0.8769 | 0.9587 |

Dev nDCG@10 for that hyperparameter choice was 0.7791. The checkpoint was then retrained on the full train split (919 positive pairs) and scored once. Its train-split nDCG@10 is 0.8626. That number is in-sample: the model was fit on those claims. It is not in the table above.

`ft_minilm` gains +0.0946 over the MiniLM it started from and remains 0.0064 below zero-shot BGE-large.

### Fusion

| Run | System | nDCG@10 | R@10 | R@100 |
| --- | --- | ---: | ---: | ---: |
| `fused_sel` | Min-max score fusion, weights frozen on the fit split | 0.7685 | 0.9009 | 0.9700 |
| `rrf_dense_minilm+pg_fts` | Reciprocal rank fusion, k=60, equal vote to MiniLM and Postgres FTS | 0.5951 | 0.7303 | 0.9450 |

`fused_sel` weights, from `ir/cache/max_fusion_config.json`:

| System | Weight |
| --- | ---: |
| `dense_bge_base` | 3 |
| `dense_bge_large` | 3 |
| `bm25_default` | 2 |
| `dense_e5_base` | 1 |
| `dense_arctic_m` | 0.5 |
| `dense_bge_small` | 0.5 |

Tuned `bm25` and `dense_nomic` were in the search and received weight 0. The method is per-query min-max normalization of each list's raw scores, then a weighted sum. `k` in the config is the RRF constant; min-max does not use it, so the file stores `k = 0`.

Selection numbers, train only: fit nDCG@10 0.8045 (688 claims), dev 0.8174 (121 claims), all-train 0.8064. Equal-weight RRF of every fused system at k=60 scored 0.7855 on the fit split. The pre-registered rule required a fit gain of at least 0.002 nDCG before a searched config could replace that baseline. The selected config cleared it. Dev for BGE-base alone was 0.7797.

On the test split, `fused_sel` minus the comparison system (`ir/results/maximize_log.md`, one look, 17 December 2026):

| Comparison | Delta nDCG@10 | 95% CI | p | W/T/L |
| --- | ---: | --- | ---: | --- |
| `dense_minilm` (0.6451) | +0.1234 | [+0.0949, +0.1523] | <0.0001 | 104/171/25 |
| `dense_bge_base` (0.7416) | +0.0268 | [+0.0111, +0.0424] | 0.0012 | 55/215/30 |
| `dense_bge_large` (0.7461) | +0.0224 | [+0.0045, +0.0411] | 0.0147 | 50/220/30 |

W/T/L counts test claims where `fused_sel` is higher, tied (absolute difference at most 1e-12), or lower. Most claims are ties because both systems already score 1.

The equal-vote RRF of MiniLM and Postgres FTS scores 0.5951, which is below MiniLM alone (0.6451). Giving a 0.3745 list the same vote as a 0.6451 list pulls relevant abstracts down. `fused_sel` avoids that by dropping Postgres FTS, keeping a real BM25 list, and letting the two BGE models outvote the weaker lists.

A perfect reorder of `fused_sel`'s top 100 scores nDCG@10 0.9700 (`ir/results/ceilings.md`). The gap from 0.7685 to 0.9700 is ranking inside a pool that already holds 97% of the labeled abstracts. The gap from 0.9700 to 1 is abstracts that never entered the top 100.

`fused_sel` has no labeled abstract in the top 10 on 27 of 300 claims (failure rate 0.0900). MiniLM fails 62 of 300 (0.2067). The ratio of those rates is 2.296. That ratio can move more than nDCG@10 can, because nDCG@10 is bounded by 1 and the failure rate is allowed to get small.

## Evaluation protocol

SciFact train has 809 claims. `split_ids` in `ir/max_common.py` sorts them, shuffles with seed 42, and holds out `round(0.15 × 809) = 121` as dev. The other 688 are the fit split. Fusion weights, the BM25 grid (k1 ∈ {0.6, 0.9, 1.2, 1.5}, b ∈ {0.4, 0.5, 0.75, 0.9, 1.0}, title repeats 1 through 5), the Qwen3 prompt, and the fine-tune grid (epochs × learning rate, then a full-train retrain) are chosen on train data. HyDE's alpha and the reranker comparison also use a fixed 200-claim train subset (seed 0), not the test split.

`python -m ir.max_fusion test` is the only fusion test evaluation. The log calls it "test eval 1" and records the frozen weights next to the score. A cross-encoder fine-tune was started after that (`python -m ir.max_ce train --model minilm-l12`). It loaded `cross-encoder/ms-marco-MiniLM-L-12-v2`, scored dev pools in memory (21,296 fused pairs, then 12,100 BGE-large pairs), printed 407 steps per epoch, and was stopped before epoch 1 finished. No checkpoint, no dev nDCG, no second test run.

`ir/analysis.py` then compares each saved test run with MiniLM on per-claim nDCG@10:

- Two-sided paired sign-flip test, 10,000 permutations.
- Paired percentile bootstrap, 10,000 resamples, 2.5 and 97.5 percentiles.
- Seed 42. One NumPy generator per run name, seeded from SHA-256 of the name. Permutations are drawn before the bootstrap.
- A tie is an absolute difference of at most 1e-12.
- p = (count of permutation means at least as extreme as the observed mean + 1) / 10001. The added 1 counts the observed sample, so p cannot be 0. The smallest printable value is `<0.0001`.
- Each p-value is one comparison. The analysis file does not adjust for its 19 comparisons against MiniLM.

The bootstrap interval in `analysis.md` for `fused_sel` versus MiniLM is [+0.0945, +0.1528], against [+0.0949, +0.1523] in the maximization log. They are two draws of the same procedure. Both exclude 0, and both give p < 0.0001.

## What didn't work and why

**Postgres AND query.** `plainto_tsquery` joins tokens with `&`, so every word of a long claim must match. That AND query scored 0.0724 nDCG@10. It is not a file in `ir/runs/`. The saved `pg_fts` run rewrites `&` to `|` and ranks survivors with `ts_rank_cd` (normalization flag 1). OR is the row in the table: 0.3745 nDCG@10, Recall@10 0.5200, Recall@100 0.7847. Still well below BM25. Postgres FTS here has no k1, no b, and no stemmer coordinated with BM25's Snowball stemmer.

**HyDE.** A SciFact claim is one sentence; an abstract is a few hundred words. HyDE asks `Qwen/Qwen2.5-0.5B-Instruct` for one greedy hypothetical abstract (about 80 words, at most 100 new tokens) and searches with

```text
q' = normalize(alpha * q + (1 - alpha) * h)
```

where `q` and `h` are L2-normalized encoder vectors. Alpha 1 is the claim alone. Alpha 0 is the hypothetical abstract alone. The 1.5B Qwen probe produced 14.34 tokens/s, under the 18 tokens/s cutoff in `ir/hyde.py`, so the 0.5B model was the generator. On 200 train claims (`ir/cache/hyde_sweep.json`):

| Embedder | Alpha 0 (HyDE only) | Best allowed alpha | Alpha 1 (claim only) | Gain over alpha 1 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM | 0.6426 | 0.5 → 0.6694 | 0.6621 | +0.0074 |
| BGE-base | 0.7003 | 0.7 → 0.7564 | 0.7551 | +0.0013 |

The sweep is allowed to pick 0, 0.3, 0.5, or 0.7. Alpha 1 is measured and then ignored by the argmax. The best allowed mix beats the claim vector by +0.0074 (MiniLM) and +0.0013 (BGE-base). Replacing the claim entirely (alpha 0) is worse than the claim, by 0.019 on MiniLM and by 0.055 on BGE-base: the draft abstract invents entities the corpus does not contain, and the vector moves toward that empty neighborhood. No test file was written.

**Small rerankers.** MS MARCO MiniLM cross-encoders on the MiniLM top 100 land at 0.6892–0.6936. Depth 50 and depth 100 differ by a few thousandths. `bge-reranker-base` reaches 0.7063. All of them inherit MiniLM's Recall@100 of 0.9250, and their oracle nDCG@10 is 0.9254, the same ceiling as the list they reorder. BGE-base, with no reranker, already scores 0.7416 and has an oracle of 0.9667. A careful reorder of a weaker pool stays under a better first stage. The cross-encoder fine-tune described in the protocol section never produced a score.

**GTE fp16 collapse.** `Alibaba-NLP/gte-base-en-v1.5` (pinned revision `a829fd0`, because the installed transformers release has no `GteModel`) was encoded in fp16. The embeddings collapsed. The discarded test nDCG@10 was 0.0186 (full precision 0.018553180960457053). `ir/dense_models.py` attributes this to RoPE under `model.half()` and notes that fp32 embeddings of this checkpoint are usable. The fp32 rerun was aborted before encode. The run files were deleted, the id is in `SKIP_NAMES` / `IGNORE_RUNS`, and there is no GTE row in the test table. 0.0186 is a broken encode, not a retrieval result.

## Ceilings

Failure rate, the share of claims with no labeled abstract in the top 10, fell from 0.2067 to 0.0900 (62/300 to 27/300).

### Oracle of the top 100

For each claim, move every positively labeled abstract in the top 100 to the front (higher grades first; here every grade is 1) and leave the other ids in their original order. That nDCG@10 is the score of a perfect reranker that is not allowed to fetch anything new.

| Run | nDCG@10 | R@100 | Oracle nDCG@10 |
| --- | ---: | ---: | ---: |
| `fused_sel` | 0.7685 | 0.9700 | 0.9700 |
| `dense_bge_base` | 0.7416 | 0.9667 | 0.9667 |
| `dense_bge_large` | 0.7461 | 0.9483 | 0.9487 |
| `ft_minilm` | 0.7397 | 0.9587 | 0.9591 |
| `dense_minilm` | 0.6451 | 0.9250 | 0.9254 |
| `bm25` | 0.6935 | 0.9127 | 0.9137 |
| `pg_fts` | 0.3745 | 0.7847 | 0.7870 |

The full list is in `ir/results/ceilings.md`. Oracle and Recall@100 nearly match because a claim has at most 5 labeled abstracts, all grade 1, so placing every retrieved positive first uses up almost the same information as "was it in the top 100?". They differ slightly when a claim has several positives and only some were retrieved: ideal DCG still charges for the ones outside the pool.

On the fit split, the union of the fused systems' top 100 covers labeled abstracts at rate 0.9898. The selected min-max list's own fit Recall@100 is 0.9806. Pooling finds almost all of the labels; the test gap that remains inside `fused_sel` is order, not coverage.

### Why 0.928 is above published results

0.928 was studied in `ir/results/ceiling_0928.md` as a target above BGE-large (0.7461 × 1.25 = 0.9326; 0.7416 × 1.25 = 0.9270; the note keeps the stated 0.928). It is mathematically inside the oracle ceiling: BGE-large's own top-100 oracle is 0.9487, BGE-base's is 0.9667, and `fused_sel`'s is 0.9700. Existing as a reorder of a saved list is a statement about the metric and the files. It is not a system that was run.

Getting there from BGE-large means gaining 0.1819 of the 0.2026 points between 0.7461 and its oracle (89.8% of that headroom). The target's loss budget is 300 − 278.4 = 21.6 nDCG points. BGE-large loses 76.1779 points across 121 imperfect claims: 36 claims at 0 (loss 36) and 85 partial claims (loss 40.1779). Each group alone exceeds 21.6. Clearing the worst losses first, at least 65 of those 121 claims have to become perfect if the others stay as they are.

Published SciFact nDCG@10, read from the linked pages on 17 December 2026 and not recomputed here:

| System | nDCG@10 | Source |
| --- | ---: | --- |
| BM25, Anserini, title and passage as separate fields | 0.665 | BEIR Table 2, [HTML](https://arxiv.org/html/2104.08663) |
| BM25 + MiniLM cross-encoder, top 100 | 0.688 | Same row, column BM25+CE |
| monoT5-3B reranking BM25's top 1000 | 0.7773 | Rosa et al. 2022, Table 1, [HTML](https://ar5iv.labs.arxiv.org/html/2206.02873) |
| RankGPT, GPT-4 (reranks 30 passages already reranked by gpt-3.5-turbo) | 0.7495 | RankGPT Table 1 prints 74.95, [HTML](https://arxiv.org/html/2304.09542v3) |
| BGE-base, Pyserini flat Faiss | 0.741 | [Pyserini BEIR table](https://castorini.github.io/pyserini/2cr/beir.html) |
| BGE-large, MTEB | 0.7464 | [MTEB SciFact](https://leaderboard.mteb.org/tasks/SciFact), printed 74.64, zero-shot True |
| NV-Embed-v2 | 0.8011 | Same page, zero-shot True |
| SFR-Embedding-2_R | 0.8591 | Same page, zero-shot True. Highest row whose zero-shot cell was True |
| MiniCPM-Embedding | 0.8660 | Same page, zero-shot cell NA |
| SANAD-Qmine, highest number printed on that page | 0.8728 | Zero-shot cell is a warning flag, not True |

0.8591 is the top confirmed zero-shot score on the page that was opened. 0.8728 is the largest number on the page, and it is not a confirmed zero-shot mark. Both are below 0.928. RankGPT GPT-4 at 0.7495 is below `fused_sel`'s measured 0.7685. monoT5-3B at 0.7773 is above it. Both published rerankers are far below 0.928. Local tuned BM25 at 0.6935 and the BEIR paper's 0.665 are different systems (k1, b, and a separate title field in Anserini); both numbers stand, and neither is required to match the other.

Nothing verified in those sources has scored 0.928 on this task. The MTEB page also does not say that an unpublished system is incapable of it. The fair claim is the measured 0.7685, the paired tests, and this published range.

### Label incompleteness

SciFact rewrote citation sentences into claims and judged the cited abstracts. Wadden et al. report evidence in 63% of cited abstracts, and Cohen's κ = 0.75 on 232 doubly annotated pairs. Abstracts that were not cited for that claim were not judged. BEIR, and `ir/metrics.py`, score an unjudged abstract as grade 0. A retriever that surfaces a real evidence abstract nobody labeled is charged as a mistake. The corpus has 5,183 abstracts and 339 test positives, 0.065 labeled pairs per abstract.

On BGE-large, 304 unlabelled abstracts sit above the first labeled hit across 121 imperfect claims (at most 3 per claim). A stratified sample of 40 claims is in `ir/results/label_audit_sample.md`. No judge was run: the Anthropic probe returned HTTP 400, credit balance too low, and no OpenAI judge call was made in that audit. Judgments requested: 0. There is no label-corrected nDCG. The holes left open, on purpose, are how often those unlabelled abstracts actually support or refute the claim, and how many claims are unwinnable because the labeled abstract itself fails SciFact's definition.

## LLM reranking (OpenAI)

An LLM (`gpt-6-luna`, reasoning effort `none`) grades each of the top-30 `fused_sel` abstracts 0–3 for a claim (supports or refutes = relevant), and the list is re-sorted by grade with ties broken by the fusion score. Depth (20 vs 30) and grade/fusion blend weight were chosen on 120 train claims; test was scored once. Code: `ir/llm_api.py`, `ir/llm_rerank.py`. Total API spend $1.12.

| run | test nDCG@10 | R@10 | R@100 |
| --- | ---: | ---: | ---: |
| `fused_sel` | 0.7685 | 0.9009 | 0.9700 |
| `llm_rerank_luna_k30_grade` | 0.7700 | 0.9032 | 0.9700 |

vs `fused_sel`: +0.0015, 95% CI [-0.0156, +0.0183], p 0.86, W/T/L 25/254/21, **not significant**. vs `dense_minilm`: +0.1249, p < 0.0001. On the train slice it was slightly below `fused_sel` (0.8139 vs 0.8159). The grades were sparse (mostly 0), so the LLM mostly agreed with the fusion order. Conclusion: a fast LLM grader adds nothing measurable on top of a strong fused retriever; the official headline stays `fused_sel`.

### Label-corrected estimate

SciFact qrels are incomplete. The same LLM judged 4,236 unlabelled top-10 test docs; 172 were added as relevant (grade 1) and all runs were re-scored on the same augmented qrels (`ir/llm_judge.py`, `ir/results/label_corrected.md`). On train the judge was strict: recall 0.54 on known positives, 0/50 false positives on low-ranked docs.

| run | official nDCG@10 | label-corrected |
| --- | ---: | ---: |
| `dense_minilm` | 0.6451 | 0.6718 |
| `fused_sel` | 0.7685 | 0.7966 |
| `llm_rerank_luna_k30_grade` | 0.7700 | 0.8357 |

These are estimates only: the judge misses about half of true positives, and a judge from the same model family favours its own reranker. Even so, no run comes near 0.928 under corrected labels, which supports the ceiling argument above: the gap to 0.928 is not just label noise.

## Interview walkthrough

Say these in your own words. The numbers are the ones in the tables above.

### nDCG@10

nDCG@10 is a ranking score in [0, 1]. For one claim:

```text
DCG@10  = sum over ranks i = 1..10 of  grade(doc at i) / log2(i + 1)
IDCG@10 = the same sum for the best order of the labeled documents
nDCG@10 = DCG@10 / IDCG@10
```

Grade 0, including every unjudged abstract, adds nothing. The reported number is the mean over the 300 test claims.

277 test claims have a single labeled abstract, so the formula collapses. IDCG is 1 / log2(2) = 1. If that abstract is at rank `r` ≤ 10, nDCG@10 = 1 / log2(r + 1). Otherwise it is 0.

| Rank of the one labeled abstract | nDCG@10 |
| --- | ---: |
| 1 | 1 / log2(2) = 1 |
| 2 | 1 / log2(3) ≈ 0.6309 |
| 3 | 1 / log2(4) = 0.5000 |
| 11 or worse | 0 |

Worked example with two labeled abstracts, which is the assertion in `ir/metrics.py`. Ranking `[irrelevant, relevant, relevant]`:

```text
DCG  = 0 + 1/log2(3) + 1/log2(4) = 0.6309 + 0.5000 = 1.1309
IDCG = 1/log2(2) + 1/log2(3)     = 1.0000 + 0.6309 = 1.6309
nDCG = 1.1309 / 1.6309 ≈ 0.6934
```

Same two hits, ideal order, scores 1. Order matters after the set of hits is fixed. That is the difference between nDCG and recall.

### Recall@k

Recall@k is the fraction of labeled abstracts that appear anywhere in the top k. Order inside the k does not matter. Two labeled abstracts, one of them in the top 10, is Recall@10 = 0.5. The implementation in `ir/metrics.py` returns 0 when a claim has no positives (this split has none of those). The table averages per-claim recall, the BEIR macro average, not a micro average over documents.

Recall@10 and the failure rate answer different questions. Failure rate is the fraction of claims with zero labeled abstracts in the top 10. A claim with two labels and one hit is a recall of 0.5 and a success on the failure rate. `fused_sel` failure rate is 27/300 = 0.0900; its Recall@10 is 0.9009.

Recall@100 is the coverage ceiling for any reranker of that list.

### BM25, k1, and b

BM25 scores a document by summing, over query terms that occur in it,

```text
IDF(t) * tf / (tf + k1 * (1 - b + b * |d| / avg|d|))
```

with Lucene IDF `log(1 + (N − df + 0.5) / (df + 0.5))`. `bm25s` method `"lucene"` is the implementation. Multiplying by the constant `(k1 + 1)` does not change the ranking.

k1 controls term-frequency saturation. Near 0.6, a second occurrence of a word adds almost nothing. Near 1.5, repeats still pay. b controls length normalization. b = 0 ignores length. b = 1 fully penalizes abstracts longer than the corpus average.

The train grid selected k1 = 1.2, b = 0.9, and the title repeated 3 times (a one-field stand-in for a separate title field). That run is `bm25` at 0.6935. The ablation `bm25_default` is Anserini's published defaults, k1 = 0.9, b = 0.4, title once, at 0.6762. Both indexes use the same English stopwords and the same Snowball stemmer on documents and queries. The BEIR paper's 0.665 is Anserini with title and passage as separate fields. Quote both numbers and say they are different systems.

Fusion kept `bm25_default` at weight 2 and gave the tuned `bm25` weight 0. The search measured a contribution, and the tuned list did not earn a positive weight next to BGE. Do not describe 0.6935 as "the lexical system inside `fused_sel`". The lexical system inside `fused_sel` is `bm25_default`.

### Bi-encoder and cross-encoder

A bi-encoder encodes the claim and the abstract separately, then compares the two vectors with cosine. The 5,183 abstract vectors are computed once. Query time is one query encode plus a comparison against those vectors. That is `dense_search` (pgvector) and `ir/dense_models.py` (cached numpy). Quality depends on the model putting a short claim and a long abstract in the same space. Prefixes (`query: `, the BGE instruction, Qwen's `Instruct:`) exist to mark which is which.

A cross-encoder scores the pair (claim, abstract) in one forward pass, so the tokens can attend to each other. It is too expensive to run on 5,183 abstracts per claim. The runs here score the top 50 or top 100 from MiniLM and sort those pairs. Joint scoring is why a cross-encoder can fix order. It cannot fix a miss outside the candidate list, which is why every rerank row has Recall@100 0.9250.

The practical punchline from this repo: the best cross-encoder on the MiniLM pool scores 0.7063, and a stronger bi-encoder with no reranker scores 0.7461. First-stage coverage dominated reranking.

### RRF and min-max score fusion

Reciprocal rank fusion ignores raw scores. For each list, a document at rank `r` (counting from 0 in this code) adds `1 / (k + r + 1)`. Lists are summed, then cut to 100. `ir/retrievers.py` uses k = 60 for MiniLM plus Postgres FTS. Rank 1 from a weak list is worth the same as rank 1 from a strong list. That is why `rrf_dense_minilm+pg_fts` scores 0.5951, under MiniLM alone: FTS's top hit gets an equal vote and displaces a better abstract.

Min-max fusion uses the scores. Inside one claim and one system, scores are mapped with `(s − min) / (max − min)`, so each list spans [0, 1] regardless of whether the model emitted cosines or BM25 sums. The lists are then added with the frozen weights. Weight 3 on each BGE model against weight 2 on BM25 means a BGE top hit can outvote BM25, and a document both lists like can still rise. `fused_sel` is that sum. The fit search also tried z-score normalization and RRF at k ∈ {20, 40, 60, 100}. Min-max won on the fit split by the pre-registered margin, was checked on the 121-claim dev split (0.8174), and only then touched the test split (0.7685).

### Hard-negative mining and MNRL

`MultipleNegativesRankingLoss` is InfoNCE on a batch of `(claim, positive abstract, hard negative)` triplets. With batch size B the batch holds B positives and B hard negatives, so each claim is scored against 2B documents and only its own positive is correct (2B − 1 negatives). Gradient accumulation is off, because micro-batches do not see each other's negatives. The MiniLM run used B = 64, so 127 negatives, loss scale 20, bf16.

Hard negatives are mined before training, from the frozen model. For each train claim take the top 30, drop labeled positives, and skip the next 3 non-positives. Those very top misses are often relevant abstracts SciFact never labeled; training against them teaches the wrong lesson. The 4th non-positive in the top 30 is the hard negative, shared by every labeled positive of that claim.

Hyperparameters were chosen on a 15% dev holdout (seed 42). The winner was 3 epochs at learning rate 5e-5, dev nDCG@10 0.7791. The model was retrained on all 919 train positives and the test split was scored once: 0.7397. If asked for the train-split score, say 0.8626 and immediately say that the model trained on those claims, so it is not comparable to the zero-shot numbers.

### HyDE

HyDE (hypothetical document embeddings) tries to fix the claim-versus-abstract mismatch by embedding a model-written abstract instead of, or mixed with, the claim. The mix is the formula in the "what didn't work" section. Alpha is a knob between the real claim and the draft. It was chosen on 200 train claims. The draft helped the claim vector by +0.0013 on BGE-base and +0.0074 on MiniLM. The draft alone hurt. BGE-base already places claims well (alpha-1 nDCG@10 0.7551 on that subset), so there was little asymmetry left for a 0.5B model to repair, and the repair hallucinates methods and numbers. This was not scored on the test split. Do not quote a test nDCG for HyDE.

### Why selecting on train and testing once matters

Every weight, k1, b, alpha, prompt, and learning rate is a chance to fit noise. If the choice that looks best on the 300 test claims is the one you report, the test score is biased upward. You have used the test set as a training set of 300 rows.

The protocol here picks fusion weights on 688 fit claims, checks the frozen recipe on 121 dev claims, and scores the test set once. The log line is "test eval 1". Dev at 0.8174 and test at 0.7685 differ by 0.0489. That gap is the reason dev is not the number on a CV. The same pattern shows up for fine-tuning: dev 0.7791, test 0.7397.

A second test look at a new idea, after seeing 0.7685, would be another selection event. The aborted cross-encoder train is recorded so the count of new test runs stays at one.

### Permutation test

The question is whether the mean nDCG gap could show up if the two systems were equally good. For each claim, take the difference `fused_sel − other`. Under that null, the sign of each difference is a coin flip. Flip all 300 signs, recompute the mean, and repeat 10,000 times. The p-value is the fraction of those means whose absolute value is at least the absolute value of the real mean, with the +1 correction so p is never 0.

p = 0.0012 against BGE-base means a gap of +0.0268 was in the extreme tail of those sign flips. The 95% bootstrap interval [+0.0111, +0.0424] resamples the 300 claim-level differences with replacement and takes the middle 95% of the resampled means. It excludes 0. W/T/L of 55/215/30 says the gain is a modest number of claims moving, on top of 215 claims where the two systems already tie. That is what a 0.03 nDCG gain looks like when many claims are already perfect.

p < 0.0001 against MiniLM, with interval about [+0.09, +0.15], is a much larger and more consistent gap (104 wins, 25 losses).

These tests are one pair at a time. Quoting three p-values does not include a Bonferroni adjustment. Say that if asked. The intervals are the better one-line summary of "how big is the gain".

### Oracle ceiling

The oracle asks a narrower question than "what is the best possible retriever?". It asks "if a reranker were perfect on the documents I already retrieved, what nDCG@10 would I get?". Move labeled abstracts in the top 100 to the front and rescore. For `fused_sel` the answer is 0.9700. Anything that only reorders that list, including a future LLM reranker, is capped at 0.9700 on these labels.

Two gaps follow. 0.9700 − 0.7685 = 0.2015 is ranking error inside the pool: the right abstracts are retrieved and not placed at the top. 1 − 0.9700 = 0.0300 is a first-stage miss, plus the metric's decision to give unjudged abstracts grade 0. Label incompleteness means part of what looks like a miss may be an unlabeled true abstract, and part of what looks like a success may depend on a thin citation label. The audit that would measure that was not run.

Use the oracle against oversized targets. 0.928 is below 0.9700, so a reorder of this pool can score 0.928 on the original labels. It is above the published numbers that were read (confirmed zero-shot top 0.8591, highest printed MTEB cell 0.8728 with a warning flag, monoT5-3B 0.7773, RankGPT GPT-4 0.7495). "Inside the oracle" and "above published systems" are both true, and they are different statements.
