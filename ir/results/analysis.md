# Test runs versus dense MiniLM

Generated 2026-12-17T21:08:35 by `python -m ir.analysis`.
Split: SciFact test, 300 queries. Baseline `dense_minilm` nDCG@10 = 0.6451 (full precision 0.6450816521455776).

Each row is that run minus the baseline, on per-query nDCG@10. Absolute delta is the difference of means. Relative delta is that difference divided by the baseline. `times baseline` is the run's mean divided by the baseline mean. The p-value is a two-sided paired sign-flip test with 10,000 permutations. The interval is a paired percentile bootstrap with 10,000 resamples. Seed 42, one generator per run name (SHA-256), permutations drawn before the bootstrap. A query is a tie when the two nDCG@10 values differ by at most 1e-12. p-values are one comparison at a time, with no multiple-comparison adjustment (19 runs against the baseline in this execution). The smallest p-value this test can return is 1/10001 ≈ 9.999e-05, printed as `<0.0001`.

| run | nDCG@10 | abs delta | rel delta | times baseline | p | 95% CI | CI excludes 0 | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| fused_sel | 0.7685 | +0.1234 | +19.13% | 1.191× | <0.0001 | [+0.0945, +0.1528] | yes | 104/171/25 |
| dense_bge_large | 0.7461 | +0.1010 | +15.66% | 1.157× | <0.0001 | [+0.0697, +0.1322] | yes | 95/171/34 |
| dense_bge_base | 0.7416 | +0.0965 | +14.97% | 1.150× | <0.0001 | [+0.0682, +0.1264] | yes | 94/176/30 |
| ft_minilm | 0.7397 | +0.0946 | +14.67% | 1.147× | <0.0001 | [+0.0693, +0.1220] | yes | 79/198/23 |
| dense_e5_base | 0.7196 | +0.0745 | +11.55% | 1.115× | <0.0001 | [+0.0472, +0.1013] | yes | 88/183/29 |
| dense_arctic_m | 0.7159 | +0.0708 | +10.97% | 1.110× | <0.0001 | [+0.0429, +0.0993] | yes | 80/185/35 |
| dense_bge_small | 0.7127 | +0.0676 | +10.48% | 1.105× | <0.0001 | [+0.0418, +0.0941] | yes | 76/190/34 |
| rerank_bge-base__dense_minilm | 0.7063 | +0.0612 | +9.49% | 1.095× | 0.0004 | [+0.0300, +0.0927] | yes | 74/175/51 |
| rerank_bge-base_d50__dense_minilm | 0.7049 | +0.0599 | +9.28% | 1.093× | 0.0002 | [+0.0306, +0.0881] | yes | 75/180/45 |
| dense_nomic | 0.7032 | +0.0581 | +9.00% | 1.090× | <0.0001 | [+0.0300, +0.0869] | yes | 79/180/41 |
| dense_qwen3 | 0.7003 | +0.0552 | +8.55% | 1.086× | 0.0007 | [+0.0240, +0.0860] | yes | 81/177/42 |
| rerank_minilm-l6_d50__dense_minilm | 0.6936 | +0.0485 | +7.52% | 1.075× | 0.0015 | [+0.0182, +0.0793] | yes | 75/180/45 |
| bm25 | 0.6935 | +0.0484 | +7.51% | 1.075× | 0.0083 | [+0.0132, +0.0847] | yes | 77/163/60 |
| rerank_minilm-l12_d50__dense_minilm | 0.6901 | +0.0450 | +6.98% | 1.070× | 0.0044 | [+0.0139, +0.0756] | yes | 75/176/49 |
| rerank_minilm-l12__dense_minilm | 0.6893 | +0.0442 | +6.86% | 1.069× | 0.0077 | [+0.0133, +0.0762] | yes | 78/170/52 |
| rerank_minilm-l6__dense_minilm | 0.6892 | +0.0441 | +6.84% | 1.068× | 0.0072 | [+0.0122, +0.0771] | yes | 77/175/48 |
| bm25_default | 0.6762 | +0.0311 | +4.82% | 1.048× | 0.1017 | [-0.0058, +0.0677] | no | 70/165/65 |
| dense_minilm | 0.6451 | +0.0000 | +0.00% | 1.000× |, |, |, | 0/300/0 |
| rrf_dense_minilm+pg_fts | 0.5951 | -0.0500 | -7.75% | 0.922× | 0.0047 | [-0.0846, -0.0158] | yes | 54/165/81 |
| pg_fts | 0.3745 | -0.2706 | -41.95% | 0.580× | <0.0001 | [-0.3173, -0.2243] | yes | 29/110/161 |

The `dense_minilm` row is the reference: the delta is zero on every query, so the test is not a finding. W/T/L counts queries on which the run's nDCG@10 is higher, equal, or lower.

Missing query ids inside an included run are scored as empty rankings, the same rule as `ir.runs.score`. Coverage:

- `fused_sel`: 300/300 test queries present in the run file.
- `dense_bge_large`: 300/300 test queries present in the run file.
- `dense_bge_base`: 300/300 test queries present in the run file.
- `ft_minilm`: 300/300 test queries present in the run file.
- `dense_e5_base`: 300/300 test queries present in the run file.
- `dense_arctic_m`: 300/300 test queries present in the run file.
- `dense_bge_small`: 300/300 test queries present in the run file.
- `rerank_bge-base__dense_minilm`: 300/300 test queries present in the run file.
- `rerank_bge-base_d50__dense_minilm`: 300/300 test queries present in the run file.
- `dense_nomic`: 300/300 test queries present in the run file.
- `dense_qwen3`: 300/300 test queries present in the run file.
- `rerank_minilm-l6_d50__dense_minilm`: 300/300 test queries present in the run file.
- `bm25`: 300/300 test queries present in the run file.
- `rerank_minilm-l12_d50__dense_minilm`: 300/300 test queries present in the run file.
- `rerank_minilm-l12__dense_minilm`: 300/300 test queries present in the run file.
- `rerank_minilm-l6__dense_minilm`: 300/300 test queries present in the run file.
- `bm25_default`: 300/300 test queries present in the run file.
- `dense_minilm`: 300/300 test queries present in the run file.
- `rrf_dense_minilm+pg_fts`: 300/300 test queries present in the run file.
- `pg_fts`: 300/300 test queries present in the run file.

No run files were skipped.

Means are the values from `ir.runs.score` (nDCG@10 over the test qrels). Per-query vectors used for the test are sorted by query id; their mean matches `score()` within 1e-9.
