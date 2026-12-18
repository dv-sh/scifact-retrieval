# Maximization log

Every test-split evaluation of a new run is appended here.
Train and dev numbers are selection metrics and are not test looks.
Baselines already scored by earlier experiments are not re-counted.


## fusion selection (train only, no test)

fit grid beat the equal-weight RRF baseline by the pre-registered margin.

Top fit configs:

| tag | method | k | fit nDCG@10 | fit R@100 | fit R@pool |
| --- | --- | ---: | ---: | ---: | ---: |
| cd-minmax | minmax | 0 | 0.8045 | 0.9806 | 0.9872 |
| cd-minmax-top4 | minmax | 0 | 0.8036 | 0.9806 | 0.9872 |
| cd-zscore | zscore | 0 | 0.8032 | 0.9649 | 0.9755 |
| cd-minmax-top4 | minmax | 0 | 0.8031 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8030 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8029 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8028 | 0.9806 | 0.9857 |
| cd-minmax | minmax | 0 | 0.8028 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8028 | 0.9806 | 0.9857 |
| cd-minmax-top4 | minmax | 0 | 0.8027 | 0.9792 | 0.9884 |
| cd-minmax-top4 | minmax | 0 | 0.8027 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8027 | 0.9806 | 0.9872 |
| cd-minmax | minmax | 0 | 0.8027 | 0.9806 | 0.9872 |
| cd-minmax-top4 | minmax | 0 | 0.8022 | 0.9806 | 0.9872 |
| cd-minmax-top4 | minmax | 0 | 0.8021 | 0.9806 | 0.9879 |

Selected `minmax` k=0 weights `{'bm25_default': 2.0, 'dense_arctic_m': 0.5, 'dense_bge_base': 3.0, 'dense_bge_large': 3.0, 'dense_bge_small': 0.5, 'dense_e5_base': 1.0}`.
Fit nDCG@10 0.8045  R@10 0.9104  R@100 0.9806. Dev nDCG@10 0.8174  R@10 0.9256  R@100 0.9917. All-train nDCG@10 0.8064  R@10 0.9127  R@100 0.9823.
dense_bge_base dev nDCG@10 0.7797.
Recall pool `rrf` k=20 weights `{'bm25_default': 1.0, 'dense_bge_base': 1.0, 'dense_bge_large': 1.0, 'dense_bge_small': 1.0}` fit R@pool 0.9884.
Fit union-of-top-100 recall 0.9898.
API keys present: OpenAI False, Anthropic True.

## test eval 1, 2026-12-17T15:09:24Z

- run: `fused_sel`
- note: Fit-selected minmax k=0 weights {'bm25_default': 2.0, 'dense_arctic_m': 0.5, 'dense_bge_base': 3.0, 'dense_bge_large': 3.0, 'dense_bge_small': 0.5, 'dense_e5_base': 1.0}. Fit nDCG@10 0.8045, dev nDCG@10 0.8174. fit grid beat the equal-weight RRF baseline by the pre-registered margin.
- nDCG@10: 0.768460
- Recall@10: 0.900889
- Recall@100: 0.970000
- vs dense_minilm (0.6451): +19.13% absolute +0.1234
- vs dense_bge_base (0.7416): +3.62% absolute +0.0268
- vs `dense_bge_base`: delta +0.0268, 95% CI [+0.0111, +0.0424], p 0.0012, W/T/L 55/215/30
- vs `dense_minilm`: delta +0.1234, 95% CI [+0.0949, +0.1523], p <0.0001, W/T/L 104/171/25
- vs `dense_bge_large` (already-saved run, not a new test look): delta +0.0224, 95% CI [+0.0045, +0.0411], p 0.0147, W/T/L 50/220/30

## API keys

OpenAI key is unset. Anthropic key is set, but every model ping returned HTTP 400 "credit balance is too low", so no LLM rerank was run and API spend is zero.

## cross-encoder (stopped before any score)

`python -m ir.max_ce train --model minilm-l12` loaded `cross-encoder/ms-marco-MiniLM-L-12-v2` and scored the dev pools in memory (21,296 fused pairs, then 12,100 bge-large pairs). It printed `steps/epoch 407` and was aborted before epoch 1 finished. No checkpoint was written, no dev nDCG was computed, and no cross-encoder test run was saved. Test evaluations of new runs: 1 (`fused_sel` only).

## test eval 2, 2026-12-17T15:55:19Z

- run: `llm_rerank_luna_k30_grade`
- note: Pointwise SciFact grades from gpt-6-luna reasoning effort none, prompt rerank-v1. Abstracts truncated to 250 words. Trained on 120 train queries (seed 42), graded depth 30. Grid (train nDCG@10): k30/grade 0.8139; k30/b75 0.8139; k30/b50 0.8139; k20/grade 0.8139; k20/b75 0.8139; k20/b50 0.8139. Selected k=30 mode=grade subset nDCG@10 0.8139 R@10 0.9250 vs fused_sel on the same subset 0.8159. Final score is the LLM grade with fusion-score ties, or a minmax blend (b75=0.75 LLM / 0.25 fusion, b50=0.50/0.50). Listwise was not run. Official fused_sel on this test pass is 0.768460.
- nDCG@10: 0.769984
- Recall@10: 0.903222
- Recall@100: 0.970000
- vs dense_minilm (0.6451): +19.36% absolute +0.1249
- vs dense_bge_base (0.7416): +3.82% absolute +0.0284
- vs `fused_sel`: delta +0.0015, 95% CI [-0.0156, +0.0183], p 0.8593, W/T/L 25/254/21
- vs `dense_minilm`: delta +0.1249, 95% CI [+0.0927, +0.1582], p <0.0001, W/T/L 109/160/31
- vs `dense_bge_base`: delta +0.0284, 95% CI [+0.0067, +0.0507], p 0.0121, W/T/L 59/201/40
