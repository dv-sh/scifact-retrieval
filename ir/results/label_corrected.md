# Label-corrected nDCG@10

Generated 2026-12-17T15:59:11Z by `python -m ir.llm_judge`.

## Method

Judge: `gpt-6-luna`, reasoning effort `none`, prompt `judge-v1`. An abstract is counted as relevant only when the judge says supports or refutes. The prompt states that a contradiction of the claim is relevant.

Calibration is on the train split only: 50 known positive qrel documents, and 50 documents drawn from ranks 81–100 of `fused_sel@train` that are not in the train qrels. Those low-ranked documents are an unconfirmed negative sample. Some can be real unlabelled evidence, so the false-positive rate is an upper bound on mistakes and the precision is a lower bound.

On the test split, every document in the top 10 of `fused_sel`, `dense_minilm`, and the LLM rerank that is absent from the official qrels was judged once. The label-corrected qrels are the official grades plus grade 1 on each judge-positive unlabelled document. The same augmented qrels are used for all three runs. nDCG@10 is recomputed with the new ideal gain, so these numbers are not on the official scale. They are comparable to each other.

## Judge agreement (train)

- Known positives judged: 50/50. Judged relevant: 27. Recall 0.540.
- Low-ranked sample judged: 50/50. Judged relevant: 0. False-positive rate 0.000.
- Precision on this balanced-style sample: 1.000 (27 true positives / 27 judge-positive calls).

## Label-corrected test nDCG@10

Judge-positive documents added to the qrels: 172. Test pairs judged: 4236. Missing judgments: 0.

| run | official nDCG@10 | label-corrected nDCG@10 | delta |
| --- | ---: | ---: | ---: |
| fused_sel | 0.7685 | 0.7966 | +0.0282 |
| dense_minilm | 0.6451 | 0.6718 | +0.0268 |
| llm_rerank_luna_k30_grade | 0.7700 | 0.8357 | +0.0657 |

## Caveats

This is an estimate, not a replacement for the official BEIR qrels. The judge was not a human, and the low-ranked calibration sample was not annotated as non-relevant. LLM judges tend to prefer rankings produced by similar LLMs, so the corrected score of the LLM rerank can be biased upward relative to `fused_sel` and `dense_minilm`. Documents outside these three top-10 lists were not judged, so the augmented ideal gain is still incomplete. API spend recorded in `ir/cache/llm_spend.json` after this step: $1.1180. The key was read from `.env` and was not written here.
