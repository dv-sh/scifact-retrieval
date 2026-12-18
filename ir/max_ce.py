"""In-domain cross-encoder reranking for SciFact.

Training and every hyperparameter (epoch, depth, score blend, max-sentence)
use the fit/dev split frozen by ``ir.max_fusion``. Test labels are read only
by ``score_test``, and only from ``python -m ir.max_ce test``.

Recipe, pre-registered before any test score:

- Start from an MS MARCO cross-encoder.
- Fit queries only. Positives are train qrels. Hard negatives are non-relevant
  documents in the fused train ranking, skipping the top 2 (the most likely
  unlabelled evidence). One random negative is included in every group.
- Loss is listwise softmax cross-entropy with label smoothing 0.1.
- Dev selects the epoch. The same dev set then selects depth, a z-score or
  rank blend with the first-stage score, the candidate pool, and whether
  max-sentence scoring of the top 40 documents helps.
- Near-equal dev scores prefer the simpler recipe only as a strict tie break.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from ir.max_common import (
    CACHE_DIR,
    FUSION_CONFIG_PATH,
    TOP_K,
    append_log,
    doc_text,
    fmt_metrics,
    load_ranking,
    load_scores,
    metrics_on,
    read_json,
    score_test,
    test_query_texts,
    train_bundle,
    write_json,
)
from ir.metrics import ndcg_at_k
from ir.runs import RUNS_DIR, gpu

MODELS_DIR = Path(__file__).parent / "models"
CE_CONFIG_PATH = CACHE_DIR / "max_ce_config.json"

SKIP_NONREL = 2
HARD_WINDOW = 20
N_HARD = 4
N_RAND = 1
N_NEG = N_HARD + N_RAND
LABEL_SMOOTHING = 0.1
SEED = 42
DEPTHS = (20, 50, 100, 200)
Z_ALPHAS = tuple(i / 10 for i in range(0, 11))
RRF_ALPHAS = (0.5, 0.75, 1.0)
RRF_K = 60
MAXSENT_DOCS = 100
# Abstracts longer than this are also shown to the cross-encoder as a middle
# window and a tail window. The model max is 512 tokens, and the long half of
# SciFact abstracts would otherwise hide the evidence sentence.
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

MODELS = {
    "minilm-l12": {
        "name": "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "lora": False,
        "lr": 2e-5,
        "batch_queries": 1,
        "grad_accum": 2,
        "epochs": 4,
        "infer_batch": 32,
        "run": "ce_ft_l12",
    },
    "minilm-l6": {
        "name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "lora": False,
        "lr": 2e-5,
        "batch_queries": 4,
        "grad_accum": 2,
        "epochs": 4,
        "infer_batch": 64,
        "run": "ce_ft_l6",
    },
    "bge-lora": {
        "name": "BAAI/bge-reranker-base",
        "lora": True,
        "lr": 1e-4,
        "batch_queries": 1,
        "grad_accum": 4,
        "epochs": 3,
        "infer_batch": 8,
        "run": "ce_ft_bge",
    },
}


def _self_check() -> None:
    head = ["a", "b", "c"]
    ce = {"a": 0.1, "b": 5.0, "c": 1.0}
    fu = {"a": 3.0, "b": 2.0, "c": 1.0}
    docs, _scores = z_order(head, ce, fu, 0.0)
    assert docs == ["a", "b", "c"], docs
    docs, _scores = z_order(head, ce, fu, 1.0)
    assert docs == ["b", "c", "a"], docs
    docs, _scores = rrf_order(head, ce, 1.0, 60)
    assert docs[0] == "b", docs
    docs, _scores = rrf_order(head, ce, 0.0, 60)
    assert docs == ["a", "b", "c"], docs
    print("max_ce self-check ok", flush=True)


def z_order(head: list[str], ce: dict[str, float], fusion: dict[str, float], alpha: float) -> tuple[list[str], list[float]]:
    ce_z = _z([ce[doc_id] for doc_id in head])
    fu_z = _z([fusion[doc_id] for doc_id in head])
    blended = [alpha * left + (1.0 - alpha) * right for left, right in zip(ce_z, fu_z)]
    order = sorted(range(len(head)), key=lambda index: -blended[index])
    return [head[index] for index in order], [blended[index] for index in order]


def rrf_order(head: list[str], ce: dict[str, float], alpha: float, k: int) -> tuple[list[str], list[float]]:
    ce_rank = {doc_id: rank for rank, doc_id in enumerate(sorted(head, key=lambda doc_id: -ce[doc_id]))}
    blended = []
    for rank, doc_id in enumerate(head):
        blended.append(alpha / (k + ce_rank[doc_id] + 1) + (1.0 - alpha) / (k + rank + 1))
    order = sorted(range(len(head)), key=lambda index: -blended[index])
    return [head[index] for index in order], [blended[index] for index in order]


def _z(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    var = sum((value - mean) ** 2 for value in values) / len(values)
    std = var ** 0.5
    if std < 1e-8:
        return [0.0] * len(values)
    return [(value - mean) / std for value in values]


def fusion_maps(run: dict[str, list[str]], scores: dict[str, list[float]], query_ids: list[str]) -> dict[str, dict[str, float]]:
    mapped = {}
    for qid in query_ids:
        docs = run[qid]
        values = scores[qid]
        mapped[qid] = {doc_id: float(values[index]) for index, doc_id in enumerate(docs) if index < len(values)}
    return mapped


def apply_ranking(
    pool_run: dict[str, list[str]],
    fusion: dict[str, dict[str, float]],
    ce_scores: dict[str, dict[str, float]],
    query_ids: list[str],
    depth: int,
    method: str,
    alpha: float,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    run: dict[str, list[str]] = {}
    out_scores: dict[str, list[float]] = {}
    for qid in query_ids:
        docs = pool_run[qid]
        head = docs[:depth]
        missing = [doc_id for doc_id in head if doc_id not in ce_scores[qid] or doc_id not in fusion[qid]]
        if missing:
            raise RuntimeError(f"{qid} is missing scores for {len(missing)} candidates")
        if method == "zscore":
            ordered, blended = z_order(head, ce_scores[qid], fusion[qid], alpha)
        elif method == "rrf":
            ordered, blended = rrf_order(head, ce_scores[qid], alpha, RRF_K)
        else:
            raise RuntimeError(method)
        if depth >= TOP_K:
            final_docs = ordered[:TOP_K]
            final_scores = blended[:TOP_K]
        else:
            tail = docs[depth:TOP_K]
            floor = min(blended) - 1.0 if blended else 0.0
            final_docs = (ordered + tail)[:TOP_K]
            final_scores = blended + [floor - index for index in range(1, len(tail) + 1)]
            final_scores = final_scores[:TOP_K]
        run[qid] = final_docs
        out_scores[qid] = [float(value) for value in final_scores]
    return run, out_scores


def grid_recipes(
    pool_name: str,
    epoch: int,
    pool_run: dict[str, list[str]],
    fusion: dict[str, dict[str, float]],
    ce_scores: dict[str, dict[str, float]],
    qrels: dict,
    query_ids: list[str],
    maxsent: bool = False,
) -> list[dict]:
    available = min(len(pool_run[qid]) for qid in query_ids)
    depths = [depth for depth in DEPTHS if depth <= available]
    if not depths:
        depths = [available]
    recipes = []
    for depth in depths:
        for alpha in Z_ALPHAS:
            run, _scores = apply_ranking(pool_run, fusion, ce_scores, query_ids, depth, "zscore", alpha)
            recipes.append(_recipe(pool_name, epoch, depth, "zscore", alpha, maxsent, metrics_on(run, qrels, query_ids)))
        for alpha in RRF_ALPHAS:
            run, _scores = apply_ranking(pool_run, fusion, ce_scores, query_ids, depth, "rrf", alpha)
            recipes.append(_recipe(pool_name, epoch, depth, "rrf", alpha, maxsent, metrics_on(run, qrels, query_ids)))
    return recipes


def _recipe(pool: str, epoch: int, depth: int, method: str, alpha: float, maxsent: bool, metrics: dict) -> dict:
    return {
        "pool": pool,
        "epoch": epoch,
        "depth": depth,
        "method": method,
        "alpha": alpha,
        "maxsent": maxsent,
        "dev": metrics,
    }


def recipe_key(recipe: dict) -> tuple:
    """Higher is better. Dev nDCG first; simplicity breaks exact ties."""
    return (
        recipe["dev"]["nDCG@10"],
        recipe["dev"]["Recall@10"],
        0 if recipe["maxsent"] else 1,
        1 if recipe["method"] == "zscore" and abs(recipe["alpha"] - 1.0) < 1e-9 else 0,
        -abs(recipe["alpha"] - 1.0),
        -recipe["depth"],
        -recipe["epoch"],
    )


def is_plain(recipe: dict) -> bool:
    return (not recipe["maxsent"]) and recipe["method"] == "zscore" and abs(recipe["alpha"] - 1.0) < 1e-9


def same_recipe(left: dict, right: dict) -> bool:
    fields = ("pool", "epoch", "depth", "method", "alpha", "maxsent", "checkpoint")
    return all(left.get(field) == right.get(field) for field in fields)


def pool_oracle(pool_run: dict[str, list[str]], qrels: dict, query_ids: list[str], depth: int) -> float:
    total = 0.0
    for qid in query_ids:
        docs = pool_run[qid][:depth]
        relevant = {doc_id for doc_id, grade in qrels[qid].items() if grade > 0}
        head = [doc_id for doc_id in docs if doc_id in relevant]
        tail = [doc_id for doc_id in docs if doc_id not in relevant]
        total += ndcg_at_k(head + tail, qrels[qid], 10)
    return total / len(query_ids)


def passage_views(doc: dict) -> list[str]:
    """Full abstract, plus middle and tail windows when the body is long."""
    title = (doc.get("title") or "").strip()
    body = (doc.get("text") or "").strip()
    full = f"{title} {body}".strip()
    if len(body) <= 1200:
        return [full]
    tail = f"{title} {body[-1200:]}".strip()
    mid_at = max(0, len(body) // 2 - 600)
    mid = f"{title} {body[mid_at : mid_at + 1200]}".strip()
    views: list[str] = []
    for text in (full, mid, tail):
        if text and text not in views:
            views.append(text)
    return views


def sentence_passages(doc: dict, limit: int = 8) -> list[str]:
    title = (doc.get("title") or "").strip()
    body = (doc.get("text") or "").strip()
    full = f"{title} {body}".strip()
    parts = [part.strip() for part in SENT_RE.split(body) if len(part.strip()) > 40]
    passages = [full]
    for part in parts[:limit]:
        passages.append(f"{title} {part}".strip())
    seen = set()
    unique = []
    for passage in passages:
        if passage and passage not in seen:
            seen.add(passage)
            unique.append(passage)
    return unique


def build_groups(bundle: dict, pool_run: dict[str, list[str]], texts: dict[str, str]) -> list[dict]:
    rng = random.Random(SEED)
    corpus_ids = list(texts)
    rng.shuffle(corpus_ids)
    groups = []
    short_hard = 0
    for qid in bundle["fit_ids"]:
        relevant = {doc_id for doc_id, grade in bundle["qrels"][qid].items() if grade > 0 and doc_id in texts}
        if not relevant:
            raise RuntimeError(f"fit query {qid} has no positive document in the corpus")
        ranked = [doc_id for doc_id in pool_run[qid] if doc_id in texts]
        nonrel = [doc_id for doc_id in ranked if doc_id not in relevant]
        hard = nonrel[SKIP_NONREL : SKIP_NONREL + HARD_WINDOW]
        if len(hard) < N_HARD:
            short_hard += 1
        banned = relevant | set(ranked[:TOP_K])
        rand = [doc_id for doc_id in corpus_ids if doc_id not in banned][:40]
        groups.append(
            {
                "qid": qid,
                "query": bundle["queries"][qid],
                "pos": sorted(relevant),
                "hard": hard,
                "rand": rand,
            }
        )
    print(
        f"training groups {len(groups)}  positives {sum(len(group['pos']) for group in groups)}  "
        f"queries with <{N_HARD} hard negatives {short_hard}",
        flush=True,
    )
    return groups


def sample_instances(
    groups: list[dict],
    rng: random.Random,
    corpus: dict,
    texts: dict[str, str],
) -> list[tuple[str, str, list[str]]]:
    instances = []
    for group in groups:
        for pos in group["pos"]:
            hard = [doc_id for doc_id in group["hard"] if doc_id != pos]
            rand = [doc_id for doc_id in group["rand"] if doc_id != pos]
            picked: list[str] = []
            if hard:
                picked.extend(rng.sample(hard, min(N_HARD, len(hard))))
            fill = [doc_id for doc_id in rand + hard if doc_id not in picked]
            rng.shuffle(fill)
            for doc_id in fill:
                if len(picked) >= N_NEG:
                    break
                picked.append(doc_id)
            while len(picked) < N_NEG:
                picked.append(picked[-1] if picked else pos)
            neg_texts = [texts[doc_id] for doc_id in picked[:N_NEG]]
            for view in passage_views(corpus[pos]):
                instances.append((group["query"], view, neg_texts))
    rng.shuffle(instances)
    return instances


def choose_max_length(tokenizer, texts: dict[str, str], queries: dict[str, str]) -> int:
    doc_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in texts.values()]
    query_lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in queries.values()]
    doc_lengths.sort()
    p99 = doc_lengths[min(len(doc_lengths) - 1, int(0.99 * len(doc_lengths)))]
    need = p99 + max(query_lengths) + 8
    if need <= 256:
        chosen = 256
    elif need <= 384:
        chosen = 384
    else:
        chosen = 512
    print(
        f"tokens doc p50 {doc_lengths[len(doc_lengths)//2]} p99 {p99} max {doc_lengths[-1]}  "
        f"query max {max(query_lengths)}  max_length {chosen}",
        flush=True,
    )
    return chosen


def _forward_logits(model, tokenizer, pairs: list[tuple[str, str]], max_length: int) -> list[float]:
    left = [query for query, _doc in pairs]
    right = [doc for _query, doc in pairs]
    encoded = tokenizer(
        left,
        right,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(**encoded).logits
    return logits.float().view(-1).detach().cpu().tolist()


def score_pairs(model, tokenizer, pairs: list[tuple[str, str]], max_length: int, batch_size: int) -> list[float]:
    model.eval()
    scores: list[float] = []
    batch = batch_size
    cursor = 0
    while cursor < len(pairs):
        step = min(batch, len(pairs) - cursor)
        try:
            scores.extend(_forward_logits(model, tokenizer, pairs[cursor : cursor + step], max_length))
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or step == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"score OOM, batch -> {batch}", flush=True)
            continue
        cursor += step
        if cursor % (batch * 20) < step:
            print(f"  scored {cursor}/{len(pairs)}", flush=True)
    if len(scores) != len(pairs):
        raise RuntimeError("score count diverged")
    return scores


def score_pool(
    model,
    tokenizer,
    queries: dict[str, str],
    texts: dict[str, str],
    pool_run: dict[str, list[str]],
    query_ids: list[str],
    depth: int,
    max_length: int,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    pairs = []
    index = []
    for qid in query_ids:
        for doc_id in pool_run[qid][:depth]:
            pairs.append((queries[qid], texts[doc_id]))
            index.append((qid, doc_id))
    print(f"scoring {len(pairs)} pairs", flush=True)
    values = score_pairs(model, tokenizer, pairs, max_length, batch_size)
    scored = {qid: {} for qid in query_ids}
    for (qid, doc_id), value in zip(index, values):
        scored[qid][doc_id] = float(value)
    return scored


def train_one_epoch(model, tokenizer, instances, optimizer, scheduler, max_length, batch_queries, grad_accum) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    seen = 0
    micro = 0
    for start in range(0, len(instances), batch_queries):
        batch = instances[start : start + batch_queries]
        left: list[str] = []
        right: list[str] = []
        for query, pos_text, neg_texts in batch:
            left.append(query)
            right.append(pos_text)
            for neg_text in neg_texts:
                left.append(query)
                right.append(neg_text)
        encoded = tokenizer(
            left,
            right,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(**encoded).logits
        logits = logits.float().view(len(batch), N_NEG + 1)
        target = torch.zeros(len(batch), dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, target, label_smoothing=LABEL_SMOOTHING)
        (loss / grad_accum).backward()
        total += float(loss.detach()) * len(batch)
        seen += len(batch)
        micro += 1
        if micro % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    if micro % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    return total / max(seen, 1)


def _load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "right"
    return tokenizer


def _load_base(name: str, lora: bool):
    from transformers import AutoModelForSequenceClassification

    dtype = torch.bfloat16 if lora else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype)
    model.config.use_cache = False
    if model.config.num_labels != 1:
        raise RuntimeError(f"{name} has num_labels={model.config.num_labels}, expected 1")
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model

        targets = [
            module_name
            for module_name, module in model.named_modules()
            if module_name.endswith("query") or module_name.endswith("value")
        ]
        # peft matches suffixes; pass the leaf names once.
        leafs = sorted({module_name.split(".")[-1] for module_name in targets})
        if not leafs:
            raise RuntimeError(f"no query/value modules found in {name}")
        head = "classifier" if any(name_ == "classifier" for name_, _module in model.named_modules()) else None
        if head is None:
            raise RuntimeError(f"no classifier head found in {name}")
        model = get_peft_model(
            model,
            LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=16,
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=leafs,
                modules_to_save=[head],
            ),
        )
        model.print_trainable_parameters()
    model.to("cuda")
    return model


def _load_checkpoint(spec: dict, checkpoint: str | None):
    from transformers import AutoModelForSequenceClassification

    if not checkpoint:
        model = _load_base(spec["name"], spec["lora"])
        tokenizer = _load_tokenizer(spec["name"])
        return model, tokenizer
    path = Path(checkpoint)
    tokenizer = _load_tokenizer(str(path))
    if spec["lora"]:
        from peft import PeftModel

        base = AutoModelForSequenceClassification.from_pretrained(spec["name"], torch_dtype=torch.bfloat16)
        base.config.use_cache = False
        model = PeftModel.from_pretrained(base, str(path))
        model.to("cuda")
    else:
        model = AutoModelForSequenceClassification.from_pretrained(str(path)).to("cuda")
        model.config.use_cache = False
    return model, tokenizer


def _save_model(model, tokenizer, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def _optimizer(model, lr: float):
    from torch.optim import AdamW

    decay, plain = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias"):
            plain.append(param)
        else:
            decay.append(param)
    return AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": plain, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def _pools(bundle: dict) -> dict[str, dict]:
    if not FUSION_CONFIG_PATH.exists():
        raise SystemExit("run `python -m ir.max_fusion tune` first")
    config = read_json(FUSION_CONFIG_PATH)
    if bundle["fit_ids"] != config["fit_ids"] or bundle["dev_ids"] != config["dev_ids"]:
        raise RuntimeError("train split does not match the frozen fusion split")
    train_pool = read_json(CACHE_DIR / "max_fusion_train_pool.json")
    pools = {"selected": train_pool["selected"]}
    recall = train_pool["recall_pool"]
    if recall["run"] != train_pool["selected"]["run"]:
        pools["recall_pool"] = recall
    pools["bge_large"] = {
        "run": load_ranking("dense_bge_large@train"),
        "scores": load_scores("dense_bge_large@train"),
    }
    for name, pool in pools.items():
        missing = [qid for qid in bundle["dev_ids"] if qid not in pool["run"]]
        if missing:
            raise RuntimeError(f"pool {name} is missing {len(missing)} dev queries")
    return pools


def _slice_pool(pool: dict, query_ids: list[str]) -> tuple[dict, dict]:
    run = {qid: pool["run"][qid] for qid in query_ids}
    scores = {qid: pool["scores"][qid] for qid in query_ids}
    return run, fusion_maps(run, scores, query_ids)


def _depth_cap(pool_run: dict[str, list[str]], query_ids: list[str]) -> int:
    return min(200, min(len(pool_run[qid]) for qid in query_ids))


def maxsent_scores(
    model,
    tokenizer,
    queries: dict[str, str],
    corpus: dict,
    texts: dict[str, str],
    ce_scores: dict[str, dict[str, float]],
    query_ids: list[str],
    max_length: int,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    """Max of the full-document logit and the best title+sentence logit, for the top 40."""
    pairs = []
    index = []
    for qid in query_ids:
        ranked = sorted(ce_scores[qid], key=lambda doc_id: -ce_scores[qid][doc_id])[:MAXSENT_DOCS]
        for doc_id in ranked:
            for passage in sentence_passages(corpus[doc_id])[1:]:
                pairs.append((queries[qid], passage))
                index.append((qid, doc_id))
    print(f"max-sentence passages {len(pairs)}", flush=True)
    if not pairs:
        return {qid: {} for qid in query_ids}
    values = score_pairs(model, tokenizer, pairs, max_length, batch_size)
    best: dict[str, dict[str, float]] = {qid: {} for qid in query_ids}
    for (qid, doc_id), value in zip(index, values):
        current = best[qid].get(doc_id, ce_scores[qid][doc_id])
        best[qid][doc_id] = max(current, float(value), ce_scores[qid][doc_id])
    return best


def _overlay(base: dict[str, dict[str, float]], extra: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    merged = {qid: dict(scores) for qid, scores in base.items()}
    for qid, scores in extra.items():
        merged[qid].update(scores)
    return merged


def _attach(recipe: dict, spec: dict, max_length: int, checkpoint: str | None) -> dict:
    full = dict(recipe)
    full.update(
        {
            "model_key": spec["run"],
            "base_model": spec["name"],
            "lora": spec["lora"],
            "max_length": max_length,
            "checkpoint": checkpoint,
            "model_spec": spec["key"] if "key" in spec else None,
        }
    )
    return full


def train(model_key: str) -> None:
    spec = dict(MODELS[model_key])
    spec["key"] = model_key
    bundle = train_bundle()
    pools = _pools(bundle)
    from ir.data import load_corpus

    corpus = load_corpus()
    texts = {doc_id: doc_text(doc) for doc_id, doc in corpus.items()}
    print(f"waiting to cache {spec['name']}", flush=True)
    _ensure_cached(spec["name"])
    tokenizer = _load_tokenizer(spec["name"])
    max_length = choose_max_length(tokenizer, texts, bundle["queries"])
    del tokenizer
    groups = build_groups(bundle, pools["selected"]["run"], texts)
    dev_ids = bundle["dev_ids"]
    qrels = bundle["qrels"]
    selected_run, selected_fusion = _slice_pool(pools["selected"], dev_ids)
    score_depth = _depth_cap(selected_run, dev_ids)
    fused_top = {qid: docs[:TOP_K] for qid, docs in selected_run.items()}
    fused_dev = metrics_on(fused_top, qrels, dev_ids)
    expected_dev = read_json(FUSION_CONFIG_PATH)["selected"]["dev"]["nDCG@10"]
    if abs(fused_dev["nDCG@10"] - expected_dev) > 1e-6:
        raise RuntimeError(
            f"fused dev nDCG {fused_dev['nDCG@10']:.6f} != frozen config {expected_dev:.6f}"
        )
    print(f"fused dev check {fmt_metrics(fused_dev)}", flush=True)
    print(
        f"dev oracle nDCG depth100 {pool_oracle(selected_run, qrels, dev_ids, min(100, score_depth)):.4f}  "
        f"depth{score_depth} {pool_oracle(selected_run, qrels, dev_ids, score_depth):.4f}",
        flush=True,
    )

    epoch_scores: dict[int, dict] = {}
    curve = []
    print("waiting for GPU lock", flush=True)
    with gpu():
        print("GPU lock acquired", flush=True)
        model = None
        try:
            model, tokenizer = _load_base(spec["name"], spec["lora"]), _load_tokenizer(spec["name"])
            # _load_base already moved the model. Tokenizer reload is cheap and matches the model.
            print(
                f"loaded {model_key}  allocated {torch.cuda.memory_allocated()/1024**3:.2f} GB",
                flush=True,
            )
            epoch_scores[0] = score_pool(
                model, tokenizer, bundle["queries"], texts, selected_run, dev_ids, score_depth, max_length, spec["infer_batch"]
            )
            bge_run, bge_fusion = _slice_pool(pools["bge_large"], dev_ids)
            bge_depth = _depth_cap(bge_run, dev_ids)
            bge_epoch0 = score_pool(
                model, tokenizer, bundle["queries"], texts, bge_run, dev_ids, bge_depth, max_length, spec["infer_batch"]
            )
            n_inst = sum(len(passage_views(corpus[doc_id])) for group in groups for doc_id in group["pos"])
            micro = math.ceil(n_inst / spec["batch_queries"])
            opt_per_epoch = math.ceil(micro / spec["grad_accum"])
            total_steps = opt_per_epoch * spec["epochs"]
            warmup = max(1, int(0.1 * opt_per_epoch))
            optimizer = _optimizer(model, spec["lr"])
            from transformers import get_linear_schedule_with_warmup

            scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
            print(
                f"steps/epoch {opt_per_epoch}  warmup {warmup}  total {total_steps}  lr {spec['lr']}",
                flush=True,
            )
            ckpt_dir = MODELS_DIR / f"ce_{model_key}"
            for epoch in range(1, spec["epochs"] + 1):
                rng = random.Random(SEED + epoch)
                instances = sample_instances(groups, rng, corpus, texts)
                loss = train_one_epoch(
                    model,
                    tokenizer,
                    instances,
                    optimizer,
                    scheduler,
                    max_length,
                    spec["batch_queries"],
                    spec["grad_accum"],
                )
                epoch_scores[epoch] = score_pool(
                    model,
                    tokenizer,
                    bundle["queries"],
                    texts,
                    selected_run,
                    dev_ids,
                    score_depth,
                    max_length,
                    spec["infer_batch"],
                )
                path = ckpt_dir / f"epoch_{epoch}"
                _save_model(model, tokenizer, path)
                plain = _plain_dev(epoch_scores[epoch], selected_run, selected_fusion, qrels, dev_ids)
                curve.append({"epoch": epoch, "loss": loss, "dev": plain, "checkpoint": str(path)})
                print(f"epoch {epoch} loss {loss:.4f}  plain-dev {fmt_metrics(plain)}", flush=True)
                torch.cuda.empty_cache()
            # Adam still owns the parameter tensors. Drop it before any second load.
            del optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()

            recipes = []
            for epoch, scores in epoch_scores.items():
                recipes.extend(grid_recipes("selected", epoch, selected_run, selected_fusion, scores, qrels, dev_ids))
            recipes.extend(grid_recipes("bge_large", 0, bge_run, bge_fusion, bge_epoch0, qrels, dev_ids))
            best = max(recipes, key=recipe_key)
            # Score the fine-tuned checkpoint on the other pools when it wins the fusion pool,
            # and always score it so a strong fine-tune is not stuck on one candidate set.
            best_ft_epoch = max(
                (recipe for recipe in recipes if recipe["pool"] == "selected" and recipe["epoch"] > 0),
                key=recipe_key,
                default=None,
            )
            extra_scored = {"bge_large": {0: bge_epoch0}}
            if best_ft_epoch is not None:
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                model, tokenizer = _load_epoch(spec, ckpt_dir, best_ft_epoch["epoch"])
                for pool_name in pools:
                    if pool_name == "selected":
                        continue
                    pool_run, pool_fusion = _slice_pool(pools[pool_name], dev_ids)
                    depth = _depth_cap(pool_run, dev_ids)
                    scored = score_pool(
                        model,
                        tokenizer,
                        bundle["queries"],
                        texts,
                        pool_run,
                        dev_ids,
                        depth,
                        max_length,
                        spec["infer_batch"],
                    )
                    extra_scored.setdefault(pool_name, {})[best_ft_epoch["epoch"]] = scored
                    recipes.extend(
                        grid_recipes(pool_name, best_ft_epoch["epoch"], pool_run, pool_fusion, scored, qrels, dev_ids)
                    )
            best = max(recipes, key=recipe_key)
            plain_best = max((recipe for recipe in recipes if is_plain(recipe)), key=recipe_key)

            # Max-sentence on the winning checkpoint. Sentence scores cover the top 40
            # full-document hits; every other candidate keeps its full-document logit.
            winning_epoch = best["epoch"]
            loaded_epoch = best_ft_epoch["epoch"] if best_ft_epoch is not None else spec["epochs"]
            if winning_epoch != loaded_epoch:
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                model, tokenizer = _load_epoch(spec, ckpt_dir, winning_epoch)
            win_pool_name = best["pool"]
            win_run, win_fusion = _slice_pool(pools[win_pool_name], dev_ids)
            if winning_epoch in epoch_scores and win_pool_name == "selected":
                base_scores = epoch_scores[winning_epoch]
            elif win_pool_name in extra_scored and winning_epoch in extra_scored[win_pool_name]:
                base_scores = extra_scored[win_pool_name][winning_epoch]
            else:
                base_scores = score_pool(
                    model,
                    tokenizer,
                    bundle["queries"],
                    texts,
                    win_run,
                    dev_ids,
                    _depth_cap(win_run, dev_ids),
                    max_length,
                    spec["infer_batch"],
                )
            hybrid_extra = maxsent_scores(
                model,
                tokenizer,
                bundle["queries"],
                corpus,
                texts,
                base_scores,
                dev_ids,
                max_length,
                spec["infer_batch"],
            )
            hybrid_scores = _overlay(base_scores, hybrid_extra)
            hybrid_recipes = grid_recipes(
                win_pool_name, winning_epoch, win_run, win_fusion, hybrid_scores, qrels, dev_ids, maxsent=True
            )
            # Only the depth already selected is a fair max-sentence comparison: the
            # sentence pass only rewrote the top 40 of that checkpoint's full-doc scores,
            # which were computed for the whole scored depth. Keep every depth; docs
            # outside the top 40 keep their full-document logit, so the grid is valid.
            hybrid_best = max(hybrid_recipes, key=recipe_key)
            if hybrid_best["dev"]["nDCG@10"] > best["dev"]["nDCG@10"]:
                best = hybrid_best
                # The hybrid scores replace the checkpoint's score cache used at test
                # only as a flag: test recomputes max-sentence itself.
            checkpoint = None if best["epoch"] == 0 else str(ckpt_dir / f"epoch_{best['epoch']}")
            plain_ckpt = None if plain_best["epoch"] == 0 else str(ckpt_dir / f"epoch_{plain_best['epoch']}")
            best = _attach(best, spec, max_length, checkpoint)
            plain_best = _attach(plain_best, spec, max_length, plain_ckpt)
            # Keep the hybrid score cache so a crash before test can be inspected.
            if best["maxsent"]:
                _dump_scores(ckpt_dir / "hybrid_dev.json", hybrid_scores)
            _dump_scores(ckpt_dir / "selected_dev_by_epoch.json", _pack_epochs(epoch_scores))
            record = {
                "curve": curve,
                "best": best,
                "plain": plain_best,
                "max_length": max_length,
                "score_depth": score_depth,
                "dev_oracle_100": pool_oracle(selected_run, qrels, dev_ids, min(100, score_depth)),
                "dev_oracle_pool": pool_oracle(selected_run, qrels, dev_ids, score_depth),
            }
            _update_config(model_key, record)
            _log_selection(model_key, record, recipes)
        finally:
            optimizer = None
            scheduler = None
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("GPU released", flush=True)


def _plain_dev(scores, pool_run, fusion, qrels, query_ids) -> dict:
    depth = min(100, _depth_cap(pool_run, query_ids))
    run, _out = apply_ranking(pool_run, fusion, scores, query_ids, depth, "zscore", 1.0)
    return metrics_on(run, qrels, query_ids)


def _load_epoch(spec: dict, ckpt_dir: Path, epoch: int):
    checkpoint = None if epoch == 0 else str(ckpt_dir / f"epoch_{epoch}")
    return _load_checkpoint(spec, checkpoint)


def _pack_epochs(epoch_scores: dict[int, dict]) -> dict:
    return {
        str(epoch): {qid: [[doc_id, value] for doc_id, value in scores.items()] for qid, scores in by_query.items()}
        for epoch, by_query in epoch_scores.items()
    }


def _dump_scores(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _update_config(model_key: str, record: dict) -> None:
    if CE_CONFIG_PATH.exists():
        config = read_json(CE_CONFIG_PATH)
        if config.get("tested"):
            raise RuntimeError("CE test already ran; refusing to change the selected recipe")
    else:
        config = {"tested": False, "models": {}}
    config.setdefault("models", {})[model_key] = {
        "curve": record["curve"],
        "best": record["best"],
        "plain": record["plain"],
        "max_length": record["max_length"],
        "dev_oracle_100": record["dev_oracle_100"],
        "dev_oracle_pool": record["dev_oracle_pool"],
    }
    previous = config.get("chosen")
    if previous is None or record["best"]["dev"]["nDCG@10"] > previous["dev"]["nDCG@10"]:
        config["chosen"] = record["best"]
        config["plain"] = record["plain"]
        config["chosen_model"] = model_key
    write_json(CE_CONFIG_PATH, config)
    print(
        f"selected {config['chosen_model']} dev {fmt_metrics(config['chosen']['dev'])}  "
        f"plain dev {fmt_metrics(config['plain']['dev'])}",
        flush=True,
    )


def _log_selection(model_key: str, record: dict, recipes: list[dict]) -> None:
    best = record["best"]
    plain = record["plain"]
    lines = [
        f"\n## cross-encoder selection `{model_key}` (dev only, no test)\n\n",
        f"Dev oracle of the fused pool @100 {record['dev_oracle_100']:.4f}, "
        f"@scored depth {record['dev_oracle_pool']:.4f}.\n\n",
        "Epoch curve is pure CE (alpha 1) at depth 100 on the fused pool.\n\n",
    ]
    for row in record["curve"]:
        lines.append(f"- epoch {row['epoch']} loss {row['loss']:.4f}  {fmt_metrics(row['dev'])}\n")
    zero = next((recipe for recipe in recipes if recipe["epoch"] == 0 and recipe["pool"] == "selected" and is_plain(recipe) and recipe["depth"] == 100), None)
    if zero:
        lines.append(f"- epoch 0 plain depth 100  {fmt_metrics(zero['dev'])}\n")
    lines.append(
        f"\nBest dev recipe: pool `{best['pool']}` epoch {best['epoch']} depth {best['depth']} "
        f"{best['method']} alpha {best['alpha']} maxsent {best['maxsent']}  {fmt_metrics(best['dev'])}.\n"
        f"Best plain CE: pool `{plain['pool']}` epoch {plain['epoch']} depth {plain['depth']}  "
        f"{fmt_metrics(plain['dev'])}.\n"
    )
    top = sorted(recipes, key=recipe_key, reverse=True)[:8]
    lines.append("\nTop dev recipes:\n\n| pool | epoch | depth | method | alpha | maxsent | nDCG@10 | R@10 | R@100 |\n")
    lines.append("| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |\n")
    for recipe in top:
        lines.append(
            f"| {recipe['pool']} | {recipe['epoch']} | {recipe['depth']} | {recipe['method']} | "
            f"{recipe['alpha']:.1f} | {recipe['maxsent']} | {recipe['dev']['nDCG@10']:.4f} | "
            f"{recipe['dev']['Recall@10']:.4f} | {recipe['dev']['Recall@100']:.4f} |\n"
        )
    append_log("".join(lines))


def _ensure_cached(name: str) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.file_download import are_symlinks_supported

    are_symlinks_supported()
    snapshot_download(name)


def test() -> None:
    if not CE_CONFIG_PATH.exists():
        raise SystemExit("run `python -m ir.max_ce train` first")
    config = read_json(CE_CONFIG_PATH)
    if config.get("tested"):
        raise SystemExit("cross-encoder test evaluation already recorded")
    if not (CACHE_DIR / "max_fusion_test_pool.json").exists():
        raise SystemExit("run `python -m ir.max_fusion test` first")
    chosen = config["chosen"]
    plain = config["plain"]
    recipes = [chosen]
    if not same_recipe(chosen, plain):
        recipes.append(plain)
    for recipe in recipes:
        run_name = _run_name(recipe, chosen)
        if (RUNS_DIR / f"{run_name}.json").exists():
            raise SystemExit(f"{run_name} already exists; refusing to score it again")
    queries = test_query_texts()
    from ir.data import load_corpus

    corpus = load_corpus()
    texts = {doc_id: doc_text(doc) for doc_id, doc in corpus.items()}
    qids = list(queries)
    pools = _test_pools(qids)
    produced = []
    print("waiting for GPU lock", flush=True)
    with gpu():
        print("GPU lock acquired", flush=True)
        holder = {"model": None, "tokenizer": None}
        loaded_key = None
        try:
            for recipe in recipes:
                spec = _spec_for_recipe(recipe)
                cache_key = (recipe.get("checkpoint"), spec["name"], recipe["lora"])
                if cache_key != loaded_key:
                    if holder["model"] is not None:
                        del holder["model"]
                        gc.collect()
                        torch.cuda.empty_cache()
                    holder["model"], holder["tokenizer"] = _load_checkpoint(spec, recipe.get("checkpoint"))
                    loaded_key = cache_key
                pool_run, fusion = pools[recipe["pool"]]
                depth = max(recipe["depth"], MAXSENT_DOCS if recipe["maxsent"] else recipe["depth"])
                ce_scores = score_pool(
                    holder["model"],
                    holder["tokenizer"],
                    queries,
                    texts,
                    pool_run,
                    qids,
                    max(depth, recipe["depth"]),
                    recipe["max_length"],
                    spec["infer_batch"],
                )
                if recipe["maxsent"]:
                    extra = maxsent_scores(
                        holder["model"],
                        holder["tokenizer"],
                        queries,
                        corpus,
                        texts,
                        ce_scores,
                        qids,
                        recipe["max_length"],
                        spec["infer_batch"],
                    )
                    ce_scores = _overlay(ce_scores, extra)
                run, scores = apply_ranking(
                    pool_run,
                    fusion,
                    ce_scores,
                    qids,
                    recipe["depth"],
                    recipe["method"],
                    recipe["alpha"],
                )
                produced.append((recipe, run, scores))
        finally:
            model = holder.get("model")
            del model
            holder["model"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("GPU released", flush=True)
    for recipe, run, scores in produced:
        note = (
            f"Dev-selected {recipe['base_model']} epoch {recipe['epoch']} "
            f"pool {recipe['pool']} depth {recipe['depth']} {recipe['method']} "
            f"alpha {recipe['alpha']} maxsent {recipe['maxsent']}. "
            f"Dev {fmt_metrics(recipe['dev'])}. "
            f"{'Final chosen recipe.' if recipe is chosen else 'Plain CE ablation, also selected on dev.'}"
        )
        score_test(_run_name(recipe, chosen), run, note, scores)
    config["tested"] = True
    write_json(CE_CONFIG_PATH, config)


def _run_name(recipe: dict, chosen: dict) -> str:
    base = recipe["model_key"]
    if same_recipe(recipe, chosen):
        return base
    return f"{base}_plain"


def _spec_for_recipe(recipe: dict) -> dict:
    for key, spec in MODELS.items():
        if spec["name"] == recipe["base_model"] and spec["run"] == recipe["model_key"]:
            found = dict(spec)
            found["key"] = key
            return found
    raise RuntimeError(f"no spec for {recipe['base_model']}")


def _test_pools(query_ids: list[str]) -> dict[str, tuple[dict, dict]]:
    payload = read_json(CACHE_DIR / "max_fusion_test_pool.json")
    pools = {}
    for name in ("selected", "recall_pool"):
        if name not in payload:
            continue
        run = payload[name]["run"]
        scores = payload[name]["scores"]
        missing = [qid for qid in query_ids if qid not in run]
        if missing:
            raise RuntimeError(f"test pool {name} missing {len(missing)} queries")
        sliced_run = {qid: run[qid] for qid in query_ids}
        pools[name] = (sliced_run, fusion_maps(sliced_run, {qid: scores[qid] for qid in query_ids}, query_ids))
    bge_run = load_ranking("dense_bge_large")
    bge_scores = load_scores("dense_bge_large")
    if bge_scores is None:
        raise RuntimeError("dense_bge_large test scores are missing")
    sliced = {qid: bge_run[qid] for qid in query_ids}
    pools["bge_large"] = (sliced, fusion_maps(sliced, {qid: bge_scores[qid] for qid in query_ids}, query_ids))
    return pools


def main() -> None:
    import faulthandler
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "test", "check"))
    parser.add_argument("--model", default="minilm-l12", choices=sorted(MODELS))
    args = parser.parse_args()
    crash_path = CACHE_DIR / "max_ce_crash.txt"
    crash_path.parent.mkdir(parents=True, exist_ok=True)
    crash_file = crash_path.open("w", encoding="utf-8")
    faulthandler.enable(crash_file)
    try:
        if args.command == "check":
            _self_check()
        elif args.command == "train":
            train(args.model)
        else:
            test()
    except Exception:
        crash_file.write(traceback.format_exc())
        crash_file.flush()
        raise
    finally:
        crash_file.close()


if __name__ == "__main__":
    main()
