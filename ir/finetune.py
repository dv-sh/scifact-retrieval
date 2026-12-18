"""Fine-tune SciFact bi-encoders with in-batch negatives and mined hard negatives.

Loss
----
``MultipleNegativesRankingLoss`` is InfoNCE over a batch of
``(query, positive, hard negative)`` triplets.

In-batch negatives: every other row in the batch is a negative. With batch size
B the batch holds B positives and B hard negatives, so each query is scored
against 2B documents and only its own positive is the correct one (2B - 1
negatives). Gradient accumulation is not used: micro-batches do not see each
other, so a larger physical batch is the only way to get more in-batch
negatives.

Hard negatives: before any fine-tuning, the frozen base model ranks the corpus.
For each train query we take its top 30, drop labelled positives, and skip the
next 3 non-positives. Those very top misses are often relevant abstracts SciFact
never labelled; using them as negatives teaches the wrong lesson. The next
document (the 4th non-positive in the top 30) is the hard negative. Each
labelled positive becomes one training row sharing that negative.

Data
----
Training uses only the SciFact train split. About 15% of train queries (seed 42)
are a dev set for choosing learning rate and epochs. Test qrels are loaded only
after that choice, and each selected model is scored on test once.

Runs
----
``python -m ir.finetune --dry-run``
``python -m ir.finetune --models minilm --sweep-only``
``python -m ir.finetune``
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from datasets import Dataset

from ir.data import load_corpus, load_qrels, load_queries
from ir.runs import gpu, list_runs, load_run, save_run, score

IR_DIR = Path(__file__).resolve().parent
MODELS_DIR = IR_DIR / "models"
CACHE_DIR = IR_DIR / "finetune_cache"
RESULTS_PATH = IR_DIR / "finetune_results.json"

SEED = 42
DEV_FRACTION = 0.15
MINE_TOP_K = 30
MINE_SKIP = 3
RETRIEVE_K = 100
WARMUP_RATIO = 0.1
LOSS_SCALE = 20.0
CACHE_VERSION = 1
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "

# Test labels stay untouched until a model has been selected on dev.
_TEST_EVAL_UNLOCKED = False


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_name: str
    run_ft: str
    run_base: str
    dense_aliases: tuple[str, ...]
    query_prompt: str | None
    max_seq_length: int
    train_batch_sizes: tuple[int, ...]
    encode_batch_size: int
    gradient_checkpointing: bool
    # (epochs, learning rate), smallest jobs first so a failure is cheap.
    grid: tuple[tuple[int, float], ...]


SPECS: dict[str, ModelSpec] = {
    "minilm": ModelSpec(
        key="minilm",
        hf_name="sentence-transformers/all-MiniLM-L6-v2",
        run_ft="ft_minilm",
        run_base="base_minilm",
        dense_aliases=("dense_minilm",),
        query_prompt=None,
        max_seq_length=256,
        train_batch_sizes=(64, 32, 16),
        encode_batch_size=128,
        gradient_checkpointing=False,
        grid=(
            (1, 2e-5),
            (1, 5e-5),
            (2, 2e-5),
            (2, 5e-5),
            (3, 2e-5),
            (3, 5e-5),
        ),
    ),
    "bge-small": ModelSpec(
        key="bge-small",
        hf_name="BAAI/bge-small-en-v1.5",
        run_ft="ft_bge-small",
        run_base="base_bge-small",
        dense_aliases=("dense_bge-small", "dense_bge_small"),
        query_prompt=BGE_QUERY_PROMPT,
        max_seq_length=512,
        train_batch_sizes=(32, 16, 8),
        encode_batch_size=64,
        gradient_checkpointing=False,
        # One epoch is already ~12 minutes at length 512 on this 4 GB GPU.
        # Learning rate is swept; epoch count is not, unlike the MiniLM run.
        grid=(
            (1, 2e-5),
            (1, 5e-5),
        ),
    ),
    "bge-base": ModelSpec(
        key="bge-base",
        hf_name="BAAI/bge-base-en-v1.5",
        run_ft="ft_bge-base",
        run_base="base_bge-base",
        dense_aliases=("dense_bge-base", "dense_bge_base"),
        query_prompt=BGE_QUERY_PROMPT,
        # Length 512 at this width does not fit a short run on 4 GB. 256 tokens
        # matches the MiniLM setup; 71% of abstracts are still truncated.
        max_seq_length=256,
        train_batch_sizes=(8, 4),
        encode_batch_size=32,
        gradient_checkpointing=True,
        grid=(
            (1, 2e-5),
            (1, 5e-5),
        ),
    ),
}


def doc_text(doc: dict) -> str:
    return f"{doc['title']} {doc['text']}".strip()


def split_train_queries(query_ids: list[str]) -> tuple[list[str], list[str]]:
    """Hold out ~15% of train queries. Sorted first so the split does not depend on dict order."""
    ids = sorted(query_ids)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    n_dev = max(1, round(len(ids) * DEV_FRACTION))
    dev = ids[:n_dev]
    fit = ids[n_dev:]
    return fit, dev


def positive_ids(qrels_q: dict[str, int], corpus_ids: set[str]) -> list[str]:
    return [doc_id for doc_id, grade in qrels_q.items() if grade > 0 and doc_id in corpus_ids]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def split_fingerprint(fit_ids: list[str], dev_ids: list[str]) -> str:
    blob = "\n".join(["fit", *sorted(fit_ids), "dev", *sorted(dev_ids)])
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def load_results() -> dict:
    results = read_json(RESULTS_PATH)
    results.setdefault("seed", SEED)
    results.setdefault("dev_fraction", DEV_FRACTION)
    results.setdefault("models", {})
    return results


def model_record(results: dict, key: str) -> dict:
    record = results["models"].setdefault(key, {"sweep": []})
    record.setdefault("sweep", [])
    return record


def config_id(epochs: int, lr: float) -> str:
    return f"e{epochs}_lr{lr:.0e}"


def metrics_payload(metrics: dict[str, float]) -> dict[str, float]:
    return {name: float(metrics[name]) for name in ("nDCG@10", "Recall@10", "Recall@100")}


def prepare_train() -> dict:
    corpus = {str(doc_id): doc for doc_id, doc in load_corpus().items()}
    queries = {str(qid): text for qid, text in load_queries("train").items()}
    qrels = {str(qid): {str(did): int(grade) for did, grade in rel.items()} for qid, rel in load_qrels("train").items()}
    missing = [qid for qid in qrels if qid not in queries]
    if missing:
        raise RuntimeError(f"{len(missing)} train qrels have no query text")
    fit_ids, dev_ids = split_train_queries(list(queries))
    if set(fit_ids) & set(dev_ids):
        raise RuntimeError("fit/dev split overlapped")
    if set(fit_ids) | set(dev_ids) != set(queries):
        raise RuntimeError("fit/dev split did not cover the train queries")
    texts = {doc_id: doc_text(doc) for doc_id, doc in corpus.items()}
    return {
        "corpus": corpus,
        "texts": texts,
        "doc_ids": list(texts),
        "queries": queries,
        "qrels": qrels,
        "fit_ids": fit_ids,
        "dev_ids": dev_ids,
    }


def subset(mapping: dict, keys: list[str]) -> dict:
    return {key: mapping[key] for key in keys}


def dry_run() -> None:
    data = prepare_train()
    corpus_ids = set(data["texts"])
    grades: dict[int, int] = {}
    missing_docs = 0
    n_pos = {"fit": 0, "dev": 0}
    groups = {"fit": set(data["fit_ids"]), "dev": set(data["dev_ids"])}
    for qid, rel in data["qrels"].items():
        for doc_id, grade in rel.items():
            grades[grade] = grades.get(grade, 0) + 1
            if grade > 0 and doc_id not in corpus_ids:
                missing_docs += 1
            elif grade > 0:
                for name, ids in groups.items():
                    if qid in ids:
                        n_pos[name] += 1
    lengths = sorted(len(text) for text in data["texts"].values())

    def pct(p: float) -> int:
        return lengths[min(len(lengths) - 1, int(p * (len(lengths) - 1)))]

    print(f"corpus={len(data['texts'])} train_queries={len(data['queries'])}")
    print(f"fit_queries={len(data['fit_ids'])} dev_queries={len(data['dev_ids'])}")
    print(f"positive_pairs fit={n_pos['fit']} dev={n_pos['dev']} missing_positive_docs={missing_docs}")
    print(f"grades={dict(sorted(grades.items()))}")
    print(f"doc_chars p50={pct(0.50)} p90={pct(0.90)} p99={pct(0.99)} max={lengths[-1]}")
    print(f"split={split_fingerprint(data['fit_ids'], data['dev_ids'])}")
    print("dry-run did not load the test split and did not use the GPU")


def load_model(spec: ModelSpec):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(spec.hf_name, device="cuda")
    print(
        f"loaded {spec.hf_name} prompts={dict(model.prompts)} "
        f"default_prompt={model.default_prompt_name!r} max_seq={model.max_seq_length}"
    )
    model.max_seq_length = spec.max_seq_length
    # Documents must not inherit a query instruction. Training prompts are explicit.
    model.default_prompt_name = None
    if spec.query_prompt:
        model.prompts["query"] = spec.query_prompt
        model.prompts["document"] = ""
    else:
        model.prompts["query"] = ""
        model.prompts["document"] = ""
    print(f"using max_seq_length={model.max_seq_length} query_prompt={spec.query_prompt!r}")
    return model


def free_cuda(*objects: object) -> None:
    for obj in objects:
        if obj is None:
            continue
        to_cpu = getattr(obj, "to", None)
        if callable(to_cpu):
            try:
                obj.to("cpu")
            except Exception:
                pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_texts(model, texts: list[str], batch_size: int, prompt: str | None) -> np.ndarray:
    batch = batch_size
    while True:
        try:
            kwargs = dict(
                batch_size=batch,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=len(texts) >= 1000,
            )
            if prompt is not None:
                kwargs["prompt"] = prompt
            vectors = model.encode(texts, **kwargs)
            return np.asarray(vectors, dtype=np.float32)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            print(f"encode OOM, retrying batch_size={batch}")
            torch.cuda.empty_cache()


def rank_embeddings(
    query_emb: np.ndarray,
    doc_emb: np.ndarray,
    query_ids: list[str],
    doc_ids: list[str],
    top_k: int,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Exact cosine. Embeddings are L2-normalised, so the dot product is cosine."""
    scores = query_emb @ doc_emb.T
    k = min(top_k, scores.shape[1])
    values, indices = torch.topk(torch.from_numpy(scores), k=k, dim=1, largest=True, sorted=True)
    indices = indices.numpy()
    values = values.numpy()
    run: dict[str, list[str]] = {}
    score_map: dict[str, list[float]] = {}
    for row, qid in enumerate(query_ids):
        chosen = indices[row]
        run[qid] = [doc_ids[int(j)] for j in chosen]
        score_map[qid] = [float(x) for x in values[row]]
    return run, score_map


def _doc_prompt(spec: ModelSpec) -> str | None:
    return "" if spec.query_prompt else None


def _query_prompt(spec: ModelSpec) -> str | None:
    return spec.query_prompt if spec.query_prompt else None


def encode_corpus(model, texts: dict[str, str], doc_ids: list[str], spec: ModelSpec) -> np.ndarray:
    model.eval()
    return encode_texts(model, [texts[doc_id] for doc_id in doc_ids], spec.encode_batch_size, _doc_prompt(spec))


def retrieve(
    model,
    queries: dict[str, str],
    texts: dict[str, str],
    doc_ids: list[str],
    spec: ModelSpec,
    top_k: int,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    doc_emb = encode_corpus(model, texts, doc_ids, spec)
    return rank_encoded_queries(model, queries, doc_emb, doc_ids, spec, top_k)


def rank_encoded_queries(
    model,
    queries: dict[str, str],
    doc_emb: np.ndarray,
    doc_ids: list[str],
    spec: ModelSpec,
    top_k: int,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    qids = list(queries)
    query_emb = encode_texts(model, [queries[qid] for qid in qids], spec.encode_batch_size, _query_prompt(spec))
    return rank_embeddings(query_emb, doc_emb, qids, doc_ids, top_k)


def mine_from_ranking(
    ranked: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    doc_ids: list[str],
) -> tuple[dict[str, str], dict[str, int]]:
    """Pick the first non-positive after skipping the top MINE_SKIP non-positives in the top MINE_TOP_K."""
    corpus = set(doc_ids)
    hard: dict[str, str] = {}
    stats = {"from_top30": 0, "extended_past_top30": 0, "random_fallback": 0}
    rng = random.Random(SEED)
    for qid in sorted(ranked):
        positives = set(positive_ids(qrels[qid], corpus))
        top = ranked[qid]
        window = top[:MINE_TOP_K]
        non_pos = [doc_id for doc_id in window if doc_id not in positives]
        pool = non_pos[MINE_SKIP:]
        if pool:
            hard[qid] = pool[0]
            stats["from_top30"] += 1
            continue
        deeper = [doc_id for doc_id in top[MINE_TOP_K:] if doc_id not in positives]
        if deeper:
            hard[qid] = deeper[0]
            stats["extended_past_top30"] += 1
            continue
        banned = positives | set(non_pos)
        choices = [doc_id for doc_id in doc_ids if doc_id not in banned]
        hard[qid] = rng.choice(choices)
        stats["random_fallback"] += 1
    return hard, stats


def cache_path(spec: ModelSpec, fingerprint: str) -> Path:
    prompt_tag = "bgeprompt" if spec.query_prompt else "noprompt"
    name = (
        f"hardneg_{spec.key}_{prompt_tag}_k{MINE_TOP_K}_skip{MINE_SKIP}"
        f"_len{spec.max_seq_length}_{fingerprint}_v{CACHE_VERSION}.json"
    )
    return CACHE_DIR / name


def mine_hard_negatives(spec: ModelSpec, data: dict) -> dict:
    fingerprint = split_fingerprint(data["fit_ids"], data["dev_ids"])
    path = cache_path(spec, fingerprint)
    cached = read_json(path)
    if cached.get("hard_negatives") and cached.get("base_dev"):
        print(f"reusing hard-negative cache {path.name}")
        return cached

    dev_qrels = subset(data["qrels"], data["dev_ids"])
    print(f"waiting for GPU lock to mine negatives with {spec.key}")
    with gpu():
        print(f"GPU lock acquired, mining {spec.key}")
        torch.cuda.reset_peak_memory_stats()
        model = load_model(spec)
        try:
            # Top 100 so dev Recall@100 is real, and so a rare empty top-30 pool can step one rank further.
            run, _scores = retrieve(
                model, data["queries"], data["texts"], data["doc_ids"], spec, top_k=RETRIEVE_K
            )
            peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        finally:
            free_cuda(model)
            del model
    hard, stats = mine_from_ranking(run, data["qrels"], data["doc_ids"])
    base_dev = metrics_payload(score(run, dev_qrels))
    payload = {
        "version": CACHE_VERSION,
        "model": spec.hf_name,
        "fingerprint": fingerprint,
        "hard_negatives": hard,
        "stats": stats,
        "base_dev": base_dev,
        "mine_peak_vram_mb": round(peak_mb, 1),
    }
    write_json(path, payload)
    print(f"mined {spec.key}: {stats} base_dev_nDCG@10={base_dev['nDCG@10']:.4f}")
    return payload


def build_triplets(
    query_ids: list[str],
    data: dict,
    hard_negatives: dict[str, str],
) -> tuple[list[str], list[str], list[str]]:
    corpus_ids = set(data["texts"])
    anchors: list[str] = []
    positives: list[str] = []
    negatives: list[str] = []
    skipped = 0
    for qid in query_ids:
        pos_ids = positive_ids(data["qrels"][qid], corpus_ids)
        neg_id = hard_negatives.get(qid)
        if not pos_ids or neg_id is None or neg_id not in data["texts"] or neg_id in pos_ids:
            skipped += 1
            continue
        neg_text = data["texts"][neg_id]
        for pos_id in pos_ids:
            anchors.append(data["queries"][qid])
            positives.append(data["texts"][pos_id])
            negatives.append(neg_text)
    if skipped:
        print(f"skipped {skipped} queries while building triplets")
    if not anchors:
        raise RuntimeError("no training triplets")
    return anchors, positives, negatives


def training_prompts(spec: ModelSpec) -> dict[str, str] | None:
    if not spec.query_prompt:
        return None
    # Empty document prompts block fallback to a default query instruction.
    return {"anchor": spec.query_prompt, "positive": "", "negative": ""}


def fit_one(
    spec: ModelSpec,
    anchors: list[str],
    positives: list[str],
    negatives: list[str],
    epochs: int,
    lr: float,
    batch_size: int,
    output_dir: Path,
) -> dict:
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    from sentence_transformers.sentence_transformer.training_args import BatchSamplers

    dataset = Dataset.from_dict({"anchor": anchors, "positive": positives, "negative": negatives})
    if dataset.column_names != ["anchor", "positive", "negative"]:
        raise RuntimeError(f"unexpected column order {dataset.column_names}")

    use_bf16 = bool(torch.cuda.is_bf16_supported())
    output_dir.mkdir(parents=True, exist_ok=True)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=WARMUP_RATIO,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=not use_bf16,
        activation_checkpointing=spec.gradient_checkpointing,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        seed=SEED,
        data_seed=SEED,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts=training_prompts(spec),
        lr_scheduler_type="linear",
        remove_unused_columns=False,
    )
    print(
        f"train {spec.key} epochs={epochs} lr={lr:.0e} batch={batch_size} "
        f"pairs={len(anchors)} precision={'bf16' if use_bf16 else 'fp16'} "
        f"checkpointing={spec.gradient_checkpointing}"
    )
    torch.cuda.reset_peak_memory_stats()
    model = load_model(spec)
    loss = MultipleNegativesRankingLoss(model, scale=LOSS_SCALE)
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
    )
    started = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - started
    losses = [float(row["loss"]) for row in trainer.state.log_history if "loss" in row]
    if losses and not np.isfinite(losses[-1]):
        raise RuntimeError(f"non-finite training loss {losses[-1]}")
    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    # Drop optimizer state before the eval encode. The trainer is the owner of that state.
    del trainer
    del loss
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model": model,
        "seconds": seconds,
        "losses": losses,
        "peak_vram_mb": round(peak_mb, 1),
        "precision": "bf16" if use_bf16 else "fp16",
        "batch_size": batch_size,
    }


def train_and_score_dev(
    spec: ModelSpec,
    data: dict,
    hard_negatives: dict[str, str],
    epochs: int,
    lr: float,
    save_dir: Path,
) -> dict:
    anchors, positives, negatives = build_triplets(data["fit_ids"], data, hard_negatives)
    dev_queries = subset(data["queries"], data["dev_ids"])
    dev_qrels = subset(data["qrels"], data["dev_ids"])
    print(f"waiting for GPU lock to train {spec.key} {config_id(epochs, lr)}")
    last_error: Exception | None = None
    for batch_size in spec.train_batch_sizes:
        try:
            with gpu():
                print("GPU lock acquired")
                model = None
                try:
                    trained = fit_one(
                        spec, anchors, positives, negatives, epochs, lr, batch_size, save_dir / "trainer"
                    )
                    model = trained.pop("model")
                    dev_run, _dev_scores = retrieve(
                        model, dev_queries, data["texts"], data["doc_ids"], spec, RETRIEVE_K
                    )
                    model.save(str(save_dir), create_model_card=False)
                finally:
                    # Free the card before releasing the lock, so the next job can use the GPU.
                    free_cuda(model)
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            dev_metrics = metrics_payload(score(dev_run, dev_qrels))
            trained["dev"] = dev_metrics
            trained["epochs"] = epochs
            trained["lr"] = lr
            trained["pairs"] = len(anchors)
            trained["loss_first"] = trained["losses"][0] if trained["losses"] else None
            trained["loss_last"] = trained["losses"][-1] if trained["losses"] else None
            del trained["losses"]
            print(
                f"dev {spec.key} {config_id(epochs, lr)} nDCG@10={dev_metrics['nDCG@10']:.4f} "
                f"R@10={dev_metrics['Recall@10']:.4f} R@100={dev_metrics['Recall@100']:.4f} "
                f"train_s={trained['seconds']:.1f} peak_mb={trained['peak_vram_mb']}"
            )
            return trained
        except torch.cuda.OutOfMemoryError as exc:
            last_error = exc
            print(f"OOM at batch {batch_size} for {spec.key} {config_id(epochs, lr)}")
            shutil.rmtree(save_dir, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"out of memory for every batch size of {spec.key}") from last_error


def select_config(sweep: list[dict]) -> dict:
    if not sweep:
        raise RuntimeError("empty sweep")

    def sort_key(row: dict) -> tuple[float, int, float]:
        # Best dev nDCG, then the shorter / smaller-step run when scores tie.
        return (row["dev"]["nDCG@10"], -int(row["epochs"]), -float(row["lr"]))

    return max(sweep, key=sort_key)


def candidate_dir(spec: ModelSpec, epochs: int, lr: float) -> Path:
    return MODELS_DIR / "_candidates" / spec.key / config_id(epochs, lr)


def sweep_model(spec: ModelSpec, data: dict, mined: dict, results: dict) -> dict:
    record = model_record(results, spec.key)
    record["hf_name"] = spec.hf_name
    record["max_seq_length"] = spec.max_seq_length
    record["query_prompt"] = spec.query_prompt
    record["base_dev"] = mined["base_dev"]
    record["mine_stats"] = mined["stats"]
    record["split"] = {
        "fingerprint": split_fingerprint(data["fit_ids"], data["dev_ids"]),
        "n_fit": len(data["fit_ids"]),
        "n_dev": len(data["dev_ids"]),
        "fit_ids": data["fit_ids"],
        "dev_ids": data["dev_ids"],
    }
    done = {row["config"] for row in record["sweep"]}
    for epochs, lr in spec.grid:
        cid = config_id(epochs, lr)
        if cid in done:
            print(f"skip finished sweep point {spec.key} {cid}")
            continue
        save_dir = candidate_dir(spec, epochs, lr)
        if save_dir.exists():
            shutil.rmtree(save_dir)
        row = train_and_score_dev(spec, data, mined["hard_negatives"], epochs, lr, save_dir)
        row["config"] = cid
        record["sweep"].append(row)
        write_json(RESULTS_PATH, results)
        done.add(cid)
    chosen = select_config(record["sweep"])
    record["selected"] = {
        "config": chosen["config"],
        "epochs": chosen["epochs"],
        "lr": chosen["lr"],
        "batch_size": chosen["batch_size"],
        "precision": chosen["precision"],
        "dev": chosen["dev"],
        "sweep_train_seconds": chosen["seconds"],
        "trained_on": "train_minus_dev",
        "checkpoint": str(candidate_dir(spec, int(chosen["epochs"]), float(chosen["lr"]))),
    }
    write_json(RESULTS_PATH, results)
    # Keep the selected sweep checkpoint until the final retrain has its own test run.
    keep = Path(record["selected"]["checkpoint"])
    parent = keep.parent
    if parent.exists():
        for path in parent.iterdir():
            if path.resolve() != keep.resolve():
                shutil.rmtree(path, ignore_errors=True)
    print(
        f"selected {spec.key} {chosen['config']} dev_nDCG@10={chosen['dev']['nDCG@10']:.4f} "
        f"(base dev {mined['base_dev']['nDCG@10']:.4f})"
    )
    return chosen


def save_ranking(name: str, run: dict[str, list[str]], scores_map: dict[str, list[float]] | None) -> None:
    existing = set(list_runs())
    if name in existing:
        print(f"run {name} already exists, leaving it untouched")
        return
    save_run(name, run, scores=scores_map)
    print(f"saved run {name}")


def base_already_published(spec: ModelSpec) -> str | None:
    existing = set(list_runs())
    for alias in spec.dense_aliases:
        if alias in existing:
            return alias
    return None


def ranking_overlap(saved: dict[str, list[str]], fresh: dict[str, list[str]], k: int = 10) -> float:
    hits = []
    for qid, docs in saved.items():
        overlap = len(set(docs[:k]) & set(fresh.get(qid, [])[:k])) / float(k)
        hits.append(overlap)
    return float(sum(hits) / len(hits)) if hits else 0.0


def query_texts_for(wanted: set[str]) -> dict[str, str]:
    """Query strings for known ids. Does not open a qrels split."""
    from datasets import load_dataset

    rows = load_dataset("BeIR/scifact", "queries")["queries"]
    return {str(row["_id"]): row["text"] for row in rows if str(row["_id"]) in wanted}


def verify_minilm_retrieval(spec: ModelSpec) -> None:
    """Compare exact-cosine MiniLM to the saved dense_minilm ranking. Does not read qrel grades."""
    if "dense_minilm" not in set(list_runs()):
        print("dense_minilm run is absent, skipping retrieval check")
        return
    results = load_results()
    if results.get("minilm_top10_overlap") is not None:
        print(f"minilm top-10 overlap already recorded: {results['minilm_top10_overlap']:.3f}")
        return
    saved = load_run("dense_minilm")
    queries = query_texts_for(set(saved))
    corpus = {str(doc_id): doc for doc_id, doc in load_corpus().items()}
    texts = {doc_id: doc_text(doc) for doc_id, doc in corpus.items()}
    doc_ids = list(texts)
    print("waiting for GPU lock to check MiniLM retrieval against dense_minilm")
    with gpu():
        print("GPU lock acquired for MiniLM retrieval check")
        model = load_model(spec)
        try:
            fresh, _scores = retrieve(model, queries, texts, doc_ids, spec, RETRIEVE_K)
        finally:
            free_cuda(model)
            del model
    overlap = ranking_overlap(saved, fresh, k=10)
    results = load_results()
    results["minilm_top10_overlap"] = overlap
    write_json(RESULTS_PATH, results)
    print(f"exact-cosine MiniLM mean top-10 overlap with dense_minilm: {overlap:.3f}")
    if overlap < 0.8:
        raise RuntimeError(
            f"MiniLM retrieval overlap {overlap:.3f} is too low to trust the shared encode path. "
            "Fix retrieval before fine-tuning."
        )


def load_model_from_dir(spec: ModelSpec, model_dir: Path):
    """Load a checkpoint and re-apply the prompt / length settings used in training."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_dir), device="cuda")
    model.max_seq_length = spec.max_seq_length
    model.default_prompt_name = None
    if spec.query_prompt:
        model.prompts["query"] = spec.query_prompt
        model.prompts["document"] = ""
    return model


def train_final(spec: ModelSpec, data: dict, mined: dict, chosen: dict, results: dict) -> Path:
    record = model_record(results, spec.key)
    final_dir = MODELS_DIR / spec.run_ft
    if record.get("final_train", {}).get("trained_on") == "full_train" and final_dir.exists():
        print(f"final checkpoint already trained: {final_dir}")
        return final_dir
    anchors, positives, negatives = build_triplets(list(data["queries"]), data, mined["hard_negatives"])
    epochs = int(chosen["epochs"])
    lr = float(chosen["lr"])
    # Prefer the batch that actually fit during the sweep.
    batches = (int(chosen["batch_size"]),) + tuple(b for b in spec.train_batch_sizes if b != int(chosen["batch_size"]))
    work = MODELS_DIR / "_work" / spec.key
    if work.exists():
        shutil.rmtree(work)
    print(f"waiting for GPU lock to retrain {spec.key} on the full train split")
    last_error: Exception | None = None
    for batch_size in batches:
        try:
            with gpu():
                print("GPU lock acquired")
                model = None
                try:
                    trained = fit_one(spec, anchors, positives, negatives, epochs, lr, batch_size, work)
                    model = trained.pop("model")
                    if final_dir.exists():
                        shutil.rmtree(final_dir)
                    model.save(str(final_dir), create_model_card=False)
                finally:
                    free_cuda(model)
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            record["final_train"] = {
                "trained_on": "full_train",
                "epochs": epochs,
                "lr": lr,
                "batch_size": trained["batch_size"],
                "precision": trained["precision"],
                "seconds": trained["seconds"],
                "peak_vram_mb": trained["peak_vram_mb"],
                "pairs": len(anchors),
                "loss_first": trained["losses"][0] if trained["losses"] else None,
                "loss_last": trained["losses"][-1] if trained["losses"] else None,
                "checkpoint": str(final_dir),
            }
            write_json(RESULTS_PATH, results)
            shutil.rmtree(work, ignore_errors=True)
            print(f"retrained {spec.key} on full train in {trained['seconds']:.1f}s")
            return final_dir
        except torch.cuda.OutOfMemoryError as exc:
            last_error = exc
            print(f"OOM retraining {spec.key} at batch {batch_size}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError(f"final retrain OOM for {spec.key}") from last_error


def score_once(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    if not _TEST_EVAL_UNLOCKED:
        raise RuntimeError("test scoring is locked until hyperparameters are selected")
    return metrics_payload(score(run, qrels))


def _rank_both_splits(
    model,
    spec: ModelSpec,
    data: dict,
    test_queries: dict[str, str],
) -> tuple[tuple[dict, dict], tuple[dict, dict]]:
    """One corpus encode, then test queries and train queries."""
    doc_emb = encode_corpus(model, data["texts"], data["doc_ids"], spec)
    test_ranked = rank_encoded_queries(model, test_queries, doc_emb, data["doc_ids"], spec, RETRIEVE_K)
    train_ranked = rank_encoded_queries(model, data["queries"], doc_emb, data["doc_ids"], spec, RETRIEVE_K)
    return test_ranked, train_ranked


def publish_model(spec: ModelSpec, data: dict, results: dict, model_dir: Path, trained_on: str) -> None:
    """Score test once. Rankings are written before metrics so a crash cannot invite a silent rerun."""
    global _TEST_EVAL_UNLOCKED
    record = model_record(results, spec.key)
    final = record.setdefault("final", {})
    if final.get("test") and final.get("runs_saved"):
        print(f"test metrics for {spec.key} already recorded, not recomputing")
        return

    _TEST_EVAL_UNLOCKED = True
    test_queries = load_queries("test")
    test_qrels = load_qrels("test")
    train_qrels = data["qrels"]

    published_base = base_already_published(spec)
    if published_base and not final.get("base_test"):
        # A previous run already saved this base model. Score that file; do not write a second copy.
        print(f"{spec.key} base run already published as {published_base}, not writing {spec.run_base}")
        final["base_run_name"] = published_base
        final["base_test"] = score_once(load_run(published_base), test_qrels)
        write_json(RESULTS_PATH, results)
    elif not published_base and not final.get("base_test"):
        print(f"waiting for GPU lock to encode the frozen {spec.key} base model")
        with gpu():
            print("GPU lock acquired")
            model = load_model(spec)
            try:
                (base_test_run, base_test_scores), (base_train_run, base_train_scores) = _rank_both_splits(
                    model, spec, data, test_queries
                )
            finally:
                free_cuda(model)
                del model
        save_ranking(spec.run_base, base_test_run, base_test_scores)
        save_ranking(f"{spec.run_base}@train", base_train_run, base_train_scores)
        final["base_run_name"] = spec.run_base
        final["base_test"] = score_once(load_run(spec.run_base), test_qrels)
        final["base_train"] = metrics_payload(score(load_run(f"{spec.run_base}@train"), train_qrels))
        write_json(RESULTS_PATH, results)

    ft_test_name = spec.run_ft
    ft_train_name = f"{spec.run_ft}@train"
    have_runs = ft_test_name in set(list_runs()) and ft_train_name in set(list_runs())
    if not have_runs:
        print(f"waiting for GPU lock to encode fine-tuned {spec.key}")
        with gpu():
            print("GPU lock acquired")
            model = load_model_from_dir(spec, model_dir)
            try:
                (ft_test_run, ft_test_scores), (ft_train_run, ft_train_scores) = _rank_both_splits(
                    model, spec, data, test_queries
                )
            finally:
                free_cuda(model)
                del model
        save_ranking(ft_test_name, ft_test_run, ft_test_scores)
        save_ranking(ft_train_name, ft_train_run, ft_train_scores)
    # Score the files on disk so the table matches the saved runs.
    final["test"] = score_once(load_run(ft_test_name), test_qrels)
    final["train"] = metrics_payload(score(load_run(ft_train_name), train_qrels))
    final["trained_on"] = trained_on
    final["runs_saved"] = True
    final["checkpoint"] = str(model_dir)
    write_json(RESULTS_PATH, results)
    print(
        f"TEST {spec.run_ft} nDCG@10={final['test']['nDCG@10']:.4f} "
        f"R@10={final['test']['Recall@10']:.4f} R@100={final['test']['Recall@100']:.4f}"
    )


def run_model(spec: ModelSpec, sweep_only: bool) -> None:
    data = prepare_train()
    results = load_results()
    if spec.key == "minilm":
        verify_minilm_retrieval(spec)
        results = load_results()
    mined = mine_hard_negatives(spec, data)
    chosen = sweep_model(spec, data, mined, results)
    if sweep_only:
        print(f"sweep only, stopping before test eval for {spec.key}")
        return
    results = load_results()
    final_dir = train_final(spec, data, mined, chosen, results)
    publish_model(spec, data, results, final_dir, trained_on="full_train")
    devbest = Path(model_record(results, spec.key)["selected"]["checkpoint"])
    if devbest.exists() and devbest.resolve() != final_dir.resolve():
        shutil.rmtree(devbest, ignore_errors=True)


def print_summary() -> None:
    results = load_results()
    print("\nmodel  base_test_nDCG  ft_test_nDCG  ft_R@10  ft_R@100  dev_nDCG  final_train_s  config")
    for key, record in results.get("models", {}).items():
        selected = record.get("selected") or {}
        final = record.get("final") or {}
        dev = (selected.get("dev") or {}).get("nDCG@10")
        test = (final.get("test") or {}).get("nDCG@10")
        base = (final.get("base_test") or record.get("base_dev") or {}).get("nDCG@10")
        r10 = (final.get("test") or {}).get("Recall@10")
        r100 = (final.get("test") or {}).get("Recall@100")
        seconds = (record.get("final_train") or {}).get("seconds")
        config = selected.get("config")
        def fmt(value: float | None) -> str:
            return f"{value:.4f}" if isinstance(value, float) else "  -   "
        print(
            f"{key:<10}{fmt(base):>14}{fmt(test):>13}{fmt(r10):>10}{fmt(r100):>10}"
            f"{fmt(dev):>10}{seconds if seconds is not None else '-':>15}  {config}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SciFact bi-encoders with hard negatives.")
    parser.add_argument("--models", nargs="+", default=["minilm", "bge-small", "bge-base"], choices=sorted(SPECS))
    parser.add_argument("--dry-run", action="store_true", help="Load the train split, print counts, and exit.")
    parser.add_argument(
        "--sweep-only",
        action="store_true",
        help="Choose hyperparameters on the dev split and do not read test qrels.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        dry_run()
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for key in args.models:
        run_model(SPECS[key], sweep_only=args.sweep_only)
    print(f"elapsed_min={(time.perf_counter() - started) / 60:.1f}")
    print_summary()


if __name__ == "__main__":
    main()
