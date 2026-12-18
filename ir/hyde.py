"""Hypothetical document embeddings (HyDE) for SciFact.

A SciFact query is a one-sentence scientific claim. A corpus document is a paper
abstract: a title plus a few hundred words of background, method, and result.
Dense encoders put both in one vector space, but the two kinds of text are not
written the same way, so the claim vector often sits away from the abstracts
that actually discuss it. That is the query–document asymmetry HyDE targets.

For each claim we ask a small instruction model to write a short hypothetical
abstract that supports or refutes the claim, embed that abstract as a passage,
and search with a normalized mix of the real claim vector and the hypothetical
one:

    q' = normalize(alpha * q + (1 - alpha) * mean(h_i))

q and each h_i are L2-normalized encoder outputs, so alpha interpolates
directions rather than magnitudes. This run uses one greedy sample, so the mean
is that single vector. Retrieval is exact cosine over the whole corpus.

HyDE hurts when the draft abstract invents entities, methods, or numbers that
are not in the real papers. The vector is then pulled toward a neighborhood
the corpus does not occupy, and recall drops. A larger alpha keeps the claim's
own wording in the query and limits that damage. Alpha is chosen on a fixed
200-query train subset; the test set is scored once.

Run from the repo root:  python -m ir.hyde
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

# Set before torch / huggingface allocate or warn.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from ir.data import load_corpus, load_qrels, load_queries
from ir.runs import gpu, load_run, save_run, score

CACHE = Path(__file__).parent / "cache"
ROOT = Path(__file__).resolve().parents[1]

GENERATORS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
)
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-base-en-v1.5"
BGE_QUERY = "Represent this sentence for searching relevant passages: "
E5_QUERY = "query: "
E5_PASSAGE = "passage: "

# Below this, 500 queries at ~100 tokens would spend most of the time budget
# inside generation, so we fall back to the smaller model.
MIN_PROBE_TOKENS_PER_SEC = 18.0
MAX_NEW_TOKENS = 100
TOP_K = 100
TRAIN_SUBSET_N = 200
TRAIN_SUBSET_SEED = 0
SWEEP_ALPHAS = (0.0, 0.3, 0.5, 0.7)
PROMPT_TAG = "v1"

SYSTEM_PROMPT = (
    "You write hypothetical PubMed-style abstracts. "
    "Given a claim, write an abstract that supports or refutes it. "
    "About 80 words. Keep the claim's technical terms and abbreviations as written. "
    "Output only the abstract, with no title, heading, or markdown."
)
USER_TEMPLATE = "Claim: {query}"

_PREAMBLE_STARTS = (
    "sure,",
    "sure.",
    "here is",
    "here's",
    "certainly,",
    "certainly.",
    "of course",
)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model_name.split("/")[-1].lower()).strip("-")


def doc_text(doc: dict) -> str:
    """Same title-plus-abstract string the MiniLM baseline indexes."""
    return f"{doc['title']} {doc['text']}".strip()


def by_int(ids):
    return sorted(ids, key=lambda x: int(x))


def text_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def release_cuda(model) -> None:
    """Drop the model and return cached GPU blocks before leaving the lock."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_abstract(text: str) -> str:
    """Drop a chat preamble or an 'Abstract' heading. The body is kept as generated."""
    text = text.replace("**", "").strip()
    if not text:
        return text
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    first = lines[0].lstrip("#").strip()
    low = first.lower()
    if low in {"abstract", "abstract:"} or low.startswith("abstract:"):
        rest = first.split(":", 1)[1].strip() if ":" in first else ""
        lines = ([rest] if rest else []) + lines[1:]
    elif any(low.startswith(prefix) for prefix in _PREAMBLE_STARTS):
        lines = lines[1:]
    else:
        lines[0] = first
    return "\n".join(line for line in lines if line).strip()


def fixed_train_ids(train_queries: dict[str, str], n: int = TRAIN_SUBSET_N) -> list[str]:
    """A fixed 200-query slice of train. Seeded once and then read back."""
    path = CACHE / "hyde_train200_ids.json"
    if path.exists():
        saved = read_json(path)
        ids = saved["ids"]
        if len(ids) != n or any(i not in train_queries for i in ids):
            raise SystemExit(f"{path} does not match the current train queries")
        return ids
    if len(train_queries) < n:
        raise SystemExit(f"train has {len(train_queries)} queries, need {n}")
    rng = random.Random(TRAIN_SUBSET_SEED)
    picked = rng.sample(by_int(train_queries), n)
    ids = by_int(picked)
    write_json(
        path,
        {
            "seed": TRAIN_SUBSET_SEED,
            "n": n,
            "method": "random.Random(seed).sample(sorted by int id), then sort by int id",
            "ids": ids,
        },
    )
    return ids


def split_queries(split: str, limit: int = 0) -> dict[str, str]:
    if split in {"train", "train200"}:
        queries = load_queries("train")
        if split == "train200":
            ids = fixed_train_ids(queries)
            queries = {i: queries[i] for i in ids}
    elif split == "test":
        queries = load_queries("test")
    else:
        raise SystemExit(f"unknown split {split}")
    if limit:
        keep = by_int(queries)[:limit]
        queries = {i: queries[i] for i in keep}
    return queries


def generation_path(model_name: str, split: str) -> Path:
    return CACHE / f"hyde_{slug(model_name)}_{split}.json"


def empty_generation_state(model_name: str, split: str) -> dict:
    return {
        "model": model_name,
        "split": split,
        "prompt_tag": PROMPT_TAG,
        "system": SYSTEM_PROMPT,
        "user_template": USER_TEMPLATE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "generations": {},
        "new_tokens": {},
        "generate_seconds": 0.0,
        "load_seconds": 0.0,
        "batch_size": None,
        "empty_replaced": 0,
    }


def load_generation_state(model_name: str, split: str) -> dict:
    path = generation_path(model_name, split)
    if not path.exists():
        state = empty_generation_state(model_name, split)
    else:
        state = read_json(path)
        if state.get("model") != model_name or state.get("prompt_tag") != PROMPT_TAG:
            print(f"ignoring {path.name}: model or prompt tag does not match", flush=True)
            state = empty_generation_state(model_name, split)
        if state.get("system") != SYSTEM_PROMPT or state.get("user_template") != USER_TEMPLATE:
            print(f"ignoring {path.name}: prompt text does not match", flush=True)
            state = empty_generation_state(model_name, split)
    if split == "train":
        # Reuse hypothetical abstracts already written for the 200-query subset.
        prior = generation_path(model_name, "train200")
        if prior.exists():
            old = read_json(prior)
            if old.get("model") == model_name and old.get("prompt_tag") == PROMPT_TAG:
                for qid, text in old.get("generations", {}).items():
                    state["generations"].setdefault(qid, text)
                for qid, n in old.get("new_tokens", {}).items():
                    state["new_tokens"].setdefault(qid, n)
    return state


def render_prompts(tokenizer, queries: list[str]) -> list[str]:
    prompts = []
    for query in queries:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(query=query)},
        ]
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return prompts


def load_generator_cpu(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    eos = model.generation_config.eos_token_id
    model.generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos,
        use_cache=True,
    )
    return tokenizer, model


def generate_batch(model, tokenizer, prompts: list[str]) -> tuple[list[str], list[int], float]:
    """Greedy decode with left padding so the batch shares one prompt width."""
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False)
    if encoded["input_ids"].shape[1] > 2048:
        raise RuntimeError("HyDE prompt exceeded 2048 tokens")
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        sequences = model.generate(**encoded, max_new_tokens=MAX_NEW_TOKENS)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    continuation = sequences[:, prompt_width:]
    pad_id = tokenizer.pad_token_id
    texts: list[str] = []
    counts: list[int] = []
    for row in continuation:
        ids = row.tolist()
        while ids and ids[-1] == pad_id:
            ids.pop()
        counts.append(len(ids))
        texts.append(clean_abstract(tokenizer.decode(ids, skip_special_tokens=True)))
    return texts, counts, seconds


def probe_model(model_name: str) -> dict:
    """Speed and left-padding check. Writes ir/cache/hyde_probe_<model>.json."""
    queries = split_queries("train200")
    sample_ids = by_int(queries)[:8]
    sample = [queries[i] for i in sample_ids]
    result = {
        "model": model_name,
        "ok": False,
        "batch_size": 4,
        "n_queries": len(sample),
        "max_new_tokens": MAX_NEW_TOKENS,
    }
    print(f"loading {model_name} on CPU", flush=True)
    tokenizer, model = load_generator_cpu(model_name)
    print("waiting for GPU lock", flush=True)
    try:
        with gpu():
            print("GPU lock acquired", flush=True)
            free, total = torch.cuda.mem_get_info()
            result["free_gb_before"] = free / 1024**3
            result["total_gb"] = total / 1024**3
            try:
                model.to("cuda")
                allocated = torch.cuda.memory_allocated() / 1024**3
                result["allocated_gb"] = allocated
                print(f"on GPU, allocated {allocated:.2f} GB, free before load {result['free_gb_before']:.2f} GB", flush=True)
                prompts = render_prompts(tokenizer, sample)
                batch_size = 4
                timed_texts: list[str] = []
                n_tokens = 0
                seconds = 0.0
                start = 0
                while start < len(prompts):
                    try:
                        batch_texts, batch_counts, batch_seconds = generate_batch(
                            model, tokenizer, prompts[start : start + batch_size]
                        )
                    except torch.cuda.OutOfMemoryError:
                        if batch_size == 1:
                            raise
                        batch_size = 1
                        torch.cuda.empty_cache()
                        print("probe OOM, retrying at batch size 1", flush=True)
                        continue
                    timed_texts.extend(batch_texts)
                    n_tokens += sum(batch_counts)
                    seconds += batch_seconds
                    start += batch_size
                solo, _, _ = generate_batch(model, tokenizer, [prompts[0]])
                consistent = solo[0] == timed_texts[0]
                result["batch_size"] = batch_size
                result.update(
                    ok=True,
                    tokens=n_tokens,
                    generate_seconds=seconds,
                    tokens_per_second=(n_tokens / seconds) if seconds else 0.0,
                    batch_consistent=consistent,
                    examples=[
                        {"query_id": qid, "query": query, "hypothetical": text}
                        for qid, query, text in zip(sample_ids, sample, timed_texts)
                    ],
                )
                print(
                    f"probe {n_tokens} tokens in {seconds:.1f}s "
                    f"({result['tokens_per_second']:.1f} tok/s), "
                    f"left-padding consistent={consistent}",
                    flush=True,
                )
                if not consistent:
                    print("solo:", solo[0][:300], flush=True)
                    print("batched:", timed_texts[0][:300], flush=True)
            except torch.cuda.OutOfMemoryError as exc:
                result["error"] = f"OOM: {exc}"
                print(result["error"], flush=True)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                result["error"] = f"OOM: {exc}"
                print(result["error"], flush=True)
            finally:
                release_cuda(model)
    finally:
        write_json(CACHE / f"hyde_probe_{slug(model_name)}.json", result)
    if not result["ok"]:
        sys.exit(2)
    return result


def choose_generator() -> dict:
    path = CACHE / "hyde_generator.json"
    if path.exists():
        choice = read_json(path)
        print(f"using generator {choice['model']}", flush=True)
        return choice
    notes = []
    chosen = None
    for name in GENERATORS:
        print(f"\n=== probing {name} ===", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "ir.hyde", "probe", "--model", name],
            cwd=str(ROOT),
        )
        probe_path = CACHE / f"hyde_probe_{slug(name)}.json"
        if not probe_path.exists():
            notes.append(f"{name}: probe exit {proc.returncode}, no result file")
            continue
        info = read_json(probe_path)
        if not info.get("ok"):
            notes.append(f"{name}: {info.get('error', 'failed')}")
            continue
        tok_s = float(info["tokens_per_second"])
        if tok_s < MIN_PROBE_TOKENS_PER_SEC and name != GENERATORS[-1]:
            notes.append(
                f"{name}: {tok_s:.1f} tok/s is under {MIN_PROBE_TOKENS_PER_SEC:.0f}; trying the smaller model"
            )
            continue
        if tok_s < MIN_PROBE_TOKENS_PER_SEC:
            notes.append(f"{name}: {tok_s:.1f} tok/s is the fallback, kept anyway")
        chosen = info
        break
    if chosen is None:
        raise SystemExit("No HyDE generator could be loaded.\n" + "\n".join(notes))
    if not chosen.get("batch_consistent", False):
        batch_size = 1
    elif "1.5B" in chosen["model"]:
        batch_size = 4
    else:
        batch_size = 8
    choice = {
        "model": chosen["model"],
        "tokens_per_second_probe": chosen["tokens_per_second"],
        "batch_consistent": chosen["batch_consistent"],
        "batch_size": batch_size,
        "allocated_gb": chosen.get("allocated_gb"),
        "free_gb_before": chosen.get("free_gb_before"),
        "notes": notes,
    }
    write_json(path, choice)
    print(f"chose {choice['model']} batch {batch_size}", flush=True)
    for note in notes:
        print("note:", note, flush=True)
    return choice


def generate_split(split: str, limit: int = 0) -> dict:
    """One GPU-lock acquisition for this split. Cached queries are not regenerated."""
    choice = choose_generator()
    model_name = choice["model"]
    queries = split_queries(split, limit=limit)
    qids = by_int(queries)
    state = load_generation_state(model_name, split)
    pending = [qid for qid in qids if not state["generations"].get(qid)]
    path = generation_path(model_name, split)
    if not pending:
        print(f"generation cache hit {path.name} ({len(qids)} queries)", flush=True)
        return state
    print(f"generating {len(pending)}/{len(qids)} for {split} with {model_name}", flush=True)
    print(f"loading {model_name} on CPU", flush=True)
    load_start = time.perf_counter()
    tokenizer, model = load_generator_cpu(model_name)
    load_seconds = time.perf_counter() - load_start
    state["load_seconds"] = float(state.get("load_seconds") or 0.0) + load_seconds
    batch_size = int(choice["batch_size"])
    print("waiting for GPU lock", flush=True)
    with gpu():
        print("GPU lock acquired", flush=True)
        try:
            model.to("cuda")
            done = len(qids) - len(pending)
            index = 0
            while index < len(pending):
                batch_ids = pending[index : index + batch_size]
                prompts = render_prompts(tokenizer, [queries[qid] for qid in batch_ids])
                try:
                    texts, token_counts, seconds = generate_batch(model, tokenizer, prompts)
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()
                    print(f"OOM, reducing batch size to {batch_size}", flush=True)
                    continue
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower() or batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    torch.cuda.empty_cache()
                    print(f"OOM, reducing batch size to {batch_size}", flush=True)
                    continue
                for qid, text, query, n_new in zip(
                    batch_ids, texts, [queries[i] for i in batch_ids], token_counts
                ):
                    if not text.strip():
                        text = query
                        state["empty_replaced"] = int(state.get("empty_replaced") or 0) + 1
                    state["generations"][qid] = text
                    state["new_tokens"][qid] = n_new
                state["generate_seconds"] = float(state.get("generate_seconds") or 0.0) + seconds
                state["batch_size"] = batch_size
                state["new_token_total"] = int(state.get("new_token_total") or 0) + sum(token_counts)
                index += len(batch_ids)
                done += len(batch_ids)
                rate = (sum(token_counts) / seconds) if seconds else 0.0
                print(
                    f"generated {done}/{len(qids)}  last batch {rate:.1f} tok/s  "
                    f"cumulative {state['generate_seconds']:.0f}s",
                    flush=True,
                )
                write_json(path, state)
        finally:
            release_cuda(model)
    print(f"wrote {path}", flush=True)
    return state


def discover_other_embedder() -> str:
    """Best non-MiniLM dense model recorded by another agent, else BGE."""
    if not CACHE.exists():
        return BGE
    found: list[tuple[float, str]] = []
    for path in CACHE.glob("*.json"):
        if path.name.startswith("hyde_"):
            continue
        try:
            payload = read_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        found.extend(_models_in(payload))
    found = [(score_value, name) for score_value, name in found if "minilm" not in name.lower()]
    if not found:
        return BGE
    found.sort(key=lambda item: item[0], reverse=True)
    print(f"other embedder candidates: {found[:5]}", flush=True)
    return found[0][1]


def _metric(obj, keys=("nDCG@10", "ndcg@10", "ndcg")) -> float | None:
    if not isinstance(obj, dict):
        return None
    for key in keys:
        if isinstance(obj.get(key), (int, float)):
            return float(obj[key])
    return None


def _models_in(obj) -> list[tuple[float, str]]:
    """Pair a model name with its train/dev nDCG when that score sits beside it.

    Test scores are ignored here so the second embedder is not chosen on the test set.
    """
    found: list[tuple[float, str]] = []
    if isinstance(obj, dict):
        score_value = None
        for bucket in ("train", "dev", "validation"):
            score_value = _metric(obj.get(bucket))
            if score_value is not None:
                break
        if score_value is None:
            # A bare metric on this object counts only when it is not under a test key.
            # Nested test dicts are skipped by the bucket preference above.
            if "test" not in obj:
                score_value = _metric(obj)
        if score_value is not None:
            for key in ("model", "model_name", "embedder", "encoder", "dense_model"):
                value = obj.get(key)
                if isinstance(value, str) and ("/" in value or value.endswith((".pt", ".bin"))):
                    found.append((score_value, value))
        for value in obj.values():
            found.extend(_models_in(value))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(_models_in(value))
    return found


def embedder_tag(model_name: str) -> str:
    low = model_name.lower()
    if "minilm" in low:
        return "minilm"
    if "bge" in low:
        return "bge"
    if "e5" in low:
        return "e5"
    cleaned = re.sub(r"[^a-z0-9]+", "", model_name.split("/")[-1].lower())
    return cleaned[:20] or "other"


def resolve_prompts(model, model_name: str) -> tuple[str | None, str | None]:
    """Query instruction for the raw claim; passage prompt for abstracts and HyDE text.

    MiniLM is encoded with no instruction so alpha=1 matches the dense baseline.
    BGE gets its query instruction only on the raw claim. Hypothetical abstracts
    and corpus abstracts are passages.
    """
    configured = getattr(model, "prompts", None) or {}
    low = model_name.lower()
    query_prompt = None
    passage_prompt = None
    if "minilm" in low:
        query_prompt, passage_prompt = None, None
    elif "query" in configured and configured["query"]:
        query_prompt = configured["query"]
    elif "bge" in low:
        query_prompt = BGE_QUERY
    elif "e5" in low:
        query_prompt = E5_QUERY

    if "minilm" in low:
        passage_prompt = None
    elif "e5" in low and not any(key in configured for key in ("document", "passage", "corpus")):
        passage_prompt = E5_PASSAGE
    else:
        for key in ("document", "passage", "corpus"):
            if key in configured and configured[key]:
                passage_prompt = configured[key]
                break
    if passage_prompt is None and getattr(model, "default_prompt_name", None):
        # Plain encode() would apply the default instruction. Force a bare passage.
        passage_prompt = ""
    return query_prompt, passage_prompt


def embedder_specs() -> list[dict]:
    path = CACHE / "hyde_embedders.json"
    if path.exists():
        return read_json(path)["embedders"]
    other = discover_other_embedder()
    if embedder_tag(other) == "minilm":
        other = BGE
    specs = [
        {"name": MINILM, "tag": "minilm"},
        {"name": other, "tag": embedder_tag(other)},
    ]
    # Tags must be unique run-name suffixes.
    if specs[1]["tag"] == "minilm":
        specs[1]["tag"] = "other"
    write_json(path, {"embedders": specs})
    return specs


def _encode(model, texts: list[str], prompt: str | None, batch_size: int) -> np.ndarray:
    kwargs = dict(
        batch_size=batch_size,
        show_progress_bar=len(texts) > 64,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    if prompt is not None:
        kwargs["prompt"] = prompt
    vectors = np.asarray(model.encode(texts, **kwargs), dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if not np.isfinite(vectors).all():
        raise RuntimeError("encoder returned a non-finite value")
    return vectors


def _npz_path(tag: str, kind: str, split: str | None) -> Path:
    if split is None:
        return CACHE / f"hyde_emb_{tag}_{kind}.npz"
    return CACHE / f"hyde_emb_{tag}_{kind}_{split}.npz"


def _load_npz(path: Path, expect_hash: str, model_name: str, prompt: str | None):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as handle:
        meta = json.loads(str(handle["meta"]))
        if meta.get("hash") != expect_hash or meta.get("model") != model_name:
            return None
        if meta.get("prompt") != (prompt or ""):
            return None
        ids = [str(x) for x in handle["ids"].tolist()]
        vectors = handle["emb"].astype(np.float32)
    return ids, vectors


def _save_npz(path: Path, ids: list[str], vectors: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")
    np.savez_compressed(
        tmp,
        ids=np.asarray(ids),
        emb=np.asarray(vectors, dtype=np.float32),
        meta=np.asarray(json.dumps(meta)),
    )
    tmp.replace(path)


def embed_split(spec: dict, split: str, queries: dict[str, str], hyde_texts: dict[str, str]):
    """Encode corpus, claims, and hypothetical abstracts. One GPU lock if not cached."""
    from sentence_transformers import SentenceTransformer

    qids = by_int(queries)
    missing = [qid for qid in qids if qid not in hyde_texts or not hyde_texts[qid]]
    if missing:
        raise SystemExit(f"missing hypothetical abstracts for {len(missing)} queries")
    corpus = load_corpus()
    doc_ids = by_int(corpus)
    doc_texts = [doc_text(corpus[doc_id]) for doc_id in doc_ids]
    claim_texts = [queries[qid] for qid in qids]
    abstract_texts = [hyde_texts[qid] for qid in qids]

    print(f"loading embedder {spec['name']} on CPU", flush=True)
    model = SentenceTransformer(spec["name"], device="cpu")
    query_prompt, passage_prompt = resolve_prompts(model, spec["name"])
    print(
        f"{spec['tag']} query prompt={query_prompt!r} passage prompt={passage_prompt!r}",
        flush=True,
    )
    spec = dict(spec)
    spec["query_prompt"] = query_prompt
    spec["passage_prompt"] = passage_prompt

    doc_hit = _load_npz(_npz_path(spec["tag"], "corpus", None), text_hash(doc_texts), spec["name"], passage_prompt)
    query_hit = _load_npz(
        _npz_path(spec["tag"], "query", split), text_hash(claim_texts), spec["name"], query_prompt
    )
    hyde_hit = _load_npz(
        _npz_path(spec["tag"], "hyde", split), text_hash(abstract_texts), spec["name"], passage_prompt
    )
    if doc_hit and query_hit and hyde_hit:
        del model
        print(f"embedding cache hit for {spec['tag']} {split}", flush=True)
        return spec, doc_hit[0], doc_hit[1], qids, query_hit[1], hyde_hit[1]

    batch_size = 64 if spec["tag"] == "minilm" else 32
    print("waiting for GPU lock", flush=True)
    with gpu():
        print("GPU lock acquired", flush=True)
        try:
            model.to("cuda")
            if doc_hit is None:
                print(f"encoding corpus with {spec['tag']}", flush=True)
                doc_vecs = _encode(model, doc_texts, passage_prompt, batch_size)
                _save_npz(
                    _npz_path(spec["tag"], "corpus", None),
                    doc_ids,
                    doc_vecs,
                    {"model": spec["name"], "prompt": passage_prompt or "", "hash": text_hash(doc_texts)},
                )
            else:
                doc_ids, doc_vecs = doc_hit
            if query_hit is None:
                query_vecs = _encode(model, claim_texts, query_prompt, batch_size)
                _save_npz(
                    _npz_path(spec["tag"], "query", split),
                    qids,
                    query_vecs,
                    {"model": spec["name"], "prompt": query_prompt or "", "hash": text_hash(claim_texts)},
                )
            else:
                query_vecs = query_hit[1]
            if hyde_hit is None:
                hyde_vecs = _encode(model, abstract_texts, passage_prompt, batch_size)
                _save_npz(
                    _npz_path(spec["tag"], "hyde", split),
                    qids,
                    hyde_vecs,
                    {"model": spec["name"], "prompt": passage_prompt or "", "hash": text_hash(abstract_texts)},
                )
            else:
                hyde_vecs = hyde_hit[1]
        finally:
            release_cuda(model)
    return spec, doc_ids, doc_vecs, qids, query_vecs, hyde_vecs


def query_vectors(q_vecs: np.ndarray, hyde_vecs: np.ndarray, alpha: float) -> np.ndarray:
    """normalize(alpha * q + (1 - alpha) * mean(hyde samples)).

    hyde_vecs is (n_queries, dim) for the one greedy sample. It is passed
    through a length-1 sample axis so the mean is explicit.
    """
    samples = hyde_vecs[None, ...]
    hyde_mean = samples.mean(axis=0)
    mixed = alpha * q_vecs + (1.0 - alpha) * hyde_mean
    norms = np.linalg.norm(mixed, axis=1, keepdims=True)
    return (mixed / np.maximum(norms, 1e-12)).astype(np.float32)


def cosine_run(
    q_vecs: np.ndarray,
    doc_vecs: np.ndarray,
    qids: list[str],
    doc_ids: list[str],
    k: int = TOP_K,
) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    """Exact cosine. Both sides are L2-normalized, so cosine is the dot product.

    Ties break toward the smaller document id so the ranking is deterministic.
    """
    if q_vecs.shape[0] != len(qids) or doc_vecs.shape[0] != len(doc_ids):
        raise RuntimeError("embedding rows do not match ids")
    scores = q_vecs @ doc_vecs.T
    k = min(k, scores.shape[1])
    part = np.argpartition(scores, -k, axis=1)[:, -k:]
    run: dict[str, list[str]] = {}
    run_scores: dict[str, list[float]] = {}
    for row, qid in enumerate(qids):
        candidates = part[row]
        order = sorted(candidates.tolist(), key=lambda index: (-float(scores[row, index]), doc_ids[index]))
        top = order[:k]
        run[qid] = [doc_ids[index] for index in top]
        run_scores[qid] = [float(scores[row, index]) for index in top]
    return run, run_scores


def score_ids(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], qids: list[str]) -> dict[str, float]:
    subset = {qid: qrels[qid] for qid in qids}
    return score(run, subset)


def rankings_for_alphas(q_vecs, hyde_vecs, doc_vecs, qids, doc_ids, alphas) -> dict[str, dict]:
    out = {}
    for alpha in alphas:
        vectors = query_vectors(q_vecs, hyde_vecs, alpha)
        run, run_scores = cosine_run(vectors, doc_vecs, qids, doc_ids)
        out[f"{alpha:.1f}"] = {"run": run, "scores": run_scores}
    return out


def sweep(limit: int = 0, save: bool = True) -> dict:
    """Pick alpha on the train subset for each embedder. Does not read the test set."""
    generator = choose_generator()
    state = load_generation_state(generator["model"], "train200")
    queries = split_queries("train200", limit=limit)
    qids = by_int(queries)
    have = [qid for qid in qids if state["generations"].get(qid)]
    if len(have) != len(qids):
        raise SystemExit(
            f"train200 generations {len(have)}/{len(qids)}. Run generate --split train200 first."
        )
    qrels = load_qrels("train")
    table = {"generator": generator["model"], "n": len(qids), "embedders": {}}
    for spec in embedder_specs():
        spec, doc_ids, doc_vecs, qids, q_vecs, hyde_vecs = embed_split(
            spec, "train200" if not limit else f"train200limit{limit}", queries, state["generations"]
        )
        # Official sweep always uses the train200 cache key when limit is 0.
        alphas = list(SWEEP_ALPHAS) + [1.0]
        packed = rankings_for_alphas(q_vecs, hyde_vecs, doc_vecs, qids, doc_ids, alphas)
        metrics = {}
        for alpha in alphas:
            key = f"{alpha:.1f}"
            metrics[key] = score_ids(packed[key]["run"], qrels, qids)
            mark = ""
            print(
                f"{spec['tag']:8} alpha={alpha:.1f}  train nDCG@10={metrics[key]['nDCG@10']:.4f}  "
                f"R@10={metrics[key]['Recall@10']:.4f}  R@100={metrics[key]['Recall@100']:.4f}{mark}",
                flush=True,
            )
        candidates = [alpha for alpha in SWEEP_ALPHAS]
        selected = max(candidates, key=lambda alpha: (metrics[f"{alpha:.1f}"]["nDCG@10"], alpha))
        print(f"selected {spec['tag']} alpha={selected:.1f}", flush=True)
        table["embedders"][spec["tag"]] = {
            "model": spec["name"],
            "query_prompt": spec.get("query_prompt"),
            "passage_prompt": spec.get("passage_prompt"),
            "metrics": metrics,
            "selected_alpha": selected,
            "rankings": {key: value["run"] for key, value in packed.items()} if save else {},
        }
        if save and not limit:
            run_name = f"hyde_{spec['tag']}@train200"
            key = f"{selected:.1f}"
            save_run(run_name, packed[key]["run"], packed[key]["scores"])
            print(f"saved run {run_name}", flush=True)
    if save and not limit:
        # Drop the bulky rankings from the small sweep file; keep a sibling.
        slim = {
            "generator": table["generator"],
            "n": table["n"],
            "embedders": {
                tag: {k: v for k, v in info.items() if k != "rankings"}
                for tag, info in table["embedders"].items()
            },
        }
        write_json(CACHE / "hyde_sweep.json", slim)
        write_json(
            CACHE / "hyde_selected.json",
            {
                tag: {
                    "alpha": info["selected_alpha"],
                    "model": info["model"],
                    "train200_nDCG@10": info["metrics"][f"{info['selected_alpha']:.1f}"]["nDCG@10"],
                }
                for tag, info in table["embedders"].items()
            },
        )
        write_json(
            CACHE / "hyde_rank_train200.json",
            {
                tag: info["rankings"]
                for tag, info in table["embedders"].items()
            },
        )
    return table


def evaluate_test(save: bool = True) -> dict:
    """Score the train-chosen alpha once. Also the alpha=0 and alpha=1 controls."""
    selected_path = CACHE / "hyde_selected.json"
    if not selected_path.exists():
        raise SystemExit("missing ir/cache/hyde_selected.json. Sweep the train subset first.")
    selected = read_json(selected_path)
    generator = choose_generator()
    state = load_generation_state(generator["model"], "test")
    queries = split_queries("test")
    qids = by_int(queries)
    if any(not state["generations"].get(qid) for qid in qids):
        raise SystemExit("test generations are incomplete")
    qrels = load_qrels("test")
    summary = {"embedders": {}}
    for spec in embedder_specs():
        tag = spec["tag"]
        if tag not in selected:
            raise SystemExit(f"no selected alpha for {tag}")
        alpha = float(selected[tag]["alpha"])
        spec, doc_ids, doc_vecs, qids, q_vecs, hyde_vecs = embed_split(
            spec, "test", queries, state["generations"]
        )
        alphas = sorted({0.0, 1.0, alpha})
        packed = rankings_for_alphas(q_vecs, hyde_vecs, doc_vecs, qids, doc_ids, alphas)
        metrics = {f"{a:.1f}": score_ids(packed[f"{a:.1f}"]["run"], qrels, qids) for a in alphas}
        for key, value in metrics.items():
            print(
                f"TEST {tag:8} alpha={key}  nDCG@10={value['nDCG@10']:.4f}  "
                f"R@10={value['Recall@10']:.4f}  R@100={value['Recall@100']:.4f}",
                flush=True,
            )
        summary["embedders"][tag] = {
            "model": spec["name"],
            "selected_alpha": alpha,
            "metrics": metrics,
        }
        if save:
            chosen = packed[f"{alpha:.1f}"]
            save_run(f"hyde_{tag}", chosen["run"], chosen["scores"])
            print(f"saved run hyde_{tag}", flush=True)
            if tag == "minilm":
                pure = packed["0.0"]
                save_run("hyde_only_minilm", pure["run"], pure["scores"])
                print("saved run hyde_only_minilm", flush=True)
            # Controls live next to the generations, not in ir/runs, so they are
            # not picked up as extra submitted systems.
            write_json(
                CACHE / f"hyde_ctrl_{tag}_test.json",
                {key: value["run"] for key, value in packed.items()},
            )
    if save:
        write_json(CACHE / "hyde_test_metrics.json", summary)
    return summary


def _mean_length(state: dict) -> dict:
    texts = list(state.get("generations", {}).values())
    if not texts:
        return {"n": 0}
    chars = [len(text) for text in texts]
    tokens = int(state.get("new_token_total") or sum(state.get("new_tokens", {}).values()))
    return {
        "n": len(texts),
        "mean_chars": sum(chars) / len(chars),
        "generate_seconds": state.get("generate_seconds"),
        "load_seconds": state.get("load_seconds"),
        "new_token_total": tokens,
        "empty_replaced": state.get("empty_replaced", 0),
    }


def report() -> dict:
    """Re-score saved runs and write ir/cache/hyde_results.json. Prints the tables."""
    selected = read_json(CACHE / "hyde_selected.json")
    sweep_metrics = read_json(CACHE / "hyde_sweep.json")
    generator = read_json(CACHE / "hyde_generator.json")
    test_qrels = load_qrels("test")
    train_qrels = load_qrels("train")
    train_ids = read_json(CACHE / "hyde_train200_ids.json")["ids"]
    # Re-score the train rankings from the saved cache so the table is score(), not a hand copy.
    train_ranks = read_json(CACHE / "hyde_rank_train200.json")
    train_table = {}
    for tag, ranks in train_ranks.items():
        train_table[tag] = {
            alpha: score_ids(run, train_qrels, train_ids) for alpha, run in ranks.items()
        }
    test_table = {}
    for name in ("hyde_minilm", "hyde_only_minilm"):
        test_table[name] = score(load_run(name), test_qrels)
    for spec in embedder_specs():
        tag = spec["tag"]
        if tag == "minilm":
            continue
        test_table[f"hyde_{tag}"] = score(load_run(f"hyde_{tag}"), test_qrels)
    controls = {}
    for tag in train_table:
        path = CACHE / f"hyde_ctrl_{tag}_test.json"
        if path.exists():
            packed = read_json(path)
            controls[tag] = {alpha: score(run, test_qrels) for alpha, run in packed.items()}
    official = None
    official_path = Path(__file__).parent / "runs" / "dense_minilm.json"
    if official_path.exists():
        official = score(load_run("dense_minilm"), test_qrels)

    model_name = generator["model"]
    gen_stats = {}
    examples = []
    for split in ("train200", "test", "train"):
        path = generation_path(model_name, split)
        if path.exists():
            state = read_json(path)
            gen_stats[split] = _mean_length(state)
            if split == "test" and not examples:
                for qid in by_int(state["generations"])[:2]:
                    queries = load_queries("test")
                    examples.append(
                        {
                            "query_id": qid,
                            "query": queries.get(qid, ""),
                            "hypothetical": state["generations"][qid],
                        }
                    )
    created = sorted(p.name for p in CACHE.glob("hyde_*"))
    created += sorted(p.name for p in (Path(__file__).parent / "runs").glob("hyde_*"))
    results = {
        "generator": generator,
        "prompt_tag": PROMPT_TAG,
        "system": SYSTEM_PROMPT,
        "user_template": USER_TEMPLATE,
        "selected": selected,
        "sweep_file_metrics": sweep_metrics,
        "train200": train_table,
        "test_runs": test_table,
        "test_controls": controls,
        "dense_minilm_saved_run": official,
        "generation": gen_stats,
        "examples": examples,
        "files": created,
    }
    write_json(CACHE / "hyde_results.json", results)
    _print_report(results)
    return results


def _print_report(results: dict) -> None:
    print("\nTrain subset (n=200) nDCG@10. Alpha chosen only from {0, 0.3, 0.5, 0.7}.", flush=True)
    print(f"{'embedder':<10}{'alpha':>8}{'nDCG@10':>10}{'R@10':>8}{'R@100':>8}  note", flush=True)
    for tag, metrics in results["train200"].items():
        chosen = float(results["selected"][tag]["alpha"])
        for alpha, value in metrics.items():
            note = []
            if abs(float(alpha) - chosen) < 1e-9 and float(alpha) != 1.0:
                note.append("selected")
            if float(alpha) == 1.0:
                note.append("no HyDE, not a candidate")
            print(
                f"{tag:<10}{float(alpha):>8.1f}{value['nDCG@10']:>10.4f}"
                f"{value['Recall@10']:>8.4f}{value['Recall@100']:>8.4f}  {' '.join(note)}",
                flush=True,
            )
    print("\nTest (scored once from saved runs / control rankings)", flush=True)
    print(f"{'run':<22}{'alpha':>8}{'nDCG@10':>10}{'R@10':>8}{'R@100':>8}", flush=True)
    for tag, info in results["selected"].items():
        alpha = float(info["alpha"])
        run_name = f"hyde_{tag}"
        value = results["test_runs"][run_name]
        print(
            f"{run_name:<22}{alpha:>8.1f}{value['nDCG@10']:>10.4f}{value['Recall@10']:>8.4f}{value['Recall@100']:>8.4f}",
            flush=True,
        )
        control = results["test_controls"].get(tag, {}).get("1.0")
        if control:
            print(
                f"{tag + ' no HyDE':<22}{1.0:>8.1f}{control['nDCG@10']:>10.4f}"
                f"{control['Recall@10']:>8.4f}{control['Recall@100']:>8.4f}",
                flush=True,
            )
        pure = results["test_controls"].get(tag, {}).get("0.0")
        if pure and abs(alpha) > 1e-9:
            label = "hyde_only_minilm" if tag == "minilm" else f"{tag} alpha 0"
            print(
                f"{label:<22}{0.0:>8.1f}{pure['nDCG@10']:>10.4f}{pure['Recall@10']:>8.4f}{pure['Recall@100']:>8.4f}",
                flush=True,
            )
    if "hyde_only_minilm" in results["test_runs"] and abs(float(results["selected"]["minilm"]["alpha"])) < 1e-9:
        value = results["test_runs"]["hyde_only_minilm"]
        print(
            f"{'hyde_only_minilm':<22}{0.0:>8.1f}{value['nDCG@10']:>10.4f}"
            f"{value['Recall@10']:>8.4f}{value['Recall@100']:>8.4f}",
            flush=True,
        )
    official = results.get("dense_minilm_saved_run")
    if official:
        print(
            f"{'dense_minilm (saved)':<22}{'':>8}{official['nDCG@10']:>10.4f}"
            f"{official['Recall@10']:>8.4f}{official['Recall@100']:>8.4f}",
            flush=True,
        )
    print("\nGeneration", flush=True)
    for split, stats in results["generation"].items():
        seconds = stats.get("generate_seconds") or 0.0
        tokens = stats.get("new_token_total") or 0
        rate = (tokens / seconds) if seconds else 0.0
        print(
            f"  {split}: n={stats.get('n')} generate_s={seconds:.1f} load_s={stats.get('load_seconds') or 0:.1f} "
            f"new_tokens={tokens} tok/s={rate:.1f} mean_chars={stats.get('mean_chars') or 0:.0f} "
            f"empty_replaced={stats.get('empty_replaced')}",
            flush=True,
        )
    print("\nExamples", flush=True)
    for example in results["examples"]:
        print(f"\n[{example['query_id']}] {example['query']}", flush=True)
        print(example["hypothetical"], flush=True)
    print("\nFiles", flush=True)
    for name in results["files"]:
        print(f"  {name}", flush=True)


def _self_check() -> None:
    q = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    h = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    pure = query_vectors(q, h, 0.0)
    assert np.allclose(pure, h, atol=1e-6)
    raw = query_vectors(q, h, 1.0)
    assert np.allclose(raw, q, atol=1e-6)
    mixed = query_vectors(q[:1], h[:1], 0.5)
    assert abs(float(mixed[0, 0] - mixed[0, 1])) < 1e-5
    assert abs(float(np.linalg.norm(mixed[0]) - 1.0)) < 1e-5
    docs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    run, run_scores = cosine_run(q[:1], docs, ["q"], ["a", "b"], k=2)
    assert run["q"] == ["a", "b"]
    assert run_scores["q"][0] > run_scores["q"][1]
    # Equal cosine: smaller doc id wins.
    tied = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    run, _ = cosine_run(q[:1], tied, ["q"], ["b", "a"], k=2)
    assert run["q"] == ["a", "b"]
    assert clean_abstract("Sure, here is an abstract:\nWe show X.") == "We show X."
    assert clean_abstract("Abstract: We show X.") == "We show X."
    assert clean_abstract("**Abstract:** We show X.") == "We show X."
    assert clean_abstract("### Abstract\nWe show X.") == "We show X."
    assert clean_abstract("We show X.") == "We show X."
    print("hyde self-check ok", flush=True)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="HyDE retrieval on SciFact")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "check", "probe", "generate", "sweep", "eval", "report"],
    )
    parser.add_argument("--split", default="train200", choices=["train200", "train", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    _self_check()
    if args.stage == "check":
        return
    if args.stage == "probe":
        if not args.model:
            raise SystemExit("probe requires --model")
        probe_model(args.model)
        return
    if args.stage == "generate":
        generate_split(args.split, limit=args.limit)
        return
    if args.stage == "sweep":
        sweep(limit=args.limit, save=not args.no_save)
        return
    if args.stage == "eval":
        evaluate_test(save=not args.no_save)
        report()
        return
    if args.stage == "report":
        report()
        return
    # Full protocol: choose the generator, fit alpha on train200, score test once.
    generate_split("train200", limit=args.limit)
    if args.limit:
        sweep(limit=args.limit, save=False)
        print("limit set: stopped before the official test evaluation", flush=True)
        return
    sweep(save=True)
    generate_split("test")
    evaluate_test(save=True)
    report()


if __name__ == "__main__":
    main()
