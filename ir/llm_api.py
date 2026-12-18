"""OpenAI client, on-disk response cache, and a hard spend cap.

The API key is loaded from the repo `.env` and is never printed, logged, or written.
Cost uses the response `usage` fields and the published per-token rates below.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(__file__).parent / "cache"
SPEND_PATH = CACHE_DIR / "llm_spend.json"
SPEND_LOCK = CACHE_DIR / "llm_spend.json.lock"
LLM_CACHE = CACHE_DIR / "llm"

# Published standard rates, USD per 1M tokens, read 2026-12-17 from
# https://developers.openai.com/api/docs/pricing and the model pages
# gpt-6-luna / gpt-6.1-terra / gpt-6.2-sol, plus the gpt-4.1-mini comparison table.
# input, cached input, output. Cache-write surcharges are not a separate usage
# field; uncached input is billed at the input rate.
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
}

# Prefer a fast non-trivial grader. Terra is stronger; Luna is the cheap mini.
CANDIDATES = ["gpt-6.1-terra", "gpt-6-luna", "gpt-4.1-mini", "gpt-4o-mini"]

LIMIT_USD = 48.0
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing (2026-12-17)"


def load_key() -> None:
    """Load OPENAI_API_KEY from .env. Do not print the value."""
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is absent")


def scrub(text: str) -> str:
    key = os.environ.get("OPENAI_API_KEY") or ""
    if key and key in text:
        text = text.replace(key, "REDACTED")
    text = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "sk-REDACTED", text)
    return text


def price_key(model: str) -> str:
    if model in PRICES:
        return model
    for name in PRICES:
        if model.startswith(name):
            return name
    raise RuntimeError(f"no published price for model {model}; refusing to call it")


def usage_cost(model: str, usage) -> tuple[float, dict]:
    """USD from usage. Output tokens already include reasoning tokens."""
    input_rate, cached_rate, output_rate = PRICES[price_key(model)]
    inp = int(getattr(usage, "input_tokens", 0) or 0)
    out = int(getattr(usage, "output_tokens", 0) or 0)
    details = getattr(usage, "input_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    cached = min(max(cached, 0), inp)
    od = getattr(usage, "output_tokens_details", None)
    reasoning = int(getattr(od, "reasoning_tokens", 0) or 0) if od is not None else 0
    usd = (inp - cached) * input_rate + cached * cached_rate + out * output_rate
    usd /= 1_000_000
    return usd, {
        "input_tokens": inp,
        "cached_tokens": cached,
        "output_tokens": out,
        "reasoning_tokens": reasoning,
    }


def _empty_spend() -> dict:
    return {
        "total_usd": 0.0,
        "limit_usd": LIMIT_USD,
        "calls": 0,
        "by_model": {},
        "price_source": PRICE_SOURCE,
        "formula": "(input_tokens - cached_tokens) * input + cached_tokens * cached + output_tokens * output, rates per token",
    }


def read_spend() -> dict:
    if not SPEND_PATH.exists():
        return _empty_spend()
    data = json.loads(SPEND_PATH.read_text(encoding="utf-8"))
    data.setdefault("total_usd", 0.0)
    data.setdefault("calls", 0)
    data.setdefault("by_model", {})
    return data


def _write_spend(data: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SPEND_PATH.with_suffix(f".json.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    last_error: Exception | None = None
    for attempt in range(10):
        try:
            tmp.replace(SPEND_PATH)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.05 * (attempt + 1))
    raise last_error if last_error else PermissionError(str(SPEND_PATH))


class Budget:
    """In-process reserve plus the on-disk total. Stops launching at `limit`."""

    def __init__(self, limit: float = LIMIT_USD):
        self.limit = limit
        self._lock = asyncio.Lock()
        self.total = 0.0
        self.reserve = 0.0
        self.calls = 0
        self._pending: list[tuple[float, str, dict]] = []

    async def load(self) -> None:
        async with self._lock:
            with FileLock(str(SPEND_LOCK)):
                data = read_spend()
                self.total = float(data["total_usd"])
                self.calls = int(data["calls"])

    @property
    def exhausted(self) -> bool:
        return self.total + self.reserve >= self.limit

    async def acquire(self, estimate: float) -> bool:
        async with self._lock:
            if self.total + self.reserve + estimate > self.limit:
                return False
            self.reserve += estimate
            return True

    async def flush(self) -> None:
        async with self._lock:
            batch = self._pending
            self._pending = []
        await asyncio.to_thread(self._flush_batch, batch)

    def _flush_batch(self, batch: list[tuple[float, str, dict]]) -> None:
        if not batch:
            return
        with FileLock(str(SPEND_LOCK)):
            data = read_spend()
            for actual, model, usage_info in batch:
                data["total_usd"] = float(data.get("total_usd", 0.0)) + actual
                data["calls"] = int(data.get("calls", 0)) + 1
                bucket = data["by_model"].setdefault(
                    model,
                    {"usd": 0.0, "calls": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0},
                )
                bucket["usd"] += actual
                bucket["calls"] += 1
                for key in ("input_tokens", "cached_tokens", "output_tokens"):
                    bucket[key] = int(bucket.get(key, 0)) + int(usage_info.get(key, 0))
            data["limit_usd"] = self.limit
            data["price_source"] = PRICE_SOURCE
            data["formula"] = _empty_spend()["formula"]
            _write_spend(data)

    async def commit(self, estimate: float, actual: float, model: str, usage_info: dict) -> None:
        batch: list[tuple[float, str, dict]] | None = None
        async with self._lock:
            self.reserve = max(0.0, self.reserve - estimate)
            self.total += actual
            self.calls += 1
            self._pending.append((actual, model, dict(usage_info)))
            crossed = self.total >= self.limit
            near = self.total >= self.limit - 0.5
            if crossed or near or len(self._pending) >= 20:
                batch = self._pending
                self._pending = []
        if batch:
            await asyncio.to_thread(self._flush_batch, batch)
        if crossed:
            raise BudgetExceeded(self.total)


class BudgetExceeded(RuntimeError):
    pass


def cache_path(payload: dict) -> Path:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return LLM_CACHE / digest[:2] / f"{digest}.json"


def cache_get(payload: dict) -> dict | None:
    path = cache_path(payload)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def cache_put(payload: dict, record: dict) -> None:
    path = cache_path(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)


def clip_words(text: str, n: int = 250) -> str:
    words = (text or "").split()
    if len(words) <= n:
        return (text or "").strip()
    return " ".join(words[:n])


async def list_model_ids(client) -> list[str]:
    ids: list[str] = []
    try:
        async for model in client.models.list():
            ids.append(model.id)
            if len(ids) >= 4000:
                break
    except Exception as exc:
        print(f"models.list failed: {scrub(str(exc))[:240]}", flush=True)
    return ids


def choose_model(ids: list[str]) -> str:
    have = set(ids)
    for name in CANDIDATES:
        if name in have or any(item.startswith(name + "-") or item == name for item in have):
            # Use the bare alias when present; otherwise the matching snapshot.
            if name in have:
                return name
            snaps = sorted(item for item in have if item.startswith(name))
            return snaps[-1]
    if not ids:
        # List failed; try the preferred alias and let the probe report a 404.
        return CANDIDATES[0]
    raise SystemExit("none of the priced candidate models are on this account")


async def complete_json(
    client,
    budget: Budget,
    *,
    model: str,
    effort: str,
    schema_name: str,
    schema: dict,
    system: str,
    user: str,
    cache_payload: dict,
    max_output_tokens: int,
    estimate: float,
) -> dict | None:
    """Return the cached or fresh JSON record, or None if the budget is closed."""
    cached = cache_get(cache_payload)
    if cached is not None and cached.get("ok"):
        return cached
    if not await budget.acquire(estimate):
        return None
    started = time.perf_counter()
    actual = 0.0
    info = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    delay = 0.4
    last_error = "unknown"
    use_effort = effort
    try:
        for attempt in range(4):
            try:
                kwargs = dict(
                    model=model,
                    input=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_output_tokens=max_output_tokens,
                    store=False,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": schema_name,
                            "strict": True,
                            "schema": schema,
                        }
                    },
                )
                if use_effort:
                    kwargs["reasoning"] = {"effort": use_effort}
                resp = await asyncio.wait_for(client.responses.create(**kwargs), timeout=40)
                if getattr(resp, "usage", None) is not None:
                    part_usd, part = usage_cost(model, resp.usage)
                    actual += part_usd
                    for key in info:
                        info[key] += int(part.get(key, 0))
                text = resp.output_text or ""
                status = getattr(resp, "status", "completed")
                if status != "completed" or not text:
                    last_error = f"status={status} empty={not text} reasoning={info['reasoning_tokens']}"
                    raise RuntimeError(last_error)
                parsed = json.loads(text)
                record = {
                    "ok": True,
                    "parsed": parsed,
                    "model": model,
                    "effort": use_effort,
                    "latency_s": round(time.perf_counter() - started, 3),
                    "cost_usd": actual,
                    **info,
                }
                cache_put(cache_payload, record)
                return record
            except BudgetExceeded:
                raise
            except json.JSONDecodeError:
                last_error = "bad json"
            except Exception as exc:
                last_error = scrub(str(exc))[:300]
                status_code = getattr(exc, "status_code", None)
                if status_code == 400 and use_effort and "reasoning" in last_error.lower():
                    use_effort = ""
                    continue
                retry = status_code in (408, 409, 429, 500, 502, 503, 504) or status_code is None
                if status_code is not None and not retry:
                    break
            if attempt < 3:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 8)
        print(f"call failed model={model} error={last_error}", flush=True)
        return None
    finally:
        await budget.commit(estimate, actual, model, info)
