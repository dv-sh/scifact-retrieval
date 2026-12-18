from datasets import load_dataset


def load_corpus() -> dict[str, dict]:
    rows = load_dataset("BeIR/scifact", "corpus")["corpus"]
    return {r["_id"]: {"title": r["title"], "text": r["text"]} for r in rows}


def load_qrels(split: str = "test") -> dict[str, dict[str, int]]:
    """query id -> {relevant doc id -> relevance grade}. IDs are ints in the raw data; we use str everywhere."""
    qrels: dict[str, dict[str, int]] = {}
    for r in load_dataset("BeIR/scifact-qrels")[split]:
        qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    return qrels


def load_queries(split: str = "test") -> dict[str, str]:
    """Only the queries that have labels in this split."""
    wanted = load_qrels(split).keys()
    rows = load_dataset("BeIR/scifact", "queries")["queries"]
    return {r["_id"]: r["text"] for r in rows if r["_id"] in wanted}
