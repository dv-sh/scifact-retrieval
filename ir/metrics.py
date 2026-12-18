"""Ranking metrics for IR evaluation."""
import math


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Out of all the relevant docs, what fraction appear in the top k?"""
    if not relevant:
        return 0.0
    top = set(ranked[:k])
    hits = sum(1 for doc_id in relevant if doc_id in top)
    return hits / len(relevant)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """
    DCG@k  = sum over positions i = 1..k of  grade(doc at i) / log2(i + 1)
    IDCG@k = the DCG@k of the best possible ranking (all relevant docs, highest grades first)
    nDCG@k = DCG@k / IDCG@k
    """
    if not relevant:
        return 0.0

    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        grade = relevant.get(doc_id, 0)
        if grade > 0:
            dcg += grade / math.log2(i + 1)

    ideal_grades = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


if __name__ == "__main__":
    rel = {"a": 1, "b": 1}
    assert recall_at_k(["a", "x", "b"], rel, 2) == 0.5
    assert recall_at_k(["a", "x", "b"], rel, 3) == 1.0
    assert ndcg_at_k(["a", "b", "x"], rel, 10) == 1.0
    assert abs(ndcg_at_k(["x", "a", "b"], rel, 10) - 0.6934) < 1e-3
    assert ndcg_at_k(["x", "y"], rel, 10) == 0.0
    print("all metric tests pass")