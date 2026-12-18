"""SciFact retrievers: dense, lexical (Postgres FTS), hybrid RRF, cross-encoder rerank."""
from __future__ import annotations

from sentence_transformers import CrossEncoder, SentenceTransformer

from ir.load import MODEL_NAME, connect

DEPTH = 100
RRF_K = 60
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def ensure_fts_index() -> None:
    """Add GIN index on English full-text vector for title + body."""
    with connect() as conn:
        conn.execute(
            """
            ALTER TABLE scifact
            ADD COLUMN IF NOT EXISTS search_vector tsvector
            """
        )
        conn.execute(
            """
            UPDATE scifact
            SET search_vector = to_tsvector('english', coalesce(title, '') || ' ' || coalesce(body, ''))
            WHERE search_vector IS NULL
               OR search_vector = ''::tsvector
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS scifact_fts_idx ON scifact USING GIN (search_vector)
            """
        )


def doc_snippet(doc_id: str) -> str:
    with connect() as conn:
        row = conn.execute(
            "SELECT title, body FROM scifact WHERE id = %s",
            (doc_id,),
        ).fetchone()
    if row is None:
        return ""
    title, body = row
    return f"{title} {body}".strip()


def dense_search(
    queries: dict[str, str],
    model: SentenceTransformer | None = None,
) -> dict[str, list[str]]:
    enc = model or SentenceTransformer(MODEL_NAME)
    qids = list(queries)
    vectors = enc.encode([queries[q] for q in qids], batch_size=64, show_progress_bar=False)
    results: dict[str, list[str]] = {}
    with connect() as conn:
        for qid, v in zip(qids, vectors):
            rows = conn.execute(
                "SELECT id FROM scifact ORDER BY embedding <=> %s::vector LIMIT %s",
                (v.tolist(), DEPTH),
            ).fetchall()
            results[qid] = [r[0] for r in rows]
    return results


def lexical_search(queries: dict[str, str]) -> dict[str, list[str]]:
    """Keyword retrieval via Postgres full-text search.

    plainto_tsquery ANDs every word, so a long claim matches almost nothing. Swapping & for |
    turns it into an OR query, and ts_rank_cd then rewards docs that cover more of the words.
    """
    ensure_fts_index()
    results: dict[str, list[str]] = {}
    with connect() as conn:
        for qid, text in queries.items():
            rows = conn.execute(
                """
                WITH q AS (
                    SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS tsq
                )
                SELECT id
                FROM scifact, q
                WHERE search_vector @@ q.tsq
                ORDER BY ts_rank_cd(search_vector, q.tsq, 1) DESC
                LIMIT %s
                """,
                (text, DEPTH),
            ).fetchall()
            results[qid] = [r[0] for r in rows]
    return results


def reciprocal_rank_fusion(
    *rankings: dict[str, list[str]],
    queries: dict[str, str],
    rrf_k: int = RRF_K,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for qid in queries:
        scores: dict[str, float] = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking.get(qid, [])):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
        out[qid] = sorted(scores, key=lambda d: scores[d], reverse=True)[:DEPTH]
    return out


def _cross_encoder() -> CrossEncoder:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(RERANKER_NAME, device=device)


def rerank(
    queries: dict[str, str],
    candidates: dict[str, list[str]],
    cross_encoder: CrossEncoder | None = None,
    top_k: int = DEPTH,
    rerank_depth: int = 50,
) -> dict[str, list[str]]:
    """Rerank top `rerank_depth` candidates; append any tail unchanged."""
    ce = cross_encoder or _cross_encoder()
    out: dict[str, list[str]] = {}
    with connect() as conn:
        for qid, query_text in queries.items():
            doc_ids = candidates.get(qid, [])[:top_k]
            if not doc_ids:
                out[qid] = []
                continue
            head = doc_ids[:rerank_depth]
            tail = doc_ids[rerank_depth:]
            snippets = []
            for doc_id in head:
                row = conn.execute(
                    "SELECT title, body FROM scifact WHERE id = %s",
                    (doc_id,),
                ).fetchone()
                snippets.append(f"{row[0]} {row[1]}".strip() if row else "")

            pairs = [[query_text, s] for s in snippets]
            scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
            ranked_head = [d for d, _ in sorted(zip(head, scores), key=lambda x: x[1], reverse=True)]
            out[qid] = ranked_head + tail
    return out