"""Put the SciFact corpus into Postgres with one MiniLM embedding per abstract.

Run once:  python -m ir.load
"""
import time

import psycopg
from sentence_transformers import SentenceTransformer

from ir.data import load_corpus

DSN = "postgresql://todo:todo@localhost:5432/todo"
MODEL_NAME = "all-MiniLM-L6-v2"


def connect():
    return psycopg.connect(DSN)


def doc_text(doc: dict) -> str:
    return f"{doc['title']} {doc['text']}".strip()


def init_table():
    with connect() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("DROP TABLE IF EXISTS scifact")
        conn.execute(
            """
            CREATE TABLE scifact (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                embedding vector(384) NOT NULL
            )
            """
        )


def load(batch_size: int = 64):
    corpus = load_corpus()
    ids = list(corpus)
    texts = [doc_text(corpus[i]) for i in ids]

    model = SentenceTransformer(MODEL_NAME)
    start = time.time()
    vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True)
    print(f"embedded {len(texts)} docs in {time.time() - start:.1f}s on {model.device}")

    init_table()
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO scifact (id, title, body, embedding) VALUES (%s, %s, %s, %s::vector)",
            [
                (i, corpus[i]["title"], corpus[i]["text"], v.tolist())
                for i, v in zip(ids, vectors)
            ],
        )
    print(f"inserted {len(ids)} rows")


if __name__ == "__main__":
    load()
