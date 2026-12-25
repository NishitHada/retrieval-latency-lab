"""Postgres + pgvector as a single engine: built-in full-text search for keywords, HNSW for vectors.

Loads the same chunks and the same embeddings as the Elasticsearch index (exported from it), so only
the engine differs. Times the bulk load and the index builds.

Keyword search uses Postgres's built-in full-text search: an English tsvector (title weighted 1.5x
the body, as in Elasticsearch's title^1.5), any query term may match (OR, like Elasticsearch's
multi_match), ranked by ts_rank with its default normalization. ts_rank is not BM25: it has no
inverse document frequency. That is the point of testing it: it is what a plain Postgres install has.

With PG_ENGINE=paradedb the same scripts run against ParadeDB (Postgres + pg_search + pgvector):
keyword search becomes BM25 from pg_search, with an English stemmer and stop words like
Elasticsearch's english analyzer; everything else is the same.

    uv run python -m bench.pg load --dataset scifact
    PG_ENGINE=paradedb uv run python -m bench.pg load --dataset scifact
"""
from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np

from .common import CANDIDATES, HNSW_EF_CONSTRUCT, HNSW_M, RRF_K, SEARCH_EF, Stopwatch, environment, \
    es_client, index_name, save

ENGINE = os.environ.get("PG_ENGINE", "postgres")  # postgres (built-in full-text) | paradedb (pg_search BM25)
PG_URL = os.environ.get("PG_URL", {"postgres": "postgresql://postgres:lab@localhost:5433/lab",
                                   "paradedb": "postgresql://postgres:lab@localhost:5434/lab"}[ENGINE])
PREFIX = {"postgres": "pg", "paradedb": "paradedb"}[ENGINE]  # result file prefix
KEYWORD_LABEL = {"postgres": "P1. PG full-text (ts_rank)", "paradedb": "P1. PG BM25 (pg_search)"}[ENGINE]
BM25_FIELD = "pdb.simple('stemmer=english', 'stopwords_language=english')"
WEIGHTS = "{0.1, 0.2, 0.667, 1.0}"  # D, C, B (body), A (title): title = 1.5x body
# OR of the query's English lexemes ('simple' re-parses the already stemmed, quoted lexemes as-is).
TSQUERY = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"


def table(ds: str) -> str:
    return index_name(ds).replace("-", "_")


def bucket(doc_id: str) -> int:
    """Stable 0-99 bucket per document, for filter tests (a stand-in for tenant or permission group)."""
    return int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16) % 100


def connect(autocommit=True):
    import psycopg
    from pgvector.psycopg import register_vector
    conn = psycopg.connect(PG_URL, autocommit=autocommit)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {SEARCH_EF}")
    return conn


def pool(size=64):
    from pgvector.psycopg import register_vector
    from psycopg_pool import ConnectionPool

    def configure(conn):
        conn.autocommit = True
        register_vector(conn)
        conn.execute(f"SET hnsw.ef_search = {SEARCH_EF}")
    return ConnectionPool(PG_URL, min_size=2, max_size=size, configure=configure, open=True)


def export_from_es(ds: str):
    """(chunk_id, doc_id, title, text, embedding) for every chunk in the Elasticsearch index."""
    from elasticsearch import helpers
    rows = []
    for h in helpers.scan(es_client(), index=index_name(ds), size=2000,
                          query={"query": {"match_all": {}}},
                          _source=["chunk_id", "doc_id", "title", "text", "embedding"]):
        s = h["_source"]
        rows.append((s["chunk_id"], s["doc_id"], s["title"], s["text"], np.asarray(s["embedding"], np.float32)))
    rows.sort(key=lambda r: r[0])
    return rows


def load(ds: str):
    sw = Stopwatch()
    with sw.time("export_from_es"):
        rows = export_from_es(ds)
    dims = len(rows[0][4])
    t = table(ds)
    conn = connect()
    conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute(f"""CREATE TABLE {t} (
        chunk_id text PRIMARY KEY, doc_id text NOT NULL, bucket smallint NOT NULL,
        title text, body text, embedding vector({dims}) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (
            setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
            setweight(to_tsvector('english', coalesce(body, '')), 'B')) STORED)""")
    with sw.time("pg_copy"):  # bulk load first, indexes after: the usual way to backfill Postgres
        with conn.cursor() as cur, cur.copy(
                f"COPY {t} (chunk_id, doc_id, bucket, title, body, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["text", "text", "int2", "text", "text", "vector"])
            for cid, did, title, text, vec in rows:
                cp.write_row((cid, did, bucket(did), title, text, vec))
    with sw.time("pg_btree_index"):
        conn.execute(f"CREATE INDEX ON {t} (doc_id)")
    with sw.time("pg_gin_index"):
        conn.execute(f"CREATE INDEX {t}_tsv ON {t} USING gin (tsv)")
    if ENGINE == "paradedb":
        with sw.time("pg_bm25_index"):
            conn.execute(f"CREATE INDEX {t}_bm25 ON {t} USING paradedb "
                         f"(chunk_id, (title::{BM25_FIELD}), (body::{BM25_FIELD}), doc_id)")
    with sw.time("pg_hnsw_index"):
        conn.execute(f"CREATE INDEX {t}_hnsw ON {t} USING hnsw (embedding vector_cosine_ops) "
                     f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCT})")
    with sw.time("pg_analyze"):
        conn.execute(f"VACUUM ANALYZE {t}")
    size = conn.execute(f"SELECT pg_total_relation_size('{t}'), pg_relation_size('{t}_hnsw'), "
                        f"pg_relation_size('{t}_tsv')").fetchone()
    ver = conn.execute("SELECT version(), extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    pgs = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'pg_search'").fetchone()
    result = {"dataset": ds, "environment": {**environment(), "postgres": ver[0].split(",")[0], "pgvector": ver[1],
                                                 **({"pg_search": pgs[0]} if pgs else {})},
              "chunks": len(rows), "dims": dims, "stages_s": sw.stages,
              "sizes_mb": {"total": size[0] / 2**20, "hnsw": size[1] / 2**20, "gin": size[2] / 2**20},
              "note": "Chunks and embeddings exported from the Elasticsearch index, so embedding time is "
                      "not included; compare with the ES and Qdrant load and index-build stages."}
    print({k: round(v, 2) for k, v in sw.stages.items()}, {k: round(v, 1) for k, v in result["sizes_mb"].items()})
    save(f"{PREFIX}_ingest_{ds}", result)


# ---------- searches (used by bench.pg_query through PgSearchers) ----------

def keyword_sql(t, size=CANDIDATES):
    if ENGINE == "paradedb":
        return bm25_sql(t, size)
    return (f"SELECT chunk_id, doc_id FROM {t}, {TSQUERY} q WHERE tsv @@ q "
            f"ORDER BY ts_rank('{WEIGHTS}', tsv, q) DESC LIMIT {size}")


def bm25_sql(t, size=CANDIDATES):
    """pg_search BM25: any query term may match (|||), title boosted 1.5x, top K by score."""
    return (f"SELECT chunk_id, doc_id FROM {t} WHERE title ||| %(q)s::text::pdb.boost(1.5) OR body ||| %(q)s "
            f"ORDER BY pdb.score(chunk_id) DESC LIMIT {size}")


def vector_sql(t, size=CANDIDATES):
    return f"SELECT chunk_id, doc_id FROM {t} ORDER BY embedding <=> %(v)s LIMIT {size}"


def _keyword_scored(t, size):
    if ENGINE == "paradedb":
        return (f"SELECT chunk_id, doc_id, pdb.score(chunk_id) AS s FROM {t} "
                f"WHERE title ||| %(q)s::text::pdb.boost(1.5) OR body ||| %(q)s ORDER BY s DESC LIMIT {size}")
    return (f"SELECT chunk_id, doc_id, ts_rank('{WEIGHTS}', tsv, q) AS s FROM {t}, {TSQUERY} q "
            f"WHERE tsv @@ q ORDER BY s DESC LIMIT {size}")


def hybrid_sql(t, size=CANDIDATES):
    """RRF in one SQL statement: the usual pgvector hybrid recipe, no extra license needed."""
    return f"""
    WITH v AS (SELECT chunk_id, doc_id, row_number() OVER (ORDER BY d) AS r FROM (
                 SELECT chunk_id, doc_id, embedding <=> %(v)s AS d FROM {t} ORDER BY d LIMIT {size}) a),
         k AS (SELECT chunk_id, doc_id, row_number() OVER (ORDER BY s DESC) AS r FROM (
                 {_keyword_scored(t, size)}) b)
    SELECT chunk_id, coalesce(v.doc_id, k.doc_id)
    FROM v FULL JOIN k USING (chunk_id)
    ORDER BY coalesce(1.0 / ({RRF_K} + v.r), 0) + coalesce(1.0 / ({RRF_K} + k.r), 0) DESC, chunk_id
    LIMIT {size}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["load"])
    ap.add_argument("--dataset", default="scifact")
    args = ap.parse_args()
    t0 = time.perf_counter()
    load(args.dataset)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
