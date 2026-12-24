"""Exact identifiers with Postgres's built-in full-text search.

Same 300 known-item tokens as bench.exact_match (identifiers that occur in exactly one document,
same seed), searched bare and inside a generic question. Compares the keyword paths (Elasticsearch
BM25 vs Postgres full-text) and the hybrids built on each, with the small embedding model that the
Postgres table holds. Postgres's English parser splits and stems codes (1099-S becomes '1099',
because 's' is a stop word), which is what this checks.

    uv run python -m bench.pg_exact --dataset fiqa
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import EMBED_MODEL, QUERY_PREFIX, dedupe_docs, device, environment, recall_at_k, save
from .data import load
from .exact_match import known_item_queries
from .pg import PREFIX
from .pg_query import PgSearchers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    corpus, _, _ = load(args.dataset)
    items, n_cands = known_item_queries(corpus, np.random.default_rng(0))  # same draw as exact_match
    s = PgSearchers(args.dataset)
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    archs = {"ES BM25": s.es_bm25, "PG full-text": s.pg_keyword, "vector (PG HNSW)": s.pg_vector,
             "ES hybrid (BM25 + vector, RRF)": s.es_hybrid_app_rrf, "PG hybrid (RRF in SQL)": s.pg_hybrid_sql}
    out = {"dataset": args.dataset, "environment": environment(), "known_items": len(items),
           "examples": [t for t, _ in items[:20]], "forms": {}}
    for form, make in (("bare", lambda t: t), ("question", lambda t: f"What does {t} refer to?")):
        qs = [make(t) for t, _ in items]
        vecs = emb.encode([QUERY_PREFIX + q for q in qs], normalize_embeddings=True).tolist()
        res = {}
        for name, fn in archs.items():
            hits = [recall_at_k(dedupe_docs([(h[1], 0.0) for h in fn(q, v)], 10), {did: 1}, 10)
                    for q, v, (_, did) in zip(qs, vecs, items)]
            res[name] = float(np.mean(hits))
        out["forms"][form] = res
        print(form, {k: round(v, 3) for k, v in res.items()}, flush=True)
    save(f"{PREFIX}_exact_{args.dataset}", out)


if __name__ == "__main__":
    main()
