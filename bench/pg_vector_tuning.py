"""pgvector knobs: the ef_search trade-off, and smaller indexes (halfvec, binary quantization).

On the FiQA table in plain Postgres (port 5433), single client, all test queries:
  1. ef_search 40 (pgvector's default), 100, 200 (the benchmark's setting), 400 on the float32 HNSW index.
  2. halfvec: an HNSW index over the embeddings cast to 16-bit floats (half the index size).
  3. Binary quantization: an HNSW index over 1 bit per dimension (Hamming distance), the top 400
     re-ranked by the full float32 distance, the usual pgvector recipe.
Reports nDCG@10, recall@10 against exact search over the same vectors, p50 latency, index size
and build time. The extra indexes are dropped afterwards.

    uv run python -m bench.pg_vector_tuning --dataset fiqa
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .common import EMBED_MODEL, HNSW_EF_CONSTRUCT, HNSW_M, QUERY_PREFIX, SEARCH_EF, dedupe_docs, device, \
    environment, ndcg_at_k, save, summarize_ms
from .data import load
from .pg import connect, table

RERANK_POOL = 400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    t = table(args.dataset)
    conn = connect()
    rows = conn.execute(f"SELECT chunk_id, embedding FROM {t} ORDER BY chunk_id").fetchall()
    ids = np.array([r[0] for r in rows])
    X = np.stack([r[1].to_numpy().astype(np.float32) for r in rows])
    dims = X.shape[1]
    _, queries, qrels = load(args.dataset)
    qids = list(queries)
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    Q = emb.encode([QUERY_PREFIX + queries[q] for q in qids], normalize_embeddings=True).astype(np.float32)
    exact10 = [set(ids[np.argsort(-s)[:10]]) for s in Q @ X.T]
    print(f"{len(rows)} chunks, {len(qids)} queries", flush=True)

    builds = {}
    with_t = time.perf_counter()
    conn.execute(f"DROP INDEX IF EXISTS {t}_half; DROP INDEX IF EXISTS {t}_bin")
    t0 = time.perf_counter()
    conn.execute(f"CREATE INDEX {t}_half ON {t} USING hnsw ((embedding::halfvec({dims})) halfvec_cosine_ops) "
                 f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCT})")
    builds["halfvec"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    conn.execute(f"CREATE INDEX {t}_bin ON {t} USING hnsw ((binary_quantize(embedding)::bit({dims})) bit_hamming_ops) "
                 f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCT})")
    builds["binary"] = time.perf_counter() - t0
    conn.execute(f"ANALYZE {t}")
    sizes = dict(zip(["float32", "halfvec", "binary"], [x / 2**20 for x in conn.execute(
        f"SELECT pg_relation_size('{t}_hnsw'), pg_relation_size('{t}_half'), pg_relation_size('{t}_bin')").fetchone()]))
    print("build s", {k: round(v, 1) for k, v in builds.items()}, "size MB", {k: round(v, 1) for k, v in sizes.items()},
          flush=True)

    f32 = f"SELECT chunk_id, doc_id FROM {t} ORDER BY embedding <=> %(v)s LIMIT 100"
    half = (f"SELECT chunk_id, doc_id FROM {t} ORDER BY embedding::halfvec({dims}) <=> %(v)s::halfvec({dims}) "
            f"LIMIT 100")
    binq = (f"SELECT chunk_id, doc_id FROM (SELECT chunk_id, doc_id, embedding FROM {t} "
            f"ORDER BY binary_quantize(embedding)::bit({dims}) <~> binary_quantize(%(v)s) LIMIT {RERANK_POOL}) c "
            f"ORDER BY embedding <=> %(v)s LIMIT 100")
    variants = [(f"float32, ef_search {ef}" + (" (default)" if ef == 40 else ""), f32, ef) for ef in (40, 100, 200, 400)]
    variants += [(f"halfvec, ef_search {SEARCH_EF}", half, SEARCH_EF),
                 (f"binary + re-rank top {RERANK_POOL}, ef_search {RERANK_POOL}", binq, RERANK_POOL)]
    out = {"dataset": args.dataset, "environment": environment(), "chunks": len(rows), "queries": len(qids),
           "index_build_s": builds, "index_mb": sizes, "variants": {}}
    for label, sql, ef in variants:
        conn.execute(f"SET hnsw.ef_search = {ef}")
        plan = " / ".join(r[0].strip() for r in conn.execute("EXPLAIN " + sql, {"v": Q[0]}).fetchall()[:4])
        for v in Q[:30]:
            conn.execute(sql, {"v": v}).fetchall()
        lat, nd, rec = [], [], []
        for qid, v, ex in zip(qids, Q, exact10):
            t0 = time.perf_counter()
            hits = conn.execute(sql, {"v": v}).fetchall()
            lat.append(time.perf_counter() - t0)
            nd.append(ndcg_at_k(dedupe_docs([(h[1], 0.0) for h in hits], 10), qrels[qid], 10))
            rec.append(len({h[0] for h in hits[:10]} & ex) / 10)
        out["variants"][label] = {"ndcg@10": float(np.mean(nd)), "recall@10_vs_exact": float(np.mean(rec)),
                                  "latency_ms": summarize_ms(lat), "plan": plan}
        print(f"{label:44s} nDCG {np.mean(nd):.3f}  recall@10 vs exact {np.mean(rec):.3f}  "
              f"p50 {np.median(lat) * 1000:5.1f} ms  p95 {np.percentile(lat, 95) * 1000:5.1f} ms", flush=True)
    conn.execute(f"SET hnsw.ef_search = {SEARCH_EF}")
    conn.execute(f"DROP INDEX {t}_half; DROP INDEX {t}_bin")
    save(f"pg_vector_tuning_{args.dataset}", out)
    print(f"done in {time.perf_counter() - with_t:.0f} s")


if __name__ == "__main__":
    main()
