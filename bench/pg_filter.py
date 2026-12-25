"""Filtered vector search: does a selective filter still return the top 10?

Each document gets a stable bucket 0-99 (a stand-in for a tenant or permission group). The test asks
for the 10 nearest chunks among buckets < N, for N = 50, 10 and 1 (about 50%, 10% and 1% of the
corpus), and compares with the exact answer computed in numpy over the same vectors.

Engines:
  - pgvector HNSW. The filter is applied to what the index scan returns (post-filtering), so with a
    selective filter the scan can run out of candidates. Tried at pgvector's default ef_search (40),
    at ef_search 200 (the benchmark's setting), and with iterative index scans (pgvector 0.8+),
    which keep scanning until enough rows pass the filter.
  - Qdrant (bucket payload index, created before loading) and Elasticsearch (filter inside kNN):
    both apply the filter during the graph search.
Copies of the FiQA chunks with a bucket field go into `lab-fiqa-filter` in Qdrant and Elasticsearch
and are deleted afterwards.

    uv run python -m bench.pg_filter --dataset fiqa
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .common import EMBED_MODEL, HNSW_EF_CONSTRUCT, HNSW_M, QUERY_PREFIX, SEARCH_EF, device, environment, \
    es_client, index_name, point_id, qdrant_client, save, summarize_ms
from .data import load
from .pg import connect, table

K = 10
CUTS = [50, 10, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--keep", action="store_true", help="keep the lab-*-filter copies")
    args = ap.parse_args()
    from elasticsearch import helpers
    from qdrant_client import models as m
    from sentence_transformers import SentenceTransformer

    t = table(args.dataset)
    conn = connect()
    rows = conn.execute(f"SELECT chunk_id, doc_id, bucket, embedding FROM {t} ORDER BY chunk_id").fetchall()
    ids = [r[0] for r in rows]
    buckets = np.array([r[2] for r in rows])
    X = np.stack([r[3].to_numpy().astype(np.float32) for r in rows])
    print(f"{len(rows)} chunks; share per cut: " +
          ", ".join(f"<{c}: {np.mean(buckets < c):.3f}" for c in CUTS), flush=True)

    _, queries, _ = load(args.dataset)
    qs = list(queries.values())[: args.queries]
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    Q = emb.encode([QUERY_PREFIX + q for q in qs], normalize_embeddings=True).astype(np.float32)

    truth = {}
    for c in CUTS:
        mask = buckets < c
        S = Q @ X[mask].T
        sub = np.array(ids)[mask]
        truth[c] = [set(sub[np.argsort(-s)[:K]]) for s in S]

    # copies with a bucket field, filter index created before loading
    name = f"{index_name(args.dataset)}-filter"
    qd, es = qdrant_client(), es_client()
    if qd.collection_exists(name):
        qd.delete_collection(name)
    qd.create_collection(name, vectors_config=m.VectorParams(size=X.shape[1], distance=m.Distance.COSINE),
                         hnsw_config=m.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
                         optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000))
    qd.create_payload_index(name, "bucket", field_schema=m.PayloadSchemaType.INTEGER)
    for i in range(0, len(rows), 512):
        qd.upsert(name, wait=True, points=[m.PointStruct(id=point_id(r[0]), vector=X[i + j].tolist(),
                                                         payload={"chunk_id": r[0], "bucket": int(r[2])})
                                           for j, r in enumerate(rows[i:i + 512])])
    while True:
        info = qd.get_collection(name)
        if str(info.status).lower().endswith("green") and (info.indexed_vectors_count or 0) >= len(rows) * 0.99:
            break
        time.sleep(0.5)
    if es.indices.exists(index=name):
        es.indices.delete(index=name)
    es.indices.create(index=name, settings={"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
                      mappings={"properties": {"chunk_id": {"type": "keyword"}, "bucket": {"type": "integer"},
                                               "embedding": {"type": "dense_vector", "dims": X.shape[1], "index": True,
                                                             "similarity": "cosine", "index_options": {
                                                                 "type": "hnsw", "m": HNSW_M,
                                                                 "ef_construction": HNSW_EF_CONSTRUCT}}}})
    helpers.bulk(es, ({"_index": name, "_id": r[0], "_source": {"chunk_id": r[0], "bucket": int(r[2]),
                                                                  "embedding": X[i].tolist()}}
                      for i, r in enumerate(rows)), chunk_size=500, request_timeout=600)
    es.indices.refresh(index=name)
    es.indices.forcemerge(index=name, max_num_segments=1, request_timeout=1800)
    es.indices.refresh(index=name)
    print("copies ready", flush=True)

    sql = f"SELECT chunk_id FROM {t} WHERE bucket < %(c)s ORDER BY embedding <=> %(v)s LIMIT {K}"
    pg_variants = {
        "pgvector, ef_search 40 (default)": ["SET hnsw.ef_search = 40", "SET hnsw.iterative_scan = off"],
        f"pgvector, ef_search {SEARCH_EF}": [f"SET hnsw.ef_search = {SEARCH_EF}", "SET hnsw.iterative_scan = off"],
        f"pgvector, ef_search {SEARCH_EF} + iterative scan (relaxed)": [
            f"SET hnsw.ef_search = {SEARCH_EF}", "SET hnsw.iterative_scan = relaxed_order"],
        f"pgvector, ef_search {SEARCH_EF} + iterative scan (strict)": [
            f"SET hnsw.ef_search = {SEARCH_EF}", "SET hnsw.iterative_scan = strict_order"],
    }

    def run_pg(c, v):
        return [r[0] for r in conn.execute(sql, {"c": c, "v": v}).fetchall()]

    def run_qd(c, v):
        r = qd.query_points(name, query=v.tolist(), limit=K, with_payload=["chunk_id"],
                            search_params=m.SearchParams(hnsw_ef=SEARCH_EF),
                            query_filter=m.Filter(must=[m.FieldCondition(key="bucket", range=m.Range(lt=c))]))
        return [p.payload["chunk_id"] for p in r.points]

    def run_es(c, v):
        r = es.search(index=name, source=["chunk_id"], size=K, knn={
            "field": "embedding", "query_vector": v.tolist(), "k": K, "num_candidates": SEARCH_EF,
            "filter": {"range": {"bucket": {"lt": c}}}})
        return [h["_source"]["chunk_id"] for h in r["hits"]["hits"]]

    out = {"dataset": args.dataset, "environment": environment(), "k": K, "queries": len(qs),
           "chunks": len(rows), "cuts": {}}
    for c in CUTS:
        res = {"share_of_corpus": float(np.mean(buckets < c))}
        plans = {}
        engines = [(k, run_pg, sets) for k, sets in pg_variants.items()] + \
                  [(f"Qdrant, hnsw_ef {SEARCH_EF}", run_qd, None), (f"Elasticsearch, num_candidates {SEARCH_EF}", run_es, None)]
        for label, fn, sets in engines:
            if sets:
                for s_ in sets:
                    conn.execute(s_)
                plan = conn.execute("EXPLAIN " + sql, {"c": c, "v": Q[0]}).fetchall()
                plans[label] = " / ".join(p[0].strip() for p in plan[:4])
            for v in Q[:20]:  # warm-up
                fn(c, v)
            got, lat = [], []
            for v in Q:
                t0 = time.perf_counter()
                got.append(fn(c, v))
                lat.append(time.perf_counter() - t0)
            n = np.array([len(g) for g in got])
            rec = np.array([len(set(g) & tr) / K for g, tr in zip(got, truth[c])])
            res[label] = {"mean_results": float(n.mean()), "queries_short_of_10": int((n < K).sum()),
                          "queries_with_0": int((n == 0).sum()), "recall@10": float(rec.mean()),
                          "latency_ms": summarize_ms(lat)}
            print(f"<{c:2d} ({res['share_of_corpus']:.1%})  {label:52s} results {n.mean():5.2f}  "
                  f"short {int((n < K).sum()):3d}  recall@10 {rec.mean():.3f}  p50 {np.median(lat) * 1000:6.1f} ms",
                  flush=True)
        res["pg_plans"] = plans
        out["cuts"][str(c)] = res
    conn.execute(f"SET hnsw.ef_search = {SEARCH_EF}")
    conn.execute("SET hnsw.iterative_scan = off")
    save(f"pg_filter_{args.dataset}", out)
    if not args.keep:
        qd.delete_collection(name)
        es.indices.delete(index=name)


if __name__ == "__main__":
    main()
