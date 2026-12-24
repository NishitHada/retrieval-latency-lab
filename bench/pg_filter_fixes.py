"""Can Postgres fix selective vector filters without iterative scans?

Same test as bench.pg_filter (top 10 nearest chunks among buckets < N, against the exact answer),
plain Postgres, with two schema-level fixes:
  1. A B-tree index on the filter column: the planner may now read only the matching rows and sort
     them by exact distance instead of scanning the HNSW index and filtering afterwards.
  2. A partial HNSW index per filter value (WHERE bucket < N): the per-tenant index pattern; the same
     idea as partitioning the table by tenant.
Each fix is tried at pgvector's default ef_search (40) and at 200, iterative scans off. Plans are
recorded, since the point is what the planner chooses.

    uv run python -m bench.pg_filter_fixes --dataset fiqa
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .common import EMBED_MODEL, HNSW_EF_CONSTRUCT, HNSW_M, QUERY_PREFIX, SEARCH_EF, device, environment, \
    save, summarize_ms
from .data import load
from .pg import connect, table

K = 10
CUTS = [50, 10, 1]


def measure(conn, sql, c, Q, truth):
    for v in Q[:20]:
        conn.execute(sql, {"c": c, "v": v}).fetchall()
    got, lat = [], []
    for v in Q:
        t0 = time.perf_counter()
        got.append([r[0] for r in conn.execute(sql, {"c": c, "v": v}).fetchall()])
        lat.append(time.perf_counter() - t0)
    n = np.array([len(g) for g in got])
    rec = np.array([len(set(g) & tr) / K for g, tr in zip(got, truth)])
    plan = " / ".join(r[0].strip() for r in conn.execute("EXPLAIN " + sql, {"c": c, "v": Q[0]}).fetchall()[:5])
    return {"mean_results": float(n.mean()), "queries_short_of_10": int((n < K).sum()),
            "recall@10": float(rec.mean()), "latency_ms": summarize_ms(lat), "plan": plan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--queries", type=int, default=300)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    t = table(args.dataset)
    conn = connect()
    rows = conn.execute(f"SELECT chunk_id, bucket, embedding FROM {t} ORDER BY chunk_id").fetchall()
    ids = np.array([r[0] for r in rows])
    buckets = np.array([r[1] for r in rows])
    X = np.stack([r[2].to_numpy().astype(np.float32) for r in rows])
    _, queries, _ = load(args.dataset)
    qs = list(queries.values())[: args.queries]
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    Q = emb.encode([QUERY_PREFIX + q for q in qs], normalize_embeddings=True).astype(np.float32)
    truth = {}
    for c in CUTS:
        mask = buckets < c
        truth[c] = [set(ids[mask][np.argsort(-s)[:K]]) for s in Q @ X[mask].T]

    sql = f"SELECT chunk_id FROM {t} WHERE bucket < %(c)s ORDER BY embedding <=> %(v)s LIMIT {K}"
    conn.execute("SET hnsw.iterative_scan = off")
    out = {"dataset": args.dataset, "environment": environment(), "k": K, "queries": len(qs), "cuts": {}}

    t0 = time.perf_counter()
    conn.execute(f"CREATE INDEX {t}_bucket ON {t} (bucket)")
    conn.execute(f"ANALYZE {t}")
    out["btree_build_s"] = time.perf_counter() - t0
    for c in CUTS:
        res = out["cuts"].setdefault(str(c), {"share_of_corpus": float(np.mean(buckets < c))})
        # psycopg prepares a statement after 5 runs; after 5 more, Postgres may switch it to one cached
        # generic plan that ignores the filter's value. So the planner's per-query choice only holds with
        # plan_cache_mode = force_custom_plan.
        for mode in ("auto", "force_custom_plan"):
            conn.execute(f"SET plan_cache_mode = {mode}")
            for ef in (40, SEARCH_EF):
                conn.execute("DEALLOCATE ALL")  # fresh prepared statement per variant
                conn.execute(f"SET hnsw.ef_search = {ef}")
                label = f"B-tree on bucket, ef_search {ef}" + (", plan_cache_mode auto (default)" if mode == "auto"
                                                               else ", force_custom_plan")
                res[label] = measure(conn, sql, c, Q, truth[c])
                r = res[label]
                print(f"<{c:2d}  {label:70s} results {r['mean_results']:5.2f}  recall {r['recall@10']:.3f}  "
                      f"p50 {r['latency_ms']['p50']:6.1f} ms  | {r['plan'][:60]}", flush=True)
        conn.execute("SET plan_cache_mode = auto")
    conn.execute(f"DROP INDEX {t}_bucket")
    conn.execute(f"ANALYZE {t}")

    for c in CUTS:
        res = out["cuts"][str(c)]
        t0 = time.perf_counter()
        conn.execute(f"CREATE INDEX {t}_part ON {t} USING hnsw (embedding vector_cosine_ops) "
                     f"WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCT}) WHERE bucket < {c}")
        conn.execute(f"ANALYZE {t}")
        res["partial_index_build_s"] = time.perf_counter() - t0
        res["partial_index_mb"] = conn.execute(f"SELECT pg_relation_size('{t}_part')").fetchone()[0] / 2**20
        # the partial index only matches when the filter is a literal the planner can prove
        lit = sql.replace("%(c)s", str(c))
        for ef in (40, SEARCH_EF):
            conn.execute(f"SET hnsw.ef_search = {ef}")
            label = f"partial HNSW index, ef_search {ef}"
            res[label] = measure(conn, lit, c, Q, truth[c])
            r = res[label]
            print(f"<{c:2d}  {label:40s} results {r['mean_results']:5.2f}  recall {r['recall@10']:.3f}  "
                  f"p50 {r['latency_ms']['p50']:6.1f} ms  | {r['plan'][:90]}", flush=True)
        conn.execute(f"DROP INDEX {t}_part")
    conn.execute(f"SET hnsw.ef_search = {SEARCH_EF}")
    conn.execute(f"ANALYZE {t}")
    save(f"pg_filter_fixes_{args.dataset}", out)


if __name__ == "__main__":
    main()
