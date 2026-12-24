"""Postgres + pgvector against Elasticsearch and Qdrant: quality, single-client latency, and load at the
same CPU budget.

Phase 1: every test query, several rounds, all architectures interleaved in random order (as in
bench.query). Quality is scored once per query; differences against the Elasticsearch counterpart get
a paired bootstrap (10,000 resamples).

Phase 2 (--load): peak throughput with Postgres and Elasticsearch each given the same CPUs (2 by
default, as in FAIR_LOAD.md), multi-process load generator from bench.fair_load.

    uv run python -m bench.pg_query --dataset scifact
    uv run python -m bench.pg_query --dataset fiqa --load
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np

from .common import EMBED_MODEL, QUERY_PREFIX, dedupe_docs, device, environment, mrr_at_k, ndcg_at_k, \
    recall_at_k, save, summarize_ms
from .data import load
from .pg import hybrid_sql, keyword_sql, pool, table, vector_sql
from .query import Searchers

B = 10_000
PG_ARCHS = ["P1. PG full-text (ts_rank)", "P2. PG vector (HNSW)",
            "P3a. PG hybrid, RRF in SQL (1 request)", "P3b. PG hybrid, app RRF (2 parallel requests)"]
ES_ARCHS = ["1. ES BM25", "2a. Qdrant vector", "2b. ES vector (kNN)", "3b. ES hybrid, app RRF (2 parallel requests)"]
PAIRS = [("P1. PG full-text (ts_rank)", "1. ES BM25"),
         ("P2. PG vector (HNSW)", "2b. ES vector (kNN)"),
         ("P3a. PG hybrid, RRF in SQL (1 request)", "3b. ES hybrid, app RRF (2 parallel requests)"),
         ("P3b. PG hybrid, app RRF (2 parallel requests)", "3b. ES hybrid, app RRF (2 parallel requests)"),
         ("P3a. PG hybrid, RRF in SQL (1 request)", "P2. PG vector (HNSW)"),
         ("1. ES BM25", "P1. PG full-text (ts_rank)")]


class PgSearchers(Searchers):
    def __init__(self, ds: str, rerank_depth: int = 0, pool_size: int = 64):
        super().__init__(ds, rerank_depth, pool_size)
        self.t = table(ds)
        self.pg = pool(pool_size)
        self._kw, self._vec, self._hyb = keyword_sql(self.t), vector_sql(self.t), hybrid_sql(self.t)

    def _pg(self, sql, **params):
        with self.pg.connection() as c:
            return c.execute(sql, params).fetchall()

    def pg_keyword(self, q, v):
        return self._pg(self._kw, q=q)

    def pg_vector(self, q, v):
        return self._pg(self._vec, v=np.asarray(v, np.float32))

    def pg_hybrid_sql(self, q, v):
        return self._pg(self._hyb, q=q, v=np.asarray(v, np.float32))

    def pg_hybrid_app(self, q, v):
        f1 = self.pool.submit(self.pg_keyword, q, v)
        f2 = self.pool.submit(self.pg_vector, q, v)
        return self._fuse([tuple(r) for r in f1.result()], [tuple(r) for r in f2.result()])

    def architectures(self):
        base = super().architectures()
        archs = {a: base[a] for a in ES_ARCHS}
        archs.update(dict(zip(PG_ARCHS, [self.pg_keyword, self.pg_vector, self.pg_hybrid_sql, self.pg_hybrid_app])))
        return archs


def single_client(s, archs, queries, qrels, vecs, rounds):
    qids = list(queries)
    lat = {a: [] for a in archs}
    per_q = {a: {} for a in archs}
    for rnd in range(rounds):
        random.Random(rnd).shuffle(qids)
        for qid in qids:
            order = list(archs.items())
            random.shuffle(order)
            for name, fn in order:
                t = time.perf_counter()
                hits = fn(queries[qid], vecs[qid])
                lat[name].append(time.perf_counter() - t)
                if rnd == 0:
                    docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)
                    rel = qrels[qid]
                    per_q[name][qid] = (ndcg_at_k(docs, rel, 10), recall_at_k(docs, rel, 10),
                                        recall_at_k(docs, rel, 100), mrr_at_k(docs, rel, 10), len(hits))
        print(f"round {rnd + 1}/{rounds} done", flush=True)
    keys = sorted(qids)
    m = {a: np.array([per_q[a][k] for k in keys]) for a in archs}
    idx = np.random.default_rng(0).integers(0, len(keys), size=(B, len(keys)))
    diffs = {}
    for a, b in PAIRS:
        d = m[a][:, 0] - m[b][:, 0]
        boots = d[idx].mean(axis=1)
        diffs[f"{a} - {b}"] = {"mean": float(d.mean()),
                               "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    return {
        "retrieval_ms": {a: summarize_ms(v) for a, v in lat.items()},
        "quality": {a: {"ndcg@10": float(x[:, 0].mean()), "recall@10": float(x[:, 1].mean()),
                        "recall@100": float(x[:, 2].mean()), "mrr@10": float(x[:, 3].mean()),
                        "mean_hits": float(x[:, 4].mean()), "queries_with_no_hits": int((x[:, 4] == 0).sum())}
                    for a, x in m.items()},
        "ndcg_diff_ci95": diffs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--load", action="store_true", help="also run the equal-CPU load test")
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    _, queries, qrels = load(args.dataset)
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    vecs = dict(zip(queries, emb.encode([QUERY_PREFIX + q for q in queries.values()],
                                        normalize_embeddings=True).tolist()))
    s = PgSearchers(args.dataset)
    archs = s.architectures()
    for qid, q in list(queries.items())[:50]:  # warm-up
        for fn in archs.values():
            fn(q, vecs[qid])
    single = single_client(s, archs, queries, qrels, vecs, args.rounds)
    result = {"dataset": args.dataset, "environment": environment(), "queries": len(queries),
              "rounds": args.rounds, **single}
    print(f"\n{'architecture':48s} {'p50':>6s} {'p95':>6s} {'nDCG@10':>8s} {'R@100':>6s} {'no hits':>7s}")
    for a in archs:
        l, qm = single["retrieval_ms"][a], single["quality"][a]
        print(f"{a:48s} {l['p50']:6.1f} {l['p95']:6.1f} {qm['ndcg@10']:8.3f} {qm['recall@100']:6.3f} "
              f"{qm['queries_with_no_hits']:7d}")
    for k, v in single["ndcg_diff_ci95"].items():
        print(f"{k:95s} {v['mean']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

    if args.load:
        from .fair_load import run_concurrency_mp
        from .query import run_concurrency
        levels = [int(x) for x in args.concurrency.split(",")]
        chosen_names = ["1. ES BM25", "2b. ES vector (kNN)", "3b. ES hybrid, app RRF (2 parallel requests)", *PG_ARCHS]
        runs = []
        for rep in range(args.repeats):
            for a in chosen_names:
                fn = archs[a]
                for qid, q in queries.items():  # warm every query once, then a discarded burst
                    fn(q, vecs[qid])
                run_concurrency(s, {a: fn}, queries, vecs, [max(levels)], 5.0)
                by = run_concurrency_mp(args.dataset, a, queries, vecs, levels, args.duration, factory=PgSearchers)
                runs.append({"repeat": rep + 1, "architecture": a, "by_concurrency": by})
        result["load"] = {"levels": levels, "duration_s": args.duration, "engine_cpus": 2, "runs": runs,
                          "note": "Elasticsearch and Postgres each limited to 2 CPUs; the other engines idle. "
                                  "Load generator: up to 4 client processes on the same host."}
    save(f"pg_query_{args.dataset}", result)


if __name__ == "__main__":
    main()
