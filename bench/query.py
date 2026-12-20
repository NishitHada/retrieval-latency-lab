"""Query latency + quality for each retrieval architecture.

Phase 1 (single client): every test query, several rounds, architectures interleaved so no
architecture benefits from running at a quieter moment. Records query-embedding time,
retrieval time (client-observed round trip), reranking time and quality (nDCG@10, Recall, MRR).

Phase 2 (concurrency): fixed-duration load at several client counts using precomputed query
vectors, reporting throughput and p50/p95/p99 per architecture.

    uv run python -m bench.query --dataset scifact
"""
from __future__ import annotations

import argparse
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import (CANDIDATES, EMBED_MODEL, QUERY_PREFIX, RERANK_MODEL, SEARCH_EF, dedupe_docs,
                     device, environment, es_client, index_name, mrr_at_k, ndcg_at_k, qdrant_client,
                     recall_at_k, rrf, save, summarize_ms)
from .data import load


class Searchers:
    """Each architecture: (query_text, query_vector) -> ranked chunk list [(chunk_id, doc_id)]."""

    def __init__(self, ds: str, rerank_depth: int, pool_size: int = 64):
        from qdrant_client import models as m
        self.m = m
        self.idx = index_name(ds)
        self.es = es_client()
        self._local = threading.local()  # qdrant-client (httpx) is not safe to share across threads
        self.pool = ThreadPoolExecutor(pool_size)  # parallel branches of the multi-request hybrids
        self.rerank_depth = rerank_depth
        self.reranker = None
        self.server_rrf_ok = self._probe_server_rrf()

    @property
    def qd(self):
        if not hasattr(self._local, "qd"):
            self._local.qd = qdrant_client()
        return self._local.qd

    # -- single branches --
    def _bm25_query(self, q):
        return {"multi_match": {"query": q, "fields": ["title^1.5", "text"]}}

    def _knn(self, v):
        return {"field": "embedding", "query_vector": v, "k": CANDIDATES, "num_candidates": SEARCH_EF}

    def _es_hits(self, resp, with_text=False):
        hits = resp["hits"]["hits"]
        if with_text:
            return [(h["_id"], h["_source"]["doc_id"], h["_source"]["title"] + ". " + h["_source"]["text"]) for h in hits]
        return [(h["_id"], h["_source"]["doc_id"]) for h in hits]

    def es_bm25(self, q, v, with_text=False):
        src = ["doc_id", "title", "text"] if with_text else ["doc_id"]
        return self._es_hits(self.es.search(index=self.idx, query=self._bm25_query(q), size=CANDIDATES, source=src), with_text)

    def es_knn(self, q, v, with_text=False):
        src = ["doc_id", "title", "text"] if with_text else ["doc_id"]
        return self._es_hits(self.es.search(index=self.idx, knn=self._knn(v), size=CANDIDATES, source=src), with_text)

    def qdrant_vector(self, q, v):
        r = self.qd.query_points(self.idx, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                                 search_params=self.m.SearchParams(hnsw_ef=SEARCH_EF))
        return [(p.payload["chunk_id"], p.payload["doc_id"]) for p in r.points]

    # -- hybrids --
    def es_hybrid_sum(self, q, v):
        """One request: ES runs BM25 + kNN and adds the scores (free license)."""
        r = self.es.search(index=self.idx, query=self._bm25_query(q), knn=self._knn(v), size=CANDIDATES, source=["doc_id"])
        return self._es_hits(r)

    def _fuse(self, a, b, with_text=False):
        meta = {h[0]: h[1:] for h in a + b}
        order = rrf([h[0] for h in a], [h[0] for h in b])[:CANDIDATES]
        return [(cid, *meta[cid]) for cid in order]

    def es_hybrid_app_rrf(self, q, v, with_text=False):
        """Two ES requests in parallel, fused with RRF in the application (free license)."""
        f1 = self.pool.submit(self.es_bm25, q, v, with_text)
        f2 = self.pool.submit(self.es_knn, q, v, with_text)
        return self._fuse(f1.result(), f2.result())

    def es_hybrid_server_rrf(self, q, v):
        """ES `rrf` retriever: one request, fused server-side (needs Enterprise/trial license)."""
        r = self.es.search(index=self.idx, size=CANDIDATES, source=["doc_id"], retriever={"rrf": {
            "retrievers": [{"standard": {"query": self._bm25_query(q)}}, {"knn": self._knn(v)}],
            "rank_window_size": CANDIDATES, "rank_constant": 60}})
        return self._es_hits(r)

    def es_bm25_qdrant_rrf(self, q, v):
        """Two engines: ES BM25 and Qdrant vectors queried in parallel, RRF in the application."""
        f1 = self.pool.submit(self.es_bm25, q, v)
        f2 = self.pool.submit(self.qdrant_vector, q, v)
        return self._fuse(f1.result(), f2.result())

    def rerank(self, q, v, timings=None):
        """Hybrid (ES app RRF, text fetched) -> cross-encoder over the top `rerank_depth` chunks."""
        t0 = time.perf_counter()
        cands = self.es_hybrid_app_rrf(q, v, with_text=True)[: self.rerank_depth]
        t1 = time.perf_counter()
        scores = self.reranker.predict([(q, c[2]) for c in cands], batch_size=64)
        t2 = time.perf_counter()
        if timings is not None:
            timings["retrieve"], timings["rerank"] = t1 - t0, t2 - t1
        order = np.argsort(-np.asarray(scores))
        return [(cands[i][0], cands[i][1]) for i in order]

    def _probe_server_rrf(self):
        try:
            self.es_hybrid_server_rrf("probe", [0.0] * 383 + [1.0])
            return True
        except Exception as e:
            print(f"server-side RRF unavailable, skipping it: {str(e)[:120]}")
            return False

    def architectures(self):
        archs = {
            "1. ES BM25": self.es_bm25,
            "2a. Qdrant vector": self.qdrant_vector,
            "2b. ES vector (kNN)": self.es_knn,
            "3a. ES hybrid, score sum (1 request)": self.es_hybrid_sum,
            "3b. ES hybrid, app RRF (2 parallel requests)": self.es_hybrid_app_rrf,
            "4. ES BM25 + Qdrant vector, app RRF": self.es_bm25_qdrant_rrf,
            "5. Hybrid 3b + cross-encoder rerank": self.rerank,
        }
        if self.server_rrf_ok:
            archs["3c. ES hybrid, server RRF (1 request)"] = self.es_hybrid_server_rrf
        return archs


def run_single(s: Searchers, archs, queries, qrels, embedder, rounds: int):
    qids = list(queries)
    lat = {a: [] for a in archs}
    rerank_parts = {"retrieve": [], "rerank": []}
    embed_t = []
    quality = {a: {"ndcg@10": [], "recall@10": [], "recall@100": [], "mrr@10": []} for a in archs}
    for rnd in range(rounds):
        random.Random(rnd).shuffle(qids)
        for qid in qids:
            q = queries[qid]
            t = time.perf_counter()
            v = embedder.encode(QUERY_PREFIX + q, normalize_embeddings=True).tolist()
            embed_t.append(time.perf_counter() - t)
            order = list(archs.items())
            random.shuffle(order)
            for name, fn in order:
                if rnd > 0 and name.startswith("5."):
                    continue  # ~1.5 s per call on CPU; one round (one sample per query) is enough
                parts = {}
                t = time.perf_counter()
                hits = fn(q, v, parts) if name.startswith("5.") else fn(q, v)
                lat[name].append(time.perf_counter() - t)
                if parts:
                    for k in parts:
                        rerank_parts[k].append(parts[k])
                if rnd == 0:  # quality is deterministic; score it once
                    docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)  # hits are (chunk_id, doc_id)
                    rel = qrels[qid]
                    quality[name]["ndcg@10"].append(ndcg_at_k(docs, rel, 10))
                    quality[name]["recall@10"].append(recall_at_k(docs, rel, 10))
                    quality[name]["recall@100"].append(recall_at_k(docs, rel, 100))
                    quality[name]["mrr@10"].append(mrr_at_k(docs, rel, 10))
        print(f"round {rnd + 1}/{rounds} done")
    return {
        "query_embedding_ms": summarize_ms(embed_t),
        "retrieval_ms": {a: summarize_ms(v) for a, v in lat.items()},
        "rerank_breakdown_ms": {k: summarize_ms(v) for k, v in rerank_parts.items()},
        "quality": {a: {k: float(np.mean(v)) for k, v in m.items()} for a, m in quality.items()},
    }


def run_rerank_sweep(s: Searchers, queries, qrels, embedder, depths, n_queries=100):
    """Cross-encoder cost and quality vs how many candidates it scores."""
    items = list(queries.items())[:n_queries]
    cands = {}
    for qid, q in items:
        v = embedder.encode(QUERY_PREFIX + q, normalize_embeddings=True).tolist()
        cands[qid] = s.es_hybrid_app_rrf(q, v, with_text=True)
    out = {}
    for d in depths:
        times, ndcg = [], []
        for qid, q in items:
            c = cands[qid][:d]
            t = time.perf_counter()
            scores = s.reranker.predict([(q, x[2]) for x in c], batch_size=64)
            times.append(time.perf_counter() - t)
            order = [c[i][1] for i in np.argsort(-np.asarray(scores))] + [x[1] for x in cands[qid][d:]]
            ndcg.append(ndcg_at_k(dedupe_docs([(o, 0.0) for o in order], 10), qrels[qid], 10))
        out[str(d)] = {"rerank_ms": summarize_ms(times), "ndcg@10": float(np.mean(ndcg))}
        print(f"rerank depth {d:4d}: p50 {out[str(d)]['rerank_ms']['p50']:7.1f} ms  nDCG@10 {out[str(d)]['ndcg@10']:.3f}")
    base = [ndcg_at_k(dedupe_docs([(x[1], 0.0) for x in cands[qid]], 10), qrels[qid], 10) for qid, _ in items]
    out["0"] = {"rerank_ms": summarize_ms([0.0]), "ndcg@10": float(np.mean(base))}
    return out


def run_concurrency(s: Searchers, archs, queries, vectors, levels, duration):
    out = {}
    items = list(queries.items())
    for name, fn in archs.items():
        out[name] = {}
        for c in levels:
            lats, errors, lock, stop = [], [], threading.Lock(), time.perf_counter() + duration
            def worker(seed):
                rng, mine, errs = random.Random(seed), [], 0
                while time.perf_counter() < stop:
                    qid, q = rng.choice(items)
                    t = time.perf_counter()
                    try:
                        fn(q, vectors[qid])
                    except Exception as e:  # count, never let a thread die silently
                        errs += 1
                        if errs == 1:
                            print(f"  error in {name}: {str(e)[:120]}")
                        continue
                    mine.append(time.perf_counter() - t)
                with lock:
                    lats.extend(mine)
                    errors.append(errs)
            ths = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
            t0 = time.perf_counter()
            for th in ths: th.start()
            for th in ths: th.join()
            wall = time.perf_counter() - t0
            out[name][str(c)] = {"qps": len(lats) / wall, "errors": sum(errors), **summarize_ms(lats)}
            if sum(errors):
                print(f"  WARNING: {sum(errors)} failed requests for {name} at c={c}")
            print(f"{name:48s} c={c:<3d} qps={len(lats) / wall:7.1f} p50={out[name][str(c)]['p50']:7.1f}ms "
                  f"p95={out[name][str(c)]['p95']:7.1f}ms")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rerank-depth", type=int, default=50)
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--duration", type=float, default=15.0, help="seconds per concurrency level")
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--concurrency-only", action="store_true",
                    help="rerun only the load test and update the existing results file")
    args = ap.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer
    _, queries, qrels = load(args.dataset)
    embedder = SentenceTransformer(EMBED_MODEL, device=device())
    s = Searchers(args.dataset, args.rerank_depth)
    s.reranker = CrossEncoder(RERANK_MODEL, device=device())
    archs = s.architectures()
    for q in list(queries.values())[:10]:  # warm-up: the first call on a GPU includes start-up cost
        embedder.encode(QUERY_PREFIX + q)
        s.reranker.predict([(q, q)] * 8)

    if args.concurrency_only:
        import json
        from .common import RESULTS
        result = json.loads((RESULTS / f"query_{args.dataset}.json").read_text())
        vecs = dict(zip(queries, embedder.encode([QUERY_PREFIX + q for q in queries.values()],
                                                 normalize_embeddings=True).tolist()))
        for _, q in list(queries.items())[:50]:  # warm-up
            for fn in archs.values():
                fn(q, vecs[_])
        result["concurrency"] = run_concurrency(s, archs, queries, vecs,
                                                [int(x) for x in args.concurrency.split(",")], args.duration)
        result["environment"] = environment()
        save(f"query_{args.dataset}", result)
        return

    # Warm-up: one pass over 50 queries, so JIT, caches and connection pools are warm.
    warm = list(queries.items())[:50]
    for _, q in warm:
        v = embedder.encode(QUERY_PREFIX + q, normalize_embeddings=True).tolist()
        for name, fn in archs.items():
            fn(q, v, {}) if name.startswith("5.") else fn(q, v)

    single = run_single(s, archs, queries, qrels, embedder, args.rounds)

    result = {"dataset": args.dataset, "environment": environment(), "queries": len(queries),
              "rounds": args.rounds, "candidates_per_branch": CANDIDATES, "search_ef": SEARCH_EF,
              "rerank_depth": args.rerank_depth, "server_rrf_available": s.server_rrf_ok, **single}

    result["rerank_sweep"] = run_rerank_sweep(s, queries, qrels, embedder, [10, 20, 50, 100])

    if not args.skip_concurrency:
        vecs = dict(zip(queries, embedder.encode([QUERY_PREFIX + q for q in queries.values()],
                                                 normalize_embeddings=True).tolist()))
        levels = [int(x) for x in args.concurrency.split(",")]
        result["concurrency"] = run_concurrency(s, archs, queries, vecs, levels, args.duration)
        result["concurrency_note"] = ("Load generator is a Python thread pool on the same machine as the "
                                      "engines; at high client counts it competes with them for CPU.")
    save(f"query_{args.dataset}", result)

    print(f"\nquery embedding: p50 {single['query_embedding_ms']['p50']:.1f} ms")
    print(f"{'architecture':48s} {'p50':>7s} {'p95':>7s} {'p99':>7s} {'nDCG@10':>8s} {'R@100':>6s}")
    for a in archs:
        l, qm = single["retrieval_ms"][a], single["quality"][a]
        print(f"{a:48s} {l['p50']:7.1f} {l['p95']:7.1f} {l['p99']:7.1f} {qm['ndcg@10']:8.3f} {qm['recall@100']:6.3f}")


if __name__ == "__main__":
    main()
