"""Is hybrid's loss caused by the setup, or by the data?

1. Exact vs approximate vector search: if HNSW on this hardware were dropping good results,
   brute-force (exact) search would score higher.
2. Fusion weighting: plain RRF gives BM25 and vectors an equal vote. Sweep the BM25 weight to see
   whether any hybrid beats vector-only.

    uv run python -m bench.fusion_check --dataset fiqa
"""
from __future__ import annotations

import argparse

import numpy as np

from .common import CANDIDATES, EMBED_MODEL, QUERY_PREFIX, RRF_K, dedupe_docs, device, ndcg_at_k, recall_at_k, save
from .data import load
from .query import Searchers


def weighted_rrf(bm25, vec, w_bm25):
    scores = {}
    for w, ranking in ((w_bm25, bm25), (1.0, vec)):
        for r, (cid, did) in enumerate(ranking):
            s = scores.setdefault(cid, [0.0, did])
            s[0] += w / (RRF_K + r + 1)
    return [(cid, v[1]) for cid, v in sorted(scores.items(), key=lambda kv: -kv[1][0])]


def score(hits, rel):
    docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)
    return ndcg_at_k(docs, rel, 10), recall_at_k(docs, rel, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    args = ap.parse_args()
    from qdrant_client import models as m
    from sentence_transformers import SentenceTransformer

    _, queries, qrels = load(args.dataset)
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    s = Searchers(args.dataset, rerank_depth=0)
    vecs = emb.encode([QUERY_PREFIX + q for q in queries.values()], normalize_embeddings=True).tolist()

    weights = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
    res = {"bm25": [], "hnsw": [], "exact": [], **{f"rrf_w{w}": [] for w in weights}}
    for (qid, q), v in zip(queries.items(), vecs):
        rel = qrels[qid]
        bm = s.es_bm25(q, v)
        hn = s.qdrant_vector(q, v)
        ex = s.qd.query_points(s.idx, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                               search_params=m.SearchParams(exact=True)).points
        ex = [(p.payload["chunk_id"], p.payload["doc_id"]) for p in ex]
        res["bm25"].append(score(bm, rel))
        res["hnsw"].append(score(hn, rel))
        res["exact"].append(score(ex, rel))
        for w in weights:
            res[f"rrf_w{w}"].append(score(weighted_rrf(bm, hn, w), rel))

    out = {k: {"ndcg@10": float(np.mean([x[0] for x in v])), "recall@100": float(np.mean([x[1] for x in v]))}
           for k, v in res.items()}
    print(f"{'setup':16s} nDCG@10  Recall@100")
    for k, v in out.items():
        print(f"{k:16s} {v['ndcg@10']:.3f}    {v['recall@100']:.3f}")
    save(f"fusion_check_{args.dataset}", {"dataset": args.dataset, "queries": len(queries),
                                           "note": "rrf_wX = BM25 weight X, vector weight 1.0; w0.0 = vector only",
                                           "results": out})


if __name__ == "__main__":
    main()
