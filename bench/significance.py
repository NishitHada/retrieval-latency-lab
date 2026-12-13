"""Are the nDCG@10 differences bigger than the noise from which queries happen to be in the test set?

Re-scores each query (same searches as model_sweep: Elasticsearch BM25 + Qdrant vectors, RRF in the
app) and runs a paired bootstrap over queries: resample the test queries with replacement 10,000
times and take the 2.5th and 97.5th percentiles of the mean. "Paired" because both setups are
scored on the same resampled queries, so the interval for a difference is much tighter than the
two separate intervals suggest.

The "best weight" is the one model_sweep picked on these same queries, so its advantage is
optimistic: a weight tuned on one set of queries and tested on another would do a little worse.

    uv run python -m bench.significance --dataset fiqa --models bge-small-en-v1.5,bge-large-en-v1.5
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .common import CANDIDATES, SEARCH_EF, dedupe_docs, index_name, ndcg_at_k, save
from .data import load
from .fusion_check import weighted_rrf
from .model_sweep import MODELS, RESULTS, prefixes
from .query import Searchers

B = 10_000


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--models", default="bge-small-en-v1.5")
    args = ap.parse_args()
    from qdrant_client import models as qm
    from sentence_transformers import SentenceTransformer

    _, queries, qrels = load(args.dataset)
    s = Searchers(args.dataset, rerank_depth=0)
    base = index_name(args.dataset)
    rng = np.random.default_rng(0)
    n = len(queries)
    idx = rng.integers(0, n, size=(B, n))  # same resamples for every comparison
    out = {"dataset": args.dataset, "queries": n, "resamples": B, "models": {}}

    bm25_hits = None
    for model in args.models.split(","):
        sweep = json.load(open(RESULTS / f"model_sweep_{args.dataset}_{model}.json"))["quality"]
        best_w = max((k for k in sweep if k.startswith("hybrid_rrf_w")), key=lambda k: sweep[k]["ndcg@10"])
        coll = base if model == "bge-small-en-v1.5" else f"{base}-{model}"
        emb = SentenceTransformer(str(MODELS / model), device="cpu")
        vecs = emb.encode([prefixes(model)[0] + q for q in queries.values()], batch_size=32,
                          normalize_embeddings=True).tolist()
        if bm25_hits is None:
            bm25_hits = [s.es_bm25(q, None) for q in queries.values()]
        per = {"bm25": [], "vector": [], "hybrid_equal": [], "hybrid_best": []}
        for (qid, _), v, bm in zip(queries.items(), vecs, bm25_hits):
            r = s.qd.query_points(coll, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                                  search_params=qm.SearchParams(hnsw_ef=SEARCH_EF))
            vec = [(p.payload["chunk_id"], p.payload["doc_id"]) for p in r.points]
            w = float(best_w.removeprefix("hybrid_rrf_w"))
            for k, hits in (("bm25", bm), ("vector", vec), ("hybrid_equal", weighted_rrf(bm, vec, 1.0)),
                            ("hybrid_best", weighted_rrf(bm, vec, w))):
                per[k].append(ndcg_at_k(dedupe_docs([(h[1], 0.0) for h in hits], 100), qrels[qid], 10))
        per = {k: np.array(v) for k, v in per.items()}
        res = {"best_weight": best_w, "mean": {}, "ci95": {}, "diff_vs_vector": {}}
        for k, v in per.items():
            res["mean"][k] = float(v.mean())
            res["ci95"][k] = ci(v[idx].mean(axis=1))
        for k in ("hybrid_equal", "hybrid_best"):
            d = per[k] - per["vector"]
            boots = d[idx].mean(axis=1)
            res["diff_vs_vector"][k] = {"mean": float(d.mean()), "ci95": ci(boots),
                                        "share_of_resamples_above_zero": float((boots > 0).mean()),
                                        "queries_better": int((d > 0).sum()), "queries_worse": int((d < 0).sum())}
        out["models"][model] = res
        print(model, json.dumps(res, indent=1), flush=True)
        del emb
    save(f"significance_{args.dataset}", out)


if __name__ == "__main__":
    main()
