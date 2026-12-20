"""Does a bigger embedding model change the picture?

For one embedding model: chunk the corpus exactly as ingest does (all bge models share one
tokenizer, as does e5, so chunk ids match the Elasticsearch index; asserted), embed it, load it into its own Qdrant
collection with the same HNSW settings, then score vector-only and hybrid (Elasticsearch BM25 +
Qdrant vectors, RRF in the app). BM25 is unchanged, so Elasticsearch is not rebuilt.

bge-small reuses the collection ingest built. Corpus embedding runs on CORPUS_DEVICE (default: the GPU,
cuda or mps, if there is one, else cpu; mps was 1.6-1.8x faster than CPU for the bigger models on an M1);
query embedding is timed on cpu and on every GPU torch can use.

    uv run python -m bench.model_sweep --dataset scifact --model bge-base-en-v1.5
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from .common import (CANDIDATES, accelerators, check_device, DATA, MODELS, QUERY_PREFIX, RESULTS, SEARCH_EF, chunk_document, dedupe_docs,
                     index_name, mrr_at_k, ndcg_at_k, qdrant_client, recall_at_k, save, summarize_ms)
from .data import load
from .fusion_check import weighted_rrf
from .query import Searchers
from .stores import qdrant_create, qdrant_points

# BM25 weight in RRF (vector weight 1.0); same grid as fusion_check, plus 0.25.
WEIGHTS = [1.5, 1.0, 0.75, 0.5, 0.3, 0.25, 0.2, 0.1]
# (query prefix, passage prefix) each model family was trained with.
PREFIXES = {"bge": (QUERY_PREFIX, ""), "e5": ("query: ", "passage: ")}


def prefixes(model_name):
    return PREFIXES[model_name.split("-")[0]]


def build(ds, model_name, corpus, model, coll, previous):
    docs = [(did, d["title"], d["text"]) for did, d in corpus.items()]
    chunks = [c for did, t, x in docs for c in chunk_document(did, t, x, model.tokenizer)]
    import json
    expected = json.load(open(f"results/ingest_{ds}.json"))["chunks"]
    # Chunk ids must match the Elasticsearch index, or hybrid would fuse different chunkings.
    assert len(chunks) == expected, f"{model_name} tokenizer gives {len(chunks)} chunks, index has {expected}"
    qd = qdrant_client()
    if previous and qd.collection_exists(coll) and qd.count(coll, exact=True).count == len(chunks):
        print(f"reusing collection {coll}")
        return previous
    cache = DATA / "emb" / f"{ds}_{model_name}.npy"
    cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        vecs, embed_s = np.load(cache), None
        print(f"loaded cached embeddings {cache.name}")
    else:
        model.encode(["warm up"] * 8)
        t = time.perf_counter()
        vecs = model.encode([prefixes(model_name)[1] + c["embed_text"] for c in chunks], batch_size=32, normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)
        embed_s = time.perf_counter() - t
        np.save(cache, vecs)
    qdrant_create(qd, coll, vecs.shape[1])
    t = time.perf_counter()
    for i in range(0, len(chunks), 256):
        qd.upsert(coll, points=qdrant_points(chunks[i:i + 256], vecs[i:i + 256]), wait=True)
    while True:
        info = qd.get_collection(coll)
        if str(info.status).lower().endswith("green") and (info.indexed_vectors_count or 0) >= len(chunks) * 0.99:
            break
        time.sleep(1)
    index_s = time.perf_counter() - t
    return {"chunks": len(chunks), "dims": int(vecs.shape[1]), "embed_s": embed_s,
            "embed_chunks_per_s": len(chunks) / embed_s if embed_s else None,
            "qdrant_load_and_index_s": index_s, "raw_vectors_mb": vecs.nbytes / 2**20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--model", default="bge-base-en-v1.5")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    corpus, queries, qrels = load(args.dataset)
    base = index_name(args.dataset)
    small = args.model == "bge-small-en-v1.5"
    coll = base if small else f"{base}-{args.model}"
    corpus_dev = check_device(os.environ.get("CORPUS_DEVICE") or (accelerators() or ["cpu"])[0])
    out = {"dataset": args.dataset, "model": args.model, "collection": coll, "corpus_device": corpus_dev}

    if small:
        import json
        ing = json.load(open(f"results/ingest_{args.dataset}.json"))
        out["build"] = {"chunks": ing["chunks"], "dims": ing["dims"], "note": "built by ingest on cpu",
                        "embed_s": ing["stages_s"]["embed"] if "stages_s" in ing else None}
    else:
        import json
        prev = RESULTS / f"model_sweep_{args.dataset}_{args.model}.json"
        previous = json.load(open(prev))["build"] if prev.exists() else None
        out["build"] = build(args.dataset, args.model, corpus,
                             SentenceTransformer(str(MODELS / args.model), device=corpus_dev), coll, previous)
    print(out["build"], flush=True)

    texts = [prefixes(args.model)[0] + q for q in queries.values()]
    lat = {}
    vecs = None
    for dev in ("cpu", *accelerators()):
        m = SentenceTransformer(str(MODELS / args.model), device=dev)
        for t in texts[:5]:
            m.encode([t])
        ms, vs = [], []
        for t in texts:
            t0 = time.perf_counter()
            vs.append(m.encode([t], normalize_embeddings=True)[0])
            ms.append(time.perf_counter() - t0)
        lat[f"query_embed_{dev}"] = summarize_ms(ms)
        if dev == "cpu":
            vecs = [v.tolist() for v in vs]
        del m

    s = Searchers(args.dataset, rerank_depth=0)
    from qdrant_client import models as qm
    scores = {k: [] for k in ["bm25", "vector", *[f"hybrid_rrf_w{w}" for w in WEIGHTS]]}
    search_ms = []
    for (qid, q), v in zip(queries.items(), vecs):
        rel = qrels[qid]
        bm = s.es_bm25(q, v)
        t0 = time.perf_counter()
        r = s.qd.query_points(coll, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                              search_params=qm.SearchParams(hnsw_ef=SEARCH_EF))
        search_ms.append(time.perf_counter() - t0)
        vec = [(p.payload["chunk_id"], p.payload["doc_id"]) for p in r.points]
        runs = {"bm25": bm, "vector": vec, **{f"hybrid_rrf_w{w}": weighted_rrf(bm, vec, w) for w in WEIGHTS}}
        for k, hits in runs.items():
            docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)
            scores[k].append((ndcg_at_k(docs, rel, 10), recall_at_k(docs, rel, 10),
                              recall_at_k(docs, rel, 100), mrr_at_k(docs, rel, 10)))
    lat["qdrant_search"] = summarize_ms(search_ms)
    out["latency_ms"] = lat
    out["quality"] = {k: dict(zip(["ndcg@10", "recall@10", "recall@100", "mrr@10"],
                                  map(float, np.mean(v, axis=0)))) for k, v in scores.items()}
    for k, v in out["quality"].items():
        print(f"{k:18s} nDCG@10 {v['ndcg@10']:.3f}  R@100 {v['recall@100']:.3f}")
    print({k: round(v["p50"], 1) for k, v in lat.items()})
    save(f"model_sweep_{args.dataset}_{args.model}", out)


if __name__ == "__main__":
    main()
