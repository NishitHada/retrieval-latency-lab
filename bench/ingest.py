"""Bulk ingestion (backfill) with per-stage timing.

Stages: parse -> chunk -> embed -> index into Elasticsearch -> index into Qdrant -> wait until
each engine has finished building its search structures. Reports throughput per stage.

    uv run python -m bench.ingest --dataset scifact
"""
from __future__ import annotations

import argparse
import json
import time

from .common import (DATA, EMBED_MODEL, Stopwatch, device, environment, es_client, index_name,
                     qdrant_client, save, chunk_document)
from .data import download
from .stores import es_action, es_create, qdrant_create, qdrant_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--batch", type=int, default=64, help="embedding batch size")
    ap.add_argument("--limit", type=int, default=0, help="only ingest the first N documents")
    args = ap.parse_args()

    from elasticsearch import helpers
    from sentence_transformers import SentenceTransformer

    sw = Stopwatch()
    root = download(args.dataset)
    with sw.time("parse"):
        docs = []
        with open(root / "corpus.jsonl") as f:
            for line in f:
                d = json.loads(line)
                docs.append((str(d["_id"]), d.get("title") or "", d.get("text") or ""))
                if args.limit and len(docs) >= args.limit:
                    break

    dev = device()
    model = SentenceTransformer(EMBED_MODEL, device=dev)
    tok = model.tokenizer
    dims = model.get_embedding_dimension()

    with sw.time("chunk"):
        chunks = [c for did, t, x in docs for c in chunk_document(did, t, x, tok)]
    n_tokens = sum(len(tok.encode(c["embed_text"], add_special_tokens=False)) for c in chunks)
    print(f"{len(docs)} docs -> {len(chunks)} chunks, {n_tokens} tokens")

    model.encode(["warm up"] * 8)  # exclude one-off model/kernel compilation from timing
    with sw.time("embed"):
        vecs = model.encode([c["embed_text"] for c in chunks], batch_size=args.batch,
                            normalize_embeddings=True, show_progress_bar=True)

    es, qd = es_client(), qdrant_client()
    idx = index_name(args.dataset)
    es_create(es, idx, dims)
    qdrant_create(qd, idx, dims)

    # Elasticsearch: bulk load with refresh disabled, then refresh and wait for merges.
    es.indices.put_settings(index=idx, settings={"refresh_interval": "-1"})
    with sw.time("es_bulk"):
        ok, errors = 0, 0
        for success, _ in helpers.parallel_bulk(es, (es_action(idx, c, v) for c, v in zip(chunks, vecs)),
                                                 thread_count=4, chunk_size=500, raise_on_error=False):
            ok += success
            errors += not success
    with sw.time("es_refresh"):
        es.indices.refresh(index=idx)
    es.indices.put_settings(index=idx, settings={"refresh_interval": "1s"})
    if errors:
        print(f"WARNING: {errors} ES bulk errors")

    # Qdrant: upsert batches (acknowledged), then wait until the optimizer has built HNSW.
    with sw.time("qdrant_upsert"):
        B = 256
        for i in range(0, len(chunks), B):
            qd.upsert(idx, points=qdrant_points(chunks[i:i + B], vecs[i:i + B]), wait=True)
    with sw.time("qdrant_index_build"):
        while True:
            info = qd.get_collection(idx)
            if str(info.status).lower().endswith("green") and (info.indexed_vectors_count or 0) >= len(chunks) * 0.99:
                break
            time.sleep(0.2)

    with sw.time("es_forcemerge"):  # one segment = steadier query latency; not needed in prod
        es.indices.forcemerge(index=idx, max_num_segments=1, request_timeout=1800)
        es.indices.refresh(index=idx)

    s = sw.stages
    stats = es.indices.stats(index=idx)["indices"][idx]["primaries"]["store"]["size_in_bytes"]
    result = {
        "dataset": args.dataset, "environment": environment(),
        "docs": len(docs), "chunks": len(chunks), "tokens": n_tokens, "dims": dims,
        "embed_batch": args.batch, "es_bulk_errors": errors,
        "stages_s": s,
        "throughput": {
            "chunk_docs_per_s": len(docs) / s["chunk"],
            "embed_chunks_per_s": len(chunks) / s["embed"],
            "embed_tokens_per_s": n_tokens / s["embed"],
            "es_bulk_chunks_per_s": len(chunks) / s["es_bulk"],
            "qdrant_upsert_chunks_per_s": len(chunks) / s["qdrant_upsert"],
        },
        "sizes": {
            "raw_vectors_mb": len(chunks) * dims * 4 / 2**20,
            "es_index_mb": stats / 2**20,
            "qdrant_indexed_vectors": qd.get_collection(idx).indexed_vectors_count,
        },
        "device": dev,
    }
    print(json.dumps({k: result[k] for k in ("stages_s", "throughput", "sizes")}, indent=2))
    save(f"ingest_{args.dataset}", result)


if __name__ == "__main__":
    main()
