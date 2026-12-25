"""Write-to-searchable latency in Postgres + pgvector.

Same documents and rate as bench.freshness (200 corpus documents re-added under new ids, 5 per
second, seed 7), written straight to Postgres without the Kafka queue: chunk, embed, then one
transaction that inserts the chunks (updating the HNSW and full-text indexes) and commits. Right after
the commit returns, a vector search with the new chunk's own embedding and a full-text search for the
new document's id filter check that it is visible. In Postgres a committed row is visible to the next
query, so the interesting numbers are the write cost and any miss.

Compare with bench.freshness's "ES index write" and "Qdrant upsert" stages and its searchable times.

    uv run python -m bench.pg_freshness --dataset fiqa
"""
from __future__ import annotations

import argparse
import random
import time
import uuid

import numpy as np

from .common import EMBED_MODEL, chunk_document, device, environment, save, summarize_ms
from .data import load
from .pg import bucket, connect, keyword_sql, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--events", type=int, default=200)
    ap.add_argument("--rate", type=float, default=5.0)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device=device())
    model.encode(["warm up"])
    corpus, _, _ = load(args.dataset)
    sources = random.Random(7).sample(list(corpus.items()), args.events)
    run_id = uuid.uuid4().hex[:8]
    t = table(args.dataset)
    writer, prober = connect(autocommit=False), connect()
    ins = f"INSERT INTO {t} (chunk_id, doc_id, bucket, title, body, embedding) VALUES (%s, %s, %s, %s, %s, %s)"
    vec_probe = f"SELECT chunk_id FROM {t} ORDER BY embedding <=> %(v)s LIMIT 10"
    stages = {"chunk": [], "embed": [], "insert + commit": [], "commit -> visible (vector search)": [],
              "commit -> visible (doc_id filter)": []}
    misses = {"vector": 0, "filter": 0}
    interval, next_send = 1.0 / args.rate, time.time()
    for i, (_, d) in enumerate(sources):
        time.sleep(max(0.0, next_send - time.time()))
        next_send += interval
        doc_id = f"fresh-{run_id}-{i}"
        t0 = time.perf_counter()
        chunks = chunk_document(doc_id, d["title"], d["text"], model.tokenizer)
        t1 = time.perf_counter()
        vecs = model.encode([c["embed_text"] for c in chunks], normalize_embeddings=True)
        t2 = time.perf_counter()
        with writer.cursor() as cur:
            cur.executemany(ins, [(c["chunk_id"], doc_id, bucket(doc_id), c["title"], c["text"], np.asarray(v, np.float32))
                                  for c, v in zip(chunks, vecs)])
        writer.commit()
        t3 = time.perf_counter()
        first = chunks[0]["chunk_id"]
        while first not in [r[0] for r in prober.execute(vec_probe, {"v": np.asarray(vecs[0], np.float32)}).fetchall()]:
            misses["vector"] += 1
            if time.perf_counter() - t3 > 5:
                break
        t4 = time.perf_counter()
        while not prober.execute(f"SELECT 1 FROM {t} WHERE doc_id = %s LIMIT 1", (doc_id,)).fetchone():
            misses["filter"] += 1
            if time.perf_counter() - t3 > 5:
                break
        t5 = time.perf_counter()
        for k, v in zip(stages, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t3]):
            stages[k].append(v)
    # keyword visibility check on the last document, for the record
    kw_hits = prober.execute(keyword_sql(t, 100), {"q": sources[-1][1]["title"] or sources[-1][1]["text"][:80]}).fetchall()
    result = {"dataset": args.dataset, "environment": environment(), "events": args.events, "rate_per_s": args.rate,
              "stage_ms": {k: summarize_ms(v) for k, v in stages.items()},
              "probe_retries": misses,
              "last_doc_in_keyword_top100": any(r[1] == f"fresh-{run_id}-{args.events - 1}" for r in kw_hits),
              "note": "Direct writes, no queue. Visibility probed right after commit returned."}
    for k, v in result["stage_ms"].items():
        print(f"{k:36s} p50 {v['p50']:7.1f}  p95 {v['p95']:7.1f}  max {v['max']:7.1f} ms")
    print("probe retries:", misses, "| last doc in keyword top 100:", result["last_doc_in_keyword_top100"])
    save(f"pg_freshness_{args.dataset}", result)
    prober.execute(f"DELETE FROM {t} WHERE doc_id LIKE 'fresh-%%'")
    prober.execute(f"VACUUM ANALYZE {t}")


if __name__ == "__main__":
    main()
