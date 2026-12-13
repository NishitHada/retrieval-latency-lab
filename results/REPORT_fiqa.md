# Retrieval latency lab: measured results (fiqa)

Measured on one laptop, not a production cluster. Use these as real reference points for the shape of the tradeoffs (what is expensive, what is cheap, how things scale with load), not as numbers to quote for a production deployment.

## Setup

- Machine: Apple M1 · 8 CPUs · 16.0 GB RAM, on AC power
- Containers: elasticsearch 2 CPU / 3 GB (2 GB heap), qdrant 2 CPU / 3 GB, redpanda 1 CPU
- Elasticsearch 9.5.7 (basic license) · Qdrant 1.20.3 · Redpanda as the Kafka-compatible queue
- Embedding model: bge-small-en-v1.5 (384 dims) · reranker: ms-marco-MiniLM-L-6-v2 · inference on **cpu**
- Both engines use float32 HNSW, m=16, ef_construction=100, search ef / num_candidates=200, 100 candidates per branch; one shard, no replicas
- Corpus: 57,638 docs → 63,725 chunks (10,483,795 tokens)
- Queries: 648 labelled test queries × 3 rounds, architectures interleaved in random order; warm caches

## 1. Bulk ingestion (backfill)

| Stage | Time (s) | Throughput |
|---|---:|---:|
| Chunking (tokenizer-based) | 22.7 | 2,541 docs/s |
| Embedding | 1,796.4 | 35.5 chunks/s · 5,836 tokens/s |
| Elasticsearch bulk (4 threads, refresh off) | 20.0 | 3,190 chunks/s |
| Elasticsearch refresh after load | 0.65 | |
| Qdrant upsert (batches of 256) | 12.4 | 5,156 chunks/s |
| Qdrant HNSW build until green | 30.2 | |

Embedding was **95%** of total ingest time. Raw vectors: 93.3 MB; Elasticsearch index on disk (text + vectors + HNSW): 140.7 MB.

## 2. Query latency and quality (single client)

Query embedding (one query, cpu): p50 **15.2 ms**, p95 17.0 ms (chat estimate: 20–100 ms). Retrieval latencies below use the vector already computed, so add this for architectures that need a vector.

| Architecture | p50 ms | p95 ms | p99 ms | Chat estimate p50 / p95 | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1. ES BM25 | 4.3 | 8.8 | 12.3 | 10–25 / 40–80 | 0.248 | 0.313 | 0.546 |
| 2a. Qdrant vector | 4.9 | 7.7 | 9.4 | 10–30 / 40–100 | 0.393 | 0.458 | 0.675 |
| 2b. ES vector (kNN) | 4.9 | 10.1 | 12.3 | – | 0.388 | 0.453 | 0.667 |
| 3a. ES hybrid, score sum (1 request) | 7.7 | 14.5 | 20.6 | 20–40 / 60–120 | 0.263 | 0.330 | 0.576 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 5.1 | 10.2 | 12.9 | 20–40 / 60–120 | 0.348 | 0.425 | 0.687 |
| 4. ES BM25 + Qdrant vector, app RRF | 5.4 | 9.9 | 11.3 | 30–60 / 80–180 | 0.353 | 0.431 | 0.686 |
| 5. Hybrid 3b + cross-encoder rerank | 1,314.4 | 1,464.2 | 1,651.8 | 80–180 / 200–500 | 0.371 | 0.449 | 0.625 |

Architecture 5 breakdown: retrieval p50 7.5 ms + cross-encoder over 50 candidates p50 **1,306.1 ms** (chat estimate for reranking: 50–300 ms).

Server-side hybrid in Elasticsearch (the `rrf` and `linear` retrievers) returned **403: needs a paid license** on the free basic license, so it is not in the table. The free options are 3a and 3b.

### Reranking cost vs depth

| Candidates reranked | Rerank p50 ms | Rerank p95 ms | nDCG@10 |
|---:|---:|---:|---:|
| 0 (no rerank, hybrid 3b) | – | – | 0.371 |
| 10 | 272.1 | 290.6 | 0.385 |
| 20 | 521.6 | 552.4 | 0.393 |
| 50 | 1,287.1 | 1,372.6 | 0.393 |
| 100 | 2,069.0 | 2,230.4 | 0.387 |

(first 100 test queries)

## 3. Under concurrent load

**Not an equal-hardware comparison:** here the two-engine architecture (4) has 4 CPUs and the Elasticsearch-only ones have 2. See `FAIR_LOAD.md` for equal CPU budgets, where single-engine hybrid (3b) out-performs the two-engine split.

| Architecture | 1 client: QPS · p50 · p95 ms | 4 clients: QPS · p50 · p95 ms | 16 clients: QPS · p50 · p95 ms |
|---|---:|---:|---:|
| 1. ES BM25 | 217 · 4.6 · 5.5 | 665 · 4.7 · 18.0 | 558 · 14.6 · 72.5 |
| 2a. Qdrant vector | 210 · 4.8 · 5.5 | 670 · 5.8 · 7.4 | 633 · 20.5 · 44.8 |
| 2b. ES vector (kNN) | 145 · 5.5 · 6.9 | 560 · 5.6 · 14.6 | 516 · 16.6 · 73.1 |
| 3a. ES hybrid, score sum (1 request) | 120 · 8.1 · 11.4 | 340 · 8.2 · 39.8 | 296 · 71.6 · 90.2 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 176 · 5.7 · 6.5 | 274 · 8.2 · 55.3 | 265 · 74.2 · 99.1 |
| 4. ES BM25 + Qdrant vector, app RRF | 173 · 5.4 · 6.7 | 435 · 9.0 · 11.3 | 423 · 34.4 · 60.5 |
| 5. Hybrid 3b + cross-encoder rerank | 1 · 1,337.4 · 1,425.3 | 1 · 3,527.7 · 3,828.5 | 1 · 15,928.2 · 16,467.7 |

Load generator is a Python thread pool on the same machine as the engines; at high client counts it competes with them for CPU. Elasticsearch is capped at 2 CPUs and tops out around 600–700 requests/s here, so 3b (two ES requests per query) saturates it at half the query rate. Architecture 4 spreads its two requests over two engines with 2 CPUs each, so it has twice the hardware: its better scaling is partly that, not only the design.

## 4a. Freshness: change → searchable (default 1 s refresh)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.6 | 2.7 | 5.9 | 5–100 |
| chunk | 1.2 | 2.8 | 8.4 | 5–50 |
| embed | 44.4 | 82.8 | 131.9 | 50–300 |
| ES index write | 6.9 | 9.3 | 9.9 | 10–100 |
| Qdrant upsert (wait=true) | 4.0 | 5.6 | 6.7 | – |
| offset commit | 0.7 | 1.0 | 1.1 | – |
| ES write returned → visible to search | 540.2 | 1,007.1 | 1,026.0 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 604.2 | 1,071.4 | 1,104.0 |
| Qdrant searchable | 77.7 | 120.8 | 181.6 |
| both searchable | 604.2 | 1,071.4 | 1,104.0 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4b. Freshness: change → searchable (`refresh=wait_for` on every write, same 5/s load: the worker falls behind)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 81,036.9 | 154,015.9 | 160,499.6 | 5–100 |
| chunk | 0.9 | 2.5 | 4.9 | 5–50 |
| embed | 44.8 | 78.1 | 135.9 | 50–300 |
| ES index write | 962.8 | 980.1 | 985.4 | 10–100 |
| Qdrant upsert (wait=true) | 5.7 | 7.5 | 8.1 | – |
| offset commit | 1.0 | 1.3 | 1.6 | – |
| ES write returned → visible to search | 16.0 | 27.5 | 33.2 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 64,520.8 | 121,731.4 | 126,811.3 |
| Qdrant searchable | 64,525.4 | 121,735.2 | 126,815.9 |
| both searchable | 64,525.4 | 121,735.2 | 126,815.9 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4c. Freshness: change → searchable (`refresh=wait_for`, at a rate the worker can sustain)

60 new documents published to Redpanda at 0.5/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.9 | 2.7 | 4.8 | 5–100 |
| chunk | 1.4 | 3.0 | 10.2 | 5–50 |
| embed | 45.5 | 84.3 | 209.5 | 50–300 |
| ES index write | 510.3 | 897.8 | 1,007.1 | 10–100 |
| Qdrant upsert (wait=true) | 5.8 | 7.3 | 9.0 | – |
| offset commit | 1.0 | 1.3 | 1.5 | – |
| ES write returned → visible to search | 17.5 | 30.7 | 35.6 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 592.5 | 992.1 | 1,088.0 |
| Qdrant searchable | 598.2 | 996.5 | 1,104.6 |
| both searchable | 598.2 | 996.5 | 1,104.6 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## Caveats

- One laptop: engines, load generator and models share CPUs. Production clusters with dedicated nodes and GPUs will differ, mostly in embedding/reranking speed and in throughput under load.
- Small corpus: the whole index fits in memory. Latency at 10M+ chunks depends on memory, sharding and quantization; rerun with `--dataset fiqa` (57K docs) or `trec-covid` (171K) to see the trend.
- Model inference ran on CPU: on this M1 the Apple GPU was no faster for batches and ~11x slower per single query. Set `DEVICE=mps` or `cuda` where it works.
- Latencies are client-observed round trips through the official Python clients, so they include client overhead (Qdrant's client validates responses with pydantic, which adds about a millisecond).
- Not measured here: document extraction (PDF/OCR), multi-tenant filtering, replicas, failures.
