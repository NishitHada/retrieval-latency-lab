# Retrieval latency lab: measured results (scifact)

Measured on one laptop, not a production cluster. Use these as real reference points for the shape of the tradeoffs (what is expensive, what is cheap, how things scale with load), not as numbers to quote for a production deployment.

## Setup

- Machine: Apple M1 · 8 CPUs · 16.0 GB RAM, on AC power
- Containers: elasticsearch 2 CPU / 3 GB (2 GB heap), qdrant 2 CPU / 3 GB, redpanda 1 CPU
- Elasticsearch 9.5.7 (basic license) · Qdrant 1.20.3 · Redpanda as the Kafka-compatible queue
- Embedding model: bge-small-en-v1.5 (384 dims) · reranker: ms-marco-MiniLM-L-6-v2 · inference on **cpu**
- Both engines use float32 HNSW, m=16, ef_construction=100, search ef / num_candidates=200, 100 candidates per branch; one shard, no replicas
- Corpus: 5,183 docs → 6,367 chunks (1,849,649 tokens)
- Queries: 300 labelled test queries × 3 rounds, architectures interleaved in random order; warm caches

## 1. Bulk ingestion (backfill)

| Stage | Time (s) | Throughput |
|---|---:|---:|
| Chunking (tokenizer-based) | 3.3 | 1,576 docs/s |
| Embedding | 300.8 | 21.2 chunks/s · 6,150 tokens/s |
| Elasticsearch bulk (4 threads, refresh off) | 2.9 | 2,220 chunks/s |
| Elasticsearch refresh after load | 0.16 | |
| Qdrant upsert (batches of 256) | 1.2 | 5,205 chunks/s |
| Qdrant HNSW build until green | 3.1 | |

Embedding was **96%** of total ingest time. Raw vectors: 9.3 MB; Elasticsearch index on disk (text + vectors + HNSW): 16.9 MB.

## 2. Query latency and quality (single client)

Query embedding (one query, cpu): p50 **23.0 ms**, p95 25.6 ms (chat estimate: 20–100 ms). Retrieval latencies below use the vector already computed, so add this for architectures that need a vector.

| Architecture | p50 ms | p95 ms | p99 ms | Chat estimate p50 / p95 | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1. ES BM25 | 3.6 | 7.3 | 8.7 | 10–25 / 40–80 | 0.653 | 0.789 | 0.913 |
| 2a. Qdrant vector | 6.2 | 6.8 | 7.4 | 10–30 / 40–100 | 0.708 | 0.831 | 0.943 |
| 2b. ES vector (kNN) | 4.4 | 8.2 | 9.4 | – | 0.708 | 0.831 | 0.943 |
| 3a. ES hybrid, score sum (1 request) | 5.1 | 8.8 | 10.0 | 20–40 / 60–120 | 0.664 | 0.811 | 0.919 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 4.5 | 7.8 | 9.2 | 20–40 / 60–120 | 0.716 | 0.855 | 0.958 |
| 4. ES BM25 + Qdrant vector, app RRF | 6.6 | 8.0 | 9.2 | 30–60 / 80–180 | 0.719 | 0.858 | 0.958 |
| 5. Hybrid 3b + cross-encoder rerank | 1,715.1 | 1,862.9 | 2,001.7 | 80–180 / 200–500 | 0.695 | 0.825 | 0.937 |

Architecture 5 breakdown: retrieval p50 7.0 ms + cross-encoder over 50 candidates p50 **1,708.1 ms** (chat estimate for reranking: 50–300 ms).

Server-side hybrid in Elasticsearch (the `rrf` and `linear` retrievers) returned **403: needs a paid license** on the free basic license, so it is not in the table. The free options are 3a and 3b.

### Reranking cost vs depth

| Candidates reranked | Rerank p50 ms | Rerank p95 ms | nDCG@10 |
|---:|---:|---:|---:|
| 0 (no rerank, hybrid 3b) | – | – | 0.771 |
| 10 | 348.0 | 384.6 | 0.752 |
| 20 | 690.0 | 772.3 | 0.741 |
| 50 | 1,737.6 | 1,908.4 | 0.717 |
| 100 | 2,987.9 | 3,357.8 | 0.716 |

(first 100 test queries)

## 3. Under concurrent load

**Not an equal-hardware comparison:** here the two-engine architecture (4) has 4 CPUs and the Elasticsearch-only ones have 2. See `FAIR_LOAD.md` for equal CPU budgets, where single-engine hybrid (3b) out-performs the two-engine split.

| Architecture | 1 client: QPS · p50 · p95 ms | 4 clients: QPS · p50 · p95 ms | 16 clients: QPS · p50 · p95 ms |
|---|---:|---:|---:|
| 1. ES BM25 | 280 · 3.5 · 4.0 | 692 · 5.0 · 8.7 | 609 · 14.7 · 72.3 |
| 2a. Qdrant vector | 148 · 6.7 · 7.1 | 464 · 8.1 · 12.0 | 494 · 27.4 · 57.8 |
| 2b. ES vector (kNN) | 191 · 4.5 · 5.0 | 563 · 5.8 · 13.9 | 494 · 16.3 · 75.6 |
| 3a. ES hybrid, score sum (1 request) | 179 · 5.5 · 6.4 | 468 · 7.2 · 19.9 | 401 · 21.7 · 82.0 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 190 · 5.2 · 5.7 | 287 · 8.0 · 53.7 | 271 · 75.5 · 95.7 |
| 4. ES BM25 + Qdrant vector, app RRF | 131 · 7.3 · 8.0 | 383 · 10.2 · 12.9 | 396 · 37.6 · 64.6 |
| 5. Hybrid 3b + cross-encoder rerank | 1 · 1,677.5 · 1,771.5 | 1 · 4,267.3 · 4,685.9 | 1 · 18,967.4 · 19,526.4 |

Load generator is a Python thread pool on the same machine as the engines; at high client counts it competes with them for CPU. Elasticsearch is capped at 2 CPUs and tops out around 600–700 requests/s here, so 3b (two ES requests per query) saturates it at half the query rate. Architecture 4 spreads its two requests over two engines with 2 CPUs each, so it has twice the hardware: its better scaling is partly that, not only the design.

## 4a. Freshness: change → searchable (default 1 s refresh)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 0.8 | 1.2 | 2.4 | 5–100 |
| chunk | 1.2 | 3.5 | 5.0 | 5–50 |
| embed | 55.0 | 136.6 | 144.0 | 50–300 |
| ES index write | 6.1 | 8.2 | 9.5 | 10–100 |
| Qdrant upsert (wait=true) | 3.6 | 4.7 | 6.2 | – |
| offset commit | 0.6 | 1.0 | 1.5 | – |
| ES write returned → visible to search | 524.0 | 960.6 | 1,030.9 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 593.3 | 1,060.1 | 1,116.1 |
| Qdrant searchable | 76.4 | 173.7 | 182.9 |
| both searchable | 593.3 | 1,060.1 | 1,116.1 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4b. Freshness: change → searchable (`refresh=wait_for` on every write, same 5/s load: the worker falls behind)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 80,261.8 | 152,944.1 | 159,418.7 | 5–100 |
| chunk | 1.6 | 4.0 | 5.0 | 5–50 |
| embed | 60.6 | 142.0 | 153.4 | 50–300 |
| ES index write | 944.4 | 967.0 | 976.9 | 10–100 |
| Qdrant upsert (wait=true) | 3.8 | 5.0 | 6.2 | – |
| offset commit | 0.5 | 0.8 | 1.2 | – |
| ES write returned → visible to search | 15.3 | 30.3 | 32.4 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 64,243.6 | 121,564.0 | 126,648.9 |
| Qdrant searchable | 64,246.9 | 121,566.7 | 126,651.9 |
| both searchable | 64,246.9 | 121,566.7 | 126,651.9 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4c. Freshness: change → searchable (`refresh=wait_for`, at a rate the worker can sustain)

60 new documents published to Redpanda at 0.5/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 0.9 | 1.2 | 2.4 | 5–100 |
| chunk | 1.6 | 4.2 | 4.8 | 5–50 |
| embed | 58.1 | 136.4 | 144.8 | 50–300 |
| ES index write | 603.4 | 991.0 | 1,007.0 | 10–100 |
| Qdrant upsert (wait=true) | 3.6 | 4.9 | 5.9 | – |
| offset commit | 0.5 | 1.0 | 1.6 | – |
| ES write returned → visible to search | 15.6 | 32.4 | 33.2 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 697.8 | 1,053.9 | 1,103.2 |
| Qdrant searchable | 701.0 | 1,072.3 | 1,106.5 |
| both searchable | 701.0 | 1,072.3 | 1,106.5 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## Caveats

- One laptop: engines, load generator and models share CPUs. Production clusters with dedicated nodes and GPUs will differ, mostly in embedding/reranking speed and in throughput under load.
- Small corpus: the whole index fits in memory. Latency at 10M+ chunks depends on memory, sharding and quantization; rerun with `--dataset fiqa` (57K docs) or `trec-covid` (171K) to see the trend.
- Model inference ran on CPU: on this M1 the Apple GPU was no faster for batches and ~11x slower per single query. Set `DEVICE=mps` or `cuda` where it works.
- Latencies are client-observed round trips through the official Python clients, so they include client overhead (Qdrant's client validates responses with pydantic, which adds about a millisecond).
- Not measured here: document extraction (PDF/OCR), multi-tenant filtering, replicas, failures.
