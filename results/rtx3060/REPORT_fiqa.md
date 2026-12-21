# Retrieval latency lab: measured results (fiqa)

Measured on one laptop, not a production cluster. Use these as real reference points for the shape of the tradeoffs (what is expensive, what is cheap, how things scale with load), not as numbers to quote for a production deployment.

## Setup

- Machine: 12th Gen Intel(R) Core(TM) i7-12700H · 20 CPUs · 11.7 GB RAM · NVIDIA GeForce RTX 3060 Laptop GPU (6.0 GB), on AC power
- Containers: elasticsearch 2 CPU / 3 GB (2 GB heap), qdrant 2 CPU / 3 GB, redpanda 1 CPU
- Elasticsearch 9.5.7 (basic license) · Qdrant 1.20.3 · Redpanda as the Kafka-compatible queue
- Embedding model: bge-small-en-v1.5 (384 dims) · reranker: ms-marco-MiniLM-L-6-v2 · inference on **cuda**
- Both engines use float32 HNSW, m=16, ef_construction=100, search ef / num_candidates=200, 100 candidates per branch; one shard, no replicas
- Corpus: 57,638 docs → 63,725 chunks (10,483,795 tokens)
- Queries: 648 labelled test queries × 3 rounds, architectures interleaved in random order; warm caches

## 1. Bulk ingestion (backfill)

| Stage | Time (s) | Throughput |
|---|---:|---:|
| Chunking (tokenizer-based) | 16.6 | 3,464 docs/s |
| Embedding | 217.2 | 293.4 chunks/s · 48,269 tokens/s |
| Elasticsearch bulk (4 threads, refresh off) | 22.8 | 2,794 chunks/s |
| Elasticsearch refresh after load | 1.23 | |
| Qdrant upsert (batches of 256) | 18.7 | 3,413 chunks/s |
| Qdrant HNSW build until green | 7.1 | |

Embedding was **74%** of total ingest time. Raw vectors: 93.3 MB; Elasticsearch index on disk (text + vectors + HNSW): 140.7 MB.

## 2. Query latency and quality (single client)

Query embedding (one query, cuda): p50 **17.8 ms**, p95 19.9 ms (chat estimate: 20–100 ms). Retrieval latencies below use the vector already computed, so add this for architectures that need a vector.

| Architecture | p50 ms | p95 ms | p99 ms | Chat estimate p50 / p95 | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1. ES BM25 | 5.1 | 6.5 | 7.4 | 10–25 / 40–80 | 0.248 | 0.313 | 0.546 |
| 2a. Qdrant vector | 4.0 | 4.9 | 6.0 | 10–30 / 40–100 | 0.393 | 0.457 | 0.673 |
| 2b. ES vector (kNN) | 5.6 | 7.4 | 8.3 | – | 0.392 | 0.457 | 0.669 |
| 3a. ES hybrid, score sum (1 request) | 8.0 | 11.1 | 12.8 | 20–40 / 60–120 | 0.264 | 0.331 | 0.576 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 6.2 | 7.7 | 8.9 | 20–40 / 60–120 | 0.352 | 0.430 | 0.686 |
| 4. ES BM25 + Qdrant vector, app RRF | 6.0 | 7.4 | 8.5 | 30–60 / 80–180 | 0.351 | 0.428 | 0.687 |
| 5. Hybrid 3b + cross-encoder rerank | 169.0 | 174.9 | 177.9 | 80–180 / 200–500 | 0.371 | 0.450 | 0.622 |

Architecture 5 breakdown: retrieval p50 7.9 ms + cross-encoder over 50 candidates p50 **160.8 ms** (chat estimate for reranking: 50–300 ms).

Server-side hybrid in Elasticsearch (the `rrf` and `linear` retrievers) returned **403: needs a paid license** on the free basic license, so it is not in the table. The free options are 3a and 3b.

### Reranking cost vs depth

| Candidates reranked | Rerank p50 ms | Rerank p95 ms | nDCG@10 |
|---:|---:|---:|---:|
| 0 (no rerank, hybrid 3b) | – | – | 0.377 |
| 10 | 35.1 | 37.2 | 0.394 |
| 20 | 68.6 | 70.0 | 0.406 |
| 50 | 165.8 | 169.2 | 0.393 |
| 100 | 252.2 | 269.6 | 0.385 |

(first 100 test queries)

## 3. Under concurrent load

**Not an equal-hardware comparison:** here the two-engine architecture (4) has 4 CPUs and the Elasticsearch-only ones have 2. See `FAIR_LOAD.md` for equal CPU budgets, where single-engine hybrid (3b) out-performs the two-engine split.

| Architecture | 1 client: QPS · p50 · p95 ms | 4 clients: QPS · p50 · p95 ms | 16 clients: QPS · p50 · p95 ms |
|---|---:|---:|---:|
| 1. ES BM25 | 236 · 4.2 · 5.0 | 521 · 4.8 · 40.5 | 477 · 16.5 · 76.3 |
| 2a. Qdrant vector | 308 · 3.1 · 4.1 | 561 · 6.8 · 9.7 | 514 · 27.9 · 50.5 |
| 2b. ES vector (kNN) | 203 · 4.8 · 6.0 | 492 · 5.3 · 36.7 | 467 · 18.2 · 76.0 |
| 3a. ES hybrid, score sum (1 request) | 139 · 7.0 · 9.8 | 317 · 7.6 · 48.2 | 302 · 72.3 · 85.4 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 183 · 5.4 · 6.0 | 245 · 8.7 · 57.6 | 246 · 78.9 · 99.2 |
| 4. ES BM25 + Qdrant vector, app RRF | 162 · 5.5 · 6.3 | 339 · 11.6 · 15.3 | 342 · 45.3 · 66.3 |
| 5. Hybrid 3b + cross-encoder rerank | 6 · 170.1 · 172.7 | 6 · 642.2 · 874.8 | 1 · 22,072.6 · 22,086.2 |

Load generator is a Python thread pool on the same machine as the engines; at high client counts it competes with them for CPU. Elasticsearch is capped at 2 CPUs and tops out around 600–700 requests/s here, so 3b (two ES requests per query) saturates it at half the query rate. Architecture 4 spreads its two requests over two engines with 2 CPUs each, so it has twice the hardware: its better scaling is partly that, not only the design.

## 4a. Freshness: change → searchable (default 1 s refresh)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.2 | 2.2 | 3.2 | 5–100 |
| chunk | 0.5 | 0.9 | 1.9 | 5–50 |
| embed | 21.9 | 54.3 | 132.0 | 50–300 |
| ES index write | 12.8 | 14.7 | 20.5 | 10–100 |
| Qdrant upsert (wait=true) | 5.6 | 8.1 | 18.7 | – |
| offset commit | 1.1 | 1.5 | 3.5 | – |
| ES write returned → visible to search | 541.9 | 991.2 | 1,007.7 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 583.1 | 1,026.9 | 1,056.4 |
| Qdrant searchable | 54.3 | 101.8 | 175.3 |
| both searchable | 583.1 | 1,026.9 | 1,056.4 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4b. Freshness: change → searchable (`refresh=wait_for` on every write, same 5/s load: the worker falls behind)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 79,506.2 | 152,018.9 | 158,446.3 | 5–100 |
| chunk | 0.4 | 0.8 | 1.8 | 5–50 |
| embed | 27.9 | 69.9 | 153.2 | 50–300 |
| ES index write | 970.6 | 983.2 | 988.8 | 10–100 |
| Qdrant upsert (wait=true) | 7.4 | 9.6 | 22.2 | – |
| offset commit | 1.2 | 2.1 | 2.7 | – |
| ES write returned → visible to search | 12.8 | 24.5 | 25.2 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 63,972.1 | 121,458.2 | 126,589.1 |
| Qdrant searchable | 63,975.2 | 121,460.8 | 126,591.9 |
| both searchable | 63,975.2 | 121,460.8 | 126,591.9 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4c. Freshness: change → searchable (`refresh=wait_for`, at a rate the worker can sustain)

60 new documents published to Redpanda at 0.5/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.5 | 2.3 | 3.9 | 5–100 |
| chunk | 0.6 | 1.3 | 3.3 | 5–50 |
| embed | 25.6 | 55.4 | 153.0 | 50–300 |
| ES index write | 691.8 | 982.5 | 1,004.7 | 10–100 |
| Qdrant upsert (wait=true) | 7.4 | 9.6 | 14.2 | – |
| offset commit | 1.2 | 1.9 | 2.2 | – |
| ES write returned → visible to search | 11.3 | 23.8 | 25.2 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 720.9 | 1,041.1 | 1,072.8 |
| Qdrant searchable | 730.9 | 1,043.3 | 1,075.2 |
| both searchable | 730.9 | 1,043.3 | 1,075.2 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## Caveats

- One laptop: engines, load generator and models share CPUs. Production clusters with dedicated nodes and GPUs will differ, mostly in embedding/reranking speed and in throughput under load.
- Small corpus: the whole index fits in memory. Latency at 10M+ chunks depends on memory, sharding and quantization; rerun with `--dataset fiqa` (57K docs) or `trec-covid` (171K) to see the trend.
- Model inference ran on the GPU (`cuda`). Search ran on the CPU in Docker, with the same limits as on the M1, so retrieval timings compare directly; model timings do not.
- Latencies are client-observed round trips through the official Python clients, so they include client overhead (Qdrant's client validates responses with pydantic, which adds about a millisecond).
- Not measured here: document extraction (PDF/OCR), multi-tenant filtering, replicas, failures.
