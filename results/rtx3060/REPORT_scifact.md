# Retrieval latency lab: measured results (scifact)

Measured on one laptop, not a production cluster. Use these as real reference points for the shape of the tradeoffs (what is expensive, what is cheap, how things scale with load), not as numbers to quote for a production deployment.

## Setup

- Machine: 12th Gen Intel(R) Core(TM) i7-12700H · 20 CPUs · 11.7 GB RAM · NVIDIA GeForce RTX 3060 Laptop GPU (6.0 GB), on AC power
- Containers: elasticsearch 2 CPU / 3 GB (2 GB heap), qdrant 2 CPU / 3 GB, redpanda 1 CPU
- Elasticsearch 9.5.7 (basic license) · Qdrant 1.20.3 · Redpanda as the Kafka-compatible queue
- Embedding model: bge-small-en-v1.5 (384 dims) · reranker: ms-marco-MiniLM-L-6-v2 · inference on **cuda**
- Both engines use float32 HNSW, m=16, ef_construction=100, search ef / num_candidates=200, 100 candidates per branch; one shard, no replicas
- Corpus: 5,183 docs → 6,367 chunks (1,849,649 tokens)
- Queries: 300 labelled test queries × 3 rounds, architectures interleaved in random order; warm caches

## 1. Bulk ingestion (backfill)

| Stage | Time (s) | Throughput |
|---|---:|---:|
| Chunking (tokenizer-based) | 3.0 | 1,746 docs/s |
| Embedding | 37.4 | 170.4 chunks/s · 49,499 tokens/s |
| Elasticsearch bulk (4 threads, refresh off) | 6.1 | 1,037 chunks/s |
| Elasticsearch refresh after load | 0.52 | |
| Qdrant upsert (batches of 256) | 1.5 | 4,173 chunks/s |
| Qdrant HNSW build until green | 1.2 | |

Embedding was **71%** of total ingest time. Raw vectors: 9.3 MB; Elasticsearch index on disk (text + vectors + HNSW): 4.1 MB.

## 2. Query latency and quality (single client)

Query embedding (one query, cuda): p50 **13.5 ms**, p95 25.7 ms (chat estimate: 20–100 ms). Retrieval latencies below use the vector already computed, so add this for architectures that need a vector.

| Architecture | p50 ms | p95 ms | p99 ms | Chat estimate p50 / p95 | nDCG@10 | Recall@10 | Recall@100 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1. ES BM25 | 6.0 | 9.5 | 11.2 | 10–25 / 40–80 | 0.653 | 0.789 | 0.913 |
| 2a. Qdrant vector | 4.2 | 6.2 | 8.3 | 10–30 / 40–100 | 0.708 | 0.831 | 0.943 |
| 2b. ES vector (kNN) | 6.8 | 10.6 | 13.8 | – | 0.703 | 0.825 | 0.928 |
| 3a. ES hybrid, score sum (1 request) | 7.8 | 12.0 | 15.4 | 20–40 / 60–120 | 0.662 | 0.811 | 0.921 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 7.2 | 11.3 | 13.9 | 20–40 / 60–120 | 0.710 | 0.845 | 0.958 |
| 4. ES BM25 + Qdrant vector, app RRF | 6.8 | 10.7 | 13.2 | 30–60 / 80–180 | 0.719 | 0.858 | 0.958 |
| 5. Hybrid 3b + cross-encoder rerank | 209.4 | 238.8 | 265.0 | 80–180 / 200–500 | 0.692 | 0.821 | 0.934 |

Architecture 5 breakdown: retrieval p50 10.0 ms + cross-encoder over 50 candidates p50 **199.4 ms** (chat estimate for reranking: 50–300 ms).

Server-side hybrid in Elasticsearch (the `rrf` and `linear` retrievers) returned **403: needs a paid license** on the free basic license, so it is not in the table. The free options are 3a and 3b.

### Reranking cost vs depth

| Candidates reranked | Rerank p50 ms | Rerank p95 ms | nDCG@10 |
|---:|---:|---:|---:|
| 0 (no rerank, hybrid 3b) | – | – | 0.767 |
| 10 | 43.4 | 50.6 | 0.748 |
| 20 | 81.7 | 87.4 | 0.741 |
| 50 | 204.6 | 214.2 | 0.717 |
| 100 | 345.7 | 383.7 | 0.716 |

(first 100 test queries)

## 3. Under concurrent load

**Not an equal-hardware comparison:** here the two-engine architecture (4) has 4 CPUs and the Elasticsearch-only ones have 2. See `FAIR_LOAD.md` for equal CPU budgets, where single-engine hybrid (3b) out-performs the two-engine split.

| Architecture | 1 client: QPS · p50 · p95 ms | 4 clients: QPS · p50 · p95 ms | 16 clients: QPS · p50 · p95 ms |
|---|---:|---:|---:|
| 1. ES BM25 | 236 · 4.2 · 4.9 | 512 · 4.8 · 39.1 | 517 · 14.9 · 75.6 |
| 2a. Qdrant vector | 326 · 3.0 · 3.5 | 536 · 6.9 · 9.7 | 557 · 26.8 · 41.1 |
| 2b. ES vector (kNN) | 218 · 4.5 · 5.4 | 523 · 5.1 · 34.0 | 509 · 17.0 · 73.5 |
| 3a. ES hybrid, score sum (1 request) | 199 · 4.9 · 5.9 | 454 · 5.8 · 38.2 | 434 · 18.6 · 77.5 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 192 · 5.1 · 5.9 | 269 · 8.3 · 54.3 | 263 · 73.4 · 96.0 |
| 4. ES BM25 + Qdrant vector, app RRF | 151 · 5.6 · 6.9 | 317 · 12.4 · 16.5 | 315 · 48.8 · 74.1 |
| 5. Hybrid 3b + cross-encoder rerank | 5 · 202.2 · 215.1 | 5 · 755.7 · 1,063.0 | 3 · 2,896.9 · 3,210.4 |

Load generator is a Python thread pool on the same machine as the engines; at high client counts it competes with them for CPU. Elasticsearch is capped at 2 CPUs and tops out around 600–700 requests/s here, so 3b (two ES requests per query) saturates it at half the query rate. Architecture 4 spreads its two requests over two engines with 2 CPUs each, so it has twice the hardware: its better scaling is partly that, not only the design.

## 4a. Freshness: change → searchable (default 1 s refresh)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.1 | 1.8 | 3.4 | 5–100 |
| chunk | 0.8 | 1.6 | 2.0 | 5–50 |
| embed | 33.8 | 105.7 | 135.4 | 50–300 |
| ES index write | 13.2 | 20.0 | 53.2 | 10–100 |
| Qdrant upsert (wait=true) | 6.2 | 15.1 | 21.8 | – |
| offset commit | 1.0 | 2.4 | 3.5 | – |
| ES write returned → visible to search | 529.4 | 982.2 | 1,009.0 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 588.7 | 1,035.0 | 1,089.0 |
| Qdrant searchable | 79.0 | 152.9 | 180.3 |
| both searchable | 588.7 | 1,035.0 | 1,089.0 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4b. Freshness: change → searchable (`refresh=wait_for` on every write, same 5/s load: the worker falls behind)

200 new documents published to Redpanda at 5.0/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 80,337.5 | 152,612.0 | 159,028.2 | 5–100 |
| chunk | 0.8 | 1.5 | 2.2 | 5–50 |
| embed | 52.6 | 169.3 | 178.3 | 50–300 |
| ES index write | 945.4 | 974.7 | 989.1 | 10–100 |
| Qdrant upsert (wait=true) | 6.8 | 14.7 | 57.6 | – |
| offset commit | 1.2 | 2.3 | 4.9 | – |
| ES write returned → visible to search | 13.2 | 25.1 | 28.4 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 64,379.8 | 121,434.5 | 126,519.1 |
| Qdrant searchable | 64,382.4 | 121,442.3 | 126,532.6 |
| both searchable | 64,382.4 | 121,442.3 | 126,532.6 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## 4c. Freshness: change → searchable (`refresh=wait_for`, at a rate the worker can sustain)

60 new documents published to Redpanda at 0.5/s; a separate worker process consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober searches both engines every 20 ms.

| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |
|---|---:|---:|---:|---|
| queue (produce -> consume) | 1.2 | 1.7 | 4.7 | 5–100 |
| chunk | 0.8 | 2.0 | 2.6 | 5–50 |
| embed | 48.6 | 140.6 | 149.3 | 50–300 |
| ES index write | 788.5 | 989.7 | 1,001.6 | 10–100 |
| Qdrant upsert (wait=true) | 7.0 | 10.4 | 15.6 | – |
| offset commit | 1.4 | 2.2 | 2.3 | – |
| ES write returned → visible to search | 12.5 | 24.4 | 26.1 | 0–1,000 |

| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|
| ES searchable | 879.9 | 1,075.3 | 1,093.5 |
| Qdrant searchable | 884.7 | 1,077.7 | 1,096.1 |
| both searchable | 884.7 | 1,077.7 | 1,096.1 |

Chat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.

## Caveats

- One laptop: engines, load generator and models share CPUs. Production clusters with dedicated nodes and GPUs will differ, mostly in embedding/reranking speed and in throughput under load.
- Small corpus: the whole index fits in memory. Latency at 10M+ chunks depends on memory, sharding and quantization; rerun with `--dataset fiqa` (57K docs) or `trec-covid` (171K) to see the trend.
- Model inference ran on the GPU (`cuda`). Search ran on the CPU in Docker, with the same limits as on the M1, so retrieval timings compare directly; model timings do not.
- Latencies are client-observed round trips through the official Python clients, so they include client overhead (Qdrant's client validates responses with pydantic, which adds about a millisecond).
- Not measured here: document extraction (PDF/OCR), multi-tenant filtering, replicas, failures.
