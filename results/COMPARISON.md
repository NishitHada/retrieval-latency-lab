# Corpus size effect: scifact vs fiqa

Same machine, settings and models for every dataset. Per-dataset detail is in REPORT_<dataset>.md.

## Corpus and ingestion

| | scifact | fiqa |
|---|---:|---:|
| Documents | 5,183 | 57,638 |
| Chunks | 6,367 | 63,725 |
| Avg tokens per chunk | 291 | 165 |
| Embedding time (s) | 301 | 1,796 |
| Embedding throughput (chunks/s) | 21.2 | 35.5 |
| Embedding throughput (tokens/s) | 6,150 | 5,836 |
| ES bulk (chunks/s) | 2,220 | 3,190 |
| Qdrant upsert (chunks/s) | 5,205 | 5,156 |
| Qdrant HNSW build (s) | 3.1 | 30.2 |
| Embedding share of ingest time | 96% | 95% |
| ES index size (MB) | 16.9 | 140.7 |

## Single-client retrieval latency, p50 / p95 ms

| Architecture | scifact | fiqa |
|---|---:|---:|
| 1. ES BM25 | 3.6 / 7.3 | 4.3 / 8.8 |
| 2a. Qdrant vector | 6.2 / 6.8 | 4.9 / 7.7 |
| 2b. ES vector (kNN) | 4.4 / 8.2 | 4.9 / 10.1 |
| 3a. ES hybrid, score sum (1 request) | 5.1 / 8.8 | 7.7 / 14.5 |
| 3b. ES hybrid, app RRF (2 parallel requests) | 4.5 / 7.8 | 5.1 / 10.2 |
| 4. ES BM25 + Qdrant vector, app RRF | 6.6 / 8.0 | 5.4 / 9.9 |
| 5. Hybrid 3b + cross-encoder rerank | 1,715.1 / 1,862.9 | 1,314.4 / 1,464.2 |
| Query embedding | 23.0 / 25.6 | 15.2 / 17.0 |

## Quality, nDCG@10 (Recall@100)

| Architecture | scifact | fiqa |
|---|---:|---:|
| 1. ES BM25 | 0.653 (0.913) | 0.248 (0.546) |
| 2a. Qdrant vector | 0.708 (0.943) | 0.393 (0.675) |
| 2b. ES vector (kNN) | 0.708 (0.943) | 0.388 (0.667) |
| 3a. ES hybrid, score sum (1 request) | 0.664 (0.919) | 0.263 (0.576) |
| 3b. ES hybrid, app RRF (2 parallel requests) | 0.716 (0.958) | 0.348 (0.687) |
| 4. ES BM25 + Qdrant vector, app RRF | 0.719 (0.958) | 0.353 (0.686) |
| 5. Hybrid 3b + cross-encoder rerank | 0.695 (0.937) | 0.371 (0.625) |

## Throughput at 16 clients, QPS (p95 ms)

| Architecture | scifact | fiqa |
|---|---:|---:|
| 1. ES BM25 | 609 (72.3) | 558 (72.5) |
| 2a. Qdrant vector | 494 (57.8) | 633 (44.8) |
| 2b. ES vector (kNN) | 494 (75.6) | 516 (73.1) |
| 3a. ES hybrid, score sum (1 request) | 401 (82.0) | 296 (90.2) |
| 3b. ES hybrid, app RRF (2 parallel requests) | 271 (95.7) | 265 (99.1) |
| 4. ES BM25 + Qdrant vector, app RRF | 396 (64.6) | 423 (60.5) |
| 5. Hybrid 3b + cross-encoder rerank | 1 (19,526.4) | 1 (16,467.7) |

## Freshness with default refresh, published → searchable p50 / p95 ms

| | scifact | fiqa |
|---|---:|---:|
| ES searchable | 593.3 / 1,060.1 | 604.2 / 1,071.4 |
| Qdrant searchable | 76.4 / 173.7 | 77.7 / 120.8 |
| both searchable | 593.3 / 1,060.1 | 604.2 / 1,071.4 |
| embed stage (one doc) | 55.0 / 136.6 | 44.4 / 82.8 |
