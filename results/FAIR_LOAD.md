# Load test with equal CPU budgets

Every architecture gets the same total engine CPUs. Elasticsearch-only architectures run on Elasticsearch with the whole budget; Qdrant-only on Qdrant with the whole budget; the two-engine architecture splits it half and half. Engines are restarted after each limit change (they size thread pools at startup) and warmed up before measuring. 15 s per level. The load generator runs as 4 Python processes on the same laptop.

**Read the 2-CPU tables as the clean comparison.** At 4 CPUs the engines plus the load generator fill all 8 cores of the M1 (half are slower efficiency cores), so 4-CPU numbers are lower bounds.

**Peak QPS** is the best of the client counts tested (1, 4, 16). Where an architecture was run more than once, the range across repeats is shown.

## scifact, 2 CPUs per architecture

| Architecture | How the CPUs are used | Peak QPS | QPS per CPU | p95 ms at peak | p50 ms, 1 client |
|---|---|---:|---:|---:|---:|
| 1. ES BM25 | Elasticsearch 2 | 705 | 353 | 19.2 | 3.8 |
| 2b. ES vector (kNN) | Elasticsearch 2 | 588 | 294 | 21.4 | 4.9 |
| 2a. Qdrant vector | Qdrant 2 | 515 | 257 | 57.0 | 6.8 |
| 3a. ES hybrid, score sum (1 request) | Elasticsearch 2 | 470 | 235 | 29.0 | 5.6 |
| 3b. ES hybrid, app RRF (2 parallel requests) | Elasticsearch 2 | 294 | 147 | 90.3 | 5.1 |
| 4. ES BM25 + Qdrant vector, app RRF | Elasticsearch 1 + Qdrant 1 | 179 | 90 | 70.0 | 7.2 |

## scifact, 4 CPUs per architecture

| Architecture | How the CPUs are used | Peak QPS | QPS per CPU | p95 ms at peak | p50 ms, 1 client |
|---|---|---:|---:|---:|---:|
| 1. ES BM25 | Elasticsearch 4 | 977 (974–981) | 244 | 49.0 | 3.5 |
| 2b. ES vector (kNN) | Elasticsearch 4 | 761 (736–787) | 190 | 31.8 | 4.6 |
| 2a. Qdrant vector | Qdrant 4 | 735 (697–772) | 184 | 42.5 | 6.8 |
| 3a. ES hybrid, score sum (1 request) | Elasticsearch 4 | 668 (653–683) | 167 | 60.3 | 5.3 |
| 3b. ES hybrid, app RRF (2 parallel requests) | Elasticsearch 4 | 484 (483–486) | 121 | 19.4 | 5.0 |
| 4. ES BM25 + Qdrant vector, app RRF | Elasticsearch 2 + Qdrant 2 | 309 (309–309) | 77 | 100.3 | 7.2 |

## fiqa, 2 CPUs per architecture

| Architecture | How the CPUs are used | Peak QPS | QPS per CPU | p95 ms at peak | p50 ms, 1 client |
|---|---|---:|---:|---:|---:|
| 1. ES BM25 | Elasticsearch 2 | 617 | 308 | 27.3 | 4.1 |
| 2a. Qdrant vector | Qdrant 2 | 567 | 284 | 53.5 | 4.9 |
| 2b. ES vector (kNN) | Elasticsearch 2 | 518 | 259 | 27.0 | 5.2 |
| 3a. ES hybrid, score sum (1 request) | Elasticsearch 2 | 311 | 156 | 44.3 | 7.7 |
| 3b. ES hybrid, app RRF (2 parallel requests) | Elasticsearch 2 | 258 | 129 | 91.5 | 5.7 |
| 4. ES BM25 + Qdrant vector, app RRF | Elasticsearch 1 + Qdrant 1 | 235 | 117 | 53.5 | 5.6 |

## fiqa, 4 CPUs per architecture

| Architecture | How the CPUs are used | Peak QPS | QPS per CPU | p95 ms at peak | p50 ms, 1 client |
|---|---|---:|---:|---:|---:|
| 1. ES BM25 | Elasticsearch 4 | 865 (839–890) | 216 | 29.2 | 4.0 |
| 2b. ES vector (kNN) | Elasticsearch 4 | 692 (685–699) | 173 | 33.4 | 5.1 |
| 2a. Qdrant vector | Qdrant 4 | 684 (610–758) | 171 | 45.6 | 4.9 |
| 3a. ES hybrid, score sum (1 request) | Elasticsearch 4 | 479 (477–482) | 120 | 11.4 | 7.4 |
| 3b. ES hybrid, app RRF (2 parallel requests) | Elasticsearch 4 | 411 (397–425) | 103 | 23.6 | 5.6 |
| 4. ES BM25 + Qdrant vector, app RRF | Elasticsearch 2 + Qdrant 2 | 367 (348–387) | 92 | 53.5 | 5.6 |

