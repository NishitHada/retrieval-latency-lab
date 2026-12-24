# Postgres + pgvector as the single engine

Postgres 17 with pgvector 0.8.1, in a container limited to 2 CPUs and 3 GB like Elasticsearch, holding the same chunks and the same bge-small embeddings (exported from the Elasticsearch index), so only the engine differs. Keyword search is Postgres's built-in full-text search: English stemming, title weighted 1.5x, any query word may match, ranked by `ts_rank` (no inverse document frequency, unlike BM25). Vectors: HNSW, m=16, ef_construction=100, ef_search=200, as in the other engines. Hybrid: RRF (k=60) over 100 candidates per branch, either in one SQL statement or in the application.

Code: `bench/pg.py` (schema, load), `pg_query.py`, `pg_filter.py`, `pg_exact.py`, `pg_freshness.py`.

## Quality and latency

nDCG@10 over all test queries; p50 is one client, round trip, three rounds interleaved with the other engines. Peak = highest queries per second over 1, 4 and 16 clients, engine limited to 2 CPUs, two runs.

### SciFact (science, 5K docs)

| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |
|---|---|---|---|---|
| Elasticsearch BM25 | 0.653 | 0.913 | 4.5 | 739 / 676 |
| Postgres full-text (ts_rank) | 0.596 | 0.855 | 9.0 | 184 / 182 |
| Elasticsearch vector | 0.708 | 0.943 | 5.8 | 619 / 576 |
| Qdrant vector | 0.708 | 0.943 | 7.8 | - |
| pgvector HNSW | 0.708 | 0.943 | 13.2 | 125 / 117 |
| Elasticsearch hybrid (app RRF) | 0.716 | 0.958 | 6.5 | 286 / 248 |
| Postgres hybrid (RRF in SQL, 1 request) | 0.687 | 0.948 | 21.1 | 76 / 77 |
| Postgres hybrid (app RRF, 2 requests) | 0.684 | 0.948 | 13.2 | 72 / 69 |

Paired bootstrap, nDCG@10 difference (95% interval; real if it excludes 0):

- Postgres full-text (ts_rank) minus Elasticsearch BM25: -0.057 [-0.086, -0.029]
- pgvector HNSW minus Elasticsearch vector: -0.000 [-0.000, +0.000]
- Postgres hybrid (RRF in SQL, 1 request) minus Elasticsearch hybrid (app RRF): -0.029 [-0.052, -0.008]
- Postgres hybrid (app RRF, 2 requests) minus Elasticsearch hybrid (app RRF): -0.032 [-0.054, -0.011]
- Postgres hybrid (RRF in SQL, 1 request) minus pgvector HNSW: -0.021 [-0.049, +0.007]

### FiQA (finance, 57K docs)

| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |
|---|---|---|---|---|
| Elasticsearch BM25 | 0.248 | 0.546 | 4.9 | 642 / 691 |
| Postgres full-text (ts_rank) | 0.184 | 0.415 | 32.8 | 47 / 46 |
| Elasticsearch vector | 0.388 | 0.667 | 6.2 | 593 / 555 |
| Qdrant vector | 0.393 | 0.675 | 6.1 | - |
| pgvector HNSW | 0.398 | 0.682 | 3.8 | 617 / 622 |
| Elasticsearch hybrid (app RRF) | 0.348 | 0.687 | 6.8 | 275 / 279 |
| Postgres hybrid (RRF in SQL, 1 request) | 0.324 | 0.666 | 36.3 | 43 / 43 |
| Postgres hybrid (app RRF, 2 requests) | 0.323 | 0.664 | 33.2 | 41 / 40 |

Paired bootstrap, nDCG@10 difference (95% interval; real if it excludes 0):

- Postgres full-text (ts_rank) minus Elasticsearch BM25: -0.064 [-0.082, -0.046]
- pgvector HNSW minus Elasticsearch vector: +0.010 [+0.004, +0.017]
- Postgres hybrid (RRF in SQL, 1 request) minus Elasticsearch hybrid (app RRF): -0.024 [-0.040, -0.008]
- Postgres hybrid (app RRF, 2 requests) minus Elasticsearch hybrid (app RRF): -0.025 [-0.041, -0.009]
- Postgres hybrid (RRF in SQL, 1 request) minus pgvector HNSW: -0.074 [-0.093, -0.054]

On SciFact (6,367 chunks) Postgres's planner chose an exact scan (read every row, sort by distance) over the HNSW index: same results as exact search, but about 120 queries/s instead of about 620 with the index on FiQA. On FiQA it used the index.

## Loading (embeddings already computed)

| | Postgres: COPY | + full-text index | + HNSW index | Elasticsearch: bulk + refresh + merge | Qdrant: upsert + index build |
|---|---|---|---|---|---|
| SciFact (science, 5K docs) | 1.1 s | 0.2 s | 1.2 s | 4.3 s | 4.4 s |
| FiQA (finance, 57K docs) | 6.5 s | 1.1 s | 19.6 s | 34.2 s | 42.6 s |

FiQA table with indexes: 343 MB (HNSW 124 MB, full-text 18 MB). Embedding the documents (30 min on the M1's CPU) dwarfs all of these.

## Filtered vector search (FiQA)

Top 10 nearest chunks among documents in a subset (a stand-in for a tenant or permission filter), 300 queries, compared with the exact filtered answer. pgvector applies the filter to what the HNSW scan returns; Qdrant and Elasticsearch filter during the graph search.

| Filter keeps | Engine | Results returned (of 10) | Queries short of 10 | Recall@10 | p50 ms |
|---|---|---|---|---|---|
| 50% | pgvector, ef_search 40 (default) | 10.0 | 0 | 0.939 | 1.2 |
| 50% | pgvector, ef_search 200 | 10.0 | 0 | 0.994 | 2.6 |
| 50% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.994 | 2.7 |
| 50% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.994 | 2.6 |
| 50% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 0.998 | 5.0 |
| 50% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 0.972 | 3.8 |
| 10% | pgvector, ef_search 40 (default) | 3.9 | 299 | 0.390 | 1.0 |
| 10% | pgvector, ef_search 200 | 10.0 | 1 | 0.966 | 2.6 |
| 10% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.967 | 2.7 |
| 10% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.966 | 2.7 |
| 10% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 1.000 | 6.6 |
| 10% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 0.939 | 3.8 |
| 1% | pgvector, ef_search 40 (default) | 0.3 | 300 | 0.033 | 1.0 |
| 1% | pgvector, ef_search 200 | 1.8 | 300 | 0.180 | 2.6 |
| 1% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.982 | 10.4 |
| 1% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.947 | 10.6 |
| 1% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 1.000 | 3.3 |
| 1% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 1.000 | 2.3 |

Postgres used the HNSW index in every case (no index on the filter column).

## Exact identifiers

The 300 known-item identifiers per dataset from `EXACT_MATCH.md`, each in exactly one document. Right document in the top 10, small embedding model. "Question" wraps the code: "What does X refer to?"

| Dataset | Query | Elasticsearch BM25 | Postgres full-text | Vector | Elasticsearch hybrid | Postgres hybrid |
|---|---|---|---|---|---|---|
| fiqa | bare | 81% | 76% | 12% | 77% | 74% |
| fiqa | question | 68% | 12% | 10% | 62% | 17% |
| scifact | bare | 97% | 93% | 40% | 93% | 92% |
| scifact | question | 67% | 36% | 39% | 69% | 58% |

Postgres's parser splits and stems codes (`1099-S` becomes `1099`; `s` is a stop word). Without inverse document frequency, the generic words in the question ("refer") count as much as the rare code, so the question form collapses.

## Write to searchable (FiQA)

200 documents at 5 per second, written directly (no queue): one transaction inserts the chunks and commits, then a vector search and a filter query check visibility.

- Insert + commit (HNSW and full-text indexes updated): p50 12.9 ms, p95 19.5 ms. For comparison: Elasticsearch index write 6.9 ms plus Qdrant upsert 4.0 ms (p50).
- Visible to the first search after commit, every time (0 retries); that search took p50 5.2 ms. Elasticsearch with its 1 s refresh: searchable after p50 604 ms; Qdrant 78 ms (both through the Kafka pipeline, so a few ms of queue are included).

## Reading it

- **pgvector's vector search was as good as Elasticsearch's and Qdrant's** on these sizes: same or slightly better nDCG, similar latency and peak throughput on FiQA when the index was used.
- **Postgres's built-in keyword search was the weak part.** Lower quality than BM25 on both datasets (a real gap), and on FiQA about 14x lower peak throughput: an OR query ranks every matching row. So Postgres hybrid was both worse and slower than Elasticsearch hybrid. A BM25 extension (for example ParadeDB's pg_search or VectorChord-BM25) would change this; I didn't test one.
- **Hybrid was again worse than vector only on finance** (-0.074 in Postgres), and tied on science.
- **Filters: pgvector's defaults lose results.** With a filter keeping 10% of the corpus, pgvector at its default ef_search returned 3.9 results instead of 10; at 1%, 0.3. Raising ef_search helps until the filter gets selective; iterative scans (`hnsw.iterative_scan`, pgvector 0.8+) restored all 10 at a few ms more. Qdrant and Elasticsearch returned 10 every time.
- **Freshness is Postgres's strength:** a committed row is searchable at once, inside the same transaction as the rest of your data. No refresh interval to wait for or tune.

Caveats: one laptop (M1), two public datasets, default `ts_rank`, no BM25 extension, single Postgres node with modest settings (`shared_buffers` 1 GB). Larger corpora shift the planner, index build times and memory needs.
