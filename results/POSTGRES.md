# Postgres as the single engine: pgvector, built-in full-text search and pg_search BM25

Two Postgres 17 containers, each limited to 2 CPUs and 3 GB like Elasticsearch, holding the same chunks and the same bge-small embeddings (exported from the Elasticsearch index), so only the engine differs:

- **Postgres + pgvector 0.8.1**, keyword search with Postgres's built-in full-text search: English stemming, title weighted 1.5x, any query word may match, ranked by `ts_rank` (no inverse document frequency, unlike BM25).
- **ParadeDB** (Postgres + pg_search 0.28.4 + pgvector 0.8.7), keyword search with pg_search's BM25: English stemmer and stop words, title boosted 1.5x, any query word may match (`|||`), top-K by score.

Vectors: HNSW, m=16, ef_construction=100, ef_search=200, as in the other engines. Hybrid: RRF (k=60) over 100 candidates per branch, in one SQL statement or in the application. All timing runs on AC power with sleep blocked (an earlier run on battery, interrupted by sleep, was discarded).

Code: `bench/pg.py` (schema, load; `PG_ENGINE=paradedb` switches engine), `pg_query.py`, `pg_exact.py`, `pg_filter.py`, `pg_filter_fixes.py`, `pg_vector_tuning.py`, `pg_freshness.py`.

## Quality, latency and throughput

nDCG@10 over all test queries. p50: one client, round trip, three rounds interleaved with the other engines. Peak: highest queries per second over 1, 4 and 16 clients, engine limited to 2 CPUs, two runs. Elasticsearch and Qdrant rows are from the plain-Postgres session (the ParadeDB session measured them again, within a few percent).

### SciFact (science, 5K docs)

| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |
|---|---|---|---|---|
| Elasticsearch BM25 | 0.653 | 0.913 | 4.6 | 764 / 778 |
| Postgres built-in full-text (ts_rank) | 0.596 | 0.855 | 9.0 | 202 / 206 |
| ParadeDB pg_search BM25 | 0.648 | 0.896 | 1.8 | 2012 / 1953 |
| Elasticsearch vector | 0.708 | 0.943 | 5.9 | 634 / 650 |
| Qdrant vector | 0.708 | 0.943 | 8.1 | - |
| pgvector HNSW | 0.708 | 0.943 | 13.4 | 131 / 133 |
| Elasticsearch hybrid (app RRF) | 0.716 | 0.958 | 6.7 | 304 / 304 |
| Postgres hybrid, built-in full-text (RRF in SQL) | 0.687 | 0.948 | 21.3 | 79 / 81 |
| Postgres hybrid, built-in full-text (app RRF) | 0.684 | 0.948 | 13.6 | 73 / 75 |
| ParadeDB hybrid, BM25 (RRF in SQL) | 0.708 | 0.947 | 15.1 | 119 / 117 |
| ParadeDB hybrid, BM25 (app RRF) | 0.708 | 0.947 | 13.8 | 117 / 116 |

Paired bootstrap, nDCG@10 difference (95% interval; a real difference if it excludes 0):

- Built-in full-text minus Elasticsearch BM25: -0.057 [-0.086, -0.029]
- pg_search BM25 minus Elasticsearch BM25: -0.005 [-0.026, +0.016]
- pgvector minus Elasticsearch vector: -0.000 [-0.000, +0.000]
- Postgres hybrid (built-in, SQL) minus Elasticsearch hybrid: -0.029 [-0.052, -0.008]
- ParadeDB hybrid (BM25, SQL) minus Elasticsearch hybrid: -0.008 [-0.026, +0.010]
- ParadeDB hybrid (BM25, SQL) minus pgvector alone: +0.001 [-0.023, +0.023]

### FiQA (finance, 57K docs)

| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |
|---|---|---|---|---|
| Elasticsearch BM25 | 0.248 | 0.546 | 4.9 | 691 / 689 |
| Postgres built-in full-text (ts_rank) | 0.184 | 0.415 | 33.0 | 47 / 47 |
| ParadeDB pg_search BM25 | 0.243 | 0.548 | 4.0 | 600 / 601 |
| Elasticsearch vector | 0.388 | 0.667 | 6.1 | 554 / 595 |
| Qdrant vector | 0.393 | 0.675 | 6.1 | - |
| pgvector HNSW | 0.398 | 0.682 | 3.8 | 587 / 583 |
| Elasticsearch hybrid (app RRF) | 0.348 | 0.687 | 6.8 | 262 / 283 |
| Postgres hybrid, built-in full-text (RRF in SQL) | 0.324 | 0.666 | 36.5 | 42 / 42 |
| Postgres hybrid, built-in full-text (app RRF) | 0.323 | 0.664 | 33.6 | 40 / 39 |
| ParadeDB hybrid, BM25 (RRF in SQL) | 0.358 | 0.690 | 7.8 | 268 / 270 |
| ParadeDB hybrid, BM25 (app RRF) | 0.356 | 0.690 | 4.7 | 243 / 235 |

Paired bootstrap, nDCG@10 difference (95% interval; a real difference if it excludes 0):

- Built-in full-text minus Elasticsearch BM25: -0.064 [-0.082, -0.046]
- pg_search BM25 minus Elasticsearch BM25: -0.006 [-0.011, -0.001]
- pgvector minus Elasticsearch vector: +0.010 [+0.004, +0.017]
- Postgres hybrid (built-in, SQL) minus Elasticsearch hybrid: -0.024 [-0.040, -0.008]
- ParadeDB hybrid (BM25, SQL) minus Elasticsearch hybrid: +0.010 [+0.003, +0.019]
- ParadeDB hybrid (BM25, SQL) minus pgvector alone: -0.040 [-0.057, -0.023]

On SciFact (6,367 chunks) Postgres's planner chose an exact scan (read every row, sort by distance) over the HNSW index, in both containers: exact results, but about 130 queries/s instead of about 600 with the index on FiQA.

## Loading (embeddings already computed)

| | COPY | full-text (GIN) | pg_search BM25 | HNSW | Elasticsearch: bulk + refresh + merge | Qdrant: upsert + build |
|---|---|---|---|---|---|---|
| SciFact (science, 5K docs) | 1.1 s | 0.2 s | 0.3 s | 1.2 s | 4.3 s | 4.4 s |
| FiQA (finance, 57K docs) | 6.5 s | 1.1 s | 1.4 s | 19.6 s | 34.2 s | 42.6 s |

FiQA table with indexes: 343 MB (HNSW 124 MB, full-text 18 MB). Embedding the documents (30 min on the M1's CPU) dwarfs all of these.

## Exact identifiers

The 300 known-item identifiers per dataset from `EXACT_MATCH.md`, each in exactly one document. Right document in the top 10, small embedding model. "Question" wraps the code: "What does X refer to?"

| Dataset | Query | Elasticsearch BM25 | Postgres built-in | pg_search BM25 | Vector | Elasticsearch hybrid | Postgres hybrid (built-in) | ParadeDB hybrid |
|---|---|---|---|---|---|---|---|---|
| fiqa | bare | 81% | 76% | 81% | 12% | 77% | 74% | 80% |
| fiqa | question | 68% | 12% | 67% | 10% | 62% | 17% | 65% |
| scifact | bare | 97% | 93% | 95% | 40% | 93% | 92% | 92% |
| scifact | question | 67% | 36% | 43% | 39% | 69% | 58% | 59% |

Postgres's built-in parser drops `s` from `1099-S` as a stop word, and without inverse document frequency the generic words in the question ("refer") count as much as the rare code, so the question form collapses. pg_search keeps `1099` and `s`, as Elasticsearch does, and its BM25 matched Elasticsearch on finance. On science the question form still trailed (43% vs 67%).

## Filtered vector search (FiQA)

Top 10 nearest chunks among documents in a subset (a stand-in for a tenant or permission filter), 300 queries, compared with the exact filtered answer. pgvector applies the filter to what the HNSW scan returns; Qdrant and Elasticsearch filter during the graph search.

| Filter keeps | Engine | Results returned (of 10) | Queries short of 10 | Recall@10 | p50 ms |
|---|---|---|---|---|---|
| 50% | pgvector, ef_search 40 (default) | 10.0 | 0 | 0.939 | 1.2 |
| 50% | pgvector, ef_search 200 | 10.0 | 0 | 0.994 | 2.7 |
| 50% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.994 | 2.7 |
| 50% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.994 | 2.6 |
| 50% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 0.997 | 5.1 |
| 50% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 0.972 | 3.8 |
| 50% | pgvector, B-tree on bucket, ef_search 40, plan_cache_mode auto (default) | 10.0 | 0 | 0.939 | 1.1 |
| 50% | pgvector, B-tree on bucket, ef_search 200, plan_cache_mode auto (default) | 10.0 | 0 | 0.994 | 2.7 |
| 50% | pgvector, B-tree on bucket, ef_search 40, force_custom_plan | 10.0 | 0 | 0.939 | 1.0 |
| 50% | pgvector, B-tree on bucket, ef_search 200, force_custom_plan | 10.0 | 0 | 0.994 | 2.6 |
| 50% | pgvector, partial HNSW index, ef_search 40 | 10.0 | 0 | 0.960 | 0.9 |
| 50% | pgvector, partial HNSW index, ef_search 200 | 10.0 | 0 | 0.995 | 2.1 |
| 10% | pgvector, ef_search 40 (default) | 3.9 | 299 | 0.389 | 1.0 |
| 10% | pgvector, ef_search 200 | 10.0 | 1 | 0.966 | 2.6 |
| 10% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.967 | 2.7 |
| 10% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.966 | 2.7 |
| 10% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 1.000 | 6.7 |
| 10% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 0.939 | 4.0 |
| 10% | pgvector, B-tree on bucket, ef_search 40, plan_cache_mode auto (default) | 3.9 | 299 | 0.389 | 1.0 |
| 10% | pgvector, B-tree on bucket, ef_search 200, plan_cache_mode auto (default) | 10.0 | 1 | 0.966 | 2.7 |
| 10% | pgvector, B-tree on bucket, ef_search 40, force_custom_plan | 3.9 | 299 | 0.389 | 1.0 |
| 10% | pgvector, B-tree on bucket, ef_search 200, force_custom_plan | 10.0 | 1 | 0.966 | 2.7 |
| 10% | pgvector, partial HNSW index, ef_search 40 | 10.0 | 0 | 0.983 | 0.7 |
| 10% | pgvector, partial HNSW index, ef_search 200 | 10.0 | 0 | 0.998 | 1.2 |
| 1% | pgvector, ef_search 40 (default) | 0.3 | 300 | 0.033 | 1.0 |
| 1% | pgvector, ef_search 200 | 1.8 | 300 | 0.180 | 2.6 |
| 1% | pgvector, ef_search 200 + iterative scan (relaxed) | 10.0 | 0 | 0.982 | 10.8 |
| 1% | pgvector, ef_search 200 + iterative scan (strict) | 10.0 | 0 | 0.946 | 11.9 |
| 1% | Qdrant, hnsw_ef 200 | 10.0 | 0 | 1.000 | 3.4 |
| 1% | Elasticsearch, num_candidates 200 | 10.0 | 0 | 1.000 | 3.0 |
| 1% | pgvector, B-tree on bucket, ef_search 40, plan_cache_mode auto (default) | 0.3 | 300 | 0.033 | 1.0 |
| 1% | pgvector, B-tree on bucket, ef_search 200, plan_cache_mode auto (default) | 10.0 | 0 | 1.000 | 1.6 |
| 1% | pgvector, B-tree on bucket, ef_search 40, force_custom_plan | 10.0 | 0 | 1.000 | 1.6 |
| 1% | pgvector, B-tree on bucket, ef_search 200, force_custom_plan | 10.0 | 0 | 1.000 | 1.6 |
| 1% | pgvector, partial HNSW index, ef_search 40 | 10.0 | 0 | 0.999 | 0.5 |
| 1% | pgvector, partial HNSW index, ef_search 200 | 10.0 | 0 | 1.000 | 0.7 |

Without an index on the filter column Postgres used the HNSW index every time. With a B-tree on it, the planner switched to reading the matching rows and sorting them (exact) only for the 1% filter. But with prepared statements (psycopg prepares a query after 5 runs) Postgres switches to one cached generic plan after 5 more; at ef_search 40 that plan was the HNSW scan, so the fix silently stopped working. `plan_cache_mode = force_custom_plan` keeps per-query planning. A partial HNSW index per filter value (or a partition per tenant) returned 10 every time, fastest of all, but needs the filter value fixed in the query and one index per value (the 10% one: 13 MB, built in 1.4 s).

## pgvector settings (FiQA)

All 648 test queries, single client, plain Postgres. Recall@10 is against exact search over the same vectors.

| Index / setting | Index size | nDCG@10 | Recall@10 vs exact | p50 ms | p95 ms |
|---|---|---|---|---|---|
| float32, ef_search 40 (default) | 125 MB | 0.391 | 0.949 | 1.2 | 1.5 |
| float32, ef_search 100 | 125 MB | 0.397 | 0.981 | 2.1 | 2.6 |
| float32, ef_search 200 | 125 MB | 0.398 | 0.993 | 2.9 | 3.7 |
| float32, ef_search 400 | 125 MB | 0.400 | 0.998 | 4.5 | 5.8 |
| halfvec, ef_search 200 | 71 MB | 0.398 | 0.992 | 2.5 | 3.1 |
| binary + re-rank top 400, ef_search 400 | 21 MB | 0.397 | 0.949 | 4.6 | 5.5 |

Build times: halfvec 15 s, binary 10 s (float32: 20 s).

## Write to searchable (FiQA)

200 documents at 5 per second, written directly (no queue): one transaction inserts the chunks and commits, then a vector search and a filter query check visibility.

- Insert + commit (HNSW and full-text indexes updated): p50 9.4 ms, p95 16.7 ms. For comparison: Elasticsearch index write 6.9 ms plus Qdrant upsert 4.0 ms (p50).
- Visible to the first search after commit, every time (0 retries); that search took p50 4.9 ms. Elasticsearch with its 1 s refresh: searchable after p50 604 ms; Qdrant 78 ms (both through the Kafka pipeline, so a few ms of queue are included). Not measured for pg_search, whose index updates on commit too.

## Reading it

- **pgvector's vector search was as good as Elasticsearch's and Qdrant's** at these sizes: same or slightly better nDCG, similar latency and peak throughput on FiQA, where it used the index.
- **Postgres's built-in keyword search was the weak part; pg_search BM25 fixed it.** Built-in `ts_rank` trailed BM25 by about 0.06 nDCG and, on FiQA, peaked at under a tenth of Elasticsearch's throughput. pg_search matched Elasticsearch BM25 on quality (-0.006 on finance, a tie on science), reached about 87% of its peak throughput on finance and about 2.6x it on the small science set. Its hybrid matched Elasticsearch's on finance (quality +0.010, throughput about the same); on science it was held back by the vector side, where the planner's exact scan capped it at about 118 queries/s.
- **Hybrid was still worse than vector only on finance** (BM25 hybrid -0.040), and close on science: a better keyword engine doesn't change that conclusion.
- **Filters: pgvector's defaults lose results.** A filter keeping 10% of the corpus returned 3.9 of 10 at the default ef_search; 1% returned 0.3. Iterative scans (pgvector 0.8+) or a partial index per filter value fixed it; a B-tree on the filter column helped only for the 1% filter, and only while the planner re-planned each query.
- **pgvector settings:** ef_search 100 gave almost all of the quality of 200 at 2 ms; halfvec cut the index by about 40% for no measurable loss; binary quantization with re-ranking cut it to a sixth at a small recall cost.
- **Freshness is Postgres's strength:** a committed row is searchable at once, in the same transaction as the rest of your data.

Caveats: one laptop (M1), two public datasets, the small embedding model, single Postgres nodes with modest settings (`shared_buffers` 1 GB), pg_search with its default BM25 parameters. Larger corpora shift the planner, index build times and memory needs.
