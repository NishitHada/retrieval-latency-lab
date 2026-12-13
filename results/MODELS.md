# Does a bigger embedding model change the result?

Same chunks, same HNSW settings (m=16, ef_construct=100, ef=200), same Elasticsearch BM25 index. Only the embedding model changes. Hybrid = Elasticsearch BM25 + Qdrant vectors fused with RRF in the app; `w` is the BM25 weight (vector weight 1), best of 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1, 1.5. Quality is document-level, on every test query. bge-small's corpus was embedded on CPU by ingest; the others on the M1 GPU (mps). e5 uses its own 'query: ' / 'passage: ' prefixes; its tokenizer gives the same chunks.

## scifact: quality (nDCG@10)

| Model | Params | Dims | BM25 | Vector | Hybrid, equal weights | Hybrid, best weight (w) | Vector Recall@100 |
|---|---|---:|---:|---:|---:|---:|---:|
| bge-small-en-v1.5 | 33M | 384 | 0.653 | 0.708 | 0.719 | **0.729** (0.3) | 0.943 |
| bge-base-en-v1.5 | 110M | 768 | 0.653 | 0.746 | 0.737 | **0.763** (0.1) | 0.958 |
| bge-large-en-v1.5 | 335M | 1024 | 0.653 | 0.740 | 0.742 | **0.762** (0.2) | 0.952 |

## scifact: cost

| Model | Query embed p50, CPU | Query embed p50, GPU | Qdrant search p50 | Corpus embed | Chunks/s | Raw vectors |
|---|---:|---:|---:|---:|---:|---:|
| bge-small-en-v1.5 | 13.7 ms | 16.3 ms | 7.4 ms | 5 min (CPU) | 21.2 | 9 MB |
| bge-base-en-v1.5 | 38.6 ms | 24.7 ms | 6.2 ms | 8 min (GPU) | 14.0 | 19 MB |
| bge-large-en-v1.5 | 113.3 ms | 54.8 ms | 6.9 ms | 24 min (GPU) | 4.4 | 25 MB |

## fiqa: quality (nDCG@10)

| Model | Params | Dims | BM25 | Vector | Hybrid, equal weights | Hybrid, best weight (w) | Vector Recall@100 |
|---|---|---:|---:|---:|---:|---:|---:|
| bge-small-en-v1.5 | 33M | 384 | 0.248 | 0.393 | 0.353 | **0.396** (0.1) | 0.675 |
| bge-base-en-v1.5 | 110M | 768 | 0.248 | 0.396 | 0.355 | **0.400** (0.1) | 0.724 |
| bge-large-en-v1.5 | 335M | 1024 | 0.248 | **0.443** | 0.382 | 0.443 (0.1) | 0.755 |
| e5-base-v2 | 110M | 768 | 0.248 | 0.393 | 0.375 | **0.405** (0.1) | 0.717 |
| e5-large-v2 | 335M | 1024 | 0.248 | 0.411 | 0.400 | **0.423** (0.2) | 0.732 |

## fiqa: cost

| Model | Query embed p50, CPU | Query embed p50, GPU | Qdrant search p50 | Corpus embed | Chunks/s | Raw vectors |
|---|---:|---:|---:|---:|---:|---:|
| bge-small-en-v1.5 | 12.5 ms | 19.4 ms | 5.8 ms | 30 min (CPU) | 35.5 | 93 MB |
| bge-base-en-v1.5 | 35.4 ms | 25.3 ms | 7.4 ms | 43 min (GPU) | 24.4 | 187 MB |
| bge-large-en-v1.5 | 106.8 ms | 54.5 ms | 8.5 ms | 136 min (GPU) | 7.8 | 249 MB |
| e5-base-v2 | 45.8 ms | 21.2 ms | 8.0 ms | 45 min (GPU) | 23.8 | 187 MB |
| e5-large-v2 | 118.5 ms | 49.5 ms | 9.2 ms | 141 min (GPU) | 7.6 | 249 MB |

## Caveats

- Two model families (bge, e5), both general-purpose. A finance-tuned model may behave differently.
- Query-embedding latency: 200 queries one at a time on an idle machine; GPU p95 is noisy (up to 140 ms).
- Query latency is one query at a time on an M1 laptop; a server GPU would cut it further.
- Corpus embedding for base/large ran on the laptop GPU, bge-small's on CPU, so the corpus-embed column compares models only roughly.
