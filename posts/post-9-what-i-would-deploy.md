What would I actually deploy for enterprise RAG?

After benchmarking keyword, vector, hybrid and fuzzy search, reranking, ingestion, freshness and Postgres, I came back to the question that started this project. My answer is simpler than I expected.

Start with one search engine. Not because Elasticsearch beats Qdrant, but because my tests gave no reason to run two by default. With the same 2-CPU budget, peak queries per second for hybrid search:
→ Elasticsearch alone: 294 (science), 258 (finance)
→ Elasticsearch + Qdrant: 179, 235

My first test said the opposite, until I noticed the two-engine setup had twice the CPUs. And this was a fixed-concurrency laptop test, not a production capacity limit.

Where I'd start:

1. One engine for keyword, vector and metadata filters. If you already run Postgres, pgvector with a BM25 extension is a real candidate. Add a vector engine only for a measured reason: recall, latency, scale or a missing feature.

2. Hybrid behind a switch. Run keyword and vector search in parallel, fuse in the app, and tune the weights on your own labelled queries.

3. A separate path for exact lookups. A question and an error code are different retrieval problems, and embeddings didn't find codes they'd never seen. Spotting lookups is the hard part: my simple rule (short queries) missed codes inside sentences. Treat this one as a proposal. Keep fuzzy matching off here, or use it only as a fallback.

4. Reranking off by default. Turn it on where evaluation shows a gain, with a small candidate set.

5. Embedding as its own capacity plan. It dominated ingestion, so give it its own scaling, batching and backpressure.

6. Freshness from the engine's refresh, not blocking writes. Alert on queue lag.

7. Deletes and permissions from day one. Change capture carries deletions and permission updates, and every query filters by permission. Test that selective filters still return enough results.

8. Evaluation as part of the system. Labelled queries, including exact lookups, scored on every change to models, weights or chunking, plus per-stage latency, freshness and queue lag.

This is a starting point derived from the experiments, not a tested production deployment.

The bigger lesson: don't start with the most sophisticated architecture. Start with your queries, measure the bottlenecks, and add complexity only when the evidence says so.

Part 9 of 9.

What would you change in this starting point?

Full benchmark and architecture: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
