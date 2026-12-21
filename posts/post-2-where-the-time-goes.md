Your vector database might be the cheapest part of your RAG pipeline.

Most retrieval debates are about the database: Elasticsearch or Qdrant, HNSW settings, one engine or two. When I timed every stage on my laptop, the database was the smallest cost.

Setup: Elasticsearch and Qdrant, 57K financial Q&A documents (64K chunks) plus a 5K-document science set, open-source embedding models, on an M1 laptop. Then I reran the timings on a laptop with an RTX 3060 GPU.

Ingestion, small model on CPU:
→ Embedding the documents: 30 min
→ Elasticsearch bulk load: 20 s
→ Qdrant load + index build: 43 s

Embedding was 95% of ingestion time. On the RTX 3060 it took 3.6 min instead of 30, and was still 74%. With a 10x bigger model it took 2 h 16 min on the M1's GPU and 34 min on the 3060, while Qdrant finished in under 2 minutes.

One query, median:
→ Vector search: 6–9 ms
→ Embedding the query, small model: 12 ms
→ Embedding the query, large model: 107 ms on CPU, 54 ms on the M1's GPU, 12 ms on the RTX 3060
→ Reranking 50 candidates: 1.3 s on CPU, 166 ms on the RTX 3060

So the search itself was the cheapest step on the list. A reranker cost over 100x the search it was reranking on CPU. The GPU made it 8x faster, and it still cost 25–50x the search.

Was the bigger model worth it? On the financial data it lifted nDCG@10 from 0.393 to 0.443, for roughly 8x the query-embedding time on CPU. Real gain, real price. On the 3060 the large model took 12 ms per query, so with a GPU the price is the GPU, not the latency. That trade moved speed and quality more than any database setting I tested.

The second surprise: adding an engine didn't add capacity.

I gave every setup the same CPU budget (2 cores) and pushed load until it peaked. Hybrid search, peak queries per second:
→ Elasticsearch alone: 294 on science, 258 on finance
→ Elasticsearch + Qdrant, 1 core each: 179 on science, 235 on finance

The single engine won on both. Likely why: a second engine means another network hop, its own thread pools and caches, and the same cores split in half. Earlier I had the two-engine setup "winning", until I noticed it was getting twice the CPUs.

What I'd take from this:
• Profile the whole pipeline before tuning the database. A few milliseconds saved in search is invisible next to 100 ms of query embedding.
• Treat model size as a cost decision, not a free upgrade.
• Rerank fewer candidates. Reranking 10 instead of 50 cut the time about 5x, for a small quality cost.
• Compare architectures at the same hardware budget, or the comparison is meaningless.

Caveats: two laptops, two public datasets. A server GPU or a hosted embedding API changes the absolute numbers again. The question to ask is the same: where does the time actually go?

Have you measured how long your RAG pipeline spends in search versus everything around it?

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
