Your vector database might be the cheapest part of your RAG pipeline.

Most retrieval debates are about the database: Elasticsearch or Qdrant, HNSW settings, one engine or two. When I timed every stage of my pipeline, the database was the smallest cost.

I measured on an M1 laptop with the models on its CPU, then reran the model timings on a laptop with an RTX 3060 GPU.

Ingestion, 63,725 chunks of financial Q&A, small embedding model:
→ Embedding the documents: 30 min (3.6 min on the GPU)
→ Elasticsearch bulk load: 20 s
→ Qdrant load and index build: 43 s

Embedding was 95% of ingestion time. On the GPU it was still 74%. A 10x bigger model took 2 h 16 min on the M1's own GPU and 34 min on the RTX 3060, while Qdrant loaded and indexed the result in under 2 minutes.

One query, median:
→ Search: 5–8 ms
→ Embedding the query, small model: 15 ms on CPU, 18 ms on the GPU
→ Embedding the query, large model: 107 ms on CPU, 54 ms on the M1's GPU, 12 ms on the RTX 3060
→ Reranking 50 candidates: 1.3 s on CPU, 166 ms on the GPU

Three things stood out:

• The GPU made reranking and document embedding about 8x faster, and search was still the cheapest step. Reranking went from over 100x the cost of a search to 25–50x. The GPU changed the size of the gap, not its direction.

• It did nothing for the small model's single query: for one short input, starting work on the GPU costs about as much as the work. The large model was different: 12 ms on the GPU against 83 ms on that laptop's own CPU.

• Model size is a cost decision. The large model lifted finance quality (nDCG@10) from 0.393 to 0.443, the biggest gain I found. On CPU it cost 7x the query time; on a GPU almost nothing per query, but now you're paying for the GPU.

What I'd take from this:
• Profile the whole pipeline before tuning the database. Milliseconds saved in search are invisible next to embedding and reranking.
• Rerank fewer candidates. 10 instead of 50 cut the time about 5x.
• Plan capacity around embedding, not search.

Caveats: two laptops, two public datasets, one off-the-shelf reranker. A server GPU or a hosted embedding API changes the absolute numbers. The question stays the same: where does your time actually go?

Part 4 of 9. Next: why a second search engine gave me less capacity, not more.

Have you measured how long your pipeline spends in search versus everything around it?

Full results: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
