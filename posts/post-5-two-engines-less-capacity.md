I added a second search engine and got less capacity.

A common RAG design uses Elasticsearch for keywords and a dedicated vector database for embeddings. Two specialists should beat one generalist. So I tested it under load.

The rule that matters: every design got the same total CPU budget, 2 cores. Peak hybrid queries per second:

Science (5K documents):
→ Elasticsearch alone: 294
→ Elasticsearch + Qdrant, 1 core each: 179

Finance (57K documents):
→ Elasticsearch alone: 258
→ Elasticsearch + Qdrant, 1 core each: 235

With 4 cores the order was the same: 484 vs 309 on science, 411 vs 367 on finance. At that size my laptop's 8 cores were also busy generating the load, so I trust the 2-core numbers more.

My first test said the opposite. Two engines "won", until I noticed they had twice the CPUs: 2 cores each, against 2 in total for one engine. I hadn't compared architectures. I'd compared budgets.

Why would two engines be slower? I didn't isolate the cause, but the likely reasons are:
• Each hybrid query waits for the slower of two engines, and each engine has half the cores.
• Cores can't be shared. When one engine is idle, the other can't borrow its CPU.
• Two sets of thread pools, caches and network calls.

This isn't a verdict on Qdrant. On vector search alone, with the full 2 cores, it was close to Elasticsearch: 567 vs 518 queries per second on finance, 515 vs 588 on science. The cost comes from splitting the work, not from the engine.

One practical catch: Elasticsearch's built-in rank fusion needs a paid licence. I ran keyword and vector search in parallel and fused the results in my own code, which the free version allows.

What I'd take from this:
• Compare designs at the same hardware budget, or the comparison means nothing.
• A second engine needs a measured reason: recall, latency, scale or a missing feature.
• Count the running costs too: two systems to secure, back up and keep in sync.

Caveats: one laptop, small datasets, up to 16 clients at a time. With separate machines and far more vectors, the answer could change.

Part 5 of 9. Next: why making a document searchable is harder than indexing it.

Are you running two search engines? What made the second one worth it?

Full method and results: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #Elasticsearch #Qdrant #VectorDatabase #SystemDesign
