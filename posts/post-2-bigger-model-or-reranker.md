Hybrid search made my results worse on financial Q&A. The usual advice is a bigger embedding model, or a reranker. I tried both.

"It's a laptop with a small model" was the obvious objection to part 1, so I checked that first.

Hardware? It changes latency far more than relevance. Exact vector search, with no index shortcuts, scored 0.400 on finance against 0.393 with the index. The index wasn't hiding good results.

A bigger model? This was the biggest gain I found. Vector search on finance (nDCG@10, higher is better):
→ bge-small, 33M parameters: 0.393
→ bge-base, 110M: 0.396
→ bge-large, 335M: 0.443

But it didn't rescue hybrid. With equal votes, hybrid scored below vector search with all five models I tried, clearly so with four. With tuned weights it tied vector search on the bge family and won by about 0.01 on a second family, e5. On science, tuned hybrid stayed slightly ahead at every bge size (0.762 vs 0.740 with the largest).

A reranker? I used an off-the-shelf cross-encoder on the top 50 hybrid results:
→ Finance: 0.371. Better than the hybrid it reranked (0.348), still below plain vector search (0.393)
→ Science: 0.695. Worse than the hybrid it reranked (0.716)

More candidates didn't help either. On a 100-query sample, all of the finance gain came from the first 20 candidates. On science, results got worse at every depth I tried, while the time grew in step with the number of candidates.

How do I know these gaps aren't luck? I resampled the test queries 10,000 times (a paired bootstrap). Equal-vote hybrid's loss on finance is real for four of the five models. Its small gain on science (0.719 vs 0.708) is within noise. The tuned gains are promising, not proven, because I picked the weights on the same queries I scored.

What I'd take from this:
• Try a better embedding model before adding stages.
• Treat a reranker as something to test, starting with 10 to 20 candidates.
• Put error bars on your evaluation before believing a 0.01 gain.

Caveats: two public datasets, two general-purpose model families, one reranker. A finance-tuned model could change the picture.

Part 2 of 9. Next: what happens when users make typos.

Has a reranker earned its place in your pipeline?

Full method and results: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #VectorSearch #Embeddings #AIEngineering #SystemDesign
