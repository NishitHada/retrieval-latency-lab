I expected hybrid search to win. On one of my two test datasets, it made results worse.

The standard RAG advice: vector search alone isn't enough, so combine it with keyword search (hybrid), then add a reranker.

So I measured it: Elasticsearch and Qdrant, two public benchmark datasets with human relevance labels, one evaluation setup throughout.

Scientific claims (5K documents):
→ Keyword: 0.653
→ Vector: 0.708
→ Hybrid: 0.719 (within statistical noise)

Financial Q&A (57K documents):
→ Keyword: 0.248
→ Vector: 0.393
→ Hybrid: 0.353 (a real loss)

(nDCG@10: quality of the top 10 results, higher is better.)

Why? My hybrid used Reciprocal Rank Fusion, which gives keyword and vector results an equal vote. On financial Q&A keyword search was weak, and its equal vote pushed good vector results down.

Tuning the weights helped. On science, tuned hybrid reached 0.729, though I picked the weight on the same queries I scored, so that's promising, not proven. On finance it only brought hybrid back level with vector search.

Then I found a gap in my own benchmark. Both datasets are mostly natural-language questions. Real users also search for exact codes: SKUs, error codes, form numbers.

So I searched for 300 identifier-like tokens per dataset, each appearing in exactly one document. Right document in the top 10, with a large embedding model (finance / science):
→ Keyword: 81% / 97%
→ Vector: 11% / 41%
→ Hybrid, weights tuned on the questions: 12% / 46%
→ Hybrid, equal weights: 78% / 94%

The weights that were best for questions made hybrid almost as blind to codes as vector search, and a bigger model didn't fix it. The test is the best case for keyword search by design, but the gap is hard to ignore.

My takeaway: hybrid search is a hypothesis, not a default. Build labelled queries from your own users, including exact lookups, and measure.

Part 1 of 4. Next: where the time actually goes in a RAG pipeline.

Has hybrid search beaten vector-only on your data, or did you add it because everyone said to?

Full method and results: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
