I expected hybrid search to win. On one of my two test datasets, it made results worse.

The standard RAG advice: vector search alone isn't enough, so add keyword search (hybrid), then add a reranker.

So I measured it. Elasticsearch and Qdrant on my laptop, two public benchmark datasets with human relevance labels, and a consistent evaluation setup across experiments.

Scientific claims (5K docs):
→ Keyword: 0.653
→ Vector only: 0.708
→ Hybrid: 0.719 ← best

Financial Q&A (57K docs):
→ Keyword: 0.248
→ Vector only: 0.393 ← best
→ Hybrid: 0.353

(nDCG@10: how good the top 10 results are, higher is better.)

Hybrid search with RRF gives the keyword and vector lists an equal vote. When keyword search is strong, that adds signal. When it's weak, as it was on the financial data, it pushes good vector results down.

Tuning the weights didn't save it. I tried giving keyword results 0.1 to 1.5 times the vector vote: the best hybrid barely edged vector-only on the financial data (0.396 vs 0.393). On science, tuning pushed hybrid to 0.729 (vector-only: 0.708).

The reranker flipped the same way: it scored 0.695 on science, below hybrid, and 0.371 on finance, above hybrid but still below vector-only. It also took 1.3–1.7 s per query on CPU, against about 5 ms for search.

Two more things I didn't expect:

• Search wasn't the slow part. Retrieval took under 8 ms (median). Embedding the query took longer, and embedding the documents was about 95% of ingestion time.

• Elasticsearch's built-in hybrid (the RRF retriever) needs a paid license. The free option, which adds the two scores, was the worst hybrid on both datasets.

My takeaway: hybrid search is a hypothesis, not a default. Build a small set of labelled queries from your own data and measure before adding moving parts.

"But it's a laptop, with a small model." So I tested both.

With the same model and index configuration, hardware changes latency far more than relevance. Even exact vector search, with no index shortcuts, scored 0.400 on finance.

Then I swapped the 33M-parameter embedding model for ones 3x and 10x bigger. On finance, the largest lifted vector-only from 0.393 to 0.443. The best hybrid only tied it, and only by giving keyword results a tenth of a vote. A second model family, e5, changed the picture: tuned hybrid beat vector-only by about 0.01. But equal-weight hybrid still lost. On science, a lightly weighted hybrid kept its small edge at every size (0.762 vs 0.740).

The bigger model has a cost: 110 ms to embed each query on CPU (55 ms on GPU), against 13 ms for the small one. Search time barely moved (6 to 9 ms).

Caveats: two general-purpose model families, an off-the-shelf reranker, two datasets. A finance-tuned model could still change the outcome. The ranking can flip, so measure on your own data.

Has hybrid search actually beaten vector-only on your data, or did you add it because everyone said to?

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
