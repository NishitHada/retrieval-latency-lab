I expected hybrid search to win. On one of my two test datasets, it made results worse.

The standard RAG advice: vector search alone isn't enough, so add keyword search (hybrid), then add a reranker.

So I measured it. Elasticsearch and Qdrant on my laptop, two public benchmark datasets with human relevance labels, and one evaluation setup throughout.

Scientific claims (5K docs):
→ Keyword: 0.653
→ Vector only: 0.708
→ Hybrid: 0.719 (a tie: within noise)

Financial Q&A (57K docs):
→ Keyword: 0.248
→ Vector only: 0.393 ← best
→ Hybrid: 0.353

(nDCG@10: top-10 quality, higher is better.)

RRF hybrid gives keyword and vector results an equal vote. When keyword search is decent, that does little harm. When it's weak, as it was on the financial data, it pushes good vector results down.

Tuning the weights (keyword vote 0.1–1.5x) didn't save it: the best hybrid only matched vector-only on finance (0.396 vs 0.393). On science, tuning lifted hybrid to 0.729 vs 0.708.

A reranker didn't beat vector-only on either, and took 1.3–1.7 s per query on CPU, against about 5 ms for search.

Then a gap I'd missed: both datasets are full sentences. Real users also type exact codes: product SKUs, error codes, form numbers.

So I searched for 300 codes that each appear in one document. Right document in the top 10:
→ Keyword: 81% on finance, 97% on science
→ Vector only: 11% / 40%
→ Hybrid tuned on the questions: 11% / 50%
→ Equal-weight hybrid: 78% / 94%

The weight that was best for questions made hybrid almost as blind to codes as vector search. A bigger model didn't fix it.

My takeaway: hybrid search is a hypothesis, not a default. Label a few hundred queries from your own data, including the lookups your users type, and measure.

"But it's a laptop, with a small model." So I tested both.

Hardware changes latency far more than relevance.

Then I tried embedding models 3x and 10x bigger than my 33M one. On finance, the largest lifted vector-only from 0.393 to 0.443. The best hybrid only tied it, with keywords at a tenth of a vote. A second model family, e5, changed the picture: tuned hybrid beat vector-only by about 0.01. Equal-weight hybrid still scored lower, clearly so with 4 of 5 models. On science, a lightly weighted hybrid kept its small edge at every size (0.762 vs 0.740).

To tell real gaps from luck, I bootstrapped the test queries: the finance loss is real; small gaps like 0.719 vs 0.708 are not. The tuned gains are promising, not proven: I picked the weights on the same queries I scored.

Caveats: two general-purpose model families, two datasets, and the code test is the best case for keywords by design. Measure on your own data.

Has hybrid search actually beaten vector-only on your data, or did you add it because everyone said to?

#RAG #VectorSearch #Elasticsearch #AIEngineering #SystemDesign
