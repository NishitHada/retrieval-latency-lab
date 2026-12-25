A document can be written to your search engine and still be invisible to your users.

So how long does it actually take, from a document changing to someone being able to find it? I built a small pipeline to measure it end to end:

Producer → Redpanda (a Kafka-compatible queue) → worker → chunking → embedding → Elasticsearch and Qdrant

The producer published 5 documents per second. A separate prober searched both engines every 20 ms until each new document showed up.

With Elasticsearch's default 1-second refresh, time to searchable:
→ Qdrant: 78 ms median, 121 ms p95
→ Elasticsearch: 604 ms median, 1,071 ms p95

That's expected: Elasticsearch makes new writes visible on each refresh, once a second by default.

Then I tried refresh=wait_for on every Elasticsearch write: don't acknowledge a write until the document is searchable. It sounds like the fresher option.

Each write now blocked for about a second, so one worker could keep up with about one document per second. Five were arriving every second. The queue backed up.

Median time to searchable: 65 seconds.

The same setting at 0.5 documents per second? About 0.6 s, the same as the default.

So the setting wasn't the problem on its own. Blocking the worker moved the wait from the search engine into the ingestion pipeline, and once documents arrived faster than the worker could write them, queue lag swamped everything else.

I reran it on a second laptop with a GPU. Embedding got faster; freshness didn't change. The delay was the refresh and the worker's throughput, not the model.

What I'd monitor in production:
• Time from source change to searchable, end to end
• Queue lag
• Embedding and indexing throughput
• Refresh behaviour, retries and backpressure

Write acknowledged ≠ searchable ≠ fresh. Improving one doesn't guarantee the others.

Caveats: one worker, one workload, laptops. This isn't a ranking of Elasticsearch against Qdrant. It's a queueing lesson worth learning before you tune refresh settings.

Part 6 of 9. Next: can Postgres do all of this on its own?

How do you measure freshness: at the write, or from the moment the source changes?

Full results: https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/
Code: https://github.com/NishitHada/retrieval-latency-lab

#RAG #Elasticsearch #Kafka #DataEngineering #SystemDesign
