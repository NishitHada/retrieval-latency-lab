Can Postgres replace your search engine for RAG? For vectors, it kept up. For keywords, it depends on one extension.

Part 5 argued for one engine instead of two. Many teams already run Postgres, so I tested it as that one engine: same documents, same embeddings, same 2-core limit as Elasticsearch.

Vector search with pgvector, on 57K finance documents (nDCG@10, peak queries per second):
→ pgvector: 0.398, about 585
→ Elasticsearch: 0.388, about 575
→ Qdrant, quality only: 0.393

No reason to leave Postgres there.

Keyword search with Postgres's built-in full-text search:
→ Postgres: 0.184, 47 queries per second
→ Elasticsearch: 0.248, about 690

That's the weak part. Its ranking doesn't know that a rare word matters more than a common one. Ask "What does 1099-S refer to?" and "refer" counts as much as the code. It found the right document for 12% of codes asked that way, against 68% for Elasticsearch.

Then I tried pg_search, an extension that adds BM25, the ranking Elasticsearch uses:
→ Quality: 0.243
→ Peak: about 600 queries per second
→ Codes inside a question: 67%

That closed the gap on finance. Hybrid search in Postgres then matched Elasticsearch's too: 0.358 vs 0.348, at about 270 queries per second each. On science, pg_search also tied on quality, but still trailed on codes inside a question (43% vs 67%).

Three more things I liked:
• A saved row is searchable by the next query. No refresh delay.
• Storing vectors at half precision cut the index from 125 to 71 MB with no measurable loss.
• Lowering ef_search from 200 to 100 kept nearly all the quality and cut the median from 2.9 to 2.1 ms.

One surprise: on the small dataset Postgres skipped the vector index and scanned every row. Results were exact, but it peaked at about 130 queries per second.

And hybrid still lost to plain vector search on finance. A better keyword engine didn't change that.

Caveats: one laptop, two small datasets, a small embedding model, one Postgres node. Check that your hosting provider offers pg_search.

Part 7 of 9. Next: the pgvector default that silently loses results.

Would you run RAG search on the Postgres you already have?

Full results: https://github.com/NishitHada/retrieval-latency-lab/blob/main/results/POSTGRES.md
Code: https://github.com/NishitHada/retrieval-latency-lab

#PostgreSQL #pgvector #RAG #VectorSearch #SystemDesign
