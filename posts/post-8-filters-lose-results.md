I asked pgvector for 10 results. It gave me 4, and no error.

Almost every enterprise search has a filter: this tenant, these permissions, this date range. So I tested vector search with a filter on 57K documents, asking for the top 10 each time.

With pgvector's default settings, average results returned:
→ Filter keeps 50% of documents: 10 of 10
→ Filter keeps 10%: 3.9 of 10
→ Filter keeps 1%: 0.3 of 10

The matching documents were there. The search just never reached them.

Why? pgvector's index first finds the nearest 40 or so chunks, then applies your filter. If only 1 in 100 chunks passes, almost nothing is left. Qdrant and Elasticsearch filter while they search, and both returned all 10 every time.

What I tried:

1. Search wider (ef_search 200 instead of 40). Fixed the 10% filter. The 1% filter still returned 1.8.

2. Iterative scans, in pgvector 0.8 and later: keep searching until there are enough results. All 10 every time. For the 1% filter it took about 11 ms instead of 1.

3. A small index for each filter value. All 10 every time, and the fastest, at 0.5 to 2 ms. But you need one index per value, so it suits a few large tenants, not thousands of small ones.

4. A normal index on the filter column. This one nearly fooled me. For the 1% filter Postgres switched to reading only the matching rows, and results were exact. Then it quietly stopped working. After a query has run several times as a prepared statement, Postgres can reuse one generic plan, and at the default search width that plan went back to the vector index. Results dropped to 0.3 again. Setting plan_cache_mode to force_custom_plan kept the fix in place.

That's a bug you'd never see in a quick test, because the first few queries look fine.

What I'd do:
• Turn on iterative scans whenever you filter with pgvector.
• Test with your most selective filter, not your average one.
• Count the results you get back, and alert when it's fewer than you asked for.

Caveats: random document groups stood in for tenants, one laptop, 300 queries per filter.

Part 8 of 9. Next: what I would actually deploy.

Have you checked how many results your filtered searches really return?

Full results: https://github.com/NishitHada/retrieval-latency-lab/blob/main/results/POSTGRES.md
Code: https://github.com/NishitHada/retrieval-latency-lab

#PostgreSQL #pgvector #RAG #VectorSearch #DataEngineering
