"""Write results/POSTGRES.md from the pg_* and paradedb_* result files.

    uv run python -m bench.pg_report
"""
from __future__ import annotations

import json

from .common import RESULTS

ES_ROWS = {"1. ES BM25": "Elasticsearch BM25", "2b. ES vector (kNN)": "Elasticsearch vector",
           "2a. Qdrant vector": "Qdrant vector", "3b. ES hybrid, app RRF (2 parallel requests)": "Elasticsearch hybrid (app RRF)"}
PG_ROWS = {"P1. PG full-text (ts_rank)": "Postgres built-in full-text (ts_rank)", "P2. PG vector (HNSW)": "pgvector HNSW",
           "P3a. PG hybrid, RRF in SQL (1 request)": "Postgres hybrid, built-in full-text (RRF in SQL)",
           "P3b. PG hybrid, app RRF (2 parallel requests)": "Postgres hybrid, built-in full-text (app RRF)"}
PD_ROWS = {"P1. PG BM25 (pg_search)": "ParadeDB pg_search BM25",
           "P3a. PG hybrid, RRF in SQL (1 request)": "ParadeDB hybrid, BM25 (RRF in SQL)",
           "P3b. PG hybrid, app RRF (2 parallel requests)": "ParadeDB hybrid, BM25 (app RRF)"}
DS = {"scifact": "SciFact (science, 5K docs)", "fiqa": "FiQA (finance, 57K docs)"}


def j(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def peaks(d):
    p = {}
    for r in d["load"]["runs"]:
        p.setdefault(r["architecture"], []).append(max(x["qps"] for x in r["by_concurrency"].values()))
    return p


def row(name, d, a, pk):
    q, l = d["quality"][a], d["retrieval_ms"][a]
    p = " / ".join(f"{x:.0f}" for x in pk[a]) if a in pk else "-"
    return f"| {name} | {q['ndcg@10']:.3f} | {q['recall@100']:.3f} | {l['p50']:.1f} | {p} |"


def ci(v):
    return f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def main():
    pg_env = j("pg_ingest_fiqa")["environment"]
    pd_env = j("paradedb_ingest_fiqa")["environment"]
    L = ["# Postgres as the single engine: pgvector, built-in full-text search and pg_search BM25", "",
         f"Two Postgres 17 containers, each limited to 2 CPUs and 3 GB like Elasticsearch, holding the same chunks "
         f"and the same bge-small embeddings (exported from the Elasticsearch index), so only the engine differs:", "",
         f"- **Postgres + pgvector {pg_env['pgvector']}**, keyword search with Postgres's built-in full-text search: "
         "English stemming, title weighted 1.5x, any query word may match, ranked by `ts_rank` (no inverse "
         "document frequency, unlike BM25).",
         f"- **ParadeDB** (Postgres + pg_search {pd_env.get('pg_search')} + pgvector {pd_env['pgvector']}), keyword "
         "search with pg_search's BM25: English stemmer and stop words, title boosted 1.5x, any query word may "
         "match (`|||`), top-K by score.", "",
         "Vectors: HNSW, m=16, ef_construction=100, ef_search=200, as in the other engines. Hybrid: RRF (k=60) over "
         "100 candidates per branch, in one SQL statement or in the application. All timing runs on AC power with "
         "sleep blocked (an earlier run on battery, interrupted by sleep, was discarded).", "",
         "Code: `bench/pg.py` (schema, load; `PG_ENGINE=paradedb` switches engine), `pg_query.py`, `pg_exact.py`, "
         "`pg_filter.py`, `pg_filter_fixes.py`, `pg_vector_tuning.py`, `pg_freshness.py`.", ""]

    L += ["## Quality, latency and throughput", "",
          "nDCG@10 over all test queries. p50: one client, round trip, three rounds interleaved with the other engines. "
          "Peak: highest queries per second over 1, 4 and 16 clients, engine limited to 2 CPUs, two runs. "
          "Elasticsearch and Qdrant rows are from the plain-Postgres session (the ParadeDB session measured them "
          "again, within a few percent).", ""]
    for ds in ("scifact", "fiqa"):
        pg, pd = j(f"pg_query_{ds}"), j(f"paradedb_query_{ds}")
        ppg, ppd = peaks(pg), peaks(pd)
        L += [f"### {DS[ds]}", "", "| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |", "|---|---|---|---|---|"]
        L.append(row("Elasticsearch BM25", pg, "1. ES BM25", ppg))
        L.append(row("Postgres built-in full-text (ts_rank)", pg, "P1. PG full-text (ts_rank)", ppg))
        L.append(row("ParadeDB pg_search BM25", pd, "P1. PG BM25 (pg_search)", ppd))
        L.append(row("Elasticsearch vector", pg, "2b. ES vector (kNN)", ppg))
        L.append(row("Qdrant vector", pg, "2a. Qdrant vector", ppg))
        L.append(row("pgvector HNSW", pg, "P2. PG vector (HNSW)", ppg))
        L.append(row("Elasticsearch hybrid (app RRF)", pg, "3b. ES hybrid, app RRF (2 parallel requests)", ppg))
        for a, name in list(PG_ROWS.items())[2:]:
            L.append(row(name, pg, a, ppg))
        for a, name in list(PD_ROWS.items())[1:]:
            L.append(row(name, pd, a, ppd))
        dg, dd = pg["ndcg_diff_ci95"], pd["ndcg_diff_ci95"]
        L += ["", "Paired bootstrap, nDCG@10 difference (95% interval; a real difference if it excludes 0):", "",
              f"- Built-in full-text minus Elasticsearch BM25: {ci(dg['P1. PG full-text (ts_rank) - 1. ES BM25'])}",
              f"- pg_search BM25 minus Elasticsearch BM25: {ci(dd['P1. PG BM25 (pg_search) - 1. ES BM25'])}",
              f"- pgvector minus Elasticsearch vector: {ci(dg['P2. PG vector (HNSW) - 2b. ES vector (kNN)'])}",
              f"- Postgres hybrid (built-in, SQL) minus Elasticsearch hybrid: "
              f"{ci(dg['P3a. PG hybrid, RRF in SQL (1 request) - 3b. ES hybrid, app RRF (2 parallel requests)'])}",
              f"- ParadeDB hybrid (BM25, SQL) minus Elasticsearch hybrid: "
              f"{ci(dd['P3a. PG hybrid, RRF in SQL (1 request) - 3b. ES hybrid, app RRF (2 parallel requests)'])}",
              f"- ParadeDB hybrid (BM25, SQL) minus pgvector alone: "
              f"{ci(dd['P3a. PG hybrid, RRF in SQL (1 request) - P2. PG vector (HNSW)'])}", ""]
    L += ["On SciFact (6,367 chunks) Postgres's planner chose an exact scan (read every row, sort by distance) "
          "over the HNSW index, in both containers: exact results, but about 130 queries/s instead of about 600 "
          "with the index on FiQA.", ""]

    L += ["## Loading (embeddings already computed)", "",
          "| | COPY | full-text (GIN) | pg_search BM25 | HNSW | Elasticsearch: bulk + refresh + merge | Qdrant: upsert + build |",
          "|---|---|---|---|---|---|---|"]
    for ds in ("scifact", "fiqa"):
        s, sd, e = j(f"pg_ingest_{ds}")["stages_s"], j(f"paradedb_ingest_{ds}")["stages_s"], j(f"ingest_{ds}")["stages_s"]
        L.append(f"| {DS[ds]} | {s['pg_copy']:.1f} s | {s['pg_gin_index']:.1f} s | {sd['pg_bm25_index']:.1f} s | "
                 f"{s['pg_hnsw_index']:.1f} s | {e['es_bulk'] + e['es_refresh'] + e['es_forcemerge']:.1f} s | "
                 f"{e['qdrant_upsert'] + e['qdrant_index_build']:.1f} s |")
    sz = j("pg_ingest_fiqa")["sizes_mb"]
    L += ["", f"FiQA table with indexes: {sz['total']:.0f} MB (HNSW {sz['hnsw']:.0f} MB, full-text {sz['gin']:.0f} MB). "
              "Embedding the documents (30 min on the M1's CPU) dwarfs all of these.", ""]

    L += ["## Exact identifiers", "",
          "The 300 known-item identifiers per dataset from `EXACT_MATCH.md`, each in exactly one document. Right "
          "document in the top 10, small embedding model. \"Question\" wraps the code: \"What does X refer to?\"", "",
          "| Dataset | Query | Elasticsearch BM25 | Postgres built-in | pg_search BM25 | Vector | Elasticsearch hybrid | Postgres hybrid (built-in) | ParadeDB hybrid |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ds in ("fiqa", "scifact"):
        e, p = j(f"pg_exact_{ds}")["forms"], j(f"paradedb_exact_{ds}")["forms"]
        for form in e:
            r, s = e[form], p[form]
            L.append(f"| {ds} | {form} | {r['ES BM25']:.0%} | {r['PG full-text']:.0%} | {s['PG full-text']:.0%} | "
                     f"{r['vector (PG HNSW)']:.0%} | {r['ES hybrid (BM25 + vector, RRF)']:.0%} | "
                     f"{r['PG hybrid (RRF in SQL)']:.0%} | {s['PG hybrid (RRF in SQL)']:.0%} |")
    L += ["", "Postgres's built-in parser drops `s` from `1099-S` as a stop word, and without inverse document "
              "frequency the generic words in the question (\"refer\") count as much as the rare code, so the "
              "question form collapses. pg_search keeps `1099` and `s`, as Elasticsearch does, and its BM25 "
              "matched Elasticsearch on finance. On science the question form still trailed (43% vs 67%).", ""]

    f = j("pg_filter_fiqa")
    L += ["## Filtered vector search (FiQA)", "",
          f"Top 10 nearest chunks among documents in a subset (a stand-in for a tenant or permission filter), "
          f"{f['queries']} queries, compared with the exact filtered answer. pgvector applies the filter to what "
          "the HNSW scan returns; Qdrant and Elasticsearch filter during the graph search.", "",
          "| Filter keeps | Engine | Results returned (of 10) | Queries short of 10 | Recall@10 | p50 ms |",
          "|---|---|---|---|---|---|"]
    fx = j("pg_filter_fixes_fiqa")
    for c, r in f["cuts"].items():
        rows = [(k, v) for k, v in r.items() if isinstance(v, dict) and "recall@10" in v]
        rows += [(f"pgvector, {k}", v) for k, v in fx["cuts"][c].items() if isinstance(v, dict) and "recall@10" in v]
        for k, v in rows:
            L.append(f"| {r['share_of_corpus']:.0%} | {k} | {v['mean_results']:.1f} | {v['queries_short_of_10']} | "
                     f"{v['recall@10']:.3f} | {v['latency_ms']['p50']:.1f} |")
    L += ["", "Without an index on the filter column Postgres used the HNSW index every time. With a B-tree on it, "
              "the planner switched to reading the matching rows and sorting them (exact) only for the 1% filter. "
              "But with prepared statements (psycopg prepares a query after 5 runs) Postgres switches to one cached "
              "generic plan after 5 more; at ef_search 40 that plan was the HNSW scan, so the fix silently stopped "
              "working. `plan_cache_mode = force_custom_plan` keeps per-query planning. A partial HNSW index per "
              "filter value (or a partition per tenant) returned 10 every time, fastest of all, but needs the filter "
              f"value fixed in the query and one index per value (the 10% one: "
              f"{fx['cuts']['10']['partial_index_mb']:.0f} MB, built in {fx['cuts']['10']['partial_index_build_s']:.1f} s).", ""]

    vt = j("pg_vector_tuning_fiqa")
    L += ["## pgvector settings (FiQA)", "",
          f"All {vt['queries']} test queries, single client, plain Postgres. Recall@10 is against exact search over "
          "the same vectors.", "",
          "| Index / setting | Index size | nDCG@10 | Recall@10 vs exact | p50 ms | p95 ms |", "|---|---|---|---|---|---|"]
    for k, v in vt["variants"].items():
        size = vt["index_mb"]["halfvec" if k.startswith("halfvec") else "binary" if k.startswith("binary") else "float32"]
        L.append(f"| {k} | {size:.0f} MB | {v['ndcg@10']:.3f} | {v['recall@10_vs_exact']:.3f} | "
                 f"{v['latency_ms']['p50']:.1f} | {v['latency_ms']['p95']:.1f} |")
    L += ["", f"Build times: halfvec {vt['index_build_s']['halfvec']:.0f} s, binary {vt['index_build_s']['binary']:.0f} s "
              f"(float32: {j('pg_ingest_fiqa')['stages_s']['pg_hnsw_index']:.0f} s).", ""]

    p, fr = j("pg_freshness_fiqa"), j("freshness_fiqa")
    sm = p["stage_ms"]
    L += ["## Write to searchable (FiQA)", "",
          f"{p['events']} documents at {p['rate_per_s']:.0f} per second, written directly (no queue): one "
          "transaction inserts the chunks and commits, then a vector search and a filter query check visibility.", "",
          f"- Insert + commit (HNSW and full-text indexes updated): p50 {sm['insert + commit']['p50']:.1f} ms, "
          f"p95 {sm['insert + commit']['p95']:.1f} ms. For comparison: Elasticsearch index write "
          f"{fr['stage_ms']['ES index write']['p50']:.1f} ms plus Qdrant upsert "
          f"{fr['stage_ms']['Qdrant upsert (wait=true)']['p50']:.1f} ms (p50).",
          f"- Visible to the first search after commit, every time ({p['probe_retries']['vector']} retries); "
          f"that search took p50 {sm['commit -> visible (vector search)']['p50']:.1f} ms. Elasticsearch with its "
          f"1 s refresh: searchable after p50 {fr['change_to_searchable_ms']['ES searchable']['p50']:.0f} ms; "
          f"Qdrant {fr['change_to_searchable_ms']['Qdrant searchable']['p50']:.0f} ms (both through the Kafka "
          "pipeline, so a few ms of queue are included). Not measured for pg_search, whose index updates on "
          "commit too.", ""]

    L += ["## Reading it", "",
          "- **pgvector's vector search was as good as Elasticsearch's and Qdrant's** at these sizes: same or "
          "slightly better nDCG, similar latency and peak throughput on FiQA, where it used the index.",
          "- **Postgres's built-in keyword search was the weak part; pg_search BM25 fixed it.** Built-in `ts_rank` "
          "trailed BM25 by about 0.06 nDCG and, on FiQA, peaked at under a tenth of Elasticsearch's throughput. "
          "pg_search matched Elasticsearch BM25 on quality (-0.006 on finance, a tie on science), reached about "
          "87% of its peak throughput on finance and about 2.6x it on the small science set. Its hybrid matched "
          "Elasticsearch's on finance (quality +0.010, throughput about the same); on science it was held back by "
          "the vector side, where the planner's exact scan capped it at about 118 queries/s.",
          "- **Hybrid was still worse than vector only on finance** (BM25 hybrid -0.040), and close on science: "
          "a better keyword engine doesn't change that conclusion.",
          "- **Filters: pgvector's defaults lose results.** A filter keeping 10% of the corpus returned 3.9 of 10 "
          "at the default ef_search; 1% returned 0.3. Iterative scans (pgvector 0.8+) or a partial index per filter "
          "value fixed it; a B-tree on the filter column helped only for the 1% filter, and only while the planner re-planned each query.",
          "- **pgvector settings:** ef_search 100 gave almost all of the quality of 200 at 2 ms; halfvec cut the "
          "index by about 40% for no measurable loss; binary quantization with re-ranking cut it to a sixth at a small recall cost.",
          "- **Freshness is Postgres's strength:** a committed row is searchable at once, in the same transaction as "
          "the rest of your data.",
          "", "Caveats: one laptop (M1), two public datasets, the small embedding model, single Postgres nodes with "
          "modest settings (`shared_buffers` 1 GB), pg_search with its default BM25 parameters. Larger corpora shift "
          "the planner, index build times and memory needs."]
    (RESULTS / "POSTGRES.md").write_text("\n".join(L) + "\n")
    print("wrote results/POSTGRES.md")


if __name__ == "__main__":
    main()
