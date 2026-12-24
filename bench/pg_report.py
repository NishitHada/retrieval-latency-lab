"""Write results/POSTGRES.md from the pg_* result files.

    uv run python -m bench.pg_report
"""
from __future__ import annotations

import json

from .common import RESULTS

NAMES = {"1. ES BM25": "Elasticsearch BM25", "P1. PG full-text (ts_rank)": "Postgres full-text (ts_rank)",
         "2b. ES vector (kNN)": "Elasticsearch vector", "2a. Qdrant vector": "Qdrant vector",
         "P2. PG vector (HNSW)": "pgvector HNSW",
         "3b. ES hybrid, app RRF (2 parallel requests)": "Elasticsearch hybrid (app RRF)",
         "P3a. PG hybrid, RRF in SQL (1 request)": "Postgres hybrid (RRF in SQL, 1 request)",
         "P3b. PG hybrid, app RRF (2 parallel requests)": "Postgres hybrid (app RRF, 2 requests)"}
ORDER = list(NAMES)
DS = {"scifact": "SciFact (science, 5K docs)", "fiqa": "FiQA (finance, 57K docs)"}


def j(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def main():
    L = ["# Postgres + pgvector as the single engine", "",
         "Postgres 17 with pgvector 0.8.1, in a container limited to 2 CPUs and 3 GB like Elasticsearch, holding "
         "the same chunks and the same bge-small embeddings (exported from the Elasticsearch index), so only "
         "the engine differs. Keyword search is Postgres's built-in full-text search: English stemming, title "
         "weighted 1.5x, any query word may match, ranked by `ts_rank` (no inverse document frequency, unlike "
         "BM25). Vectors: HNSW, m=16, ef_construction=100, ef_search=200, as in the other engines. Hybrid: RRF "
         "(k=60) over 100 candidates per branch, either in one SQL statement or in the application.", "",
         "Code: `bench/pg.py` (schema, load), `pg_query.py`, `pg_filter.py`, `pg_exact.py`, `pg_freshness.py`.", ""]

    L += ["## Quality and latency", "",
          "nDCG@10 over all test queries; p50 is one client, round trip, three rounds interleaved with the "
          "other engines. Peak = highest queries per second over 1, 4 and 16 clients, engine limited to 2 CPUs, "
          "two runs.", ""]
    for ds in ("scifact", "fiqa"):
        d = j(f"pg_query_{ds}")
        peak = {}
        for r in d["load"]["runs"]:
            peak.setdefault(r["architecture"], []).append(max(x["qps"] for x in r["by_concurrency"].values()))
        L += [f"### {DS[ds]}", "", "| Setup | nDCG@10 | Recall@100 | p50 ms | Peak queries/s |", "|---|---|---|---|---|"]
        for a in ORDER:
            q, l = d["quality"][a], d["retrieval_ms"][a]
            pk = " / ".join(f"{p:.0f}" for p in peak[a]) if a in peak else "-"
            L.append(f"| {NAMES[a]} | {q['ndcg@10']:.3f} | {q['recall@100']:.3f} | {l['p50']:.1f} | {pk} |")
        L += ["", "Paired bootstrap, nDCG@10 difference (95% interval; real if it excludes 0):", ""]
        for k, v in d["ndcg_diff_ci95"].items():
            a, b = k.split(" - ")
            if a == "1. ES BM25":
                continue
            L.append(f"- {NAMES[a]} minus {NAMES[b]}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
        L.append("")
    L += ["On SciFact (6,367 chunks) Postgres's planner chose an exact scan (read every row, sort by distance) "
          "over the HNSW index: same results as exact search, but about 120 queries/s instead of about 620 "
          "with the index on FiQA. On FiQA it used the index.", ""]

    ing = {ds: j(f"pg_ingest_{ds}") for ds in ("scifact", "fiqa")}
    es_ing = {ds: j(f"ingest_{ds}") for ds in ("scifact", "fiqa")}
    L += ["## Loading (embeddings already computed)", "",
          "| | Postgres: COPY | + full-text index | + HNSW index | Elasticsearch: bulk + refresh + merge | Qdrant: upsert + index build |",
          "|---|---|---|---|---|---|"]
    for ds in ("scifact", "fiqa"):
        s, e = ing[ds]["stages_s"], es_ing[ds]["stages_s"]
        L.append(f"| {DS[ds]} | {s['pg_copy']:.1f} s | {s['pg_gin_index']:.1f} s | {s['pg_hnsw_index']:.1f} s | "
                 f"{e['es_bulk'] + e['es_refresh'] + e['es_forcemerge']:.1f} s | "
                 f"{e['qdrant_upsert'] + e['qdrant_index_build']:.1f} s |")
    L += ["", f"FiQA table with indexes: {ing['fiqa']['sizes_mb']['total']:.0f} MB "
              f"(HNSW {ing['fiqa']['sizes_mb']['hnsw']:.0f} MB, full-text {ing['fiqa']['sizes_mb']['gin']:.0f} MB). "
              "Embedding the documents (30 min on the M1's CPU) dwarfs all of these.", ""]

    f = j("pg_filter_fiqa")
    L += ["## Filtered vector search (FiQA)", "",
          f"Top 10 nearest chunks among documents in a subset (a stand-in for a tenant or permission filter), "
          f"{f['queries']} queries, compared with the exact filtered answer. pgvector applies the filter to what "
          "the HNSW scan returns; Qdrant and Elasticsearch filter during the graph search.", "",
          "| Filter keeps | Engine | Results returned (of 10) | Queries short of 10 | Recall@10 | p50 ms |",
          "|---|---|---|---|---|---|"]
    for c, r in f["cuts"].items():
        for k, v in r.items():
            if isinstance(v, dict) and "recall@10" in v:
                L.append(f"| {r['share_of_corpus']:.0%} | {k} | {v['mean_results']:.1f} | {v['queries_short_of_10']} | "
                         f"{v['recall@10']:.3f} | {v['latency_ms']['p50']:.1f} |")
    L += ["", "Postgres used the HNSW index in every case (no index on the filter column).", ""]

    L += ["## Exact identifiers", "",
          "The 300 known-item identifiers per dataset from `EXACT_MATCH.md`, each in exactly one document. Right "
          "document in the top 10, small embedding model. \"Question\" wraps the code: \"What does X refer to?\"", "",
          "| Dataset | Query | Elasticsearch BM25 | Postgres full-text | Vector | Elasticsearch hybrid | Postgres hybrid |",
          "|---|---|---|---|---|---|---|"]
    for ds in ("fiqa", "scifact"):
        e = j(f"pg_exact_{ds}")["forms"]
        for form, r in e.items():
            L.append(f"| {ds} | {form} | {r['ES BM25']:.0%} | {r['PG full-text']:.0%} | {r['vector (PG HNSW)']:.0%} | "
                     f"{r['ES hybrid (BM25 + vector, RRF)']:.0%} | {r['PG hybrid (RRF in SQL)']:.0%} |")
    L += ["", "Postgres's parser splits and stems codes (`1099-S` becomes `1099`; `s` is a stop word). Without "
              "inverse document frequency, the generic words in the question (\"refer\") count as much as the "
              "rare code, so the question form collapses.", ""]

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
          "pipeline, so a few ms of queue are included).", ""]

    L += ["## Reading it", "",
          "- **pgvector's vector search was as good as Elasticsearch's and Qdrant's** on these sizes: same or "
          "slightly better nDCG, similar latency and peak throughput on FiQA when the index was used.",
          "- **Postgres's built-in keyword search was the weak part.** Lower quality than BM25 on both datasets "
          "(a real gap), and on FiQA about 14x lower peak throughput: an OR query ranks every matching row. "
          "So Postgres hybrid was both worse and slower than Elasticsearch hybrid. A BM25 extension "
          "(for example ParadeDB's pg_search or VectorChord-BM25) would change this; I didn't test one.",
          "- **Hybrid was again worse than vector only on finance** (-0.074 in Postgres), and tied on science.",
          "- **Filters: pgvector's defaults lose results.** With a filter keeping 10% of the corpus, pgvector at its "
          "default ef_search returned 3.9 results instead of 10; at 1%, 0.3. Raising ef_search helps until the "
          "filter gets selective; iterative scans (`hnsw.iterative_scan`, pgvector 0.8+) restored all 10 at a "
          "few ms more. Qdrant and Elasticsearch returned 10 every time.",
          "- **Freshness is Postgres's strength:** a committed row is searchable at once, inside the same "
          "transaction as the rest of your data. No refresh interval to wait for or tune.",
          "", "Caveats: one laptop (M1), two public datasets, default `ts_rank`, no BM25 extension, single "
          "Postgres node with modest settings (`shared_buffers` 1 GB). Larger corpora shift the planner, index "
          "build times and memory needs."]
    (RESULTS / "POSTGRES.md").write_text("\n".join(L) + "\n")
    print("wrote results/POSTGRES.md")


if __name__ == "__main__":
    main()
