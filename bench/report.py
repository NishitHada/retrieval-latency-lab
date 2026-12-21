"""Build results/REPORT.md from the JSON results, next to the estimates quoted in the source chat.

    uv run python -m bench.report --dataset scifact
"""
from __future__ import annotations

import argparse
import json

from .common import RESULTS

# The ranges given in the ChatGPT conversation ("illustrative planning estimates"), for comparison.
CLAIMED_QUERY = {
    "1. ES BM25": ("10–25", "40–80"),
    "2a. Qdrant vector": ("10–30", "40–100"),
    "3a. ES hybrid, score sum (1 request)": ("20–40", "60–120"),
    "3b. ES hybrid, app RRF (2 parallel requests)": ("20–40", "60–120"),
    "3c. ES hybrid, server RRF (1 request)": ("20–40", "60–120"),
    "4. ES BM25 + Qdrant vector, app RRF": ("30–60", "80–180"),
    "5. Hybrid 3b + cross-encoder rerank": ("80–180", "200–500"),
}
CLAIMED_STAGE = {
    "queue (produce -> consume)": "5–100",
    "chunk": "5–50",
    "embed": "50–300",
    "ES index write": "10–100",
}


DIR = RESULTS  # --results-dir points this at another machine's results, e.g. results/rtx3060


def load(name):
    p = DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, nd=1):
    return "–" if x is None or x != x else f"{x:,.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--results-dir", default=str(RESULTS))
    args = ap.parse_args()
    ds = args.dataset
    global DIR
    from pathlib import Path
    DIR = Path(args.results_dir)
    ing, qry = load(f"ingest_{ds}"), load(f"query_{ds}")
    fr, fr_wait = load(f"freshness_{ds}"), load(f"freshness_{ds}_wait_for")
    fr_wait_slow = load(f"freshness_{ds}_wait_for_slow")
    env = (qry or ing or fr or {}).get("environment", {})
    L = []
    w = L.append
    w(f"# Retrieval latency lab: measured results ({ds})\n")
    w("Measured on one laptop, not a production cluster. Use these as real reference points for the shape of "
      "the tradeoffs (what is expensive, what is cheap, how things scale with load), not as numbers to quote "
      "for a production deployment.\n")
    w("## Setup\n")
    gpu = env.get("gpu")
    w(f"- Machine: {env.get('machine')} · {env.get('host_cpus')} CPUs · {env.get('host_ram_gb')} GB RAM"
      + (f" · {gpu['name']} ({gpu['memory_gb']} GB)" if gpu else "") + ", on AC power")
    w(f"- Containers: {env.get('docker_limits')}")
    w(f"- Elasticsearch {env.get('elasticsearch')} (basic license) · Qdrant {env.get('qdrant')} · Redpanda as the Kafka-compatible queue")
    w(f"- Embedding model: bge-small-en-v1.5 (384 dims) · reranker: ms-marco-MiniLM-L-6-v2 · inference on **{env.get("device")}**")
    w("- Both engines use float32 HNSW, m=16, ef_construction=100, search ef / num_candidates=200, 100 candidates per branch; one shard, no replicas")
    if ing:
        w(f"- Corpus: {ing['docs']:,} docs → {ing['chunks']:,} chunks ({ing['tokens']:,} tokens)")
    if qry:
        w(f"- Queries: {qry['queries']} labelled test queries × {qry['rounds']} rounds, architectures interleaved in random order; warm caches")
    w("")

    if ing:
        s, t = ing["stages_s"], ing["throughput"]
        w("## 1. Bulk ingestion (backfill)\n")
        w("| Stage | Time (s) | Throughput |")
        w("|---|---:|---:|")
        w(f"| Chunking (tokenizer-based) | {f(s['chunk'])} | {f(t['chunk_docs_per_s'], 0)} docs/s |")
        w(f"| Embedding | {f(s['embed'])} | {f(t['embed_chunks_per_s'])} chunks/s · {f(t['embed_tokens_per_s'], 0)} tokens/s |")
        w(f"| Elasticsearch bulk (4 threads, refresh off) | {f(s['es_bulk'])} | {f(t['es_bulk_chunks_per_s'], 0)} chunks/s |")
        w(f"| Elasticsearch refresh after load | {f(s['es_refresh'], 2)} | |")
        w(f"| Qdrant upsert (batches of 256) | {f(s['qdrant_upsert'])} | {f(t['qdrant_upsert_chunks_per_s'], 0)} chunks/s |")
        w(f"| Qdrant HNSW build until green | {f(s['qdrant_index_build'])} | |")
        total = sum(s.values())
        w(f"\nEmbedding was **{100 * s['embed'] / total:.0f}%** of total ingest time. Raw vectors: "
          f"{f(ing['sizes']['raw_vectors_mb'])} MB; Elasticsearch index on disk (text + vectors + HNSW): "
          f"{f(ing['sizes']['es_index_mb'])} MB.\n")

    if qry:
        w("## 2. Query latency and quality (single client)\n")
        e = qry["query_embedding_ms"]
        w(f"Query embedding (one query, {env.get('device')}): p50 **{f(e['p50'])} ms**, p95 {f(e['p95'])} ms "
          f"(chat estimate: 20–100 ms). Retrieval latencies below use the vector already computed, so "
          f"add this for architectures that need a vector.\n")
        w("| Architecture | p50 ms | p95 ms | p99 ms | Chat estimate p50 / p95 | nDCG@10 | Recall@10 | Recall@100 |")
        w("|---|---:|---:|---:|---|---:|---:|---:|")
        for a, l in qry["retrieval_ms"].items():
            qm = qry["quality"][a]
            c = CLAIMED_QUERY.get(a)
            w(f"| {a} | {f(l['p50'])} | {f(l['p95'])} | {f(l['p99'])} | {c[0] + ' / ' + c[1] if c else '–'} | "
              f"{f(qm['ndcg@10'], 3)} | {f(qm['recall@10'], 3)} | {f(qm['recall@100'], 3)} |")
        rb = qry.get("rerank_breakdown_ms", {})
        if rb.get("rerank", {}).get("n"):
            w(f"\nArchitecture 5 breakdown: retrieval p50 {f(rb['retrieve']['p50'])} ms + cross-encoder over "
              f"{qry['rerank_depth']} candidates p50 **{f(rb['rerank']['p50'])} ms** (chat estimate for reranking: 50–300 ms).")
        if not qry.get("server_rrf_available"):
            w("\nServer-side hybrid in Elasticsearch (the `rrf` and `linear` retrievers) returned **403: needs a paid "
              "license** on the free basic license, so it is not in the table. The free options are 3a and 3b.")
        w("")
        if qry.get("rerank_sweep"):
            w("### Reranking cost vs depth\n")
            w("| Candidates reranked | Rerank p50 ms | Rerank p95 ms | nDCG@10 |")
            w("|---:|---:|---:|---:|")
            for d, r in sorted(qry["rerank_sweep"].items(), key=lambda kv: int(kv[0])):
                lab = "0 (no rerank, hybrid 3b)" if d == "0" else d
                w(f"| {lab} | {f(r['rerank_ms']['p50']) if d != '0' else '–'} | "
                  f"{f(r['rerank_ms']['p95']) if d != '0' else '–'} | {f(r['ndcg@10'], 3)} |")
            w("\n(first 100 test queries)\n")
        if qry.get("concurrency"):
            w("## 3. Under concurrent load\n")
            w("**Not an equal-hardware comparison:** here the two-engine architecture (4) has 4 CPUs and the "
              "Elasticsearch-only ones have 2. See `FAIR_LOAD.md` for equal CPU budgets, where single-engine "
              "hybrid (3b) out-performs the two-engine split.\n")
            levels = list(next(iter(qry["concurrency"].values())).keys())
            w("| Architecture | " + " | ".join(f"{c} client{'s' if c != '1' else ''}: QPS · p50 · p95 ms" for c in levels) + " |")
            w("|---|" + "---:|" * len(levels))
            for a, by in qry["concurrency"].items():
                w(f"| {a} | " + " | ".join(f"{f(by[c]['qps'], 0)} · {f(by[c]['p50'])} · {f(by[c]['p95'])}" for c in levels) + " |")
            w(f"\n{qry.get('concurrency_note', '')} Elasticsearch is capped at 2 CPUs and tops out around "
              "600–700 requests/s here, so 3b (two ES requests per query) saturates it at half the query rate. "
              "Architecture 4 spreads its two requests over two engines with 2 CPUs each, so it has twice the "
              "hardware: its better scaling is partly that, not only the design.\n")

    for num, title, data in (("4a", "default 1 s refresh", fr),
                             ("4b", "`refresh=wait_for` on every write, same 5/s load: the worker falls behind", fr_wait),
                             ("4c", "`refresh=wait_for`, at a rate the worker can sustain", fr_wait_slow)):
        if not data:
            continue
        w(f"## {num}. Freshness: change → searchable ({title})\n")
        w(f"{data['events']} new documents published to Redpanda at {data['rate_per_s']}/s; a separate worker process "
          f"consumes, chunks, embeds (online, one document at a time) and writes to both engines; a prober "
          f"searches both engines every {data['poll_ms']:.0f} ms.\n")
        w("| Stage | p50 ms | p95 ms | p99 ms | Chat estimate ms |")
        w("|---|---:|---:|---:|---|")
        for k, v in data["stage_ms"].items():
            w(f"| {k} | {f(v['p50'])} | {f(v['p95'])} | {f(v['p99'])} | {CLAIMED_STAGE.get(k, '–')} |")
        v = data["es_write_to_visible_ms"]
        w(f"| ES write returned → visible to search | {f(v['p50'])} | {f(v['p95'])} | {f(v['p99'])} | 0–1,000 |")
        w("\n| End to end (published → searchable) | p50 ms | p95 ms | p99 ms |")
        w("|---|---:|---:|---:|")
        for k, v in data["change_to_searchable_ms"].items():
            w(f"| {k} | {f(v['p50'])} | {f(v['p95'])} | {f(v['p99'])} |")
        w("\nChat's suggested freshness target for ordinary text: p50 2–3 s, p95 5–10 s.\n")

    w("## Caveats\n")
    w("- One laptop: engines, load generator and models share CPUs. Production clusters with dedicated nodes "
      "and GPUs will differ, mostly in embedding/reranking speed and in throughput under load.")
    w("- Small corpus: the whole index fits in memory. Latency at 10M+ chunks depends on memory, sharding and "
      "quantization; rerun with `--dataset fiqa` (57K docs) or `trec-covid` (171K) to see the trend.")
    if env.get("device", "cpu") == "cpu":
        w("- Model inference ran on CPU: on the M1 the Apple GPU was no faster for batches and ~11x slower per single "
          "query. Set `DEVICE=mps` or `cuda` where it works.")
    else:
        w(f"- Model inference ran on the GPU (`{env.get('device')}`). Search ran on the CPU in Docker, with the same "
          "limits as on the M1, so retrieval timings compare directly; model timings do not.")
    w("- Latencies are client-observed round trips through the official Python clients, so they include "
      "client overhead (Qdrant's client validates responses with pydantic, which adds about a millisecond).")
    w("- Not measured here: document extraction (PDF/OCR), multi-tenant filtering, replicas, failures.")
    out = DIR / f"REPORT_{ds}.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
