"""Side-by-side comparison of datasets (corpus size effect) -> results/COMPARISON.md

    uv run python -m bench.compare scifact fiqa
"""
from __future__ import annotations

import json
import sys

from .common import RESULTS


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x, nd=1):
    return "–" if x is None or x != x else f"{x:,.{nd}f}"


def main():
    dss = sys.argv[1:] or ["scifact", "fiqa"]
    ing = {d: load(f"ingest_{d}") for d in dss}
    qry = {d: load(f"query_{d}") for d in dss}
    fr = {d: load(f"freshness_{d}") for d in dss}
    L = []
    w = L.append
    w(f"# Corpus size effect: {' vs '.join(dss)}\n")
    w("Same machine, settings and models for every dataset. Per-dataset detail is in REPORT_<dataset>.md.\n")

    w("## Corpus and ingestion\n")
    w("| | " + " | ".join(dss) + " |")
    w("|---|" + "---:|" * len(dss))
    rows = [
        ("Documents", lambda i: f(i["docs"], 0)),
        ("Chunks", lambda i: f(i["chunks"], 0)),
        ("Avg tokens per chunk", lambda i: f(i["tokens"] / i["chunks"], 0)),
        ("Embedding time (s)", lambda i: f(i["stages_s"]["embed"], 0)),
        ("Embedding throughput (chunks/s)", lambda i: f(i["throughput"]["embed_chunks_per_s"])),
        ("Embedding throughput (tokens/s)", lambda i: f(i["throughput"]["embed_tokens_per_s"], 0)),
        ("ES bulk (chunks/s)", lambda i: f(i["throughput"]["es_bulk_chunks_per_s"], 0)),
        ("Qdrant upsert (chunks/s)", lambda i: f(i["throughput"]["qdrant_upsert_chunks_per_s"], 0)),
        ("Qdrant HNSW build (s)", lambda i: f(i["stages_s"]["qdrant_index_build"])),
        ("Embedding share of ingest time", lambda i: f"{100 * i['stages_s']['embed'] / sum(i['stages_s'].values()):.0f}%"),
        ("ES index size (MB)", lambda i: f(i["sizes"]["es_index_mb"])),
    ]
    for label, fn in rows:
        w(f"| {label} | " + " | ".join(fn(ing[d]) if ing[d] else "–" for d in dss) + " |")

    archs = list(next(q for q in qry.values() if q)["retrieval_ms"])
    w("\n## Single-client retrieval latency, p50 / p95 ms\n")
    w("| Architecture | " + " | ".join(dss) + " |")
    w("|---|" + "---:|" * len(dss))
    for a in archs:
        cells = []
        for d in dss:
            l = (qry[d] or {}).get("retrieval_ms", {}).get(a)
            cells.append(f"{f(l['p50'])} / {f(l['p95'])}" if l else "–")
        w(f"| {a} | " + " | ".join(cells) + " |")
    w("| Query embedding | " + " | ".join(
        f"{f(qry[d]['query_embedding_ms']['p50'])} / {f(qry[d]['query_embedding_ms']['p95'])}" if qry[d] else "–"
        for d in dss) + " |")

    w("\n## Quality, nDCG@10 (Recall@100)\n")
    w("| Architecture | " + " | ".join(dss) + " |")
    w("|---|" + "---:|" * len(dss))
    for a in archs:
        cells = []
        for d in dss:
            m = (qry[d] or {}).get("quality", {}).get(a)
            cells.append(f"{f(m['ndcg@10'], 3)} ({f(m['recall@100'], 3)})" if m else "–")
        w(f"| {a} | " + " | ".join(cells) + " |")

    w("\n## Throughput at 16 clients, QPS (p95 ms)\n")
    w("| Architecture | " + " | ".join(dss) + " |")
    w("|---|" + "---:|" * len(dss))
    for a in archs:
        cells = []
        for d in dss:
            c = (qry[d] or {}).get("concurrency", {}).get(a, {}).get("16")
            cells.append(f"{f(c['qps'], 0)} ({f(c['p95'])})" if c else "–")
        w(f"| {a} | " + " | ".join(cells) + " |")

    w("\n## Freshness with default refresh, published → searchable p50 / p95 ms\n")
    w("| | " + " | ".join(dss) + " |")
    w("|---|" + "---:|" * len(dss))
    for k in ("ES searchable", "Qdrant searchable", "both searchable"):
        w(f"| {k} | " + " | ".join(
            f"{f(fr[d]['change_to_searchable_ms'][k]['p50'])} / {f(fr[d]['change_to_searchable_ms'][k]['p95'])}"
            if fr[d] else "–" for d in dss) + " |")
    w("| embed stage (one doc) | " + " | ".join(
        f"{f(fr[d]['stage_ms']['embed']['p50'])} / {f(fr[d]['stage_ms']['embed']['p95'])}" if fr[d] else "–"
        for d in dss) + " |")

    out = RESULTS / "COMPARISON.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
