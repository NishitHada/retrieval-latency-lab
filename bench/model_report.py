"""results/model_sweep_*.json -> results/MODELS.md"""
from __future__ import annotations

import json

from .common import RESULTS

ORDER = ["bge-small-en-v1.5", "bge-base-en-v1.5", "bge-large-en-v1.5", "e5-base-v2", "e5-large-v2"]
PARAMS = {"bge-small-en-v1.5": "33M", "bge-base-en-v1.5": "110M", "bge-large-en-v1.5": "335M",
          "e5-base-v2": "110M", "e5-large-v2": "335M"}


def main():
    # Query-embedding latency re-measured on an idle machine (200 queries, one at a time): the in-sweep
    # GPU numbers ran straight after hours of corpus embedding and were erratic (495 ms once).
    qlat = json.load(open(RESULTS / "query_embed_latency.json"))
    runs = {}
    for p in RESULTS.glob("model_sweep_*.json"):
        d = json.load(open(p))
        runs[(d["dataset"], d["model"])] = d
    L = ["# Does a bigger embedding model change the result?\n",
         "Same chunks, same HNSW settings (m=16, ef_construct=100, ef=200), same Elasticsearch BM25 index. "
         "Only the embedding model changes. Hybrid = Elasticsearch BM25 + Qdrant vectors fused with RRF in "
         "the app; `w` is the BM25 weight (vector weight 1), best of 0.1, 0.2, 0.25, 0.3, 0.5, 0.75, 1, 1.5. Quality is document-level, on every test query. "
         "bge-small's corpus was embedded on CPU by ingest; the others on the M1 GPU (mps). e5 uses its own "
         "'query: ' / 'passage: ' prefixes; its tokenizer gives the same chunks.\n"]
    for ds in ("scifact", "fiqa"):
        ms = [m for m in ORDER if (ds, m) in runs]
        if not ms:
            continue
        L.append(f"## {ds}: quality (nDCG@10)\n")
        L.append("| Model | Params | Dims | BM25 | Vector | Hybrid, equal weights | Hybrid, best weight (w) | Vector Recall@100 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for m in ms:
            d = runs[(ds, m)]
            q = d["quality"]
            eq = q["hybrid_rrf_w1.0"]["ndcg@10"]
            bw, bv = max(((k.removeprefix("hybrid_rrf_w"), v["ndcg@10"]) for k, v in q.items()
                          if k.startswith("hybrid_rrf_w")), key=lambda kv: kv[1])
            best = max(eq, bv, q["vector"]["ndcg@10"])
            cell = lambda x: f"**{x:.3f}**" if x == best else f"{x:.3f}"
            L.append(f"| {m} | {PARAMS[m]} | {d['build']['dims']} | {q['bm25']['ndcg@10']:.3f} | "
                     f"{cell(q['vector']['ndcg@10'])} | {cell(eq)} | {cell(bv)} ({bw}) | "
                     f"{q['vector']['recall@100']:.3f} |")
        L.append(f"\n## {ds}: cost\n")
        L.append("| Model | Query embed p50, CPU | Query embed p50, GPU | Qdrant search p50 | Corpus embed | Chunks/s | Raw vectors |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for m in ms:
            d = runs[(ds, m)]
            lat, b = d["latency_ms"], d["build"]
            emb = f"{b['embed_s'] / 60:.0f} min" + (" (CPU)" if "note" in b else " (GPU)") if b.get("embed_s") else "cached"
            rate = f"{b['chunks'] / b['embed_s']:.1f}" if b.get("embed_s") else "-"
            mb = b.get("raw_vectors_mb") or b["chunks"] * b["dims"] * 4 / 2**20
            ql = lambda dev: f"{qlat[f'{ds}|{m}|{dev}']['p50']:.1f} ms" if f"{ds}|{m}|{dev}" in qlat else "-"
            gpu = ql("cuda") if ql("mps") == "-" else ql("mps")
            L.append(f"| {m} | {ql('cpu')} | {gpu} | "
                     f"{lat['qdrant_search']['p50']:.1f} ms | {emb} | {rate} | {mb:.0f} MB |")
        L.append("")
    L.append("## Caveats\n")
    L.append("- Two model families (bge, e5), both general-purpose. A finance-tuned model may behave differently.")
    L.append("- Query-embedding latency: 200 queries one at a time on an idle machine; GPU p95 is noisy (up to 140 ms).")
    L.append("- Query latency is one query at a time on an M1 laptop; a server GPU would cut it further.")
    L.append("- Corpus embedding for base/large ran on the laptop GPU, bge-small's on CPU, so the corpus-embed "
             "column compares models only roughly.")
    (RESULTS / "MODELS.md").write_text("\n".join(L) + "\n")
    print(f"wrote {RESULTS / 'MODELS.md'}")


if __name__ == "__main__":
    main()
