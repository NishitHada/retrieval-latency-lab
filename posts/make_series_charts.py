"""Charts for LinkedIn posts 2, 3, 5, 7 and 8, drawn from results/*.json.

    uv run --with matplotlib python posts/make_series_charts.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
R = OUT.parent / "results"
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]


def load(name):
    return json.loads((R / f"{name}.json").read_text())


def chart(out, title, sub, foot, labels, series, fmt, xmax):
    """Horizontal bars. series: [(legend name or None, colour or list of colours, values)]."""
    n = len(series)
    h = 0.62 if n == 1 else 0.38
    fig, ax = plt.subplots(figsize=(12, 7), dpi=110)
    fig.subplots_adjust(left=0.31, right=0.95, top=0.80 if n == 1 else 0.75, bottom=0.12)
    y = list(range(len(labels)))[::-1]
    for i, (name, color, vals) in enumerate(series):
        off = 0 if n == 1 else (0.5 - i) * (h + 0.03)
        ax.barh([v + off for v in y], vals, height=h, color=color, label=name)
        for yi, v in zip(y, vals):
            ax.text(v + xmax * 0.01, yi + off, fmt(v), va="center", fontsize=14, color=TEXT)
    ax.set_yticks(y, labels, fontsize=14)
    ax.tick_params(axis="y", colors=TEXT, length=0)
    ax.set_xlim(0, xmax * 1.08)
    ax.set_xticks([])
    for side, sp in ax.spines.items():
        sp.set_visible(side == "left")
        sp.set_color(GRID)
    fig.text(0.04, 0.925, title, fontsize=21, fontweight="bold", color=TEXT)
    fig.text(0.04, 0.872, sub, fontsize=14, color=MUTED)
    if n > 1:
        fig.legend(loc="upper left", bbox_to_anchor=(0.035, 0.85), ncol=2, frameon=False, fontsize=14,
                   handlelength=1.2)
    fig.text(0.04, 0.035, foot, fontsize=11, color=MUTED)
    fig.savefig(OUT / out, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def models():
    q = load("query_fiqa")["quality"]
    sweep = {m: load(f"model_sweep_fiqa_{m}")["quality"]["vector"]["ndcg@10"]
             for m in ("bge-small-en-v1.5", "bge-base-en-v1.5", "bge-large-en-v1.5")}
    vals = [q["3b. ES hybrid, app RRF (2 parallel requests)"]["ndcg@10"],
            q["5. Hybrid 3b + cross-encoder rerank"]["ndcg@10"], *sweep.values()]
    chart("model-or-reranker.png", "A bigger model helped more than a reranker",
          "Financial Q&A, nDCG@10 (quality of the top 10 results, higher is better)",
          "648 labelled queries · hybrid uses the small model and equal votes · reranker: ms-marco-MiniLM on the top 50",
          ["Hybrid, small model", "Hybrid + reranker", "Vector, small model (33M)", "Vector, base model (110M)",
           "Vector, large model (335M)"], [(None, [MUTED, MUTED, BLUE, BLUE, BLUE], vals)], lambda v: f"{v:.3f}", 0.46)


def fuzzy():
    m = load("fuzzy_fiqa")["models"]["bge-small-en-v1.5"]
    sets = [("known_item_typo", "Code with a typo"), ("known_item_bare", "Code typed correctly"),
            ("known_item_question", "Correct code in a question")]
    chart("fuzzy-tradeoff.png", "Fuzzy matching rescued mistyped codes and broke correct ones",
          "Financial Q&A, keyword search: how often the right document was in the top 10",
          "300 codes, each in exactly one document · Elasticsearch BM25, fuzziness off vs AUTO",
          [n for _, n in sets],
          [("Fuzzy off", BLUE, [m[k]["recall@10"]["bm25_off"] for k, _ in sets]),
           ("Fuzzy on", ORANGE, [m[k]["recall@10"]["bm25_auto"] for k, _ in sets])], lambda v: f"{v:.0%}", 1.0)


def engines():
    # Peak QPS at 2 CPUs per design, from results/FAIR_LOAD.md (order: science, finance)
    chart("one-engine-vs-two.png", "Same CPU budget: one engine handled more hybrid queries than two",
          "Peak hybrid queries per second, 2 CPU cores in total for each design",
          "Up to 16 clients, load generated on the same laptop · hybrid = keyword + vector search, fused in the app",
          ["Science (5K documents)", "Finance (57K documents)"],
          [("Elasticsearch alone (2 cores)", BLUE, [294, 258]),
           ("Elasticsearch + Qdrant (1 core each)", ORANGE, [179, 235])], lambda v: f"{v:.0f}", 300)


def postgres():
    pg, pd = load("pg_query_fiqa")["quality"], load("paradedb_query_fiqa")["quality"]
    v = lambda d, k: d[k]["ndcg@10"]
    chart("postgres-vs-elasticsearch.png", "Postgres kept up on vectors; keywords needed an extension",
          "Financial Q&A, nDCG@10 (quality of the top 10 results, higher is better)",
          "648 labelled queries, same documents and embeddings · pgvector 0.8 · pg_search adds BM25 ranking to Postgres",
          ["Vector: Elasticsearch", "Vector: Postgres (pgvector)", "Keyword: Elasticsearch",
           "Keyword: Postgres built-in", "Keyword: Postgres + pg_search"],
          [(None, [MUTED, BLUE, MUTED, ORANGE, BLUE],
            [v(pg, "2b. ES vector (kNN)"), v(pg, "P2. PG vector (HNSW)"), v(pg, "1. ES BM25"),
             v(pg, "P1. PG full-text (ts_rank)"), v(pd, "P1. PG BM25 (pg_search)")])], lambda x: f"{x:.3f}", 0.42)


def filters():
    cuts = load("pg_filter_fiqa")["cuts"]
    default = [cuts[c]["pgvector, ef_search 40 (default)"]["mean_results"] for c in ("50", "10", "1")]
    key = next(k for k in cuts["1"] if "iterative" in k and "relaxed" in k)
    fixed = [cuts[c][key]["mean_results"] for c in ("50", "10", "1")]
    chart("filters-lose-results.png", "The stricter the filter, the fewer results pgvector returned",
          "Average results returned when asking for 10",
          "57K financial documents, 300 queries per filter · fix: ef_search 200 with iterative scans (pgvector 0.8+)",
          ["Filter keeps 50%", "Filter keeps 10%", "Filter keeps 1%"],
          [("Default settings", ORANGE, default), ("Iterative scans on", BLUE, fixed)], lambda x: f"{x:.1f}", 10)


if __name__ == "__main__":
    for f in (models, fuzzy, engines, postgres, filters):
        f()
