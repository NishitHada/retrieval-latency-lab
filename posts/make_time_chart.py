"""Chart for post 2: time per stage on the M1 (models on CPU) vs the RTX 3060 laptop (models on GPU).

    cd ~/claude_code/retrieval-latency-lab && uv run --with matplotlib python \
        ~/claude_code/linkedin-posts/search-and-retrieval-engineering/02-where-the-time-goes/make_time_chart.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

R = Path.home() / "claude_code/retrieval-latency-lab/results"
OUT = Path(__file__).with_name("where-the-time-goes-two-machines.png")
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams["font.family"] = "Helvetica Neue"


def j(p):
    return json.loads((R / p).read_text())


qa, qb = j("query_fiqa.json"), j("rtx3060/query_fiqa.json")
ia, ib = j("ingest_fiqa.json")["stages_s"], j("rtx3060/ingest_fiqa.json")["stages_s"]
large_cpu = j("query_embed_latency.json")["fiqa|bge-large-en-v1.5|cpu"]["p50"]
large_gpu = j("rtx3060/model_sweep_fiqa_bge-large-en-v1.5.json")["latency_ms"]["query_embed_cuda"]["p50"]
hyb = "4. ES BM25 + Qdrant vector, app RRF"

query = [  # label, M1 ms, RTX 3060 ms
    ("Hybrid search (database)", qa["retrieval_ms"][hyb]["p50"], qb["retrieval_ms"][hyb]["p50"]),
    ("Embed the query, small model", qa["query_embedding_ms"]["p50"], qb["query_embedding_ms"]["p50"]),
    ("Embed the query, large model", large_cpu, large_gpu),
    ("Rerank 50 candidates", qa["rerank_sweep"]["50"]["rerank_ms"]["p50"], qb["rerank_sweep"]["50"]["rerank_ms"]["p50"]),
]
ingest = [  # label, M1 s, RTX 3060 s
    ("Elasticsearch bulk load", ia["es_bulk"], ib["es_bulk"]),
    ("Qdrant load + index build", ia["qdrant_upsert"] + ia["qdrant_index_build"],
     ib["qdrant_upsert"] + ib["qdrant_index_build"]),
    ("Embed documents, small model", ia["embed"], ib["embed"]),
]


def ms(x):
    return f"{x:,.0f} ms" if x >= 100 else f"{x:.0f} ms"


def secs(x):
    return f"{x / 60:.1f} min" if x >= 120 else f"{x:.0f} s"


def panel(ax, rows, fmt, ticks, ticklabels, title, unit):
    H = 0.36
    y = list(range(len(rows)))[::-1]
    for yi, (_, a, b) in zip(y, rows):
        for v, c, off in ((a, BLUE, H / 2 + 0.02), (b, ORANGE, -H / 2 - 0.02)):
            ax.barh(yi + off, v, height=H, color=c)
            ax.text(v * 1.12, yi + off, fmt(v), va="center", fontsize=12.5, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=13.5)
    ax.tick_params(axis="y", colors=TEXT, length=0)
    ax.set_xscale("log")
    ax.set_xlim(ticks[0], ticks[-1] * 4)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(ticklabels, fontsize=11.5, color=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=TEXT, pad=10)
    ax.text(1.0, 1.02, unit, transform=ax.transAxes, ha="right", va="bottom", fontsize=11.5, color=MUTED)


fig = plt.figure(figsize=(11, 11), dpi=110)
gs = fig.add_gridspec(2, 1, height_ratios=[4, 3], hspace=0.38, left=0.33, right=0.93, top=0.83, bottom=0.07)
panel(fig.add_subplot(gs[0]), query, ms, [1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"],
      "One query", "median, log scale")
panel(fig.add_subplot(gs[1]), ingest, secs, [10, 100, 1000], ["10 s", "100 s", "1,000 s"],
      "Loading 63,725 chunks", "log scale")
fig.text(0.04, 0.955, "A GPU sped up the models about 8x. Search was still the cheapest step", fontsize=19,
         fontweight="bold", ha="left", color=TEXT)
fig.text(0.04, 0.925, "Time per stage, financial Q&A dataset (57K docs). Search runs on 2 CPUs per engine on both laptops.",
         fontsize=13, color=MUTED, ha="left")
for x, c, lab in ((0.04, BLUE, "Apple M1, models on CPU"), (0.33, ORANGE, "RTX 3060 laptop, models on GPU")):
    fig.patches.append(plt.Rectangle((x, 0.886), 0.018, 0.014, color=c, transform=fig.transFigure, figure=fig))
    fig.text(x + 0.026, 0.893, lab, fontsize=13, color=TEXT, va="center")
fig.text(0.04, 0.02, "Elasticsearch 9.5 + Qdrant 1.20 · BEIR FiQA · small = bge-small (33M), large = bge-large (335M) · "
         "reranker ms-marco-MiniLM-L-6-v2 · reranking measured on 100 queries", fontsize=10, color=MUTED, ha="left")
fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
