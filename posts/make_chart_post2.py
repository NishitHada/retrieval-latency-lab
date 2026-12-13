"""Chart for LinkedIn post 2: where the time goes in a RAG pipeline (FiQA, 64K chunks, M1 laptop).

Numbers come from results/query_embed_latency.json and results/model_sweep_fiqa_*.json (query
embedding, search, large-model corpus embedding) and results/REPORT_fiqa.md (small-model ingestion,
reranker; typed in below).
Writes posts/where-the-time-goes.png (1200x1200).

    uv run --with matplotlib python posts/make_chart_post2.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
DB, MODEL = "#257de0", "#f47230"  # reference categorical slots 1 and 2, validated (CVD ΔE 29)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

lat = json.loads((R / "query_embed_latency.json").read_text())
small = json.loads((R / "model_sweep_fiqa_bge-small-en-v1.5.json").read_text())
large = json.loads((R / "model_sweep_fiqa_bge-large-en-v1.5.json").read_text())


def p50(key):
    v = lat[key]
    return v["p50"] if isinstance(v, dict) else v


# search p50 range across every embedding model swept on FiQA (bge small/base/large, e5 base/large)
searches = [json.loads(f.read_text())["latency_ms"]["qdrant_search"]["p50"]
            for f in sorted(R.glob("model_sweep_fiqa_*.json"))]
search_lo, search_hi = min(searches), max(searches)

# (label, value, color, value text)
QUERY = [
    ("Vector search (Qdrant)", search_hi, DB, f"{search_lo:.0f}–{search_hi:.0f} ms"),
    ("Embed query, small model, CPU", p50("fiqa|bge-small-en-v1.5|cpu"), MODEL, None),
    ("Embed query, large model, GPU", p50("fiqa|bge-large-en-v1.5|mps"), MODEL, None),
    ("Embed query, large model, CPU", p50("fiqa|bge-large-en-v1.5|cpu"), MODEL, None),
    ("Rerank 50 candidates, CPU", 1306.1, MODEL, None),  # REPORT_fiqa.md, architecture 5 breakdown
]
# minutes; REPORT_fiqa.md section 1 (small model) and the bge-large sweep build
INGEST = [
    ("Elasticsearch bulk load", 20.0 / 60, DB, "20 s"),
    ("Qdrant load + index build", (12.4 + 30.2) / 60, DB, "43 s"),
    ("Embed documents, small model, CPU", 1796.4 / 60, MODEL, "30 min"),
    ("Embed documents, large model, GPU", large["build"]["embed_s"] / 60, MODEL, None),
]
INGEST[3] = INGEST[3][:3] + (f"{int(INGEST[3][1] // 60)} h {INGEST[3][1] % 60:.0f} min",)

plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15, "text.color": TEXT,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT})
fig, axes = plt.subplots(2, 1, figsize=(10, 10), dpi=120,
                         gridspec_kw={"height_ratios": [len(QUERY), len(INGEST)]})
fig.subplots_adjust(left=0.37, right=0.90, top=0.80, bottom=0.10, hspace=0.45)

PANELS = [(QUERY, "One query", "median, ms", 1500, [0, 500, 1000, 1500], lambda v: f"{v:,.0f} ms"),
          (INGEST, "Loading 64K chunks", "minutes", 150, [0, 30, 60, 90, 120, 150], None)]
for ax, (rows, title, unit, xmax, ticks, fmt) in zip(axes, PANELS):
    y = list(range(len(rows)))[::-1]
    for yi, (label, v, color, txt) in zip(y, rows):
        ax.barh(yi, v, height=0.62, color=color)
        ax.text(v + xmax * 0.012, yi, txt or fmt(v), va="center", fontsize=13, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, xmax)
    ax.set_xticks(ticks)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=12)
    ax.annotate(unit, xy=(1, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                ha="right", va="bottom", fontsize=13, color=MUTED)

fig.text(0.04, 0.945, "The database was the cheapest part of my RAG pipeline",
         fontsize=22, fontweight="bold", ha="left")
fig.text(0.04, 0.905, "Time per stage, financial Q&A dataset (57K docs), one M1 laptop",
         fontsize=14, color=MUTED, ha="left")
fig.legend(handles=[Patch(color=DB, label="Database (Elasticsearch, Qdrant)"),
                    Patch(color=MODEL, label="Model inference")],
           loc="upper left", bbox_to_anchor=(0.03, 0.885), ncol=2, frameon=False, fontsize=14,
           handlelength=1.2, columnspacing=2)
fig.text(0.04, 0.03, "Elasticsearch 9.5 + Qdrant 1.20 · BEIR FiQA · small = bge-small (33M), "
         "large = bge-large (335M) · reranker ms-marco-MiniLM-L-6-v2", fontsize=11, color=MUTED, ha="left")
out = ROOT / "posts" / "where-the-time-goes.png"
fig.savefig(out, facecolor="white")
print(f"wrote {out}")
for rows in (QUERY, INGEST):
    for r in rows:
        print(f"  {r[0]:38s} {r[1]:9.2f}")
