"""Chart for LinkedIn post 1: hybrid search quality depends on the dataset, with a small and a large
embedding model.

Reads results/model_sweep_<ds>_<model>.json and writes posts/hybrid-not-always-better.png (1200x1200).

    uv run --with matplotlib python posts/make_chart.py

Hybrid = Elasticsearch BM25 + Qdrant vectors, RRF in the app, for both models. "Best weight" is the
best BM25 weight of 0.1-1.5 (vector weight 1).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
ROWS = ["Keyword (BM25)", "Vector only", "Hybrid, equal weights", "Hybrid, best weight"]
DATASETS = [("scifact", "Scientific claims", "5K docs · 300 queries"),
            ("fiqa", "Financial Q&A", "57K docs · 648 queries")]
# Model size is ordered, so one hue light -> dark. Every bar carries a value label (the light step is
# below 3:1 contrast on white, so the label is the relief).
SMALL, LARGE = "#8dbbec", "#1f5fbf"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def values(ds):
    """Both models through one pipeline: Elasticsearch BM25 + Qdrant vectors, RRF in the app."""
    out = []
    for model in ("bge-small-en-v1.5", "bge-large-en-v1.5"):
        q = json.loads((R / f"model_sweep_{ds}_{model}.json").read_text())["quality"]
        out.append([q["bm25"]["ndcg@10"], q["vector"]["ndcg@10"], q["hybrid_rrf_w1.0"]["ndcg@10"],
                    max(v["ndcg@10"] for k, v in q.items() if k.startswith("hybrid_rrf_w"))])
    return out

plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15, "text.color": TEXT,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT})
fig, axes = plt.subplots(2, 1, figsize=(10, 10), dpi=120)
fig.subplots_adjust(left=0.30, right=0.93, top=0.78, bottom=0.10, hspace=0.42)
H = 0.36  # bar height; the 0.04 between a row's two bars is the surface gap

for ax, (ds, name, size) in zip(axes, DATASETS):
    small, large = values(ds)
    y = list(range(len(ROWS)))[::-1]
    for vals, off, color in ((small, H / 2 + 0.02, SMALL), (large, -H / 2 - 0.02, LARGE)):
        best = round(max(vals), 3)  # ties at the shown precision are all bold
        ax.barh([yi + off for yi in y], vals, height=H, color=color)
        for yi, v in zip(y, vals):
            ax.text(v + 0.008, yi + off, f"{v:.3f}", va="center", fontsize=13,
                    fontweight="bold" if round(v, 3) == best else "normal", color=TEXT)
    ax.set_yticks(y, ROWS)
    ax.set_xlim(0, 0.85)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(name, loc="left", fontsize=17, fontweight="bold", pad=12)
    ax.annotate(size, xy=(1, 1), xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                ha="right", va="bottom", fontsize=13, color=MUTED)

fig.text(0.04, 0.945, "A 10x bigger embedding model didn't rescue hybrid on finance",
         fontsize=22, fontweight="bold", ha="left")
fig.text(0.04, 0.905, "Search quality (nDCG@10, higher is better). Bold = best for that model.",
         fontsize=14, color=MUTED, ha="left")
fig.legend(handles=[Patch(color=SMALL, label="bge-small (33M params)"),
                    Patch(color=LARGE, label="bge-large (335M params)")],
           loc="upper left", bbox_to_anchor=(0.03, 0.885), ncol=2, frameon=False, fontsize=14,
           handlelength=1.2, columnspacing=2)
fig.text(0.04, 0.03, "Elasticsearch 9.5 + Qdrant 1.20 · BEIR SciFact and FiQA · hybrid = BM25 + vectors (RRF), "
         "best keyword weight of 0.1–1.5", fontsize=11, color=MUTED, ha="left")
out = ROOT / "posts" / "hybrid-not-always-better.png"
fig.savefig(out, facecolor="white")
print(f"wrote {out}")
