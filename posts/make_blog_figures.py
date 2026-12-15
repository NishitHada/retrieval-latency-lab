"""Figures for the blog post: rerank depth, the five retrieval designs, and a starting architecture.

    uv run --with matplotlib python posts/make_blog_figures.py

Writes posts/rerank-depth.png, posts/retrieval-designs.png, posts/starting-architecture.png and
posts/exact-match.png.
Rerank numbers come from results/query_<dataset>.json ("rerank_sweep", first 100 test queries).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15, "text.color": TEXT,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def rerank_depth():
    depths = [0, 10, 20, 50, 100]
    data = {}
    for ds, name, color in (("scifact", "Scientific claims", BLUE), ("fiqa", "Financial Q&A", ORANGE)):
        sw = json.loads((R / f"query_{ds}.json").read_text())["rerank_sweep"]
        base = sw["0"]["ndcg@10"]
        data[ds] = (name, color, [sw[str(d)]["ndcg@10"] - base for d in depths],
                    [0] + [sw[str(d)]["rerank_ms"]["p50"] for d in depths[1:]])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.4), dpi=110)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.16, wspace=0.28)
    for ds, (name, color, dq, ms) in data.items():
        a1.plot(depths, dq, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        a2.plot(depths, ms, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        a1.annotate(f"{dq[-1]:+.3f}", (depths[-1], dq[-1]), xytext=(-10, 10),
                    textcoords="offset points", ha="right", fontsize=13, color=TEXT)
        a2.annotate(f"{ms[-1] / 1000:.1f} s", (depths[-1], ms[-1]), xytext=(-8, 8),
                    textcoords="offset points", ha="right", fontsize=13, color=TEXT)
    a1.axhline(0, color=MUTED, linewidth=1)
    a1.set_title("Change in nDCG@10 vs no reranker", loc="left", fontsize=16, fontweight="bold", pad=10)
    a2.set_title("Rerank time per query, median", loc="left", fontsize=16, fontweight="bold", pad=10)
    a2.set_yticks([0, 1000, 2000, 3000], ["0", "1 s", "2 s", "3 s"])
    for ax in (a1, a2):
        style(ax)
        ax.set_xticks(depths)
        ax.set_xlabel("Candidates reranked")
    fig.text(0.04, 0.93, "Past 20 candidates, reranking only added cost", fontsize=22,
             fontweight="bold", ha="left")
    fig.text(0.04, 0.875, "Cross-encoder on hybrid results, CPU. First 100 test queries per dataset.",
             fontsize=14, color=MUTED, ha="left")
    fig.legend(handles=[Line2D([], [], color=c, marker="o", linewidth=2, label=n)
                        for n, c, *_ in data.values()],
               loc="upper left", bbox_to_anchor=(0.035, 0.85), ncol=2, frameon=False, fontsize=14)
    fig.text(0.04, 0.03, "Reranker ms-marco-MiniLM-L-6-v2 · candidates from design 3b (Elasticsearch BM25 + kNN, RRF in the app)",
             fontsize=11, color=MUTED, ha="left")
    fig.savefig(ROOT / "posts" / "rerank-depth.png", facecolor="white")
    return data


def box(ax, x, y, w, h, title, sub="", fill="#f3f6fb", edge="#c9d3e3", bold=True, size=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, linewidth=1.2))
    ty = y + h / 2 + (0.13 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=TEXT)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center", fontsize=size - 2, color=MUTED)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3,
                                                        shrinkA=0, shrinkB=0, mutation_scale=14))


ES_FILL, ES_EDGE = "#e3eefc", "#9cc2f0"
QD_FILL, QD_EDGE = "#fde9df", "#f5b392"
APP_FILL, APP_EDGE = "#f1f1f1", "#cfcfcf"


def designs():
    rows = [
        ("1  Keyword", [("es", "Elasticsearch", "BM25")], None),
        ("2  Vector", [("qd", "", "")], None),
        ("3a Hybrid, one request", [("es", "Elasticsearch", "BM25 + kNN, scores added")], None),
        ("3b Hybrid, fused in app", [("es", "Elasticsearch", "BM25"), ("es", "Elasticsearch", "kNN")], "RRF in app"),
        ("4  Two engines", [("es", "Elasticsearch", "BM25"), ("qd", "Qdrant", "vectors")], "RRF in app"),
        ("5  Hybrid + rerank", [("es", "Elasticsearch", "BM25"), ("es", "Elasticsearch", "kNN")],
         "RRF in app → cross-encoder"),
    ]
    fig, ax = plt.subplots(figsize=(12, 9.6), dpi=110)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    ax.text(0.2, 9.2, "Where the work happens in each design", fontsize=21, fontweight="bold")
    ax.text(0.2, 8.78, "Blue = Elasticsearch · orange = Qdrant · grey = my application code",
            fontsize=13, color=MUTED)
    y = 7.55
    for label, engines, fuse in rows:
        ax.text(0.2, y + 0.4, label, fontsize=14, fontweight="bold", va="center")
        box(ax, 3.4, y, 1.2, 0.8, "Query", fill=APP_FILL, edge=APP_EDGE, bold=False)
        if label.startswith("2"):
            arrow(ax, 4.6, y + 0.4, 5.3, y + 0.4)
            box(ax, 5.3, y + 0.1, 1.85, 0.6, "Qdrant (2a)", fill=QD_FILL, edge=QD_EDGE, bold=False, size=12)
            ax.text(7.3, y + 0.4, "or", ha="center", va="center", fontsize=12, color=MUTED)
            box(ax, 7.45, y + 0.1, 1.85, 0.6, "Elasticsearch (2b)", fill=ES_FILL, edge=ES_EDGE, bold=False, size=12)
            arrow(ax, 9.3, y + 0.4, 10.0, y + 0.4)
        elif len(engines) == 1:
            k, t, s = engines[0]
            f, e = (ES_FILL, ES_EDGE) if k == "es" else (QD_FILL, QD_EDGE)
            arrow(ax, 4.6, y + 0.4, 5.3, y + 0.4)
            box(ax, 5.3, y, 4.0, 0.8, t, s, fill=f, edge=e)
            arrow(ax, 9.3, y + 0.4, 10.0, y + 0.4)
        else:
            for i, (k, t, s) in enumerate(engines):
                f, e = (ES_FILL, ES_EDGE) if k == "es" else (QD_FILL, QD_EDGE)
                yy = y + 0.45 - i * 0.5
                arrow(ax, 4.6, y + 0.4, 5.3, yy + 0.2)
                box(ax, 5.3, yy, 1.9, 0.42, f"{t} · {s}", fill=f, edge=e, bold=False, size=11)
            box(ax, 7.6, y + 0.1, 1.7, 0.6, fuse.split(" → ")[0], fill=APP_FILL, edge=APP_EDGE, bold=False, size=11)
            arrow(ax, 7.2, y + 0.65, 7.6, y + 0.5)
            arrow(ax, 7.2, y + 0.16, 7.6, y + 0.3)
            if "cross-encoder" in fuse:
                arrow(ax, 9.3, y + 0.4, 9.45, y + 0.4)
                box(ax, 9.45, y + 0.05, 1.15, 0.7, "Rerank", "top 50", fill=APP_FILL, edge=APP_EDGE, size=11)
                arrow(ax, 10.6, y + 0.4, 10.75, y + 0.4)
            else:
                arrow(ax, 9.3, y + 0.4, 10.0, y + 0.4)
        ax.text(11.75, y + 0.4, "Top 10", ha="right", va="center", fontsize=12, color=MUTED)
        y -= 1.25
    ax.text(0.2, 0.15, "Every design that needs a vector embeds the query first, in the app.",
            fontsize=12, color=MUTED)
    fig.savefig(ROOT / "posts" / "retrieval-designs.png", facecolor="white")


def architecture():
    fig, ax = plt.subplots(figsize=(12, 12.4), dpi=110)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12.4)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    ax.text(0.3, 12.0, "Where I'd start: one engine, measured additions", fontsize=21, fontweight="bold")
    ax.text(0.3, 11.58, "Not a tested deployment. Dashed boxes are added only when an evaluation on your data justifies them.",
            fontsize=12.5, color=MUTED)
    W, X, H = 11.4, 0.3, 0.95
    steps = [
        (10.35, "Source systems", "Postgres · GitHub · Confluence · S3", APP_FILL, APP_EDGE),
        (9.0, "Change capture and queue", "Debezium · Kafka or Redpanda · deletes and permission changes too", APP_FILL, APP_EDGE),
        (7.65, "Processing workers", "Extract · chunk · embed · attach ACL metadata  —  plan capacity here: embedding was 95% of ingest in my test", APP_FILL, APP_EDGE),
    ]
    for y, t, s, f, e in steps:
        box(ax, X, y, W, H, t, s, fill=f, edge=e)
    for y1, y2 in ((10.35, 9.0 + H), (9.0, 7.65 + H), (7.65, 6.3 + H)):
        arrow(ax, 6.0, y1, 6.0, y2)
    box(ax, X, 6.3, 7.4, H, "Elasticsearch", "BM25 · vectors (kNN) · metadata and ACL filters", fill=ES_FILL, edge=ES_EDGE)
    ax.add_patch(FancyBboxPatch((7.9, 6.3), 3.8, H, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor=QD_EDGE, linewidth=1.4, linestyle=(0, (5, 4))))
    ax.text(9.8, 6.3 + H / 2 + 0.13, "Separate vector engine", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(9.8, 6.3 + H / 2 - 0.17, "only with a measured reason", ha="center", va="center", fontsize=11, color=MUTED)
    arrow(ax, 4.0, 6.3, 4.0, 4.95 + H)
    arrow(ax, 9.8, 6.3, 9.8, 4.95 + H)
    box(ax, X, 4.95, W, H, "Retrieval service", "Embed query · search · fuse with tuned weights · enforce permissions", fill=APP_FILL, edge=APP_EDGE)
    arrow(ax, 6.0, 4.95, 6.0, 3.6 + H)
    ax.add_patch(FancyBboxPatch((X, 3.6), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor="#bdbdbd", linewidth=1.4, linestyle=(0, (5, 4))))
    ax.text(6.0, 3.6 + H / 2 + 0.13, "Reranker", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.text(6.0, 3.6 + H / 2 - 0.17, "only if it helps on your queries · keep the candidate count small",
            ha="center", va="center", fontsize=11, color=MUTED)
    arrow(ax, 6.0, 3.6, 6.0, 2.25 + H)
    box(ax, X, 2.25, W, H, "LLM or agent", "Grounded context · citations · answer", fill=APP_FILL, edge=APP_EDGE)
    box(ax, X, 0.45, W, 1.2, "Evaluation, running all the time",
        "Labelled queries from your own data · nDCG and recall per change · latency per stage, not just search",
        fill="#eef7ee", edge="#9fd0a3")
    fig.savefig(ROOT / "posts" / "starting-architecture.png", facecolor="white")


def exact_match():
    """Known-item lookups of rare codes: hit@10 per setup, bge-large, both datasets."""
    rows = [("bm25", "BM25"), ("vector", "Vector only"), ("hybrid_equal", "Hybrid, equal weights"),
            ("hybrid_tuned", "Hybrid, tuned weight"), ("router_lookup", "Hybrid, short lookups routed")]
    data = {ds: json.loads((R / f"exact_match_{ds}.json").read_text())["models"]["bge-large-en-v1.5"]
            for ds in ("scifact", "fiqa")}
    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=110)
    fig.subplots_adjust(left=0.27, right=0.95, top=0.74, bottom=0.15)
    H = 0.36
    y = list(range(len(rows)))[::-1]
    for (ds, name, color), off in zip((("scifact", "Scientific claims", BLUE), ("fiqa", "Financial Q&A", ORANGE)),
                                      (H / 2 + 0.02, -H / 2 - 0.02)):
        vals = [data[ds]["known_item_bare"]["all"]["recall@10"][k] for k, _ in rows]
        ax.barh([yi + off for yi in y], vals, height=H, color=color, label=name)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi + off, f"{v:.0%}", va="center", fontsize=13, color=TEXT)
    ax.set_yticks(y, [n for _, n in rows])
    ax.tick_params(axis="y", colors=TEXT)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    w = {ds: data[ds]["tuned_weight"] for ds in data}
    fig.text(0.04, 0.93, "Searching for an exact code: vector search mostly missed it", fontsize=21,
             fontweight="bold", ha="left")
    fig.text(0.04, 0.875, "Right document in the top 10, for 300 codes per dataset that each occur in one document",
             fontsize=14, color=MUTED, ha="left")
    fig.legend(loc="upper left", bbox_to_anchor=(0.035, 0.85), ncol=2, frameon=False, fontsize=14,
               handlelength=1.2, columnspacing=2)
    fig.text(0.04, 0.02, f"bge-large-en-v1.5 · tuned keyword weight {w['scifact']} (science) and {w['fiqa']} (finance), "
             "picked on natural-language queries\n"
             "Routed = queries of up to 4 words containing a code get equal weights; everything else gets the tuned weight",
             fontsize=10.5, color=MUTED, ha="left")
    fig.savefig(ROOT / "posts" / "exact-match.png", facecolor="white")


if __name__ == "__main__":
    d = rerank_depth()
    designs()
    architecture()
    exact_match()
    for ds, (name, _, dq, ms) in d.items():
        print(name, [round(x, 3) for x in dq], [round(x) for x in ms])
