"""Freshness chart for post 3: median time from a document entering the pipeline to being searchable.

    cd ~/claude_code/retrieval-latency-lab && uv run --with matplotlib python \
        ~/claude_code/linkedin-posts/search-and-retrieval-engineering/03-searchable-is-harder-than-indexed/make_freshness_chart.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

R = Path.home() / "claude_code/retrieval-latency-lab/results"
OUT = Path(__file__).with_name("freshness-backlog.png")
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#1f2328", "#6b7280", "#e5e7eb"
plt.rcParams["font.family"] = "Helvetica Neue"


def p50(name, engine="both searchable"):
    d = json.loads((R / f"freshness_fiqa{name}.json").read_text())
    return d["change_to_searchable_ms"][engine]["p50"] / 1000, d["rate_per_s"]


rows = [  # label, seconds, colour
    ("Default 1 s refresh", *p50(""), BLUE),
    ("Wait for refresh on every write", *p50("_wait_for_slow"), BLUE),
    ("Wait for refresh on every write", *p50("_wait_for"), ORANGE),
]

fig, ax = plt.subplots(figsize=(12, 6.2), dpi=110)
fig.subplots_adjust(left=0.30, right=0.93, top=0.74, bottom=0.17)
y = list(range(len(rows)))[::-1]
for yi, (label, s, rate, c) in zip(y, rows):
    ax.barh(yi, s, height=0.55, color=c)
    ax.text(s * 1.12, yi, f"{s:.1f} s" if s < 10 else f"{s:.0f} s", va="center", fontsize=15, color=TEXT,
            fontweight="bold" if c == ORANGE else "normal")
ax.set_yticks(y, [f"{label}\n{rate:g} documents per second" for label, _, rate, _ in rows], fontsize=13)
ax.tick_params(axis="y", colors=TEXT, length=0)
ax.set_xscale("log")
ax.set_xlim(0.1, 300)
ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticklabels(["0.1 s", "1 s", "10 s", "100 s"], fontsize=12, color=MUTED)
ax.tick_params(axis="x", length=0)
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_visible(False)

fig.text(0.04, 0.92, "Blocking every write backed up the queue: documents took 100x longer to appear", fontsize=20,
         fontweight="bold", ha="left", color=TEXT)
fig.text(0.04, 0.855, "Median time from a document entering the pipeline to being searchable in Elasticsearch and "
         "Qdrant (log scale)", fontsize=13.5, color=MUTED, ha="left")
fig.text(0.04, 0.05, "Financial Q&A corpus · one ingestion worker · each blocking write took about a second, so at 5 "
         "documents per second the queue backed up\nPipeline: Redpanda queue, then chunk, embed and write to Elasticsearch + Qdrant; "
         "a prober searched both engines every 20 ms", fontsize=10.5, color=MUTED, ha="left")
fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
