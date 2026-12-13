"""Summarise results/fair_load.json -> results/FAIR_LOAD.md

    uv run python -m bench.fair_report
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .common import RESULTS


def main():
    d = json.loads((RESULTS / "fair_load.json").read_text())
    levels = [str(x) for x in d["levels"]]
    groups = defaultdict(list)  # (dataset, budget, arch) -> list of by_concurrency
    split = {}
    for r in d["runs"]:
        groups[(r["dataset"], r["budget"], r["architecture"])].append(r["by_concurrency"])
        split[r["architecture"]] = r["config"]
    L = ["# Load test with equal CPU budgets\n",
         "Every architecture gets the same total engine CPUs. Elasticsearch-only architectures run on "
         "Elasticsearch with the whole budget; Qdrant-only on Qdrant with the whole budget; the two-engine "
         "architecture splits it half and half. Engines are restarted after each limit change (they size "
         "thread pools at startup) and warmed up before measuring. 15 s per level. The load "
         "generator runs as 4 Python processes on the same laptop.\n",
         "**Read the 2-CPU tables as the clean comparison.** At 4 CPUs the engines plus the load generator "
         "fill all 8 cores of the M1 (half are slower efficiency cores), so 4-CPU numbers are lower bounds.\n",
         "**Peak QPS** is the best of the client counts tested "
         f"({', '.join(levels)}). Where an architecture was run more than once, the range across repeats is shown.\n"]
    for ds in sorted({k[0] for k in groups}, key=lambda x: (x != "scifact", x)):
        for budget in sorted({k[1] for k in groups if k[0] == ds}):
            L.append(f"## {ds}, {budget} CPUs per architecture\n")
            L.append("| Architecture | How the CPUs are used | Peak QPS | QPS per CPU | p95 ms at peak | p50 ms, 1 client |")
            L.append("|---|---|---:|---:|---:|---:|")
            rows = []
            for (dds, b, arch), runs in groups.items():
                if dds != ds or b != budget:
                    continue
                peaks = []
                for by in runs:
                    best = max(levels, key=lambda c: by[c]["qps"])
                    peaks.append((by[best]["qps"], by[best]["p95"], by["1"]["p50"] if "1" in by else float("nan")))
                q = [p[0] for p in peaks]
                qps = float(np.mean(q))
                rng = f" ({min(q):,.0f}–{max(q):,.0f})" if len(q) > 1 else ""
                how = {"Elasticsearch only": f"Elasticsearch {budget}",
                       "Qdrant only": f"Qdrant {budget}",
                       "Split across both": f"Elasticsearch {budget / 2:g} + Qdrant {budget / 2:g}"}[split[arch]]
                rows.append((qps, f"| {arch} | {how} | {qps:,.0f}{rng} | {qps / budget:,.0f} | "
                                  f"{np.mean([p[1] for p in peaks]):.1f} | {np.mean([p[2] for p in peaks]):.1f} |"))
            for _, row in sorted(rows, key=lambda x: -x[0]):
                L.append(row)
            L.append("")
    out = RESULTS / "FAIR_LOAD.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
