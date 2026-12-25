"""Load test with an equal CPU budget per architecture.

The first load test gave Elasticsearch 2 CPUs and Qdrant 2 CPUs, so the two-engine architecture
had twice the hardware of the Elasticsearch-only ones. Here every architecture gets the same
total budget B:
    Elasticsearch-only architectures: Elasticsearch gets B CPUs
    Qdrant-only:                      Qdrant gets B CPUs
    Elasticsearch + Qdrant:           B/2 each
Engines size their thread pools from the CPU count at startup, so containers are restarted
after every limit change. Memory stays at 3 GB each (both indexes fit easily).

    uv run python -m bench.fair_load --budgets 2,4 --repeats 2 --datasets scifact,fiqa
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request

from .common import EMBED_MODEL, QDRANT_URL, QUERY_PREFIX, device, environment, save
from .data import load
from .query import Searchers, run_concurrency

ES_C, QD_C = "retrieval-latency-lab-elasticsearch-1", "retrieval-latency-lab-qdrant-1"
ES_ARCHS = ["1. ES BM25", "2b. ES vector (kNN)", "3a. ES hybrid, score sum (1 request)",
            "3b. ES hybrid, app RRF (2 parallel requests)"]
CONFIGS = [  # (name, es_cpus_fraction, qdrant_cpus_fraction, architectures)
    ("Elasticsearch only", 1.0, 0.5, ES_ARCHS),
    ("Qdrant only", 0.5, 1.0, ["2a. Qdrant vector"]),
    ("Split across both", 0.5, 0.5, ["4. ES BM25 + Qdrant vector, app RRF"]),
]


def http_ok(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def set_limits(es_cpus: float, qd_cpus: float):
    for c, cpus in ((ES_C, es_cpus), (QD_C, qd_cpus)):
        subprocess.run(["docker", "update", f"--cpus={cpus}", c], check=True, capture_output=True)
        subprocess.run(["docker", "restart", c], check=True, capture_output=True)
    deadline = time.time() + 240
    while time.time() < deadline:
        if http_ok("http://localhost:9200/_cluster/health?wait_for_status=yellow&timeout=1s") and \
                http_ok(f"{QDRANT_URL}/readyz"):
            break
        time.sleep(1)
    else:
        raise SystemExit("engines did not come back after restart")
    with urllib.request.urlopen("http://localhost:9200/_nodes/os") as r:
        procs = [n["os"]["allocated_processors"] for n in json.loads(r.read())["nodes"].values()][0]
    return procs


def _client_proc(ds, arch, items, vectors, threads, duration, ready, go, out, factory=Searchers):
    """One load-generator process: its own clients, `threads` threads, fixed duration."""
    import random
    import threading
    s = factory(ds, rerank_depth=0)
    fn = s.architectures()[arch]
    fn(items[0][1], vectors[items[0][0]])  # open connections before the clock starts
    lats, errs, lock = [], [0], threading.Lock()
    ready.set()
    go.wait()
    stop = time.perf_counter() + duration
    def worker(seed):
        rng, mine = random.Random(seed), []
        while time.perf_counter() < stop:
            qid, q = rng.choice(items)
            t = time.perf_counter()
            try:
                fn(q, vectors[qid])
            except Exception:
                with lock:
                    errs[0] += 1
                continue
            mine.append(time.perf_counter() - t)
        with lock:
            lats.extend(mine)
    ths = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in ths: t.start()
    for t in ths: t.join()
    out.put((lats, errs[0]))


def run_concurrency_mp(ds, arch, queries, vectors, levels, duration, max_procs=4, factory=Searchers):
    """Like query.run_concurrency, but spread over processes so one Python process's GIL
    can't cap throughput (the Qdrant client alone saturated one core at ~600 req/s)."""
    import multiprocessing as mp
    from .common import summarize_ms
    ctx = mp.get_context("spawn")
    items = list(queries.items())
    res = {}
    for c in levels:
        procs_n = min(c, max_procs)
        per = [c // procs_n + (1 if i < c % procs_n else 0) for i in range(procs_n)]
        out, go = ctx.Queue(), ctx.Event()
        readies = [ctx.Event() for _ in per]
        ps = [ctx.Process(target=_client_proc, args=(ds, arch, items, vectors, n, duration, r, go, out, factory))
              for n, r in zip(per, readies)]
        for p in ps: p.start()
        for r in readies: r.wait(120)
        t0 = time.perf_counter()
        go.set()
        parts = [out.get(timeout=duration + 120) for _ in ps]
        wall = time.perf_counter() - t0
        for p in ps: p.join()
        lats = [x for l, _ in parts for x in l]
        errors = sum(e for _, e in parts)
        res[str(c)] = {"qps": len(lats) / wall, "errors": errors, "client_processes": procs_n, **summarize_ms(lats)}
        print(f"{arch:48s} c={c:<3d} procs={procs_n} qps={res[str(c)]['qps']:7.1f} "
              f"p50={res[str(c)]['p50']:7.1f}ms p95={res[str(c)]['p95']:7.1f}ms"
              + (f"  ERRORS={errors}" if errors else ""), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="2,4")
    ap.add_argument("--repeats", type=int, default=2, help="repeats for the largest budget")
    ap.add_argument("--datasets", default="scifact,fiqa")
    ap.add_argument("--concurrency", default="1,4,16")
    ap.add_argument("--duration", type=float, default=15.0)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    budgets = [int(b) for b in args.budgets.split(",")]
    datasets = args.datasets.split(",")
    levels = [int(x) for x in args.concurrency.split(",")]
    emb = SentenceTransformer(EMBED_MODEL, device=device())
    data = {}
    for ds in datasets:
        _, queries, _ = load(ds)
        vecs = dict(zip(queries, emb.encode([QUERY_PREFIX + q for q in queries.values()],
                                            normalize_embeddings=True).tolist()))
        data[ds] = (queries, vecs)

    runs = []
    for budget in budgets:
        reps = args.repeats if budget == max(budgets) else 1
        for rep in range(reps):
            for cname, es_f, qd_f, archs in CONFIGS:
                es_cpus, qd_cpus = budget * es_f, budget * qd_f
                procs = set_limits(es_cpus, qd_cpus)
                print(f"\n== budget {budget} CPUs, repeat {rep + 1}: {cname} "
                      f"(ES {es_cpus:g} CPUs [sees {procs}], Qdrant {qd_cpus:g})", flush=True)
                for ds in datasets:
                    queries, vecs = data[ds]
                    s = Searchers(ds, rerank_depth=0)
                    all_archs = s.architectures()
                    chosen = {a: all_archs[a] for a in archs}
                    # Warm-up after the restart (JVM JIT, caches): every query once, then a discarded
                    # burst at the highest concurrency.
                    for qid, q in queries.items():
                        for fn in chosen.values():
                            fn(q, vecs[qid])
                    print("  (warm-up burst, discarded)", flush=True)
                    run_concurrency(s, chosen, queries, vecs, [max(levels)], 8.0)
                    res = {a: run_concurrency_mp(ds, a, queries, vecs, levels, args.duration) for a in chosen}
                    for a, by in res.items():
                        engine_cpus = es_cpus if cname == "Elasticsearch only" else qd_cpus if cname == "Qdrant only" else budget
                        runs.append({"budget": budget, "repeat": rep + 1, "config": cname, "dataset": ds,
                                     "architecture": a, "engine_cpus": engine_cpus, "by_concurrency": by})
                    s.pool.shutdown()

    set_limits(2, 2)  # back to the compose defaults
    save("fair_load", {"environment": environment(), "levels": levels, "duration_s": args.duration,
                       "note": "Budget = total engine CPUs per architecture. Idle engine kept at half budget "
                               "(it receives no queries). Load generator runs on the same host.",
                       "runs": runs})


if __name__ == "__main__":
    main()
