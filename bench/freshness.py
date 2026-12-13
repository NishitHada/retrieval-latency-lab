"""Change-to-searchable latency through a real event pipeline.

    producer --(Redpanda/Kafka topic)--> ingestion worker (separate process):
        consume -> chunk -> embed -> index Elasticsearch -> upsert Qdrant
    prober: polls both engines with *search* requests until each new document is visible.

Every event carries its produce timestamp; the worker stamps each stage; the prober stamps first
visibility per engine. All on one host clock, so cross-process timestamps are comparable.

    uv run python -m bench.freshness --dataset scifact --events 200 --rate 5
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import time
import uuid

from .common import EMBED_MODEL, KAFKA, chunk_document, device, environment, es_client, index_name, \
    qdrant_client, save, summarize_ms
from .stores import es_action, qdrant_points

TOPIC = "doc-changes"


def worker(ds: str, run_id: str, n_events: int, es_refresh: str | None, out: mp.Queue, ready: mp.Event):
    from confluent_kafka import Consumer
    from elasticsearch import Elasticsearch  # noqa: F401  (imported via es_client)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device=device())
    model.encode(["warm up"])
    es, qd, idx = es_client(), qdrant_client(), index_name(ds)
    c = Consumer({"bootstrap.servers": KAFKA, "group.id": f"lab-{run_id}", "auto.offset.reset": "earliest",
                  "enable.auto.commit": False, "fetch.wait.max.ms": 10})
    c.subscribe([TOPIC])
    c.poll(0.5)  # join the group before the producer starts
    ready.set()
    done = 0
    while done < n_events:
        msg = c.poll(0.5)
        if msg is None or msg.error():
            continue
        t = {"consumed": time.time()}
        ev = json.loads(msg.value())
        if ev.get("run") != run_id:
            continue
        chunks = chunk_document(ev["doc_id"], ev["title"], ev["text"], model.tokenizer)
        t["chunked"] = time.time()
        vecs = model.encode([x["embed_text"] for x in chunks], normalize_embeddings=True)
        t["embedded"] = time.time()
        from elasticsearch import helpers
        kw = {"refresh": es_refresh} if es_refresh else {}
        helpers.bulk(es, (es_action(idx, x, v) for x, v in zip(chunks, vecs)), **kw)
        t["es_indexed"] = time.time()
        qd.upsert(idx, points=qdrant_points(chunks, vecs), wait=True)
        t["qdrant_indexed"] = time.time()
        c.commit(msg, asynchronous=False)
        t["committed"] = time.time()
        out.put({"doc_id": ev["doc_id"], "produced": ev["produced"], "chunks": len(chunks), **t})
        done += 1
    c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--events", type=int, default=200)
    ap.add_argument("--rate", type=float, default=5.0, help="events per second")
    ap.add_argument("--es-refresh", default=None, choices=[None, "wait_for", "true"],
                    help="ES refresh on write; default None = rely on the 1s refresh interval")
    ap.add_argument("--poll-ms", type=float, default=20)
    ap.add_argument("--tag", default="", help="suffix for the result file name")
    args = ap.parse_args()

    from confluent_kafka import Producer
    from confluent_kafka.admin import AdminClient, NewTopic
    from qdrant_client import models as m
    from .data import load

    admin = AdminClient({"bootstrap.servers": KAFKA})
    if TOPIC not in admin.list_topics(timeout=10).topics:
        admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])[TOPIC].result()

    corpus, _, _ = load(args.dataset)
    rng = random.Random(7)
    sources = rng.sample(list(corpus.items()), args.events)
    run_id = uuid.uuid4().hex[:8]

    ctx = mp.get_context("spawn")  # fresh interpreter: the worker is a separate process, as in production
    out, ready = ctx.Queue(), ctx.Event()
    proc = ctx.Process(target=worker, args=(args.dataset, run_id, args.events, args.es_refresh, out, ready))
    proc.start()
    ready.wait(120)

    es, qd, idx = es_client(), qdrant_client(), index_name(args.dataset)
    prod = Producer({"bootstrap.servers": KAFKA, "linger.ms": 0, "acks": "all"})
    produced, visible = {}, {"es": {}, "qdrant": {}}
    pending_es, pending_qd = set(), set()
    interval, next_send, i = 1.0 / args.rate, time.time(), 0
    poll_s = args.poll_ms / 1000
    deadline = None
    while True:
        now = time.time()
        if i < args.events and now >= next_send:
            (sid, d) = sources[i]
            doc_id = f"fresh-{run_id}-{i}"
            ev = {"run": run_id, "doc_id": doc_id, "title": d["title"], "text": d["text"], "produced": time.time()}
            prod.produce(TOPIC, key=doc_id, value=json.dumps(ev))
            prod.poll(0)
            produced[doc_id] = ev["produced"]
            pending_es.add(doc_id)
            pending_qd.add(doc_id)
            i += 1
            next_send += interval
        if pending_es:  # one search request covering all pending ids (search visibility, not GET)
            r = es.search(index=idx, size=len(pending_es) * 4, source=["doc_id"],
                          query={"terms": {"doc_id": sorted(pending_es)}})
            t = time.time()
            for h in r["hits"]["hits"]:
                d = h["_source"]["doc_id"]
                if d in pending_es:
                    visible["es"][d] = t
                    pending_es.discard(d)
        if pending_qd:
            pts, _ = qd.scroll(idx, limit=len(pending_qd) * 4, with_payload=["doc_id"], with_vectors=False,
                               scroll_filter=m.Filter(must=[m.FieldCondition(
                                   key="doc_id", match=m.MatchAny(any=sorted(pending_qd)))]))
            t = time.time()
            for p in pts:
                d = p.payload["doc_id"]
                if d in pending_qd:
                    visible["qdrant"][d] = t
                    pending_qd.discard(d)
        if i >= args.events and not pending_es and not pending_qd:
            break
        if i >= args.events and deadline is None:
            deadline = time.time() + 120
        if deadline and time.time() > deadline:
            print(f"timed out with {len(pending_es)} ES / {len(pending_qd)} Qdrant pending")
            break
        time.sleep(poll_s)
    prod.flush()

    stages = []
    while len(stages) < args.events:
        try:
            stages.append(out.get(timeout=30))
        except Exception:
            break
    proc.join(30)

    def gaps(a, b):
        return [s[b] - s[a] for s in stages]
    per_stage = {
        "queue (produce -> consume)": gaps("produced", "consumed"),
        "chunk": gaps("consumed", "chunked"),
        "embed": gaps("chunked", "embedded"),
        "ES index write": gaps("embedded", "es_indexed"),
        "Qdrant upsert (wait=true)": gaps("es_indexed", "qdrant_indexed"),
        "offset commit": gaps("qdrant_indexed", "committed"),
    }
    ids = list(produced)
    e2e = {
        "ES searchable": [visible["es"][d] - produced[d] for d in ids if d in visible["es"]],
        "Qdrant searchable": [visible["qdrant"][d] - produced[d] for d in ids if d in visible["qdrant"]],
        "both searchable": [max(visible["es"][d], visible["qdrant"][d]) - produced[d]
                            for d in ids if d in visible["es"] and d in visible["qdrant"]],
    }
    # ES-specific: time between the index write returning and the doc being visible to search (refresh)
    by_id = {s["doc_id"]: s for s in stages}
    es_refresh_wait = [visible["es"][d] - by_id[d]["es_indexed"] for d in ids if d in visible["es"] and d in by_id]

    result = {
        "dataset": args.dataset, "environment": environment(), "events": args.events, "rate_per_s": args.rate,
        "es_refresh_param": args.es_refresh or "none (refresh_interval=1s)", "poll_ms": args.poll_ms,
        "events_processed": len(stages),
        "mean_chunks_per_event": sum(s["chunks"] for s in stages) / max(len(stages), 1),
        "stage_ms": {k: summarize_ms(v) for k, v in per_stage.items()},
        "change_to_searchable_ms": {k: summarize_ms(v) for k, v in e2e.items()},
        "es_write_to_visible_ms": summarize_ms(es_refresh_wait),
        "note": f"Visibility measured by polling every {args.poll_ms:.0f} ms, so values are upper bounds "
                f"within one poll interval.",
    }
    suffix = (f"_{args.es_refresh}" if args.es_refresh else "") + (f"_{args.tag}" if args.tag else "")
    save(f"freshness_{args.dataset}{suffix}", result)
    for k, v in result["stage_ms"].items():
        print(f"{k:32s} p50 {v['p50']:8.1f}  p95 {v['p95']:8.1f} ms")
    for k, v in result["change_to_searchable_ms"].items():
        print(f"{k:32s} p50 {v['p50']:8.1f}  p95 {v['p95']:8.1f}  p99 {v['p99']:8.1f} ms")

    # clean up the synthetic docs so query benchmarks stay on the original corpus
    es.delete_by_query(index=idx, query={"prefix": {"doc_id": "fresh-"}}, refresh=True)
    qd.delete(idx, points_selector=m.FilterSelector(filter=m.Filter(must=[m.FieldCondition(
        key="doc_id", match=m.MatchAny(any=ids))])))


if __name__ == "__main__":
    main()
