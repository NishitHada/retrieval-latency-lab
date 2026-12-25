"""Does fuzzy keyword matching help, and what does it cost?

Elasticsearch's multi_match takes a `fuzziness` setting: each query word may also match index terms
that are a few edits away (an edit is inserting, deleting or changing a letter, or swapping two
neighbours). Three settings: off, 1 edit, and AUTO (0 edits for words of 1-2 letters, 1 for 3-5,
2 for longer words). Nothing is reindexed; fuzziness is applied at query time.

Query sets:
- test: the labelled test queries, as written (almost no typos).
- test_typo: the same queries with one typo each, in one word of 4+ letters that isn't a stopword:
  a QWERTY-neighbour substitution, a dropped letter, a doubled letter or two swapped letters, never
  in the first letter. Seeded, so the same typos every run.
- known_item_bare / known_item_question: the 300 exact codes from bench/exact_match.py (same seed,
  same codes), bare and inside "What does <code> refer to?". Fuzzy matching may let a near-miss code
  (BRCA2 for BRCA1) outrank the right document.
- known_item_typo: the bare codes with one typo, the case fuzzy matching is meant for.

Setups per fuzziness: BM25, hybrid with equal weights, hybrid with the tuned keyword weight (from
model_sweep). Vector only doesn't use fuzziness, so it runs once per query set. BM25 latency is timed
one query at a time.

    uv run python -m bench.fuzzy --dataset fiqa --models bge-small-en-v1.5,bge-large-en-v1.5
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time

import numpy as np

from .common import CANDIDATES, SEARCH_EF, dedupe_docs, index_name, mrr_at_k, ndcg_at_k, recall_at_k, save
from .data import load
from .exact_match import known_item_queries, paired_ci
from .fusion_check import weighted_rrf
from .model_sweep import MODELS, RESULTS, prefixes
from .query import Searchers

B = 10_000
FUZZ = {"off": None, "1": "1", "auto": "AUTO"}
STOP = set("""a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each few for from further had
has have having he her here hers him his how i if in into is it its itself just me more most my no nor
not now of off on once only or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up very was we were what when where
which while who whom why will with would you your""".split())
QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGH = {}
for r, row in enumerate(QWERTY):
    for c, ch in enumerate(row):
        n = set()
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < 3:
                for cc in (c - 1, c, c + 1):
                    if 0 <= cc < len(QWERTY[rr]) and QWERTY[rr][cc] != ch:
                        n.add(QWERTY[rr][cc])
        NEIGH[ch] = sorted(n)
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")


def typo_word(w: str, rnd: random.Random) -> str:
    """One realistic edit, never at the first character."""
    i = rnd.randrange(1, len(w))
    kind = rnd.choice(["sub", "del", "dup", "swap"] if i < len(w) - 1 else ["sub", "del", "dup"])
    ch = w[i]
    if kind == "sub":
        if ch.lower() in NEIGH:
            new = rnd.choice(NEIGH[ch.lower()])
            new = new.upper() if ch.isupper() else new
        elif ch.isdigit():
            new = rnd.choice([d for d in "0123456789" if d != ch])
        else:
            return w[:i] + w[i + 1:]
        return w[:i] + new + w[i + 1:]
    if kind == "del":
        return w[:i] + w[i + 1:]
    if kind == "dup":
        return w[:i] + ch + w[i:]
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def typo_query(q: str, rnd: random.Random) -> tuple[str, str, str]:
    """Return (typo'd query, original word, typo'd word)."""
    words = [m for m in WORD.finditer(q) if len(m.group()) >= 4 and m.group().lower() not in STOP]
    if not words:
        words = [max(WORD.finditer(q), key=lambda m: len(m.group()))]
    m = rnd.choice(words)
    w = m.group()
    t = typo_word(w, rnd)
    return q[:m.start()] + t + q[m.end():], w, t


def bm25_query(q: str, fuzz: str | None) -> dict:
    mm = {"query": q, "fields": ["title^1.5", "text"]}
    if fuzz:
        mm["fuzziness"] = fuzz
    return {"multi_match": mm}


def summarize(ms):
    a = np.array(ms) * 1000
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fiqa")
    ap.add_argument("--models", default="bge-small-en-v1.5")
    args = ap.parse_args()
    from qdrant_client import models as qm
    from sentence_transformers import SentenceTransformer

    corpus, queries, qrels = load(args.dataset)
    s = Searchers(args.dataset, rerank_depth=0)
    rng = np.random.default_rng(0)
    items, _ = known_item_queries(corpus, rng)  # same seed as exact_match: the same 300 codes
    rnd = random.Random(0)

    test = [(q, qrels[qid]) for qid, q in queries.items()]
    typo_rows, typo_examples = [], []
    for q, rel in test:
        tq, w, t = typo_query(q, rnd)
        typo_rows.append((tq, rel))
        typo_examples.append({"original": w, "typo": t})
    ki_typo, ki_typo_examples = [], []
    for code, did in items:
        t = typo_word(code, rnd)
        ki_typo.append((t, {did: 1}))
        ki_typo_examples.append({"code": code, "typo": t})
    sets = {"test": test, "test_typo": typo_rows,
            "known_item_bare": [(t, {did: 1}) for t, did in items],
            "known_item_question": [(f"What does {t} refer to?", {did: 1}) for t, did in items],
            "known_item_typo": ki_typo}
    print("typo examples:", [f"{e['original']}->{e['typo']}" for e in typo_examples[:10]],
          [f"{e['code']}->{e['typo']}" for e in ki_typo_examples[:10]], flush=True)

    # BM25 for every set and fuzziness, timed one query at a time (warm-up first).
    for q, _ in test[:20]:
        for f in FUZZ.values():
            s.es.search(index=s.idx, query=bm25_query(q, f), size=CANDIDATES, source=["doc_id"])
    bm25, lat = {}, {}
    for name, rows in sets.items():
        for fk, f in FUZZ.items():
            hits, ms = [], []
            for q, _ in rows:
                t0 = time.perf_counter()
                r = s.es.search(index=s.idx, query=bm25_query(q, f), size=CANDIDATES, source=["doc_id"])
                ms.append(time.perf_counter() - t0)
                hits.append([(h["_id"], h["_source"]["doc_id"]) for h in r["hits"]["hits"]])
            bm25[(name, fk)] = hits
            lat[f"{name}|{fk}"] = summarize(ms)
        print(name, "BM25 p50 ms:", {fk: round(lat[f"{name}|{fk}"]["p50"], 1) for fk in FUZZ}, flush=True)

    out = {"dataset": args.dataset, "fuzziness": {k: v or "0" for k, v in FUZZ.items()},
           "typo_examples": typo_examples[:30], "known_item_typo_examples": ki_typo_examples[:30],
           "bm25_latency_ms": lat, "models": {}}
    base = index_name(args.dataset)
    for model in args.models.split(","):
        sweep = json.load(open(RESULTS / f"model_sweep_{args.dataset}_{model}.json"))["quality"]
        tuned_key = max((k for k in sweep if k.startswith("hybrid_rrf_w")), key=lambda k: sweep[k]["ndcg@10"])
        w_tuned = float(tuned_key.removeprefix("hybrid_rrf_w"))
        coll = base if model == "bge-small-en-v1.5" else f"{base}-{model}"
        emb = SentenceTransformer(str(MODELS / model), device="cpu")
        res = {"tuned_weight": w_tuned}
        scores = {}
        for name, rows in sets.items():
            vecs = emb.encode([prefixes(model)[0] + q for q, _ in rows], batch_size=32,
                              normalize_embeddings=True).tolist()
            vec_hits = []
            for v in vecs:
                r = s.qd.query_points(coll, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                                      search_params=qm.SearchParams(hnsw_ef=SEARCH_EF))
                vec_hits.append([(p.payload["chunk_id"], p.payload["doc_id"]) for p in r.points])
            per = {"vector": vec_hits}
            for fk in FUZZ:
                bm = bm25[(name, fk)]
                per[f"bm25_{fk}"] = bm
                per[f"hybrid_equal_{fk}"] = [weighted_rrf(b, v, 1.0) for b, v in zip(bm, vec_hits)]
                per[f"hybrid_tuned_{fk}"] = [weighted_rrf(b, v, w_tuned) for b, v in zip(bm, vec_hits)]
            m = {}
            for k, runs in per.items():
                rows_m = []
                for hits, (_, rel) in zip(runs, rows):
                    docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)
                    rows_m.append((ndcg_at_k(docs, rel, 10), recall_at_k(docs, rel, 10), mrr_at_k(docs, rel, 10),
                                   float(bool(docs) and docs[0] in rel)))
                m[k] = np.array(rows_m)
            scores[name] = m
            n = len(rows)
            idx = rng.integers(0, n, size=(B, n))
            diffs = {}
            for fam in ("bm25", "hybrid_equal", "hybrid_tuned"):
                for fk in ("1", "auto"):
                    diffs[f"{fam}_{fk} - {fam}_off"] = paired_ci(m[f"{fam}_{fk}"][:, 0], m[f"{fam}_off"][:, 0], idx)
            for fk in FUZZ:
                diffs[f"hybrid_tuned_{fk} - vector"] = paired_ci(m[f"hybrid_tuned_{fk}"][:, 0], m["vector"][:, 0], idx)
            res[name] = {"n": n,
                         "ndcg@10": {k: float(v[:, 0].mean()) for k, v in m.items()},
                         "recall@10": {k: float(v[:, 1].mean()) for k, v in m.items()},
                         "mrr@10": {k: float(v[:, 2].mean()) for k, v in m.items()},
                         "top1": {k: float(v[:, 3].mean()) for k, v in m.items()},
                         "ndcg_diff_ci95": diffs}
            print(f"{model:18s} {name:20s} n={n:4d} nDCG@10 " +
                  "  ".join(f"{k} {v[:, 0].mean():.3f}" for k, v in m.items()), flush=True)
        # How much a typo costs each setup: typo'd minus clean, paired by query.
        res["typo_cost_ndcg_ci95"] = {}
        for clean, typo in (("test", "test_typo"), ("known_item_bare", "known_item_typo")):
            n = len(sets[clean])
            idx = rng.integers(0, n, size=(B, n))
            res["typo_cost_ndcg_ci95"][typo] = {
                k: paired_ci(scores[typo][k][:, 0], scores[clean][k][:, 0], idx) for k in scores[clean]}
        out["models"][model] = res
        del emb
    save(f"fuzzy_{args.dataset}", out)


if __name__ == "__main__":
    main()
