"""Does vector search miss exact identifiers, and does a weight tuned on natural-language queries make
hybrid miss them too?

Two tests, same pipeline as model_sweep (Elasticsearch BM25 + Qdrant vectors, RRF in the app):

1. Slice: split the existing labelled test queries into those containing an identifier-like token
   (a word with both letters and digits, like 401k or BRCA1, or an all-caps acronym, like IRA or
   ETF) and the rest, and score each slice separately.

2. Known-item: pick tokens of that kind that occur in exactly one document of the corpus (codes,
   gene names, tickers, model numbers), and search for each one. The document containing it is the
   right answer by construction. Two query forms: the bare token, and the token inside a generic
   question. This is the best case for keyword search on purpose: it asks whether embeddings can
   find an exact string at all.

Setups: BM25, vector only, hybrid with equal weights, hybrid with the keyword weight tuned on the
natural-language test queries (from model_sweep), and two routers that give some queries equal weights
and the rest the tuned weight: "router" switches for any query containing an identifier,
"router_lookup" only for short lookup-style queries (an identifier and at most 4 words).

    uv run python -m bench.exact_match --dataset fiqa --models bge-small-en-v1.5,bge-large-en-v1.5
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import numpy as np

from .common import CANDIDATES, SEARCH_EF, dedupe_docs, index_name, mrr_at_k, ndcg_at_k, recall_at_k, save
from .data import load
from .fusion_check import weighted_rrf
from .model_sweep import MODELS, RESULTS, prefixes
from .query import Searchers

TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
COMMON_NUMERIC = re.compile(r"^\d+(st|nd|rd|th|s|bn|mm|mg|ml|kg|km|cm|am|pm|yr|yrs|mo|wk|wks|min|hr|hrs)$", re.I)
B = 10_000
KNOWN_ITEMS = 300


def identifier_tokens(text: str) -> list[str]:
    """Tokens that look like codes, IDs or acronyms.

    A part (split on - _ . /) that mixes letters and digits (401k, BRCA1, 17p13, SKU-7742X), capitals
    joined to a number (IL-6, COVID-19), or an all-caps word of 2+ letters (IRA, ETF, E_CONN_REFUSED).
    Hyphenated phrases such as 12-year-old or 10-fold are not identifiers.
    """
    out = []
    for t in TOKEN.findall(text):
        parts = [g for g in re.split(r"[-_./]", t) if g]
        mixed = any(any(c.isalpha() for c in g) and any(c.isdigit() for c in g) and not COMMON_NUMERIC.match(g)
                    for g in parts)
        caps_num = any(g.isalpha() and g.isupper() for g in parts) and any(g.isdigit() for g in parts)
        acronym = 2 <= sum(c.isalpha() for c in t) <= 6 and not any(c.isdigit() for c in t) and t.isupper()
        if mixed or caps_num or acronym:
            out.append(t)
    return out


URL_ESCAPE = re.compile(r"^(2[0-9A-F]|3[A-F]|5[BD]|7[BD])[A-Za-z]{2,}")
AMOUNT = re.compile(r"^[\d.,]+(k|m|b|t|bn|mn|mil|million|billion|trillion|lakhs?|crores?|x|h|hrs?|mph|months?|years?|yrs?|day|days"
                    r"|lbs?|g|gb|mb|gig|kw|w|ms|cal|carat|sqft|feet|ft|ish|nds|yes|eur|usd|c|cu)"
                    r"(/\w+)?$|^[\d.,]+\.\d+[a-z]{1,3}$", re.I)


def code_like(t: str) -> bool:
    """Strict filter for known-item tokens: a capital letter plus a digit, or a short all-caps acronym; drops URL-escape
    fragments (%20Services) and amounts (1.62m, 15.5K, 10k-15k)."""
    parts = [g for g in re.split(r"[-_./]", t) if g]
    all_amounts = all(AMOUNT.match(g) or g.replace(",", "").isdigit() for g in parts)  # 10k-15k, 100/200k
    has_upper = any(c.isupper() for c in t)
    has_digit = any(c.isdigit() for c in t)
    is_code = has_upper and has_digit                               # BRCA1, 144A, SKU-7742X, COVID-19
    is_acronym = not has_digit and t.isupper() and 2 <= sum(c.isalpha() for c in t) <= 6   # IRA, WCAG
    return (bool(identifier_tokens(t)) and (is_code or is_acronym) and not URL_ESCAPE.match(t)
            and not AMOUNT.match(t) and not all_amounts)


def lookup_style(q: str) -> bool:
    """A short query built around an identifier, like a search box lookup: 'SKU-7742X specs'."""
    return bool(identifier_tokens(q)) and len(q.split()) <= 4


def known_item_queries(corpus, rng):
    """(token, doc_id) for identifier tokens that occur in exactly one document."""
    df, where = Counter(), {}
    for did, d in corpus.items():
        toks = {t.lower(): t for t in identifier_tokens(d["title"] + " " + d["text"]) if code_like(t)}
        for low, t in toks.items():
            df[low] += 1
            where[low] = (t, did)
    cands = sorted(where[low] for low, n in df.items()
                   if n == 1 and 3 <= len(low) <= 20 and not low.startswith(("http", "www")))
    pick = rng.choice(len(cands), size=min(KNOWN_ITEMS, len(cands)), replace=False)
    return [cands[i] for i in sorted(pick)], len(cands)


def paired_ci(a, b, idx):
    d = np.asarray(a) - np.asarray(b)
    boots = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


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
    items, n_cands = known_item_queries(corpus, rng)
    print(f"{len(items)} known-item tokens sampled from {n_cands} candidates, e.g. {[t for t, _ in items[:12]]}")

    test_q = list(queries.items())
    is_id = [bool(identifier_tokens(q)) for _, q in test_q]
    print(f"test queries with an identifier token: {sum(is_id)} of {len(test_q)}; "
          f"e.g. {[q for (_, q), f in zip(test_q, is_id) if f][:5]}")
    ki_bare = [(t, {did: 1}) for t, did in items]
    ki_question = [(f"What does {t} refer to?", {did: 1}) for t, did in items]
    sets = {"test": [(q, qrels[qid]) for qid, q in test_q], "known_item_bare": ki_bare,
            "known_item_question": ki_question}
    bm25 = {name: [s.es_bm25(q, None) for q, _ in rows] for name, rows in sets.items()}

    out = {"dataset": args.dataset, "test_lookup_style_queries": int(sum(lookup_style(q) for _, q in test_q)), "known_item_candidates": n_cands, "known_items": len(items),
           "known_item_examples": [t for t, _ in items[:40]],
           "test_queries": len(test_q), "test_identifier_queries": int(sum(is_id)),
           "test_identifier_examples": [q for (_, q), f in zip(test_q, is_id) if f][:20], "models": {}}
    base = index_name(args.dataset)
    for model in args.models.split(","):
        sweep = json.load(open(RESULTS / f"model_sweep_{args.dataset}_{model}.json"))["quality"]
        tuned_key = max((k for k in sweep if k.startswith("hybrid_rrf_w")), key=lambda k: sweep[k]["ndcg@10"])
        w_tuned = float(tuned_key.removeprefix("hybrid_rrf_w"))
        coll = base if model == "bge-small-en-v1.5" else f"{base}-{model}"
        emb = SentenceTransformer(str(MODELS / model), device="cpu")
        res = {"tuned_weight": w_tuned}
        for name, rows in sets.items():
            vecs = emb.encode([prefixes(model)[0] + q for q, _ in rows], batch_size=32,
                              normalize_embeddings=True).tolist()
            per = {k: [] for k in ("bm25", "vector", "hybrid_equal", "hybrid_tuned", "router", "router_lookup")}
            flags = is_id if name == "test" else [True] * len(rows)
            for (q, rel), v, bm, ident in zip(rows, vecs, bm25[name], flags):
                look = lookup_style(q)
                r = s.qd.query_points(coll, query=v, limit=CANDIDATES, with_payload=["doc_id", "chunk_id"],
                                      search_params=qm.SearchParams(hnsw_ef=SEARCH_EF))
                vec = [(p.payload["chunk_id"], p.payload["doc_id"]) for p in r.points]
                runs = {"bm25": bm, "vector": vec, "hybrid_equal": weighted_rrf(bm, vec, 1.0),
                        "hybrid_tuned": weighted_rrf(bm, vec, w_tuned),
                        "router": weighted_rrf(bm, vec, 1.0 if ident else w_tuned),
                        "router_lookup": weighted_rrf(bm, vec, 1.0 if look else w_tuned)}
                for k, hits in runs.items():
                    docs = dedupe_docs([(h[1], 0.0) for h in hits], 100)
                    per[k].append((ndcg_at_k(docs, rel, 10), recall_at_k(docs, rel, 10), mrr_at_k(docs, rel, 10)))
            per = {k: np.array(v) for k, v in per.items()}
            slices = {"all": np.ones(len(rows), bool)}
            if name == "test":
                slices = {"all": np.ones(len(rows), bool), "identifier": np.array(is_id),
                          "no_identifier": ~np.array(is_id)}
            res[name] = {}
            for sl, mask in slices.items():
                n = int(mask.sum())
                idx = rng.integers(0, n, size=(B, n))
                m = {k: v[mask] for k, v in per.items()}
                res[name][sl] = {
                    "n": n,
                    "ndcg@10": {k: float(v[:, 0].mean()) for k, v in m.items()},
                    "recall@10": {k: float(v[:, 1].mean()) for k, v in m.items()},
                    "mrr@10": {k: float(v[:, 2].mean()) for k, v in m.items()},
                    "ndcg_diff_ci95": {
                        "hybrid_equal - vector": paired_ci(m["hybrid_equal"][:, 0], m["vector"][:, 0], idx),
                        "hybrid_tuned - vector": paired_ci(m["hybrid_tuned"][:, 0], m["vector"][:, 0], idx),
                        "router - hybrid_tuned": paired_ci(m["router"][:, 0], m["hybrid_tuned"][:, 0], idx),
                        "router - vector": paired_ci(m["router"][:, 0], m["vector"][:, 0], idx),
                        "router_lookup - hybrid_tuned": paired_ci(m["router_lookup"][:, 0], m["hybrid_tuned"][:, 0], idx),
                    },
                }
                r10 = res[name][sl]["recall@10"]
                print(f"{model:18s} {name:20s} {sl:14s} n={n:4d}  hit/recall@10  " +
                      "  ".join(f"{k} {v:.3f}" for k, v in r10.items()), flush=True)
        out["models"][model] = res
        del emb
    save(f"exact_match_{args.dataset}", out)


if __name__ == "__main__":
    main()
