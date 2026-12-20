"""Shared config, clients, chunking, metrics and timing helpers."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
KAFKA = os.environ.get("KAFKA", "localhost:9092")

# Models are fetched into models/ by setup.sh (plain HTTPS); loading from disk avoids hub calls at run time.
MODELS = ROOT / "models"
EMBED_MODEL = os.environ.get("EMBED_MODEL", str(MODELS / "bge-small-en-v1.5"))
RERANK_MODEL = os.environ.get("RERANK_MODEL", str(MODELS / "ms-marco-MiniLM-L-6-v2"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# bge models want this prefix on queries (not on passages).
QUERY_PREFIX = os.environ.get("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")

CHUNK_TOKENS = 400
CHUNK_OVERLAP = 64

# HNSW settings kept identical in both engines so the comparison is like for like.
HNSW_M = 16
HNSW_EF_CONSTRUCT = 100
SEARCH_EF = 200  # ES num_candidates / Qdrant hnsw_ef
CANDIDATES = 100  # chunks fetched per retrieval branch
RRF_K = 60


def index_name(ds: str) -> str:
    return f"lab-{ds}"


def es_client():
    from elasticsearch import Elasticsearch
    # Default pool is 10 connections per node; the load test runs up to 32 requests at once.
    return Elasticsearch(ES_URL, request_timeout=120, connections_per_node=64)


def qdrant_client():
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_URL, timeout=120)


def accelerators() -> list[str]:
    """GPU devices torch can use here: 'cuda' (NVIDIA) and/or 'mps' (Apple)."""
    import torch
    out = []
    if torch.cuda.is_available():
        out.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append("mps")
    return out


def check_device(dev: str) -> str:
    """Fail loudly instead of silently timing the CPU when a GPU was asked for but isn't usable."""
    if dev.split(":")[0] in ("cuda", "mps") and dev.split(":")[0] not in accelerators():
        import torch
        raise SystemExit(f"DEVICE={dev} requested, but torch {torch.__version__} can't use it here. "
                         "For NVIDIA, install the CUDA build of torch (see README, 'Running on an NVIDIA GPU').")
    return dev


def device() -> str:
    # CPU by default. On an M1 the Apple GPU (mps) was no faster for batches and ~11x slower for
    # single-query embedding (kernel launch overhead). Set DEVICE=cuda or mps to compare, or
    # DEVICE=auto for an NVIDIA GPU when there is one, else CPU.
    dev = os.environ.get("DEVICE", "cpu")
    if dev == "auto":
        dev = "cuda" if "cuda" in accelerators() else "cpu"
    return check_device(dev)


def gpu_info() -> dict | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(0)
        return {"name": p.name, "memory_gb": round(p.total_memory / 2**30, 1), "cuda": torch.version.cuda,
                "torch": torch.__version__}
    except Exception:
        return None


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


# ---------- chunking ----------

def chunk_document(doc_id: str, title: str, text: str, tokenizer) -> list[dict]:
    """Structure-aware chunking: keep paragraphs together, split long ones by token window.

    Each chunk carries the title as a header so a chunk still says what document it is from.
    """
    paras = [p.strip() for p in text.split("\n") if p.strip()] or [text]
    chunks, buf, buf_len = [], [], 0
    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append(" ".join(buf))
        buf, buf_len = [], 0
    for p in paras:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if len(ids) > CHUNK_TOKENS:  # long paragraph: sliding token window
            flush()
            step = CHUNK_TOKENS - CHUNK_OVERLAP
            for s in range(0, len(ids), step):
                chunks.append(tokenizer.decode(ids[s:s + CHUNK_TOKENS]))
                if s + CHUNK_TOKENS >= len(ids):
                    break
        elif buf_len + len(ids) > CHUNK_TOKENS:
            flush()
            buf, buf_len = [p], len(ids)
        else:
            buf.append(p)
            buf_len += len(ids)
    flush()
    return [
        {"doc_id": doc_id, "chunk_id": f"{doc_id}#{i}", "title": title,
         "text": c, "embed_text": f"{title}. {c}" if title else c}
        for i, c in enumerate(chunks)
    ]


# ---------- ranking helpers ----------

def dedupe_docs(chunk_hits: list[tuple[str, float]], k: int) -> list[str]:
    """Chunk hits (doc_id, score) in rank order -> first k distinct doc ids."""
    seen, out = set(), []
    for doc_id, _ in chunk_hits:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
            if len(out) == k:
                break
    return out


def rrf(*rankings: list[str], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion over ranked lists of keys (chunk ids)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=scores.get, reverse=True)


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int) -> float:
    relevant = {d for d, g in rel.items() if g > 0}
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


# ---------- timing ----------

def pct(values, q) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else float("nan")


def summarize_ms(values_s: list[float]) -> dict:
    ms = [v * 1000 for v in values_s]
    return {"n": len(ms), "p50": pct(ms, 50), "p95": pct(ms, 95), "p99": pct(ms, 99),
            "mean": float(np.mean(ms)) if ms else float("nan"), "max": max(ms) if ms else float("nan")}


@dataclass
class Stopwatch:
    stages: dict = field(default_factory=dict)

    def time(self, name):
        sw = self
        class _T:
            def __enter__(self):
                self.t = time.perf_counter()
            def __exit__(self, *a):
                sw.stages[name] = sw.stages.get(name, 0.0) + time.perf_counter() - self.t
        return _T()


def environment() -> dict:
    """Hardware and versions, stored with every result so numbers are never quoted without context."""
    def sh(cmd):
        try:
            return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    env = {
        "machine": (sh("sysctl -n machdep.cpu.brand_string")
                    or sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2") or platform.processor()),
        "os": platform.platform(),
        "host_cpus": os.cpu_count(),
        "host_ram_gb": round(int(sh("sysctl -n hw.memsize")
                                 or int(sh("awk '/MemTotal/ {print $2}' /proc/meminfo") or 0) * 1024) / 2**30, 1),
        "gpu": gpu_info(),
        "docker_limits": "elasticsearch 2 CPU / 3 GB (2 GB heap), qdrant 2 CPU / 3 GB, redpanda 1 CPU",
        "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL, "device": device(),
        "python": platform.python_version(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        env["elasticsearch"] = es_client().info()["version"]["number"]
    except Exception:
        pass
    try:
        import urllib.request
        with urllib.request.urlopen(QDRANT_URL, timeout=5) as r:
            env["qdrant"] = json.loads(r.read()).get("version")
    except Exception:
        pass
    return env


def save(name: str, payload: dict) -> Path:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {path}")
    return path
