"""Download and load BEIR datasets (public relevance-judged corpora)."""
from __future__ import annotations

import csv
import json
import sys
import urllib.request

from pathlib import Path

from .common import DATA

# The BEIR datasets, from their Hugging Face mirror (the original university server is often unreachable).
HF = "https://huggingface.co/datasets/BeIR/{repo}/resolve/main/{path}"
# scifact: 5.2K docs / 300 test queries (fast). fiqa: 57K docs / 648 queries. trec-covid: 171K docs / 50 queries.
DATASETS = ("scifact", "fiqa", "trec-covid", "nfcorpus")


def _fetch(url: str, dest: Path):
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def download(name: str) -> Path:
    """Fetch corpus, queries and test qrels; write them in BEIR's original layout."""
    if name not in DATASETS:
        sys.exit(f"unknown dataset {name}; choose from {DATASETS}")
    target = DATA / name
    if (target / "corpus.jsonl").exists():
        return target
    import pyarrow.parquet as pq
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    print(f"downloading {name} from Hugging Face ...")
    for part in ("corpus", "queries"):
        pq_path = target / f"{part}.parquet"
        _fetch(HF.format(repo=name, path=f"{part}/{part}-00000-of-00001.parquet"), pq_path)
        with open(target / f"{part}.jsonl", "w") as f:
            for row in pq.read_table(pq_path).to_pylist():
                f.write(json.dumps(row) + "\n")
        pq_path.unlink()
    _fetch(HF.format(repo=f"{name}-qrels", path="test.tsv"), target / "qrels" / "test.tsv")
    return target


def load(name: str):
    root = download(name)
    corpus = {}
    with open(root / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d["_id"])] = {"title": d.get("title") or "", "text": d.get("text") or ""}
    queries = {}
    with open(root / "queries.jsonl") as f:
        for line in f:
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]
    qrels: dict[str, dict[str, int]] = {}
    with open(root / "qrels" / "test.tsv") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return corpus, queries, qrels
