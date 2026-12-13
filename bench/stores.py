"""Index/collection definitions and write helpers for Elasticsearch and Qdrant."""
from __future__ import annotations

from .common import HNSW_EF_CONSTRUCT, HNSW_M, point_id


def es_create(es, index: str, dims: int):
    if es.indices.exists(index=index):
        es.indices.delete(index=index)
    es.indices.create(
        index=index,
        settings={"number_of_shards": 1, "number_of_replicas": 0},
        mappings={
            "properties": {
                "doc_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "title": {"type": "text", "analyzer": "english"},
                "text": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "dense_vector", "dims": dims, "index": True, "similarity": "cosine",
                    # float32 HNSW, same graph parameters as Qdrant. ES 9 would otherwise
                    # default to quantized (bbq) vectors, which is a different comparison.
                    "index_options": {"type": "hnsw", "m": HNSW_M, "ef_construction": HNSW_EF_CONSTRUCT},
                },
            }
        },
    )


def es_action(index: str, c: dict, vec) -> dict:
    return {
        "_index": index, "_id": c["chunk_id"],
        "_source": {"doc_id": c["doc_id"], "chunk_id": c["chunk_id"], "title": c["title"],
                    "text": c["text"], "embedding": [float(x) for x in vec]},
    }


def qdrant_create(qd, name: str, dims: int):
    from qdrant_client import models as m
    if qd.collection_exists(name):
        qd.delete_collection(name)
    qd.create_collection(
        name,
        vectors_config=m.VectorParams(size=dims, distance=m.Distance.COSINE),
        hnsw_config=m.HnswConfigDiff(m=HNSW_M, ef_construct=HNSW_EF_CONSTRUCT),
        # Build HNSW even for small segments; the default threshold would leave a small
        # corpus as brute-force search, which is not what a large deployment does.
        optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000),
    )
    # Payload index before bulk load, so filters never trigger a rebuild later.
    qd.create_payload_index(name, "doc_id", field_schema=m.PayloadSchemaType.KEYWORD)


def qdrant_points(chunks: list[dict], vecs):
    from qdrant_client import models as m
    return [
        m.PointStruct(id=point_id(c["chunk_id"]), vector=[float(x) for x in v],
                      payload={"doc_id": c["doc_id"], "chunk_id": c["chunk_id"]})
        for c, v in zip(chunks, vecs)
    ]
