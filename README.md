# Retrieval latency lab

Measures real numbers for five ways to build the retrieval layer of an AI application. It covers
query latency, search quality, behaviour under load, ingestion throughput and how long a changed
document takes to become searchable. It replaces estimates with measurements you can rerun.

Write-up: [I benchmarked hybrid search on my laptop. It wasn't always better.](https://nishithada.github.io/myblog/tech/hybrid-search-benchmark/)

## Findings

Measured on one Apple M1 laptop (8 cores, 16 GB) with Elasticsearch 9.5 and Qdrant 1.20, on two
BEIR datasets: SciFact (5K docs, scientific claims) and FiQA (57K docs, financial Q&A).

- **Hybrid isn't a free win.** Equal-weight RRF helped on SciFact (nDCG@10 0.719 vs 0.708
  vector-only) and hurt on FiQA (0.353 vs 0.393), where BM25 is weak (0.248). Tuning the BM25
  weight only brought FiQA level (0.396). Summing scores in one request was the worst hybrid on both.
  A paired bootstrap shows the FiQA loss is real, but the SciFact gain from equal-weight hybrid is
  within the noise; only tuned hybrid beats vector-only on SciFact by more than the noise, and the
  weight was tuned on the same queries, so that gain is promising rather than proven.
- **Not the hardware, not (only) the model.** Exact vector search scored 0.400 on FiQA, so HNSW
  wasn't hiding results. Across five embedding models (bge small/base/large, e5 base/large),
  equal-weight hybrid always lost to vector-only on FiQA; tuned hybrid tied with bge and won by
  about 0.01 with e5 (in-sample). bge-large lifted vector-only to 0.443, the biggest gain found.
- **Vector search mostly can't find exact codes.** For 300 identifier-like tokens per dataset that
  each occur in one document (`1099-S`, `BRCA1`, ...), the right document was in the top 10 for
  81% / 97% of searches with BM25 (FiQA / SciFact), 11% / 41% with vector-only (bge-large), and
  12% / 46% with hybrid at the BM25 weight tuned on the natural-language queries. Equal weights
  recovered 78% / 94%. Test queries that merely mention an identifier (EIN, 401k) did not need more
  BM25 weight. Routing short lookups to equal weights fixed bare codes without hurting questions,
  but missed codes wrapped in a sentence.
- **The database was the cheapest stage.** Search p50 was 4-9 ms. Query embedding took 12 ms
  (bge-small, CPU) to 107 ms (bge-large, CPU), the cross-encoder took 1.3-1.7 s for 50 candidates,
  and corpus embedding was 95% of ingestion time.
- **A GPU sped up the models, not the search.** Rerunning on an RTX 3060 laptop (CUDA) made
  reranking and document embedding about 8x faster (reranking 50 candidates: 166 ms vs 1.3 s on FiQA;
  embedding the corpus: 3.6 vs 30 min). Search stayed at 4-8 ms on both machines and was still the
  cheapest stage; quality matched to within 0.006 nDCG.
- **One engine beat two at the same CPU budget.** With 2 CPUs per design, hybrid inside
  Elasticsearch peaked at 294 / 258 QPS (SciFact / FiQA) vs 179 / 235 for Elasticsearch + Qdrant
  with 1 CPU each. An earlier test that gave the two-engine design twice the CPUs said the opposite.
- **Freshness.** With the default 1 s refresh, new documents were searchable in Qdrant at p50 78 ms
  and in Elasticsearch at 604 ms. `refresh=wait_for` on every write made the single worker fall
  behind at 5 docs/s (p50 65 s).
- **Postgres can be the one engine, with the right extension.** On FiQA, pgvector matched Elasticsearch
  and Qdrant on vector search (nDCG@10 0.398 vs 0.388 / 0.393, about 585 QPS). Built-in full-text
  search was the weak part (0.184 vs 0.248 for BM25, 47 vs about 690 QPS); the pg_search extension's
  BM25 closed most of the gap (0.243, 600 QPS). Hybrid was still below vector-only on FiQA.
- **pgvector filters lose results at the default settings.** A filter keeping 10% of documents
  returned 3.9 of 10 results, 1% returned 0.3. Iterative scans or a partial index per filter value
  returned all 10. A B-tree on the filter column only helped at 1%, and stopped helping once Postgres
  switched to a generic plan for the prepared statement.
- **Fuzzy matching is a trade.** One typo per query cost vector search 0.060 nDCG on FiQA and BM25
  0.038; with `fuzziness: AUTO` BM25 lost almost nothing, and mistyped codes went from 7% to 44% in
  the top 10. But correctly typed codes fell from 81% to 59%, clean questions lost 0.053 nDCG, and
  latency nearly doubled: near misses outrank the exact code (`1099-S` returns `1099-B`).

Full results:

| File | What |
|---|---|
| [`results/REPORT_scifact.md`](results/REPORT_scifact.md), [`results/REPORT_fiqa.md`](results/REPORT_fiqa.md) | Ingestion, latency, quality, rerank depth, load, freshness per dataset |
| [`results/COMPARISON.md`](results/COMPARISON.md) | The two datasets side by side |
| [`results/FAIR_LOAD.md`](results/FAIR_LOAD.md) | Load test with an equal CPU budget per design |
| [`results/MODELS.md`](results/MODELS.md) | Five embedding models: quality and cost |
| `results/fusion_check_*.json` | Exact vs HNSW search, BM25 weight sweep |
| `results/significance_*.json` | Paired-bootstrap 95% confidence intervals for hybrid minus vector-only |
| [`results/HARDWARE.md`](results/HARDWARE.md) | M1 (CPU) vs RTX 3060 laptop (CUDA), stage by stage |
| [`results/rtx3060/`](results/rtx3060) | The RTX 3060 run's raw results and reports |
| [`results/EXACT_MATCH.md`](results/EXACT_MATCH.md) | Exact-identifier tests: known-item code lookups and identifier queries |
| [`results/POSTGRES.md`](results/POSTGRES.md) | Postgres (pgvector, built-in full-text, pg_search BM25): quality, load, filters, index settings, freshness |
| [`results/FUZZY.md`](results/FUZZY.md) | Fuzzy keyword matching on clean, mistyped and exact-code queries |
| [`posts/`](posts) | LinkedIn series (nine posts, `post-1` to `post-9`) and the scripts behind their charts |

The "chat estimate" columns in the reports are the latency estimates an AI assistant gave before
any of this was measured; they are kept for comparison.

| # | Architecture | How it runs here |
|---|---|---|
| 1 | Lexical search | Elasticsearch BM25 |
| 2 | Vector-only | Qdrant HNSW (and Elasticsearch kNN for a like-for-like engine comparison) |
| 3 | Hybrid in one engine | Elasticsearch BM25 + kNN: (a) one request, scores summed; (b) two parallel requests, RRF in the app; (c) server-side RRF if your license allows |
| 4 | Hybrid across engines | Elasticsearch BM25 + Qdrant vectors in parallel, RRF in the app |
| 5 | Multi-stage | 3b, then a cross-encoder reranks the top candidates |

The freshness test runs a real event pipeline: producer → Redpanda (Kafka API) → worker process
(chunk → embed → write to both engines) → prober searching both engines until the document appears.

## Run

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
./run.sh            # scifact: 5K docs, 300 labelled queries
./run.sh fiqa       # 57K docs: see how latency moves with corpus size
```

Results land in `results/*.json` and `results/REPORT_<dataset>.md`. Each step can be run on its own:
`uv run python -m bench.{ingest,query,freshness,report} --help`.

### Running on an NVIDIA GPU (Windows)

Quality scores don't depend on the hardware; the timings for embedding and reranking do. To measure
those on an NVIDIA GPU, run inside WSL2 (Ubuntu), so `run.sh` and Docker work unchanged:

1. Install the current NVIDIA driver on Windows (not inside WSL), then WSL2 with Ubuntu and Docker
   Desktop with WSL integration turned on. In WSL, `nvidia-smi` should list the GPU.
2. Clone the repo inside the WSL file system (`~/`, not `/mnt/c/`, which is much slower), install uv,
   and run `uv sync`. On Linux and Windows `pyproject.toml` takes torch from PyTorch's CUDA 12.6 index.
3. Check torch sees the GPU: `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"`.
4. Keep the laptop plugged in, on its best-performance power mode. Docker limits stay as in
   `docker-compose.yml` (2 CPUs and 3 GB per engine), so search timings stay comparable.

```bash
DEVICE=cuda ./run.sh fiqa                       # ingest (document embedding), per-stage latency, freshness
DEVICE=cuda uv run python -m bench.query --dataset fiqa --rerank-depth 10   # reranking cost at other depths
DEVICE=cuda uv run python -m bench.query --dataset fiqa --rerank-depth 20
uv run python -m bench.model_sweep --dataset fiqa --model bge-large-en-v1.5   # times query embedding on cpu and cuda
```

Every result file records the CPU, GPU, OS and device it ran on (`environment` in the JSON). The
results overwrite the Mac's in `results/`, so run on a separate clone or branch, then copy them into a
folder of their own and compare (this is how `results/rtx3060/` was made):

```bash
uv run python -m bench.report --dataset fiqa --results-dir results/rtx3060
uv run python -m bench.hardware_compare --b results/rtx3060      # -> results/HARDWARE.md
```

## Fairness choices

- Both engines: float32 vectors, HNSW m=16, ef_construction=100, search ef / num_candidates=200,
  100 candidates per branch, one shard, no replicas, same CPU and memory limits.
- Elasticsearch 9 would otherwise quantize vectors (bbq) by default, and Qdrant would skip HNSW for
  small collections. Both defaults are overridden so the two engines are compared like for like.
- Architectures run interleaved in random order per query, after a warm-up pass.
- Quality uses the BEIR relevance labels (nDCG@10, Recall@10/100, MRR@10) at document level.

## Knobs

- `DEVICE=cpu|cuda|mps|auto` for model inference. CPU is the default: on an M1 the GPU was no faster for the
  small model. `auto` picks an NVIDIA GPU if there is one. Asking for a GPU torch can't use stops the run
  instead of quietly timing the CPU. For base and large models the M1 GPU embedded the corpus 1.6-1.8x
  faster (`CORPUS_DEVICE` in the model sweep; default: the GPU if there is one).
- `EMBED_MODEL` / `RERANK_MODEL`: local paths or Hugging Face ids.
- `--rerank-depth` and `--concurrency` on the query benchmark; `--rate` and `--es-refresh` on the freshness test.

## Gotchas found while building this

- PyTorch is pinned below 2.9: newer builds crash on macOS 14 with the Apple GPU.
- `bench/align_models.py` rewrites the reranker's weights file. Its tensors start at misaligned byte
  offsets, and transformers 5 maps them without copying, which gives NaN scores or a bus error on
  Apple Silicon. The weights are unchanged.
- Elasticsearch's server-side hybrid (`rrf` and `linear` retrievers) needs a paid license; the free
  license returns 403.
- Models are downloaded with curl because the Hugging Face client's transfer stalled here.

Compare datasets side by side (corpus-size effect): `uv run python -m bench.compare scifact fiqa` writes `results/COMPARISON.md`.

## Follow-up experiments

```bash
uv run python -m bench.fusion_check --dataset fiqa          # exact vs HNSW, BM25 weight sweep
uv run python -m bench.fair_load --budgets 2,4 --repeats 2 --datasets scifact,fiqa
uv run python -m bench.fair_report                          # -> results/FAIR_LOAD.md
uv run python -m bench.model_sweep --dataset fiqa --model bge-large-en-v1.5   # model in models/<name>
uv run python -m bench.model_report                         # -> results/MODELS.md
uv run python -m bench.significance --dataset fiqa --models bge-small-en-v1.5,e5-large-v2   # bootstrap CIs
uv run python -m bench.exact_match --dataset fiqa --models bge-small-en-v1.5,bge-large-en-v1.5   # exact codes
uv run python -m bench.exact_match_report                   # -> results/EXACT_MATCH.md
uv run python -m bench.fuzzy --dataset fiqa                 # fuzziness off / 1 / AUTO
uv run python -m bench.fuzzy_report                         # -> results/FUZZY.md
uv run python -m bench.pg load --dataset fiqa               # load Postgres; PG_ENGINE=paradedb for ParadeDB
uv run python -m bench.pg_query --dataset fiqa              # also pg_exact, pg_filter, pg_filter_fixes, pg_vector_tuning, pg_freshness
uv run python -m bench.pg_report                            # -> results/POSTGRES.md
```

The bigger models are downloaded the same way as in `run.sh` (from `BAAI/bge-*-en-v1.5` and
`intfloat/e5-*-v2`). On a 16 GB laptop, stop Redpanda and Elasticsearch while embedding with a
large model, or it swaps; `model_sweep` needs Elasticsearch back for scoring.

## License

Code: MIT. Datasets (BEIR SciFact, FiQA) and models keep their own licenses and are not included.
