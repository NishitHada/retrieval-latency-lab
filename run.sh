#!/usr/bin/env bash
# Full run: start engines, fetch models, ingest, benchmark queries, measure freshness, write the report.
#   ./run.sh [dataset]      dataset: scifact (default, ~15 min on an M1 CPU) | fiqa | trec-covid | nfcorpus
set -euo pipefail
cd "$(dirname "$0")"
DS="${1:-scifact}"

docker compose up -d --wait

get() { repo=$1; dir=$2; shift 2
  for f in "$@"; do
    [ -s "$dir/$f" ] && continue
    mkdir -p "$dir/$(dirname "$f")"
    curl -sSfL --retry 3 --max-time 300 -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
  done; }
get BAAI/bge-small-en-v1.5 models/bge-small-en-v1.5 config.json model.safetensors tokenizer.json \
  tokenizer_config.json special_tokens_map.json vocab.txt modules.json sentence_bert_config.json \
  config_sentence_transformers.json 1_Pooling/config.json
get cross-encoder/ms-marco-MiniLM-L-6-v2 models/ms-marco-MiniLM-L-6-v2 config.json model.safetensors \
  tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt

uv sync -q
uv run python -m bench.align_models
uv run python -m bench.ingest --dataset "$DS"
uv run python -m bench.query --dataset "$DS"
uv run python -m bench.freshness --dataset "$DS"
uv run python -m bench.freshness --dataset "$DS" --es-refresh wait_for
uv run python -m bench.freshness --dataset "$DS" --es-refresh wait_for --rate 0.5 --events 60 --tag slow
uv run python -m bench.report --dataset "$DS"
