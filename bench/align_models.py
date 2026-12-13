"""Rewrite safetensors files whose tensors start at misaligned byte offsets.

Some older Hub files (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2) have a header length that leaves
every tensor at an offset that is not a multiple of 4. transformers 5 maps weights zero-copy, and on
Apple Silicon that gives NaN outputs or a bus error. Re-saving pads the header, so offsets align.
Weights are unchanged; the check below compares every tensor.

    uv run python -m bench.align_models
"""
from __future__ import annotations

import json
import struct

from .common import MODELS


ELEMENT_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2}


def misaligned(path) -> bool:
    """True if any tensor does not start at a multiple of its element size."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return any((8 + n + v["data_offsets"][0]) % ELEMENT_BYTES.get(v["dtype"], 1)
               for k, v in header.items() if k != "__metadata__")


def main():
    import torch
    from safetensors.torch import load_file, save_file
    for path in MODELS.glob("*/model.safetensors"):
        if not misaligned(path):
            continue
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(n)).get("__metadata__")
        tensors = {k: v.clone() for k, v in load_file(path).items()}  # clone: copy out of the mmap
        tmp = path.with_suffix(".aligned")
        save_file(tensors, tmp, metadata=meta)
        again = load_file(tmp)
        assert all(torch.equal(tensors[k], again[k]) for k in tensors) and not misaligned(tmp)
        tmp.replace(path)
        print(f"realigned {path.parent.name}")


if __name__ == "__main__":
    main()
