"""Convert the original BF16 safetensors file into float16 shards with metadata.

Why this exists:
- V100 (Volta, sm_70) has no native BF16 compute, so the weights must be fp16.
- The official checkpoint is a single BF16 safetensors file without a
  `__metadata__` block. transformers 4.46.3 refuses to load metadata-less shards
  directly; the official script works around this by loading the whole 6.7 GB
  state_dict into host RAM, which needs ~13 GB peak. Streaming tensor by tensor
  into ~1.6 GB shards with {"format": "pt"} metadata avoids that.

Usage:
    python convert_fp16_shards.py --raw <model-00001-of-000001.safetensors> --out <model_dir>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TARGET_SHARD_BYTES = int(1.6 * 1024 ** 3)

DTYPE_BYTES = {
    "BF16": 2, "F16": 2, "F32": 4, "F64": 8,
    "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="original model-00001-of-000001.safetensors")
    parser.add_argument("--out", required=True, help="output model directory")
    args = parser.parse_args()
    raw_file = Path(args.raw)
    out_dir = Path(args.out)
    if not raw_file.exists() or raw_file.stat().st_size < 6_000_000_000:
        print("raw weights missing or incomplete:", raw_file)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    shard = safe_open(str(raw_file), framework="pt", device="cpu")
    keys = list(shard.keys())
    print("tensors:", len(keys), flush=True)

    sizes = {}
    for k in keys:
        sl = shard.get_slice(k)
        shape = sl.get_shape()
        dtype = sl.get_dtype()
        numel = 1
        for d in shape:
            numel *= d
        sizes[k] = numel * DTYPE_BYTES.get(dtype, 2)
        if dtype != "BF16":
            print("non-bf16 tensor:", k, dtype, shape, flush=True)

    shards = []
    current = []
    acc = 0
    for k in keys:
        if current and acc + sizes[k] > TARGET_SHARD_BYTES:
            shards.append(current)
            current = []
            acc = 0
        current.append(k)
        acc += sizes[k]
    if current:
        shards.append(current)
    total_shards = len(shards)
    print("shards:", total_shards, flush=True)

    weight_map = {}
    total_bytes = 0
    t0 = time.time()
    for i, shard_keys in enumerate(shards, start=1):
        name = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        out_path = out_dir / name
        tensors = {}
        for k in shard_keys:
            t = shard.get_tensor(k)
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float16)
            tensors[k] = t.contiguous()
            weight_map[k] = name
        total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())
        save_file(tensors, str(out_path), metadata={"format": "pt"})
        del tensors
        print(
            f"shard {i}/{total_shards} written: {name} keys={len(shard_keys)} "
            f"elapsed={time.time() - t0:.1f}s",
            flush=True,
        )

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    print("done, total fp16 bytes:", total_bytes, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
