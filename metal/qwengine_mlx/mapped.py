"""Read only the quantized PLE rows needed for a batch from MLX safetensors."""

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np


class MappedTables:
    def __init__(self, path, layer, embedding):
        path = Path(path)
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        headers = {}
        self.tables = []
        for head, table in enumerate(embedding.ngram_embedding):
            parts = []
            for kind in ("weight", "scales", "biases"):
                key = f"model.layers.{layer}.ple.ple_embedding.ngram_embedding.{head}.{kind}"
                if key not in index or getattr(table, "mode", None) != "affine":
                    raise ValueError(
                        "Mapped PLE requires the per-head MLX affine checkpoint. "
                        "Use --ple gpu for other layouts."
                    )
                shard = path / index[key]
                if shard not in headers:
                    with shard.open("rb") as f:
                        size = int.from_bytes(f.read(8), "little")
                        if not 0 < size <= 100_000_000:
                            raise ValueError(
                                f"Invalid safetensors header in {shard.name}"
                            )
                        headers[shard] = (8 + size, json.loads(f.read(size)))
                base, header = headers[shard]
                field = header[key]
                dtype = {"U32": "<u4", "BF16": "<u2", "F16": "<f2", "F32": "<f4"}[
                    field["dtype"]
                ]
                shape = tuple(field["shape"])
                start, end = field["data_offsets"]
                if (
                    shape != getattr(table, kind).shape
                    or start < 0
                    or end - start != math.prod(shape) * np.dtype(dtype).itemsize
                ):
                    raise ValueError(f"Invalid shape or offsets for {key}")
                data = np.memmap(
                    shard, dtype=dtype, mode="r", offset=base + start, shape=shape
                )
                parts.append(data)
            self.tables.append(tuple(parts))
        self.scale_dtype = embedding.ngram_embedding[0].scales.dtype
        self.bits = embedding.ngram_embedding[0].bits
        self.group_size = embedding.ngram_embedding[0].group_size

    def __call__(self, rows):
        # A single synchronization per batch. Copy only selected packed rows
        # from the OS page cache; dequantize all heads in one Metal operation.
        indices = np.array(rows)
        packed = []
        for kind in range(3):
            pieces = [
                table[kind][indices[..., h]] for h, table in enumerate(self.tables)
            ]
            packed.append(mx.array(np.stack(pieces, axis=-2)))
        weights, scales, biases = packed
        output = mx.dequantize(
            weights,
            scales.view(self.scale_dtype),
            biases.view(self.scale_dtype),
            bits=self.bits,
            group_size=self.group_size,
        )
        return output.reshape(*rows.shape[:-1], -1)
