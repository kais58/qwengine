import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx import nn
from qwengine_mlx.mapped import MappedTables


class MappedTests(unittest.TestCase):
    def test_sharded_affine_rows_match_quantized_embeddings(self):
        mx.random.seed(3)
        tables = []
        weight_map = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for head in range(4):
                source = nn.Embedding(64 + head, 128)
                source.set_dtype(mx.bfloat16)
                table = source.to_quantized(group_size=64, bits=4)
                tables.append(table)
                shard = f"model-{head}.safetensors"
                fields = {
                    f"model.layers.1.ple.ple_embedding.ngram_embedding.{head}.{kind}": getattr(
                        table, kind
                    )
                    for kind in ("weight", "scales", "biases")
                }
                mx.save_safetensors(str(root / shard), fields)
                weight_map.update(dict.fromkeys(fields, shard))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
            store = MappedTables(root, 1, SimpleNamespace(ngram_embedding=tables))
            ids = mx.random.randint(0, 64, (2, 5, len(tables)))
            expected = mx.concatenate(
                [table(ids[..., i]) for i, table in enumerate(tables)], -1
            )
            self.assertTrue(mx.array_equal(store(ids), expected).item())
