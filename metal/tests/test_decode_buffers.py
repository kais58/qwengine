import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import mlx.core as mx

from qwengine_mlx.chat import Engine, QwenEngine


class BufferTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(hasattr(mx, "config"), "requires scoped MLX configuration")
    async def test_decode_scope_respects_overrides_and_restores_limits(self):
        ops = "MLX_MAX_OPS_PER_BUFFER"
        mb = "MLX_MAX_MB_PER_BUFFER"

        def limits():
            return mx.config.get(ops, -1), mx.config.get(mb, -1)

        with (
            patch.object(Engine, "__init__", return_value=None),
            patch.object(Engine, "start", new_callable=AsyncMock),
            patch.object(
                mx, "device_info", return_value={"device_name": "Apple M4 Max"}
            ),
            patch.dict(os.environ, clear=True),
            mx.config.scoped_update(**{ops: 73, mb: 50}),
        ):
            engine = QwenEngine(
                None, None, config=SimpleNamespace(decode_concurrency=1), gpu_ple=True
            )
            row = SimpleNamespace(
                request=SimpleNamespace(tokens=range(32_768)), num_generated=0
            )
            decoding = SimpleNamespace(
                decode=limits, add=lambda *args, **kwargs: None, _generations={0: row}
            )
            engine._worker = SimpleNamespace(_decoding=decoding)
            await engine.start()
            self.assertEqual(limits(), (73, 50))
            self.assertEqual(decoding.decode(), (73, 1024))
            self.assertEqual(limits(), (73, 50))
            row.num_generated = 1
            self.assertEqual(decoding.decode(), (73, 50))
            decoding._generations.clear()
            self.assertEqual(decoding.decode(), (73, 50))

    @unittest.skipUnless(hasattr(mx, "config"), "requires scoped MLX configuration")
    def test_warmed_device_defaults_and_explicit_environment(self):
        ops = "MLX_MAX_OPS_PER_BUFFER"
        mb = "MLX_MAX_MB_PER_BUFFER"
        with (
            patch.object(Engine, "__init__", return_value=None),
            patch.object(
                mx, "device_info", return_value={"device_name": "Apple M4 Max"}
            ),
            patch.dict(os.environ, clear=True),
            mx.config.scoped_update(**{ops: 50, mb: 50}),
        ):
            config = SimpleNamespace(decode_concurrency=1)
            engine = QwenEngine(None, None, config=config, gpu_ple=True)
            self.assertEqual(engine._decode_buffers, {ops: 600, mb: 1024})
            with patch.dict(os.environ, {ops: "50"}):
                engine = QwenEngine(None, None, config=config, gpu_ple=True)
                self.assertEqual(engine._decode_buffers, {mb: 1024})

    def test_other_profiles_keep_mlx_defaults(self):
        for name, rows, gpu in (
            ("Apple M4", 1, True),
            ("Apple M4 Max", 4, True),
            ("Apple M4 Max", 1, False),
        ):
            with (
                self.subTest(device=name, rows=rows, gpu=gpu),
                patch.object(Engine, "__init__", return_value=None),
                patch.object(mx, "device_info", return_value={"device_name": name}),
            ):
                engine = QwenEngine(
                    None,
                    None,
                    config=SimpleNamespace(decode_concurrency=rows),
                    gpu_ple=gpu,
                )
                self.assertEqual(engine._decode_buffers, {})
