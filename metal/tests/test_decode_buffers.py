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
            mx.config.scoped_update(**{ops: 73, mb: -1}),
        ):
            engine = QwenEngine(
                None, None, config=SimpleNamespace(decode_concurrency=1), gpu_ple=True
            )
            decoding = SimpleNamespace(decode=limits, add=lambda *args, **kwargs: None)
            engine._worker = SimpleNamespace(_decoding=decoding)
            await engine.start()
            self.assertEqual(limits(), (73, -1))
            self.assertEqual(decoding.decode(), (73, 1024))
            self.assertEqual(limits(), (73, -1))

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
