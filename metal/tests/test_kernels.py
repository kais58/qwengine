import unittest

import mlx.core as mx
from qwengine_mlx.backend import row_ids, stream_mix


class KernelTests(unittest.TestCase):
    def test_hash_across_eos_and_chunk_boundary(self):
        # Full-width products catch accidental 32-bit Metal arithmetic.
        eos = 248044
        mults = [11373131414351, 10221432514291, 28143721801333]
        sizes = [20000003 + 2 * i for i in range(16)]
        histories = [
            [eos, eos, 237905, 248042, eos, 10, 4],
            [44, 63, eos, eos, 248319, 345, 300],
        ]

        def kernel(history):
            return row_ids(
                mx.array(history),
                mx.array(mults, mx.int64),
                mx.array(sizes, mx.int64),
                eos,
            ).tolist()

        rows = kernel(histories)
        for batch, tokens in enumerate(histories):
            for i in range(2, len(tokens)):
                bigram = (tokens[i] * mults[0]) ^ (tokens[i - 1] * mults[1])
                older = eos if tokens[i - 1] == eos else tokens[i - 2]
                trigram = bigram ^ (older * mults[2])
                self.assertEqual(
                    rows[batch][i - 2],
                    [
                        (bigram if h < 8 else trigram) % size
                        for h, size in enumerate(sizes)
                    ],
                )
        self.assertEqual(
            kernel([seq[-3:] for seq in histories]), [[row[-1]] for row in rows]
        )

    def test_gated_residual_against_mlx(self):
        mx.random.seed(10)
        for dtype in (mx.bfloat16, mx.float32):
            logits = mx.random.normal((2, 3, 4 * 2048)).astype(dtype)
            normed = mx.random.normal(logits.shape).astype(dtype)
            expected = (mx.sigmoid(logits) * normed).reshape(2, 3, 4, 2048).mean(-2)
            actual = stream_mix(logits, normed, 4)
            tol = 0.008 if dtype == mx.bfloat16 else 1e-6
            self.assertTrue(mx.allclose(expected, actual, atol=tol, rtol=tol).item())
