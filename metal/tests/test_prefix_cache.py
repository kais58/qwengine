import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from mlx_lm.models.cache import ArraysCache, KVCache, LRUPromptCache, PromptTrie

from qwengine_mlx.chat import Engine, QwenEngine

from qwengine_mlx.prefix_cache import RecurrentPromptTrie


class RecurrentPrefixTests(unittest.TestCase):
    def test_same_reusable_checkpoint_as_upstream(self):
        reference, index = PromptTrie(), RecurrentPromptTrie()
        sequences = [[], [1], [1, 2], [1, 2, 3, 1], [1, 2, 3, 2], [2, 3, 1]]
        for trie in (reference, index):
            for prefix in sequences:
                trie.add("a", prefix, tuple(prefix))
            trie.add("b", [1, 2, 3], (1, 2, 3))
            trie.pop("a", [1, 2, 3, 2])
        for model in ("a", "b", "absent"):
            for n in range(6):
                for query in itertools.product(range(1, 4), repeat=n):
                    tokens = list(query)
                    expected = reference.search(model, tokens)
                    actual = index.search(model, tokens)
                    self.assertEqual(
                        (actual.exact, actual.shorter),
                        (expected.exact, expected.shorter),
                    )
                    self.assertIsNone(actual.longer)

    def test_diverging_request_never_visits_descendants(self):
        class CannotIterate(dict):
            def __iter__(self):
                raise AssertionError("unusable suffix was traversed")

        index = RecurrentPromptTrie()
        index.add(None, [1, 2, 3, 4], 42)
        index._trie[None][1][2] = CannotIterate(index._trie[None][1][2])
        self.assertIsNone(index.search(None, [1, 2, 9]).shorter)


class EnginePrefixTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_recurrent_models_install_the_index_and_keep_existing_state(self):
        for layer, expected in ((ArraysCache(2), RecurrentPromptTrie), (KVCache(), PromptTrie)):
            with (
                self.subTest(layer=type(layer).__name__),
                patch.object(Engine, "__init__", return_value=None),
                patch.object(Engine, "start", new_callable=AsyncMock),
            ):
                engine = QwenEngine(
                    SimpleNamespace(make_cache=lambda: [layer]),
                    None,
                    config=SimpleNamespace(decode_concurrency=1),
                )
                store = LRUPromptCache()
                store._trie.add(None, [1, 2, 3], "existing")
                engine._worker = SimpleNamespace(
                    _cache_store=store, _decoding=SimpleNamespace(add=lambda: None)
                )
                await engine.start()
                self.assertIs(type(store._trie), expected)
                self.assertEqual(store._trie.get(None, [1, 2, 3]), "existing")
