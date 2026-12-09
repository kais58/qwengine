from mlx_lm.models.cache import PromptTrie, PromptTrieResult


class RecurrentPromptTrie(PromptTrie):
    """Find reusable checkpoints for models with a non-trimmable recurrent state."""

    def search(self, model, tokens):
        node = self._trie.get(model, {})
        matched = 0
        checkpoint = 0 if "__value__" in node else None
        for token in tokens:
            if token not in node:
                break
            node = node[token]
            matched += 1
            if "__value__" in node:
                checkpoint = matched

        if checkpoint == len(tokens):
            return PromptTrieResult(model, tokens, None, None, 0)
        # Match MLX-LM's shorter-prefix selection. A longer key cannot be
        # trimmed to the query because ArraysCache only stores the final state.
        shorter = tokens[:checkpoint] if checkpoint is not None and checkpoint > 1 else None
        return PromptTrieResult(model, None, shorter, None, matched)
