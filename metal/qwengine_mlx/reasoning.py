"""Reserve answer space for Qwen4's single-token reasoning delimiters."""

import mlx.core as mx


def thinking_limit(max_tokens: int, requested: int | None = None) -> int:
    """Default to a quarter of the completion, capped at 2,048 thinking tokens."""
    if requested is None:
        return min(max_tokens // 4, 2048)
    # The close delimiter uses a token, and the answer needs room to start.
    return min(requested, max(0, max_tokens - 2))


def thinking_processor(tokenizer, prompt_size, limit):
    start, end = tokenizer.think_start_id, tokenizer.think_end_id

    def process(tokens, logits):
        generated = tokens.size - prompt_size
        if generated < limit:
            return logits
        # After the deadline a new reasoning block would eat the reserved answer.
        logits[..., start] = -float("inf")
        if generated > limit:
            return logits

        forced = mx.full_like(logits, -float("inf"))
        forced[..., end] = 0
        if limit == 0:
            return forced
        # Inspect only generated tokens. Earlier turns may contain either delimiter.
        past = tokens[-limit:]
        positions = mx.arange(limit)
        last_open = mx.max(mx.where(past == start, positions, -1))
        last_close = mx.max(mx.where(past == end, positions, -1))
        return mx.where(last_open >= last_close, forced, logits)

    return process
