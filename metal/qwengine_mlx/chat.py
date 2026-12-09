"""Connect Qwen4's thinking budget to the pinned MLX-LM chat server."""

import dataclasses
import os

import fastapi
import mlx.core as mx
import pydantic
from mlx_lm.models.cache import ArraysCache
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.api.openai import route, schema
from mlx_lm.server_v2.engine.core import Engine

from .prefix_cache import RecurrentPromptTrie
from .reasoning import thinking_limit, thinking_processor


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class GenerationParams(settings.GenerationParams):
    thinking_budget: int | None = None


class ChatRequest(schema.ChatRequest):
    thinking_budget: int | None = pydantic.Field(default=None, ge=0)


router = fastapi.APIRouter(route_class=route.OpenAIRoute)


@router.post("/v1/chat/completions")
@router.post("/chat/completions")
async def chat_completions(
    body: ChatRequest, req: fastapi.Request, state: app.ServerStateDep
):
    params = state.config.default_params
    if body.thinking_budget is not None:
        params = dataclasses.replace(params, thinking_budget=body.thinking_budget)
        # One request can override the default without changing other clients' settings.
        config = state.config.model_copy(update={"default_params": params})
        state = dataclasses.replace(state, config=config)
    total = (
        body.max_completion_tokens or body.max_tokens or state.engine.config.max_tokens
    )
    if total > 0 and thinking_limit(total, params.thinking_budget) == 0:
        # With a tiny completion, close reasoning in the prompt so even one token
        # is available to the answer. Keep other template settings and validation.
        kwargs = {
            **(body.chat_template_kwargs or {}),
            "reasoning_effort": "off",
            "enable_thinking": None,
        }
        body = body.model_copy(update={"chat_template_kwargs": kwargs})
    return await route.chat_completions(body, req, state)


# Retain the upstream models and raw-completion endpoints and their error handling.
router.routes.extend(
    r for r in route.router.routes if r.endpoint is not route.chat_completions
)


class QwenEngine(Engine):
    def __init__(self, model, tokenizer, *, config, gpu_ple=False):
        super().__init__(model, tokenizer, config=config)
        # ArraysCache can never trim, even before a rotating KV cache fills.
        self._recurrent_cache = hasattr(model, "make_cache") and any(
            type(layer) is ArraysCache for layer in model.make_cache()
        )
        self._budget_tokenizer = tokenizer
        self._decode_buffers = {}
        if (
            gpu_ple
            and config.decode_concurrency == 1
            and hasattr(mx, "config")
            and mx.device_info()["device_name"] == "Apple M4 Max"
        ):
            # MLX caches the first queried default. Loading the model normally
            # primes both limits to 50 on a Max GPU before this engine exists.
            defaults = {"MLX_MAX_OPS_PER_BUFFER": 600, "MLX_MAX_MB_PER_BUFFER": 1024}
            self._decode_buffers = {
                name: value
                for name, value in defaults.items()
                if name not in os.environ and mx.config.get(name, 50) == 50
            }

    async def start(self):
        await super().start()
        # MLX-LM constructs the decode queue on its worker during warm-up.
        if self._recurrent_cache:
            store = self._worker._cache_store
            if not isinstance(store._trie, RecurrentPromptTrie):
                # The store keeps its checkpoints and eviction order on a repeated start.
                index = RecurrentPromptTrie()
                index._trie = store._trie._trie
                store._trie = index
        decoding = self._worker._decoding
        if self._decode_buffers:
            decode = decoding.decode

            def decode_with_buffers():
                # There is at most one row. Larger buffers helped through 32K
                # tokens, but gave inconsistent throughput near the 128K limit.
                row = next(iter(decoding._generations.values()), None)
                if row is None or len(row.request.tokens) + row.num_generated > 32_768:
                    return decode()
                # The same worker also runs prefill. Apply these settings only
                # while it submits a decode step, including its MLX evaluation.
                with mx.config.scoped_update(**self._decode_buffers):
                    return decode()

            decoding.decode = decode_with_buffers
        # Attach the thinking budget at row admission so it is per request.
        add = decoding.add

        def add_with_budget(generation, *, sampler, logits_processors):
            request = generation.request
            if request.text_state == "reasoning":
                limit = thinking_limit(
                    generation.max_tokens,
                    getattr(request.params, "thinking_budget", None),
                )
                processor = thinking_processor(
                    self._budget_tokenizer, len(request.tokens), limit
                )
                logits_processors = [*logits_processors, processor]
            return add(generation, sampler=sampler, logits_processors=logits_processors)

        decoding.add = add_with_budget
