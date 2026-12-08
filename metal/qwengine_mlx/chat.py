"""Connect Qwen4's thinking budget to the pinned MLX-LM chat server."""

import dataclasses

import fastapi
import pydantic
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.api.openai import route, schema
from mlx_lm.server_v2.engine.core import Engine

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
    def __init__(self, model, tokenizer, *, config):
        super().__init__(model, tokenizer, config=config)
        self._budget_tokenizer = tokenizer

    async def start(self):
        await super().start()
        # MLX-LM constructs the decode queue on its worker during warm-up.
        # Attach at row admission so batching, sampling, cancellation and usage
        # follow the same paths as unmodified MLX-LM. This hook is instance-local.
        decoding = self._worker._decoding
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
