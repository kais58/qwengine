"""Experimental loopback benchmark route sharing the normal MLX scheduler and weights."""

import dataclasses
import json
import re
from pathlib import Path

import fastapi
import mlx.core as mx
import numpy as np
import pydantic
from mlx_lm.server_v2.api import app
from mlx_lm.server_v2.api.openai import route

import qwbench_schema
from qwengine_mlx import chat, server


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True)
class SchemaParams(chat.GenerationParams):
    # None means ordinary text. The JSON string "null" selects json_object.
    benchmark_format: str | None = None
    benchmark_tool_names: tuple[str, ...] = ()


def mask_processor(matcher, prompt_size):
    consumed = prompt_size

    def process(tokens, logits):
        nonlocal consumed
        # MLX pipelines one lookahead step, even after the sampled stop token.
        if matcher.finished:
            return logits
        if tokens.size > consumed:
            for token in tokens[consumed:].tolist():
                matcher.advance(token)
            consumed = tokens.size
        if matcher.waiting or matcher.finished:
            return logits
        bits = np.unpackbits(matcher.mask().view(np.uint8), bitorder="little")
        width = logits.shape[-1]
        if bits.size < width:
            bits = np.pad(bits, (0, width - bits.size))
        return mx.where(mx.array(bits[:width], dtype=mx.bool_), logits, -float("inf"))

    return process


def tool_processor(tokenizer, names, prompt_size):
    # Mask the opening Qwen4 call up to an allowed function name. The model
    # writes its arguments and closing tags, and MLX-LM parses the actual call.
    prefixes = [
        tokenizer.encode(f"<tool_call>\n<function={name}>\n", add_special_tokens=False)
        for name in names
    ]
    candidates = prefixes
    position = 0
    finished = False

    def process(tokens, logits):
        nonlocal candidates, position, finished
        if finished:
            return logits
        generated = tokens.size - prompt_size
        if generated:
            if generated != position + 1:
                raise ValueError("Tool prefix token history was discontinuous")
            previous = tokens[-1].item()
            candidates = [ids for ids in candidates if ids[position] == previous]
            position += 1
        if any(len(ids) == position for ids in candidates):
            finished = True
            return logits
        allowed = sorted({ids[position] for ids in candidates})
        masked = mx.full_like(logits, -float("inf"))
        masked[..., allowed] = logits[..., allowed]
        return masked

    return process


class SchemaEngine(chat.QwenEngine):
    def __init__(self, model, tokenizer, *, config, gpu_ple=False):
        super().__init__(model, tokenizer, config=config, gpu_ple=gpu_ple)
        path = Path(tokenizer.name_or_path)
        self.vocab = qwbench_schema.Vocabulary(
            *(
                (path / name).read_text()
                for name in (
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json",
                )
            )
        )

    async def start(self):
        await super().start()
        decoding = self._worker._decoding
        add = decoding.add

        def add_with_schema(generation, *, sampler, logits_processors):
            request = generation.request
            fmt = getattr(request.params, "benchmark_format", None)
            names = getattr(request.params, "benchmark_tool_names", ())
            if names:
                logits_processors = [
                    *logits_processors,
                    tool_processor(self._budget_tokenizer, names, len(request.tokens)),
                ]
            if fmt is not None:
                schema = None if fmt == "null" else fmt
                matcher = self.vocab.compile(schema, request.text_state == "reasoning")
                logits_processors = [
                    *logits_processors,
                    mask_processor(matcher, len(request.tokens)),
                ]
            return add(generation, sampler=sampler, logits_processors=logits_processors)

        decoding.add = add_with_schema


router = fastapi.APIRouter(route_class=route.OpenAIRoute)


@router.post("/benchmark/v1/chat/completions")
async def constrained(
    body: chat.ChatRequest, req: fastapi.Request, state: app.ServerStateDep
):
    if body.tool_choice == "required" or isinstance(body.tool_choice, dict):
        tools = body.tools or []
        names = tuple((t.get("function") or {}).get("name", "") for t in tools)
        if not names or any(
            not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", n)
            for n in names
        ):
            raise route.http.APIError(
                400, "Expected declared function tools", param="tools"
            )
        if (
            body.reasoning_effort != "off"
            or body.response_format is not None
            or body.chat_template_kwargs
        ):
            raise route.http.APIError(
                400,
                "Tool benchmark requires reasoning off and the standard template",
                param="tool_choice",
            )
        if isinstance(body.tool_choice, dict):
            choice = body.tool_choice
            name = (choice.get("function") or {}).get("name")
            if choice.get("type") != "function" or name not in names:
                raise route.http.APIError(
                    400, "Unknown function choice", param="tool_choice"
                )
            names = (name,)
        params = dataclasses.replace(
            state.config.default_params, benchmark_tool_names=names
        )
        config = state.config.model_copy(update={"default_params": params})
        body = body.model_copy(update={"tool_choice": "auto"})
        return await chat.chat_completions(
            body, req, dataclasses.replace(state, config=config)
        )

    fmt = body.response_format or {}
    try:
        if fmt == {"type": "json_object"}:
            spec = None
        elif fmt.get("type") == "json_schema" and isinstance(
            fmt["json_schema"]["schema"], dict
        ):
            spec = json.dumps(fmt["json_schema"]["schema"])
        else:
            raise ValueError("Expected json_object or json_schema")
        state.engine.vocab.compile(spec)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise route.http.APIError(
            400, str(exc), param="response_format", code="invalid_schema"
        ) from exc

    params = dataclasses.replace(
        state.config.default_params, benchmark_format=spec or "null"
    )
    config = state.config.model_copy(update={"default_params": params})
    body = body.model_copy(update={"response_format": None})
    return await chat.chat_completions(
        body, req, dataclasses.replace(state, config=config)
    )


if __name__ == "__main__":
    router.include_router(chat.router)
    server.GenerationParams = SchemaParams
    server.QwenEngine = SchemaEngine
    server.router = router
    server.main()
