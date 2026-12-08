import argparse

import mlx.core as mx
import uvicorn
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app

from .backend import DEFAULT_CONTEXT, load_engine
from .chat import GenerationParams, QwenEngine, router
from .cli import nonnegative, positive


def main():
    p = argparse.ArgumentParser(description="Serve Qwen4 on Metal over the OpenAI API")
    p.add_argument(
        "--ple",
        choices=("mmap", "gpu"),
        default="mmap",
        help="map the embedding tables from disk or keep them on the GPU",
    )
    p.add_argument(
        "--model-dir", help="local MLX checkpoint (default: pinned 4-bit Qwen4)"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--ctx", type=positive, default=DEFAULT_CONTEXT)
    p.add_argument("--max-running", type=positive, default=1)
    p.add_argument(
        "--prefill-step-size",
        type=positive,
        default=None,
        help="prefill tokens per step (default: 1024 serial, 256 with batching)",
    )
    p.add_argument(
        "--prompt-cache-entries",
        type=int,
        default=8,
        help="maximum number of reusable prompt states (0 disables caching)",
    )
    p.add_argument(
        "--prompt-cache-mib",
        type=int,
        default=4096,
        help="memory budget for reusable prompt states in MiB",
    )
    p.add_argument(
        "--thinking-budget",
        type=nonnegative,
        help="default maximum thinking tokens per reply",
    )
    args = p.parse_args()
    if min(args.prompt_cache_entries, args.prompt_cache_mib) < 0:
        p.error("prompt cache limits must be nonnegative")
    if args.ctx < 2 or not 1 <= args.port <= 65535:
        p.error("expected --ctx >= 2 and a port from 1 to 65535")
    model, tokenizer, ctx = load_engine(args.model_dir, args.ple)
    mx.set_cache_limit(1024**3)
    config = settings.EngineConfig(
        context_length=min(args.ctx, ctx),
        max_tokens=512,
        decode_concurrency=args.max_running,
        prefill_step_size=args.prefill_step_size
        or (256 if args.max_running > 1 else 1024),
        prompt_cache_size=args.prompt_cache_entries,
        prompt_cache_bytes=args.prompt_cache_mib * 1024**2,
    )
    state = app.ServerState(
        engine=QwenEngine(model, tokenizer, config=config, gpu_ple=args.ple == "gpu"),
        tokenizer=tokenizer,
        config=settings.ServerConfig(
            model_id="qwen4",
            default_params=GenerationParams(thinking_budget=args.thinking_budget),
            template_kwargs={"enable_thinking": None, "reasoning_effort": "off"},
        ),
    )
    uvicorn.run(app.make_app(state, router), host=args.host, port=args.port)
