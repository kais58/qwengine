import argparse

import mlx.core as mx
import uvicorn
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.api import app, openai
from mlx_lm.server_v2.engine.core import Engine

from .backend import load_engine
from .cli import positive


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
    p.add_argument("--ctx", type=positive, default=8192)
    p.add_argument("--max-running", type=positive, default=1)
    args = p.parse_args()
    if args.ctx < 2 or not 1 <= args.port <= 65535:
        p.error("expected --ctx >= 2 and a port from 1 to 65535")
    model, tokenizer, ctx = load_engine(args.model_dir, args.ple)
    mx.set_cache_limit(1024**3)
    config = settings.EngineConfig(
        context_length=min(args.ctx, ctx),
        max_tokens=512,
        decode_concurrency=args.max_running,
        prefill_step_size=256,
        prompt_cache_size=1,
        prompt_cache_bytes=512 * 1024**2,
    )
    state = app.ServerState(
        engine=Engine(model, tokenizer, config=config),
        tokenizer=tokenizer,
        config=settings.ServerConfig(
            model_id="qwen4",
            template_kwargs={"enable_thinking": None, "reasoning_effort": "off"},
        ),
    )
    uvicorn.run(app.make_app(state, openai.router), host=args.host, port=args.port)
