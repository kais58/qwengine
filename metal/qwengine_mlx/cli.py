import argparse
import json
import sys
from pathlib import Path

from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from .backend import DEFAULT_CONTEXT, load_engine
from .reasoning import thinking_limit, thinking_processor


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def main():
    p = argparse.ArgumentParser(description="Run Qwen4 on Metal")
    p.add_argument(
        "--ple",
        choices=("mmap", "gpu"),
        default="mmap",
        help="map the embedding tables from disk or keep them on the GPU",
    )
    p.add_argument(
        "--model-dir", help="local MLX checkpoint (default: pinned 4-bit Qwen4)"
    )
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--messages", type=Path, help="JSON array of chat messages")
    inputs.add_argument(
        "--chat", action="store_true", help="keep a conversation in this terminal"
    )
    p.add_argument("--max-new", type=positive, default=512)
    p.add_argument("--ctx", type=positive, default=DEFAULT_CONTEXT)
    p.add_argument(
        "--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off"
    )
    p.add_argument(
        "--no-thinking", dest="reasoning_effort", action="store_const", const="off"
    )
    p.add_argument(
        "--thinking-budget", type=nonnegative, help="maximum thinking tokens per reply"
    )
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--stats", action="store_true")
    args = p.parse_args()
    messages = []
    tools = None
    if args.messages:
        document = json.loads(args.messages.read_text())
        if isinstance(document, dict):
            messages = document.get("messages")
            tools = document.get("tools")
        else:
            messages = document
        if not isinstance(messages, list):
            p.error(
                "--messages expects an array or an object containing a messages array"
            )
    elif not args.chat:
        messages.append({"role": "user", "content": args.prompt})
    model, tokenizer, ctx = load_engine(args.model_dir, args.ple)
    sampler = make_sampler(temp=0 if args.greedy else 0.7, top_p=0.95)
    while True:
        if args.chat:
            try:
                prompt = input("You> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not prompt.strip():
                continue
            messages.append({"role": "user", "content": prompt})
        budget = thinking_limit(args.max_new, args.thinking_budget)
        effort = args.reasoning_effort if budget else "off"
        tokens = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=None,
            reasoning_effort=effort,
            tools=tools,
        )
        if len(tokens) + args.max_new > min(args.ctx, ctx):
            p.error("prompt plus --max-new exceeds the context limit")
        thinking = effort != "off"
        processors = (
            [thinking_processor(tokenizer, len(tokens), budget)] if thinking else []
        )
        content, reasoning = [], []
        for part in stream_generate(
            model,
            tokenizer,
            tokens,
            max_tokens=args.max_new,
            sampler=sampler,
            logits_processors=processors,
            prefill_step_size=256,
        ):
            if part.token == tokenizer.think_end_id:
                thinking = False
            elif part.token == tokenizer.think_start_id:
                thinking = True
            else:
                (reasoning if thinking else content).append(part.text)
                print(
                    part.text,
                    end="",
                    file=sys.stderr if thinking else sys.stdout,
                    flush=True,
                )
        print(flush=True)
        if args.stats:
            print(
                f"{part.prompt_tokens} prompt tokens, {part.generation_tokens} generated, "
                f"{part.generation_tps:.1f} decode tok/s, "
                f"{part.peak_memory:.2f} GB peak MLX memory",
                file=sys.stderr,
            )
        if not args.chat:
            return
        messages.append(
            {
                "role": "assistant",
                "content": "".join(content),
                "reasoning_content": "".join(reasoning),
            }
        )
