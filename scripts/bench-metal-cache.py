"""Measure first-token latency when returning to a project after switching chats."""

import argparse
import json
import os
import time
import urllib.request


def request(url, model, project, question):
    ledger = "".join(f"Record {i}, task complete.\n" for i in range(250))
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": f"Project {project}.\n{ledger}"},
            {"role": "user", "content": question},
        ],
        "temperature": 0,
        "max_tokens": 12,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    first = None
    answer = []
    usage = {}
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            chunk = json.loads(payload)
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                if text := choice["delta"].get("content"):
                    if first is None:
                        first = time.monotonic()
                    answer.append(text)
    if first is None or not usage:
        raise RuntimeError("Missing streamed content or usage")
    return {
        "ttft_s": round(first - start, 4),
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        "answer": "".join(answer),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    args = parser.parse_args()
    url = args.base_url.rstrip("/") + "/chat/completions"
    for i in range(3):
        for tag, name, question in (
            ("A", "A", "Reply with exactly YES."),
            ("B", "B", "Reply with exactly OK."),
            ("Aagain", "A", "What is 3+2? Give only the answer."),
        ):
            result = request(url, args.model, f"{i}-{name}", question)
            print(json.dumps({"trial": i + 1, "turn": tag, **result}), flush=True)
