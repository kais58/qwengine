"""DGX-style Qwen4 HTTP workloads. All prompts are synthetic; writes JSONL."""

import argparse
import concurrent.futures as futures
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = {
    "json": 'Produce a JSON array with 80 distinct objects. Each has fields "id", "city", "temperature", and "condition". Output just the array.',
    "code": "Implement a complete, thread-safe LRU cache with expiration, capacity changes, statistics and tests in Python. Give the full source.",
    "prose": "Write a detailed eight-paragraph natural history essay explaining how deciduous forests change over the four seasons, with concrete examples in each paragraph.",
}


def msg(text):
    return [{"role": "user", "content": text}]


class Run:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.path = Path(args.output)
        if self.path.exists():
            raise SystemExit(f"Output already exists: {self.path}")
        self.start = time.monotonic()
        self.tokenizer = None

    def now(self):
        return round(time.monotonic() - self.start, 6)

    def save(self, row):
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def chat(
        self,
        case,
        messages,
        limit,
        *,
        effort="off",
        barrier=None,
        first_event=None,
        expected=(),
        stream=True,
        json_target=None,
        **options,
    ):
        body = dict(
            model=self.args.model,
            messages=messages,
            temperature=0,
            max_tokens=limit,
            reasoning_effort=effort,
            stream=stream,
            **options,
        )
        if stream:
            body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json"}
        if key := os.getenv("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            self.args.url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
        )
        if barrier:
            barrier.wait(timeout=30)
        row = dict(case=case, limit=limit, effort=effort, start=self.now())
        times, content, reasoning = [], [], []
        try:
            with urllib.request.urlopen(req, timeout=1200) as resp:
                row["status"] = resp.status
                if stream:
                    done = False
                    for line in resp:
                        if not line.startswith(b"data: "):
                            continue
                        payload = line[6:].strip()
                        if payload == b"[DONE]":
                            done = True
                            break
                        item = json.loads(payload)
                        if "error" in item:
                            raise ValueError(str(item["error"])[:300])
                        if item.get("usage"):
                            row["usage"] = item["usage"]
                        for choice in item.get("choices", []):
                            delta = choice["delta"]
                            text = delta.get("content") or ""
                            thought = (
                                delta.get("reasoning_content")
                                or delta.get("reasoning")
                                or ""
                            )
                            if text or thought:
                                times.append(self.now())
                                if text.strip() and "first_answer" not in row:
                                    row["first_answer"] = times[-1]
                                content.append(text)
                                reasoning.append(thought)
                                if first_event:
                                    first_event.set()
                            if choice.get("finish_reason"):
                                row["finish"] = choice["finish_reason"]
                    if not done or not row.get("usage") or not row.get("finish"):
                        raise ValueError("incomplete stream")
                else:
                    item = json.load(resp)
                    choice = item["choices"][0]
                    row.update(usage=item["usage"], finish=choice["finish_reason"])
                    content.append(choice["message"].get("content") or "")
                    row["tool_calls"] = choice["message"].get("tool_calls", [])
        except urllib.error.HTTPError as e:
            row.update(status=e.code, error=e.read(4096).decode(errors="replace")[:450])
        except Exception as e:
            row["error"] = str(e)[:450]
        row.update(end=self.now(), events=times, text="".join(content))
        thought = "".join(reasoning)
        row["reasoning_chars"] = len(thought)
        if case.startswith(("budget/", "effort/")) and self.tokenizer is not None:
            row["reasoning_tokens_reencoded"] = len(
                self.tokenizer.encode(thought, add_special_tokens=False)
            )
            row["answer_tokens_reencoded"] = len(
                self.tokenizer.encode(row["text"], add_special_tokens=False)
            )
        if json_target is not None:
            row["json_target"] = json_target
            try:
                row["json_match"] = json.dumps(
                    json.loads(row["text"]), sort_keys=True
                ) == json.dumps(json_target, sort_keys=True)
            except ValueError:
                row["json_match"] = False
        if expected:
            row["expected"] = expected
            row["hits"] = [v.lower() in row["text"].lower() for v in expected]
        self.save(row)
        return row

    def wave(self, prefix, count, fn):
        barrier = threading.Barrier(count)
        with futures.ThreadPoolExecutor(count) as pool:
            jobs = [pool.submit(fn, f"{prefix}/{i}", i, barrier) for i in range(count)]
            return [f.result() for f in jobs]

    def basics(self):
        for effort in ("off", "high"):
            for kind, prompt in PROMPTS.items():
                self.chat(f"single/{kind}/{effort}", msg(prompt), 384, effort=effort)

    def reasoning(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for kind, prompt in PROMPTS.items():
            for limit in (2048, 8192, 16384):
                row = self.chat(
                    f"budget/{kind}/{limit}", msg(prompt), limit, effort="high"
                )
                print(row["case"], row.get("finish"), len(row["text"]), flush=True)
                if row.get("finish") == "stop" or "error" in row:
                    break

    def answer_recovery(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for limit in (384, 2048, 8192, 16384):
            for kind, prompt in PROMPTS.items():
                if kind == "json" and limit not in (384, 8192):
                    continue
                row = self.chat(
                    f"budget/{kind}/{limit}", msg(prompt), limit, effort="high"
                )
                print(row["case"], row.get("finish"), len(row["text"]), flush=True)

    def sweep(self):
        for count in (1, 2, 4, 8, 16, 24):
            self.wave(
                f"wave/{count}",
                count,
                lambda name, i, b: self.chat(
                    name, msg(PROMPTS["code"]), 256, barrier=b
                ),
            )
            print("wave complete", count, flush=True)

    def code_effort(self):
        from mlx_lm.utils import load_tokenizer

        self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        for effort in ("off", "low"):
            self.chat(
                f"effort/code/{effort}", msg(PROMPTS["code"]), 8192, effort=effort
            )

    def ledger(self, target, seed, question=None):
        from mlx_lm.utils import load_tokenizer

        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
        rng = random.Random(seed)
        words = [
            "cedar",
            "tern",
            "moss",
            "vine",
            "opal",
            "kite",
            "quill",
            "elm",
            "jade",
            "wren",
            "ash",
        ]
        keys = [
            f"{a}-{b}-{rng.randrange(100, 999)}"
            for a, b in (rng.sample(words, 2) for _ in range(3))
        ]
        cities = ["Bath", "Dover", "York", "Perth", "Ely", "Exeter"]
        entries = [
            f"Log {i}: {rng.choice(cities)} cleared {rng.randrange(100, 999)} crates."
            for i in range(target // 8 + 5)
        ]
        ask = question or (
            "Give the three signed passwords in ALPHA, BRAVO, CHARLIE order first. "
            "Then write a detailed six-paragraph guide to checking a shipment."
        )

        def build(n, pad):
            lines = entries[:n]
            for j, pos in reversed(list(enumerate([15, n // 2, n - 10]))):
                lines.insert(
                    pos,
                    f"Signed {'ALPHA BRAVO CHARLIE'.split()[j]} password: {keys[j]}",
                )
            return msg(
                f"Ledger {seed}. Read the audit log.\n"
                + "\n".join(lines)
                + "\n"
                + " ok" * pad
                + "\n"
                + ask
            )

        def length(m):
            return len(
                self.tokenizer.apply_chat_template(
                    m,
                    add_generation_prompt=True,
                    enable_thinking=None,
                    reasoning_effort="off",
                )
            )

        n = target // 14
        for _ in range(5):
            size = length(build(n, 0))
            if 0 <= target - size < 40:
                break
            n = max(50, min(len(entries), int(n * (target - 18) / size)))
        m = build(n, max(0, target - length(build(n, 0))))
        return m, keys

    def context(self):
        for target in (32010, 127868):
            m, keys = self.ledger(target, target + 11)
            for phase in ("cold", "warm"):
                self.chat(f"context/{target}/{phase}", m, 128, expected=keys)
                print("context", target, phase, flush=True)

    def extended(self):
        m, keys = self.ledger(271179, 271190)
        for phase in ("cold", "warm"):
            self.chat(f"context/271179/{phase}", m, 128, expected=keys)
            print("extended", phase, flush=True)

    def extended_output(self):
        m, keys = self.ledger(271179, 271190)
        self.chat("context/271179/warm-long-output", m, 1024, expected=keys)

    def bounds(self):
        # Submit the actual over-limit prompt. The server's error gives its rendered length.
        for target in (138944, 271179, 1026196):
            if self.tokenizer is None:
                from mlx_lm.utils import load_tokenizer

                self.tokenizer = load_tokenizer(Path(self.args.tokenizer))
            prefix = f"Bound test {target}. ALPHA is amber."
            suffix = " BRAVO is green. CHARLIE is blue. List the three values."
            n = target
            for _ in range(2):
                m = msg(prefix + " log" * n + suffix)
                actual = len(
                    self.tokenizer.apply_chat_template(
                        m,
                        add_generation_prompt=True,
                        enable_thinking=None,
                        reasoning_effort="off",
                    )
                )
                n += target - actual
            self.chat(f"bound/{target}", m, 64)
            print("bound", target, flush=True)

    def sessions(self, churn=False):
        label = "churn" if churn else "sessions"
        sessions = []
        for i in range(8):
            m, keys = self.ledger(
                16384 if churn else 2048,
                330 + i if churn else 220 + i,
                "Reply with just the BRAVO password.",
            )
            ans = self.chat(f"{label}/prime/{i}", m, 32, expected=[keys[1]])
            sessions.append(
                (
                    m
                    + [
                        {"role": "assistant", "content": ans["text"]},
                        {
                            "role": "user",
                            "content": "Now give just the CHARLIE password.",
                        },
                    ],
                    keys[2],
                )
            )
        if churn:
            for i in range(2):
                m, keys = self.ledger(
                    127000, 800 + i, "Give the three signed passwords only."
                )
                self.chat(f"churn/scan/{i}", m, 64, expected=keys)
                print("scan", i, flush=True)
        for i, (m, key) in enumerate(sessions):
            self.chat(f"{label}/return/{i}", m, 32, expected=[key])
        print(label, "complete", flush=True)

    def churn(self):
        self.sessions(churn=True)

    def overlap(self):
        # Start the long prefill only once all four short streams have produced output.
        m, keys = self.ledger(
            self.args.mixed_tokens, 908, "Give the three signed passwords only."
        )
        signals = [threading.Event() for _ in range(4)]
        with futures.ThreadPoolExecutor(4) as pool:
            b = threading.Barrier(4)
            jobs = [
                pool.submit(
                    self.chat,
                    f"fair/short/{i}",
                    msg(PROMPTS["code"]),
                    256,
                    first_event=signals[i],
                    barrier=b,
                )
                for i in range(4)
            ]
            for s in signals:
                s.wait(15)
            self.chat("fair/long", m, 64, expected=keys)
            for job in jobs:
                job.result()

    def tools(self):
        fn = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up city weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
        cities = ["York", "Oslo", "Lima", "Tokyo", "Perth", "Paris"]
        for count in (1, 2, 4, 6):

            def invoke(name, i, b):
                city = cities[i]
                return self.chat(
                    name,
                    msg(f"Trial {count}/{i}. Use get_weather for {city}."),
                    128,
                    barrier=b,
                    stream=False,
                    tools=[fn],
                    tool_choice="auto",
                )

            self.wave(f"tools/{count}", count, invoke)
        for choice in (
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ):
            self.chat(
                "tool-choice/" + ("required" if isinstance(choice, str) else "named"),
                msg("Use get_weather for Oslo."),
                64,
                stream=False,
                tools=[fn],
                tool_choice=choice,
            )

    def plain_json(self):
        cases = [
            ("Return an object with sum equal to 18 plus 24.", {"sum": 42}),
            ("Sort 8, 2, 5 into an ascending array.", [2, 5, 8]),
            ("Return a JSON boolean: is 29 prime?", True),
            ("Convert the lowercase word lab to uppercase as a JSON string.", "LAB"),
            (
                "Build an object with approved false and reason null.",
                {"approved": False, "reason": None},
            ),
            (
                "List just the vowel letters in home, in order, as an array of strings.",
                ["o", "e"],
            ),
            (
                "Return an object whose nested sensor object has integer id 7.",
                {"sensor": {"id": 7}},
            ),
            ("Return the length in characters of silver as a JSON integer.", 6),
            ("Return the first three positive even integers as an array.", [2, 4, 6]),
            (
                "Group red and blue under the object key colors, in that order, as an array.",
                {"colors": ["red", "blue"]},
            ),
            (
                "Return a JSON string containing one newline between first and second.",
                "first\nsecond",
            ),
            (
                "Return two objects in an array, with id values 1 and 2 respectively and no other keys.",
                [{"id": 1}, {"id": 2}],
            ),
            (
                "Return an object with numerator 3 and denominator 4 as integers.",
                {"numerator": 3, "denominator": 4},
            ),
        ]
        for i, (task, target) in enumerate(cases):
            self.chat(
                f"plain-json/{i}",
                msg(task + " Output only raw JSON, without Markdown."),
                128,
                json_target=target,
            )

    def formats(self):
        # Extract the 21 schema literals from the fork's 22-case C++ unit suite.
        import re

        source = (
            Path(__file__).resolve().parents[2] / "tests/test_structured_output.cpp"
        ).read_text()
        block = source.split("void test_22_schemas(", 1)[1].split(
            "22 complex schemas", 1
        )[0]
        schemas = [
            json.loads(x)
            for x in re.findall(r'from_json_schema\(R"\((.*?)\)"\)', block, re.S)
        ]
        schemas.extend(
            [
                {"type": "boolean"},
                {"type": "array", "items": {"enum": ["red", "green"]}},
                {
                    "type": "object",
                    "required": ["result"],
                    "properties": {"result": {"const": 42}},
                },
                {"type": "string", "enum": ["complete", "pending"]},
            ]
        )
        assert len(schemas) == 25, len(schemas)

        def request_format(label, fmt):
            self.chat(
                label,
                msg("Generate one JSON value meeting the supplied response format."),
                128,
                stream=False,
                response_format=fmt,
            )

        def fmt(s):
            return {
                "type": "json_schema",
                "json_schema": {"name": "benchmark", "strict": True, "schema": s},
            }

        request_format("format/valid/0", {"type": "json_object"})
        for i, s in enumerate(schemas):
            request_format(f"format/valid/{i + 1}", fmt(s))
        for i, s in enumerate(
            [
                {"type": "bogus"},
                {"$ref": "#/$defs/missing"},
                {"enum": []},
                {"type": "string", "minLength": 5, "maxLength": 2},
                {"type": "integer", "minimum": 10, "maximum": 5},
            ]
        ):
            request_format(f"format/invalid/{i}", fmt(s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--mixed-tokens", type=int, default=138944)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", help="local checkpoint directory")
    parser.add_argument(
        "groups",
        nargs="+",
        choices=(
            "basics",
            "answer_recovery",
            "reasoning",
            "code_effort",
            "sweep",
            "bounds",
            "context",
            "extended",
            "extended_output",
            "sessions",
            "churn",
            "overlap",
            "tools",
            "formats",
            "plain_json",
        ),
    )
    args = parser.parse_args()
    run = Run(args)
    for group in args.groups:
        print("start", group, flush=True)
        getattr(run, group)()
        print("complete", group, flush=True)


if __name__ == "__main__":
    main()
