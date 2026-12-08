"""Compare two complete runs of the decode and decode_context workloads."""

import argparse
import gzip
import json
import statistics
from pathlib import Path

from summarize import cached, tps, ttft


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    cases = {row["case"]: row for row in rows}
    expected = (
        {"decode/warmup"}
        | {
            f"decode/{kind}/{effort}/{i}"
            for kind in ("code", "prose", "json")
            for effort in ("off", "high")
            for i in range(3)
        }
        | {
            f"decode/context/{size}/{phase}"
            for size in (4096, 32010, 127868)
            for phase in ("cold", "warm")
        }
    )
    if len(cases) != len(rows) or set(cases) != expected:
        raise ValueError(f"{path} contains duplicate, missing or unexpected cases")
    for name, row in cases.items():
        if row.get("status") != 200 or row.get("error") or not row.get("events"):
            raise ValueError(f"{path}: {name} did not finish successfully")
        if not name.startswith("decode/context/") and name != "decode/warmup":
            if row["usage"]["completion_tokens"] != 384:
                raise ValueError(f"{path}: {name} did not generate 384 tokens")
    return cases


def measurement(before, after, metric):
    old = statistics.median(map(metric, before))
    new = statistics.median(map(metric, after))
    return {
        "before": round(old, 3),
        "after": round(new, 3),
        "change_pct": round(100 * (new / old - 1), 2),
    }


def compare(before, after):
    different = []
    for name, a in before.items():
        b = after[name]
        if (
            a["text"],
            a["reasoning_sha256"],
            a["finish"],
            a["usage"]["completion_tokens"],
        ) != (
            b["text"],
            b["reasoning_sha256"],
            b["finish"],
            b["usage"]["completion_tokens"],
        ):
            different.append(name)
    short = [
        name
        for name in before
        if name != "decode/warmup" and not name.startswith("decode/context/")
    ]
    old_short = [before[k] for k in short]
    new_short = [after[k] for k in short]
    result = {
        "short_requests": len(short),
        "short_median_decode_tps": measurement(old_short, new_short, tps),
        "short_median_request_s": measurement(
            old_short, new_short, lambda row: row["end"] - row["start"]
        ),
        "output_differences": different,
        "by_prompt": {},
        "context": {},
    }
    for kind in ("code", "prose", "json"):
        for effort in ("off", "high"):
            keys = [f"decode/{kind}/{effort}/{i}" for i in range(3)]
            result["by_prompt"][f"{kind}/{effort}"] = measurement(
                [before[k] for k in keys], [after[k] for k in keys], tps
            )
    for size in (4096, 32010, 127868):
        for phase in ("cold", "warm"):
            name = f"decode/context/{size}/{phase}"
            a, b = before[name], after[name]
            if a["usage"]["prompt_tokens"] != b["usage"]["prompt_tokens"]:
                raise ValueError(f"Prompt token counts differ for {name}")
            result["context"][f"{size}/{phase}"] = {
                "prompt_tokens": a["usage"]["prompt_tokens"],
                "cached_before_after": [cached(a), cached(b)],
                "decode_tps": measurement([a], [b], tps),
                "first_token_s": measurement([a], [b], ttft),
                "retrieved_before_after": [sum(a["hits"]), sum(b["hits"])],
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(read(args.before), read(args.after)), indent=2))
