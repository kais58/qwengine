"""Summarize raw suite JSONL files (plain or gzip). No third-party dependencies."""

import argparse
import ast
import gzip
import json
import math
import re
from pathlib import Path
from statistics import median


def pct(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1] if values else None


def ttft(r):
    return r["events"][0] - r["start"]


def tps(r):
    ts = r["events"]
    return (
        (r["usage"]["completion_tokens"] - 1) / (ts[-1] - ts[0])
        if len(ts) > 1
        else None
    )


def cached(r):
    return r["usage"]["prompt_tokens_details"]["cached_tokens"]


def hitrate(rs):
    return (
        100 * sum(cached(r) for r in rs) / sum(r["usage"]["prompt_tokens"] for r in rs)
    )


def has_all_records(text):
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return (
        isinstance(value, list)
        and len(value) == 80
        and all(
            isinstance(obj, dict)
            and {"id", "city", "temperature", "condition"} <= obj.keys()
            for obj in value
        )
        and len({str(obj["id"]) for obj in value}) == 80
    )


def budget_check(kind, text):
    if kind == "json":
        fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text.strip(), re.S)
        return {
            "valid_array_of_80": has_all_records(text),
            "valid_after_removing_fence": bool(fenced and has_all_records(fenced[1])),
        }
    if kind == "code":
        if not text.strip():
            return {"syntax_ok": False}
        blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, re.S) or [text]
        try:
            tree = ast.parse("\n".join(blocks))
        except SyntaxError:
            return {"syntax_ok": False}
        return {
            "syntax_ok": True,
            "test_functions": sum(
                isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name.startswith("test")
                for n in ast.walk(tree)
            ),
        }
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if len(p.split()) >= 20]
    return {"prose_paragraphs_20plus_words": len(paras)}


def summarize(rows):
    by_case = {r["case"]: r for r in rows}
    assert len(by_case) == len(rows), "duplicate cases in the same profile"

    def subset(prefix):
        return [r for r in rows if r["case"].startswith(prefix)]

    out = {
        "requests": len(rows),
        "errors": {r["case"]: r.get("error") for r in rows if "error" in r},
    }

    def success(r):
        return not r.get("error") and r.get("status") == 200

    if subset("single/"):
        out["single"] = {
            r["case"]: {
                "decode": tps(r),
                "ttft": ttft(r),
                "tokens": r["usage"]["completion_tokens"],
                "final_chars": len(r["text"]),
                "finish": r["finish"],
            }
            for r in subset("single/")
            if success(r)
        }
    for c in [1, 2, 4, 8, 16, 24]:
        rs = subset(f"wave/{c}/")
        if not rs:
            continue
        ok = [r for r in rs if success(r) and len(r["events"]) > 1]
        out.setdefault("wave", {})[c] = {"completed": len(ok), "submitted": len(rs)}
        if ok:
            wall = max(r["end"] for r in rs) - min(r["start"] for r in rs)
            out["wave"][c].update(
                aggregate=sum(r["usage"]["completion_tokens"] for r in ok) / wall,
                per_stream=median(tps(r) for r in ok),
                p95_ttft=pct([ttft(r) for r in ok], 0.95),
            )
    if subset("context/"):
        out["context"] = {}
        for r in subset("context/"):
            if not success(r):
                continue
            u = r["usage"]
            out["context"][r["case"]] = {
                "prompt": u["prompt_tokens"],
                "cached": cached(r),
                "hits": sum(r["hits"]),
                "ttft": ttft(r),
                "decode": tps(r),
                "client_prefill": (u["prompt_tokens"] - cached(r)) / ttft(r),
            }
    for group in ["sessions", "churn"]:
        rs = [r for r in subset(group + "/return/") if success(r)]
        if rs:
            out[group] = {
                "returns": len(rs),
                "hit_pct": hitrate(rs),
                "median_ttft": median(ttft(r) for r in rs),
                "hit_pct_each": [hitrate([r]) for r in rs],
                "correct_returns": sum(all(r["hits"]) for r in rs),
                "correct_prime": sum(
                    success(r) and all(r["hits"]) for r in subset(group + "/prime/")
                ),
            }
    if subset("churn/scan/"):
        out["scans"] = [
            {
                "prompt": r["usage"]["prompt_tokens"],
                "cached": cached(r),
                "ttft": ttft(r),
                "hits": sum(r["hits"]),
            }
            for r in subset("churn/scan/")
            if success(r)
        ]
    if "fair/long" in by_case:
        long = by_case["fair/long"]
        attempted = subset("fair/short/")
        shorts = [r for r in attempted if success(r)]
        out["mixed_status"] = {
            "long_completed": success(long),
            "shorts_completed": len(shorts),
            "shorts_submitted": len(attempted),
            "short_output_events": [len(r["events"]) for r in attempted],
            "already_streaming": sum(
                bool(r["events"]) and r["events"][0] <= long["start"] < r["events"][-1]
                for r in attempted
            ),
            "long_wall": long["end"] - long["start"],
        }
        if success(long):
            # Include gaps that straddle the start/end of long prompt processing.
            gaps = [
                b - a
                for r in shorts
                for a, b in zip(r["events"], r["events"][1:])
                if b >= long["start"] and a <= long["events"][0]
            ]
            all_gaps = [
                b - a for r in shorts for a, b in zip(r["events"], r["events"][1:])
            ]
            out["mixed"] = {
                "long_prompt": long["usage"]["prompt_tokens"],
                "long_cached": cached(long),
                "long_ttft": ttft(long),
                "long_hits": sum(long["hits"]),
                "streams": len(shorts),
                "tokens": [r["usage"]["completion_tokens"] for r in shorts],
                "already_streaming": sum(
                    r["events"][0] <= long["start"] < r["events"][-1] for r in shorts
                ),
                "gaps_overlapping_long": len(gaps),
                "overlap_p95": pct(gaps, 0.95),
                "overlap_max": max(gaps, default=None),
                "overlap_over_1s": sum(x > 1 for x in gaps),
                "all_p95_gap": pct(all_gaps, 0.95),
            }
    if subset("tools/"):
        out["tools"] = {}
        cities = ["York", "Oslo", "Lima", "Tokyo", "Perth", "Paris"]
        for count in (1, 2, 4, 6):
            rs = subset(f"tools/{count}/")

            def correct(r):
                calls = r.get("tool_calls", [])
                if len(calls) != 1 or calls[0]["function"]["name"] != "get_weather":
                    return False
                try:
                    return json.loads(calls[0]["function"]["arguments"]) == {
                        "city": cities[int(r["case"].split("/")[-1])]
                    }
                except (TypeError, ValueError):
                    return False

            out["tools"][count] = {
                "correct": sum(correct(r) for r in rs),
                "total": len(rs),
                "cold": sum(success(r) and cached(r) == 0 for r in rs),
            }
    if subset("plain-json/"):
        rs = subset("plain-json/")
        out["plain_json"] = {
            "exact": sum(success(r) and r["json_match"] for r in rs),
            "total": len(rs),
            "failed": [r["case"] for r in rs if not success(r) or not r["json_match"]],
        }
    if subset("format/"):
        out["response_format"] = {
            kind: {
                "submitted": len(subset(f"format/{kind}/")),
                "http_200": sum(success(r) for r in subset(f"format/{kind}/")),
                "http_400": sum(
                    r.get("status") == 400 for r in subset(f"format/{kind}/")
                ),
            }
            for kind in ("valid", "invalid")
        }
    for prefix, key in (("budget/", "budgets"), ("effort/", "code_effort")):
        rs = subset(prefix)
        if not rs:
            continue
        out[key] = [
            {
                "case": r["case"],
                "finish": r.get("finish"),
                "tokens": r.get("usage", {}).get("completion_tokens"),
                "reasoning": r["reasoning_tokens_reencoded"],
                "answer": r["answer_tokens_reencoded"],
                "time_to_answer": None
                if "first_answer" not in r
                else r["first_answer"] - r["start"],
                "wall": r["end"] - r["start"],
                "check": budget_check(r["case"].split("/")[1], r["text"]),
            }
            for r in rs
        ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    data = {}
    for path in args.files:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as fd:
            data[path.name.split(".")[0]] = summarize([json.loads(line) for line in fd])
    print(json.dumps(data, indent=2, allow_nan=False))
