"""Score and audit a complete Studio equivalents run, including compressed logs."""

import argparse
import gzip
import json
import re
import statistics
from pathlib import Path

from jsonschema import Draft202012Validator

from equivalents import CITIES, FUNCTIONS, value_shape
from fixtures import SEMANTIC_CASES, format_schemas
from summarize import cached, hitrate, tps, ttft


def load(root, filename):
    path = root / (filename + ".jsonl")
    if path.is_file():
        stream = path.open()
    else:
        stream = gzip.open(str(path) + ".gz", "rt")
    with stream:
        rows = [json.loads(line) for line in stream]
    index = {row["case"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate case in {filename}")
    return index


def passwords(text):
    # Compare both the label and the value. Ignore Markdown emphasis.
    return [
        (k.upper(), v.lower())
        for k, v in re.findall(
            r"\b(ALPHA|BRAVO|CHARLIE)\b(?:\s+password)?\s*[:=\-]\s*([a-z]+-[a-z]+-\d+)",
            text.replace("*", "").replace("`", ""),
            re.I,
        )
    ]


def score_corpus(rows):
    if len(rows) != 35:
        raise ValueError("Expected 32 windows, two reducers and the manifest")
    manifest = rows["corpus/manifest"]
    labels = dict(zip(manifest["expected"], ("ALPHA", "BRAVO", "CHARLIE"), strict=True))
    expected = [(label, key) for key, label in labels.items()]
    result = {
        "source_tokens": manifest["source_tokens"],
        "window_tokens": manifest["window_input_tokens"],
    }
    for phase in ("cold", "repeat"):
        windows = [rows[f"corpus/{phase}/{i}"] for i in range(16)]
        reducer = rows[f"corpus/{phase}/reduce"]
        every = windows + [reducer]
        if any(r.get("finish") != "stop" for r in every):
            raise ValueError("Corpus pass failed to finish")
        net = sum(r["end"] - r["start"] for r in every)
        correct = 0
        false_values = []
        for r, keys in zip(windows, manifest["expected_by_window"], strict=True):
            pairs = [(labels[k], k) for k in keys]
            answer = r["text"]
            # Every planted or invented value has the form word-word-number.
            values = re.findall(r"\b[a-z]+-[a-z]+-\d+\b", answer.lower())
            false_values.extend(v for v in values if v not in keys)
            if sorted(passwords(answer)) == sorted(pairs) and sorted(values) == sorted(
                keys
            ):
                if keys or answer.strip().upper().startswith("NONE"):
                    correct += 1
        result[phase] = {
            "correct_windows": correct,
            "unexpected_values": false_values,
            "reducer_pairs": passwords(reducer["text"]),
            "ordered_exact_reducer": passwords(reducer["text"]) == expected
            and re.findall(r"\b[a-z]+-[a-z]+-\d+\b", reducer["text"].lower())
            == list(labels),
            "windows_prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in windows),
            "windows_cached_tokens": sum(cached(r) for r in windows),
            "windows_cache_hit_pct": hitrate(windows),
            "window_ttfts_above_3s": sum(ttft(r) > 3 for r in windows),
            "median_window_ttft_s": statistics.median(ttft(r) for r in windows),
            "reducer_s": reducer["end"] - reducer["start"],
            "summed_request_s": net,
        }
    result["combined_elapsed_s"] = (
        rows["corpus/repeat/reduce"]["end"] - rows["corpus/cold/0"]["start"]
    )
    return result


def json_value(text):
    def bad_constant(raw):
        raise ValueError(f"Invalid JSON constant {raw}")

    return json.loads(text, parse_constant=bad_constant)


def validation(row, schema):
    if row.get("status") != 200 or row.get("finish") != "stop":
        return row.get("error", row.get("finish", "missing response"))
    try:
        value = json_value(row["text"])
    except ValueError as exc:
        return str(exc)
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    return error.message if error else None


def score_schemas(rows):
    if len(rows) != 59:
        raise ValueError(
            "Expected 26 shapes, five invalids, 26 semantic cases and two controls"
        )
    shapes = [rows[f"schema/shape/{i}"] for i in range(26)]
    failures = {
        r["case"]: error
        for r, schema in zip(
            shapes, [{"type": "object"}, *format_schemas()], strict=True
        )
        if (error := validation(r, schema)) is not None
    }
    rates = [
        rate
        for r in shapes
        if r.get("finish") == "stop" and (rate := tps(r)) is not None
    ]
    result = {
        "shapes": len(shapes),
        "shape_failures": failures,
        "shape_http200": sum(r.get("status") == 200 for r in shapes),
        "shape_stopped": sum(r.get("finish") == "stop" for r in shapes),
        "shape_rate_cases": len(rates),
        "shape_median_ttft_s": statistics.median(ttft(r) for r in shapes if r["events"])
        if any(r["events"] for r in shapes)
        else None,
        "shape_decode_tps_min_median_max": [
            min(rates),
            statistics.median(rates),
            max(rates),
        ]
        if rates
        else None,
    }
    invalids = [rows[f"schema/invalid/{i}"] for i in range(5)]
    result["invalid_rejected_with_schema_400"] = sum(
        r.get("status") == 400
        and json.loads(r["error"]).get("error", {}).get("code") == "invalid_schema"
        for r in invalids
    )
    for effort in ("off", "high"):
        problems = {}
        for i, (_, target) in enumerate(SEMANTIC_CASES):
            row = rows[f"schema/semantic/{effort}/{i}"]
            error = validation(row, value_shape(target))
            if error or not row.get("json_match"):
                problems[str(i)] = error or "Wrong value"
        result["semantic_" + effort] = {
            "total": len(SEMANTIC_CASES),
            "failures": problems,
        }
    result["controls"] = {
        name: rows["schema/control/" + name].get("json_match") is True
        and rows["schema/control/" + name].get("finish") == "stop"
        for name in ("allOf", "conflict")
    }
    return result


def correct_call(row, name, city):
    try:
        calls = row["tool_calls"]
        fn = calls[0]["function"]
        args = json_value(fn["arguments"])
        return (
            row["status"] == 200
            and row["finish"] == "tool_calls"
            and len(calls) == 1
            and calls[0]["type"] == "function"
            and fn["name"] == name
            and args == {"city": city}
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return False


def score_tools(rows, mode):
    if len(rows) != (14 if mode == "forced" else 12):
        raise ValueError("Incomplete tool trial")
    result = {}
    for choice in ("required", "named"):
        cases = [rows[f"tools/{mode}/{choice}/{i}"] for i in range(6)]
        result[choice] = {
            "clients": len(cases),
            "correct_calls": sum(
                correct_call(r, list(FUNCTIONS)[i % 2], CITIES[i])
                for i, r in enumerate(cases)
            ),
            "wall_s": max(r["end"] for r in cases) - min(r["start"] for r in cases),
        }
    if mode == "forced":
        result["contradictory_prompt_obeyed_choice"] = correct_call(
            rows["tools/control/conflict"], "get_weather", "Paris"
        )
        result["undeclared_rejected_400"] = (
            rows["tools/control/undeclared"].get("status") == 400
        )
    return result


def score_newline(rows):
    if len(rows) != 2:
        raise ValueError("Expected both reasoning settings for the wording control")
    return {
        effort: rows[f"newline-wording/{effort}"].get("json_match") is True
        and rows[f"newline-wording/{effort}"].get("finish") == "stop"
        for effort in ("off", "high")
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    root = p.parse_args().directory
    print(
        json.dumps(
            {
                "corpus": score_corpus(load(root, "corpus")),
                "schema": score_schemas(load(root, "structured")),
                "forced_tools": score_tools(load(root, "forced"), "forced"),
                "automatic_tools": score_tools(load(root, "tools"), "auto"),
                "reworded_plain": score_newline(load(root, "newline")),
                "reworded_constrained": score_newline(
                    load(root, "newline-constrained")
                ),
            },
            indent=2,
        )
    )
