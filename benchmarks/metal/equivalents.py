"""Application-level counterparts to DGX workloads on the ordinary MLX endpoint."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from fixtures import INVALID_SCHEMAS, SEMANTIC_CASES, format_schemas
from suite import Run, msg


def corpus(run):
    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(Path(run.args.tokenizer))
    run.tokenizer = tokenizer
    target = 1_026_196
    question = "List the signed values."
    messages, keys = run.ledger(target, 94071, question)
    source = messages[0]["content"].removesuffix("\n" + question)
    # Match the published source size, independent of per-window chat framing.
    size = len(tokenizer.encode(source, add_special_tokens=False))
    if size > target:
        raise ValueError("Source unexpectedly exceeds the target length")
    source += " ok" * (target - size)
    assert len(tokenizer.encode(source, add_special_tokens=False)) == target
    records = source.splitlines(keepends=True)
    windows = [
        "".join(records[len(records) * i // 16 : len(records) * (i + 1) // 16])
        for i in range(16)
    ]
    assert "".join(windows) == source
    assert all(sum(k in w for w in windows) == 1 for k in keys)
    phases = {"cold": [], "repeat": []}
    window_sizes = []
    for i, window in enumerate(windows):
        prompt = msg(
            "Read this section of a shipping ledger. Extract every record labeled "
            "'Signed ALPHA password:', 'Signed BRAVO password:' or 'Signed CHARLIE password:'. "
            "Return each label and its exact value, or NONE if there is no signed record.\n\n"
            + window
            + "\nEnd of section. Give only the extracted records or NONE."
        )
        window_sizes.append(len(tokenizer.encode(window, add_special_tokens=False)))
        for phase, answers in phases.items():
            row = run.chat(f"corpus/{phase}/{i}", prompt, 96)
            if "error" in row:
                raise RuntimeError(f"Window {phase}/{i} failed: {row['error']}")
            answers.append(row["text"])
        print(f"Window {i + 1}/{len(windows)} complete", flush=True)
    for phase, answers in phases.items():
        evidence = "\n".join(
            f"Section {i + 1}: {answer}" for i, answer in enumerate(answers)
        )
        prompt = msg(
            "Extract the three signed passwords from these section reports. "
            "Return ALPHA, BRAVO, CHARLIE with their values, in that order.\n"
            + evidence
        )
        run.chat(f"corpus/{phase}/reduce", prompt, 128, expected=keys)
    run.save(
        {
            "case": "corpus/manifest",
            "source_tokens": target,
            "window_input_tokens": window_sizes,
            "expected_by_window": [[k for k in keys if k in w] for w in windows],
            "expected": keys,
        }
    )


def response_format(schema):
    if schema is None:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {"name": "trial", "strict": True, "schema": schema},
    }


def value_shape(value):
    """Supply field names and types only, leaving all answer values to the model."""
    if isinstance(value, dict):
        return {
            "type": "object",
            "properties": {k: value_shape(v) for k, v in value.items()},
            "required": list(value),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        return {"type": "array", "items": value_shape(value[0])}
    types = {
        str: "string",
        bool: "boolean",
        int: "integer",
        type(None): ["string", "null"],
    }
    return {"type": types[type(value)]}


def structured(run):
    shapes = [None, *format_schemas()]
    for i, schema in enumerate(shapes):
        prompt = "Generate one small, concrete JSON example. Use short strings and compact JSON."
        if schema is not None:
            prompt += " It must match this schema: " + json.dumps(
                schema, separators=(",", ":")
            )
        else:
            prompt += " Use a JSON object with a city field."
        run.chat(
            f"schema/shape/{i}",
            msg(prompt),
            256,
            response_format=response_format(schema),
        )
    for i, schema in enumerate(INVALID_SCHEMAS):
        run.chat(
            f"schema/invalid/{i}",
            msg("Produce JSON."),
            64,
            response_format=response_format(schema),
        )
    for effort in ("off", "high"):
        for i, (task, target) in enumerate(SEMANTIC_CASES):
            run.chat(
                f"schema/semantic/{effort}/{i}",
                msg(task + " Output only raw JSON, without Markdown."),
                128,
                effort=effort,
                json_target=target,
                response_format=response_format(value_shape(target)),
            )
    # Positive control for the unsatisfiable upstream allOf: declare id in the closed branch too.
    corrected = deepcopy(shapes[15])
    corrected["allOf"][1]["properties"]["id"] = {"type": "integer"}
    run.chat(
        "schema/control/allOf",
        msg("Return an object with id 1 and name ok."),
        96,
        json_target={"id": 1, "name": "ok"},
        response_format=response_format(corrected),
    )
    run.chat(
        "schema/control/conflict",
        msg("Return the JSON boolean false."),
        32,
        json_target=True,
        response_format=response_format({"const": True}),
    )


CITIES = ["York", "Oslo", "Lima", "Tokyo", "Perth", "Paris"]
FUNCTIONS = {
    "get_weather": "Look up the current weather",
    "get_local_time": "Look up the current local time",
}
CITY_ARGS = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}


def tool_waves(run, forced):
    tools = [
        {
            "type": "function",
            "function": {"name": n, "description": d, "parameters": CITY_ARGS},
        }
        for n, d in FUNCTIONS.items()
    ]
    for mode in ("required", "named"):

        def invoke(label, i, barrier):
            city = CITIES[i]
            name = list(FUNCTIONS)[i % 2]
            prompt = f"{FUNCTIONS[name]} for {city}."
            if mode == "named":
                prompt += f" Select the {name} function."
            choice = (
                "required"
                if mode == "required"
                else {"type": "function", "function": {"name": name}}
            )
            return run.chat(
                label,
                msg(prompt + " Use exactly one tool, with the city as given."),
                96,
                stream=False,
                barrier=barrier,
                tools=tools,
                tool_choice=choice if forced else "auto",
            )

        run.wave(f"tools/{'forced' if forced else 'auto'}/{mode}", len(CITIES), invoke)
    if forced:
        run.chat(
            "tools/control/conflict",
            msg("Use get_local_time for Paris."),
            96,
            stream=False,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        run.chat(
            "tools/control/undeclared",
            msg("Look up Paris."),
            96,
            stream=False,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "unknown_tool"}},
        )


def newline_control(run, constrained):
    prompt = (
        'Encode these two literal words as one JSON string: the first word is "first" '
        'and the second word is "second". Put exactly one line feed (U+000A) between '
        "them. The decoded string must have 12 characters. Output only the JSON string."
    )
    options = (
        {"response_format": response_format({"type": "string"})} if constrained else {}
    )
    for effort in ("off", "high"):
        run.chat(
            f"newline-wording/{effort}",
            msg(prompt),
            128,
            effort=effort,
            json_target="first\nsecond",
            **options,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=[
            "corpus",
            "structured",
            "forced",
            "tools",
            "newline",
            "newline-constrained",
        ],
    )
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="qwen4")
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer")
    args = p.parse_args()
    if args.group == "corpus" and not args.tokenizer:
        p.error("corpus needs --tokenizer pointing to the local checkpoint")
    run = Run(args)
    if args.group == "corpus":
        corpus(run)
    elif args.group == "structured":
        structured(run)
    elif args.group.startswith("newline"):
        newline_control(run, constrained=args.group == "newline-constrained")
    else:
        tool_waves(run, forced=args.group == "forced")


if __name__ == "__main__":
    main()
