# Mac Studio equivalents for the remaining DGX benchmarks

One 64 GiB M4 Max Mac Studio ran the 4-bit Qwen4-35B-A3B text checkpoint with MLX 0.32.5. The corpus test used the ordinary 131,072-token GPU-resident worker. A temporary six-request worker used the same weights and scheduler for the JSON and tool tests. All prompts were synthetic, temperature was zero, and each listed trial ran once. The checkpoint, precision and decoding engine differ from the two-Spark setup. [DGX benchmark and hardware](https://github.com/totally-tim/qwengine/blob/568aa0ff2a5ef2f657e7cb37a0e37305626577df/README.md#measured-results)

## Retrieval over 1,026,196 source tokens

The client divided one ledger into sixteen contiguous windows of 59,967–64,889 tokens at record boundaries. Every record was included. Each request extracted signed values or reported their absence. A final request received only the sixteen model answers and had to return the three labeled values in order.

| Metric | First read | Immediate window repeats |
| --- | ---: | ---: |
| Windows with correct records or correct absence | 16/16 | 16/16 |
| Correct label/value pairs in final answer | 3/3 | 3/3 |
| Invented password values across windows | 0 | 0 |
| Cached window prompt tokens | 0 / 1,027,557 | 1,027,541 / 1,027,557 |
| Median window time to first token | 46.51 s | 0.191 s |
| Final reduction | 0.86 s | 0.52 s |
| Sum of the 16 requests and final reduction | 741.18 s | 31.62 s |

Every window was repeated immediately after its first read, so the warm timings measure reuse of the most recent window. Both interleaved passes and the reductions together took 773.77 s from the first submission. Seven of the sixteen warm windows still took more than three seconds to return their first token. Chat instructions account for the difference between source tokens and prompt tokens. Some empty windows included an explanation after `NONE`; none introduced a spurious password.

This measures full-corpus extraction with sixteen independent attention windows. The DGX attended to 1,026,196 tokens in one request and reported 6,367 tok/s cold prefill. The Studio's ordinary endpoint rejected that request length. Its largest previously measured single prompt was 271,179 tokens on the extended profile. [Studio single-context results](../2026-12-08-m4-max/#long-context-retrieval)

## Constrained JSON

The experimental route applied the upstream C++ token mask to MLX logits during answer generation. Each request got its own matcher. High-effort requests could reason before the JSON mask took effect. The client parsed the final answer and checked it with the independent Python `jsonschema` Draft 2020-12 validator.

| Check | Studio result |
| --- | ---: |
| Format requests returning HTTP 200 and stopping naturally | 26/26 |
| Outputs independently passing their original schema | 25/26 |
| Malformed or unsatisfiable controls returning schema-specific HTTP 400 | 5/5 |
| Exact semantic answers with reasoning off | 12/13 |
| Exact semantic answers with reasoning high | 12/13 |
| Previous prompt-only run on the same 13 tasks | 9/13 |

The one failing shape is upstream’s `allOf` fixture. Its first branch requires `id`. Its second branch permits only `name` and forbids additional properties, including `id`. The upstream matcher accepted `{"id":1,"name":"Alice"}`; the independent validator rejected it. A separate control that declared `id` in the second branch passed. Another control asked for `false` while requiring the constant `true`; the decoder returned `true`.

Median time to first token was 0.132 s across the 26 shape requests. The client estimated 82.7–161.4 tok/s, median 91.1, for the 24 responses with at least two nonempty stream events. The two very short responses provided no interval to time. These are stream-based estimates on short outputs. The DGX report gives 151–408 tok/s and reports 26/26 formats and 13/13 semantic checks; its exact HTTP prompts were unavailable. The Studio suite combines the 22 upstream C++ fixture cases with four additional shapes.

The only semantic miss at either effort was the newline task. Both answers were valid JSON strings with the wrong content. In a separate repeat we clarified that the literal words were “first” and “second,” with exactly one U+000A between them. With the string schema, both efforts then returned the exact value. With the revised wording alone, reasoning off passed and high returned a one-element array. The main 12/13 scores retain the original prompt.

## Tool selection at six concurrent clients

Each wave alternated weather and local-time requests for six distinct cities and offered both functions. Success required a `tool_calls` finish, exactly one function call, the expected name and the exact city argument. Each wave ran once.

| Request | Exactly correct | Wave wall time |
| --- | ---: | ---: |
| Experimental route, `tool_choice: required` | 6/6 | 2.37 s |
| Experimental route, named `tool_choice` | 6/6 | 2.28 s |
| Ordinary route, automatic choice on the required-test prompts | 6/6 | 2.19 s |
| Ordinary route, automatic choice on the named-test prompts | 6/6 | 2.19 s |

The experimental route masks the opening tokens through a declared function name. The model generates the arguments and the ordinary MLX parser emits the call. A conflicting prompt requested local time for Paris while the API selected weather. The response called `get_weather` with exactly `{"city":"Paris"}`. An undeclared named choice returned HTTP 400. These controls distinguish honoring the API selection from following a prompt. The earlier one-function automatic-tool suite returned 5/6 at six clients, on a different set of prompts.

The ordinary Studio endpoint retains its existing API. The additional schema and forced-tool routes are available when launching the opt-in benchmark server.

## Reproduction and data

The scoring input contains 123 HTTP responses and one ledger manifest. The raw rows include finish reasons, usage, timing and synthetic outputs. [Run instructions](../../README.md#missing-dgx-workloads-on-the-studio) · [Machine-readable scores](summary.json) · [Ledger](corpus.jsonl.gz) · [Constrained JSON](structured.jsonl.gz) · [Forced tools](forced.jsonl.gz) · [Automatic tools](tools.jsonl.gz) · [Reworded task, ordinary route](newline.jsonl.gz) · [Reworded task, constrained route](newline-constrained.jsonl.gz)
