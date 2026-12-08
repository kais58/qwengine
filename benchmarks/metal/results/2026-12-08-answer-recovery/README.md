# Recovering visible answers on the 64 GB M4 Max

Measured 8 December 2026 with the same Qwen4-35B-A3B 4-bit checkpoint, MLX-LM revision, GPU-resident PLE and greedy settings as the [initial M4 Max benchmarks](../2026-12-08-m4-max/). The serial tests repeated the exact JSON, code and essay prompts at high reasoning effort. The worker allowed one quarter of each completion for reasoning, capped at 2,048 tokens.

## High-effort requests

| Task | Total limit | Previous answer tokens ≈ | New reasoning tokens ≈ | New answer tokens ≈ | First visible answer (s) | Finish | Output check |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| json | 384 | 0 | 96 | 287 | 2.60 | length | Partial array |
| code | 384 | 0 | 96 | 287 | 1.27 | length | Partial source |
| prose | 384 | 0 | 96 | 287 | 1.27 | length | 2 paragraphs of ≥20 words |
| code | 2,048 | 0 | 512 | 1,535 | 6.20 | length | Partial source |
| prose | 2,048 | 0 | 512 | 1,535 | 6.38 | length | 7 paragraphs of ≥20 words |
| json | 8,192 | 2,405 | 1,126 | 2,405 | 13.90 | stop | 80 records, Markdown fenced |
| code | 8,192 | 0 | 2,048 | 6,143 | 25.07 | length | Python parses, 35 test definitions |
| prose | 8,192 | 0 | 2,045 | 1,889 | 25.16 | stop | 8 paragraphs of ≥20 words |
| code | 16,384 | 0 | 2,048 | 6,546 | 25.16 | stop | Python parses, 35 test definitions |
| prose | 16,384 | 0 | 2,045 | 1,889 | 25.19 | stop | 8 paragraphs of ≥20 words |

Token counts in the reasoning and answer columns come from separately re-tokenizing their stream fields. First visible answer is the time from submission to the first non-whitespace content. The table records one run per prompt and limit. A length-limited response can end during an explanation even when the enclosed source files are complete.

## Checking the code

At 8,192 total tokens the response contained two closed Python blocks, the cache implementation and its unittest module. With the supplied module name, all 35 generated tests passed locally on Python 3.14.7 with filesystem writes and network access denied. The response reached its token limit in a Markdown table after both source files. At the 16,384-token limit, the model returned the byte-identical implementation and test module, added usage guidance, then stopped naturally at 8,596 total completion tokens. This checks the model’s own examples, including expiration and thread safety. It provides no independent guarantee of correctness.

## Per-request controls

The batched worker also received concurrent streaming and non-streaming requests with different budgets. All three nonnegative overrides produced visible text. Negative and boolean values returned HTTP 400. [Override measurements](overrides.json)

| Requested thinking tokens | HTTP mode | Actual thinking tokens ≈ | Visible answer tokens ≈ |
| ---: | --- | ---: | ---: |
| 12 | Streaming | 12 | 147 |
| 36 | Non-streaming | 36 | 123 |
| 0 | Non-streaming | 0 | 160 |

## Four short streams during a long prefill

The earlier 1,024-token-chunk run returned stream errors on all five requests. This run set `--max-running 24 --ctx 147456` and used the new batching default of 256 prefill tokens per step. All 4 short streams had started before the long submission. Each finished its 256-token response and the 138,945-token cold prompt retrieved 3/3 values. Long-prompt first-token latency was 142.93 s. Short-stream gaps during the prefill had a p95 of 0.242 s and a maximum of 0.480 s, with 0 gaps above one second. Event timing is measured at the client.

The normal Studio service uses one decoder, a 131,072-token context and 1,024-token prefill steps. The worker needs the larger test context to admit the 139K mixed-load prompt.

The benchmark client records final answers, finish reasons and streaming times. [Reproduction commands](../../README.md) · [Summary](summary.json) · [High-effort requests](high.jsonl.gz) · [Mixed-load requests](mixed.jsonl.gz)
