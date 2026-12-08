# Single-stream Qwen4 generation on the M4 Max

Median generation speed rose from **83.1 to 102.4 tokens/s (+23.2%)** over 18 streamed 384-token replies. Median time for the whole request fell from 4.72 to 3.86 seconds. All 25 paired requests matched in answer text, streamed reasoning digest, completion length and finish reason.

Measured on 8 December 2026 on a 64 GB Mac Studio with a 40-core M4 Max GPU, MLX 0.32.5 and MLX-LM revision `7b35ab571`. Both builds used the same `mlx-community/Qwen4-35B-A3B-4bit-text` checkpoint at `a273992`, GPU-resident PLE, a 131,072-token context, a 4 GiB prompt cache and one active decoder. A second model remained resident. The baseline was [`1709fca`](https://github.com/kais58/qwengine/commit/1709fca). The optimized server used [`50fd0fb`](https://github.com/kais58/qwengine/commit/50fd0fb).

## Short prompts

Each cell is median tokens/s over three requests at temperature zero. Each build started with a fresh worker and one 24-token benchmark warmup. The final measurements came from the installed service through its ordinary launch configuration. The rate is (completion tokens − 1) divided by the time from first to last nonempty streamed event over loopback. Reasoning tokens count toward generated tokens. The whole-request measurement above also includes time to first token and stream completion.

| Prompt | Reasoning off, before → after | High reasoning, before → after |
| --- | ---: | ---: |
| Code | 83.1 → 102.4 | 83.5 → 102.5 |
| Prose | 83.2 → 102.4 | 82.8 → 102.2 |
| JSON | 83.1 → 102.0 | 83.7 → 102.4 |

## Generation after long prompts

Each ledger ran once from an empty matching prefix and once immediately afterward. Each reply used 128 generated tokens, and recovered all three requested values in both builds. The cache reused all but the last prompt token on each warm repeat in both builds. First-token time includes preparing or restoring the prefix. These six pairs give one observation per condition.

| Prompt tokens | Cold decode, tok/s | Warm decode, tok/s | Cold first token, s | Warm first token, s |
| ---: | ---: | ---: | ---: | ---: |
| 4,097 | 71.4 → 91.1 | 73.5 → 91.4 | 3.05 → 2.63 | 0.13 → 0.14 |
| 32,011 | 69.9 → 81.0 | 70.9 → 81.3 | 20.35 → 20.34 | 0.10 → 0.11 |
| 127,869 | 61.4 → 59.6 | 63.9 → 63.5 | 92.24 → 91.83 | 12.64 → 13.24 |

A prototype used the larger command buffers at every context length. It produced 102.0 tokens/s on the 18 short requests. At 128K, cold and warm generation measured 44.2 and 67.5 tokens/s. A separate installed-service repeat produced 48.9 and 50.2 tokens/s. One cold reply included a 875 ms gap between streamed events. These results led to using the original Metal settings above 32,768 active tokens. [Prototype revision](https://github.com/kais58/qwengine/commit/c4348ea) · [All-lengths trial](all-lengths.jsonl.gz) · [Independent repeat](all-lengths-repeat.jsonl.gz)

The 128K warm first-token measurement varied substantially between runs on this shared 64 GB machine. Two runs with the default Metal settings took 12.64 s and 54.57 s while reporting the same cached token count. A single pair at that length gives only a single observation of cache latency. [Default-settings repeat](default-settings-repeat.jsonl.gz)

## Why the change is limited to Metal scheduling

A first integration run produced 81.8 tokens/s. The model loader had already populated MLX’s runtime settings with the Max GPU defaults, and the server treated them as user overrides. The optimized build recognizes the warmed device defaults and honors explicit launch settings.

The Max GPU defaults in MLX 0.32.5 allow 50 operations and 50 MiB of accumulated buffer work before submitting a Metal command buffer. The server raises those thresholds to 600 and 1,024 MiB when the active prompt plus generated tokens fit within 32,768 tokens on the tested GPU profile. Above that length it uses native MLX scheduling, including when a reply crosses the boundary mid-generation. Grouping more operations per submission reduces overhead between tokens. The MiB value controls submission timing. Prefill uses the normal MLX settings. Explicit environment overrides take precedence. [MLX Metal thresholds](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/device.cpp#L695-L715)

| Exploratory configuration | Output tokens per request | Median tok/s |
| --- | ---: | ---: |
| Stock MLX settings, two three-prompt runs | 192 | 84.30 / 83.55 |
| Compiled recurrent and output steps, stock Metal settings | 192 | 95.01 |
| Compiled steps, 150 operations / 256 MiB during decode, two six-prompt runs | 384 | 102.55 / 101.93 |
| Original graph, 150 operations / 256 MiB during decode | 384 | 99.55 |
| Original graph, 300 operations / 512 MiB during decode | 384 | 100.82 |
| Original graph, 600 operations / 1,024 MiB during decode | 384 | 102.22 |

These short screening runs guided configuration selection. The 18-request paired benchmark above tests the chosen settings through the regular server entry point.

The original graph with tuned scheduling matched the more complex compiled prototype in the six-prompt tests. Packing pairs of quantized dense projections changed two of three greedy answers, reproduced in a second pass. The shipped change preserves the original projection operations, weights and sampler.

[Before measurements](before.jsonl.gz) · [After measurements](after.jsonl.gz) · [Paired scores](summary.json) · [Reproduction commands](../../README.md#measuring-single-stream-generation)
