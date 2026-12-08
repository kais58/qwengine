# Qwen4-35B-A3B on a 64 GB M4 Max Mac Studio

Measured 8 December 2026 on one 40-core Apple GPU, macOS 27.2.1, Python 3.12.14, MLX 0.32.5, MLX-LM at `7b35ab571`, and the Metal port at `ce5961c`. The checkpoint is `mlx-community/Qwen4-35B-A3B-4bit-text` revision `a273992`. Another model service shared the Studio. The client sent greedy requests over loopback directly to the Metal worker.

The comparison uses the published two-DGX-Spark qwengine numbers. The Spark run used two 128 GB GB10 machines, tensor parallelism, NVFP4 weights and DFlash2. We recreated the workload descriptions with synthetic prompts and one run per case or wave. Prompt text, tokenization, precision, draft decoding and memory capacity differ. [Upstream measurements and SGLang baseline](https://github.com/totally-tim/qwengine/blob/568aa0ff2a5ef2f657e7cb37a0e37305626577df/README.md#measured-results)

The default prefill step was 1,024 tokens. The mixed-load retry used 256. The main tests used eight cache entries. The normal profile used GPU-resident PLE, one active decoder, a 131,072-token context and a 4 GiB prompt cache. The batched trial allowed 24 active decoders and 147,456 total tokens. The extended trial used memory-mapped PLE, one active decoder, a 278,528-token context and an 8 GiB prompt cache.

The fixed 384-token tests characterize decode throughput. Responsiveness with high reasoning effort is measured by time to the first visible answer in the next section. The reasoning study preserves the answer and each token count but omits reasoning text.

## Single stream at 384 completion tokens

| Prompt | Effort | Studio decode tok/s | DGX decode tok/s | Studio first token (s) | Studio answer characters |
| --- | --- | --- | --- | --- | --- |
| json | off | 81.9 | 335.5 | 0.298 | 991 |
| code | off | 83.2 | 160.4 | 0.103 | 1654 |
| prose | off | 83.3 | 121.6 | 0.122 | 1850 |
| json | high | 82.8 | 176.6 | 0.110 | 0 |
| code | high | 82.6 | 166.1 | 0.105 | 0 |
| prose | high | 83.6 | 148.2 | 0.104 | 0 |
| Mean |  | 82.9 | 184.7 | — | — |

All six Studio runs reached the 384-token limit. Each high-effort run spent the entire allowance before emitting visible answer text. These rates describe decoding speed, including reasoning.

## Reasoning allowance and usable answers

The same prompts ran at high effort with successively larger total completion limits. The budget sweep stopped at the first natural completion or at the 16,384-token ceiling. The API's `max_tokens` (or `max_completion_tokens`) covers reasoning and the visible answer together. Reasoning and answer token counts below are estimates from separately re-tokenizing the two stream fields. The completion count is authoritative server usage. The prose budget trials used a fresh client process after a connection interruption. Each row is timed independently.

| Task | Total allowance | Finish | Generated | Reasoning ≈ | Answer ≈ | First answer (s) | Total (s) | Output check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| json | 2,048 | length | 2,048 | 1,126 | 921 | 14.8 | 26.5 | Incomplete or invalid array |
| json | 8,192 | stop | 3,533 | 1,126 | 2,405 | 15.4 | 47.5 | 80 records inside Markdown fences |
| code | 2,048 | length | 2,048 | 2,048 | 0 | — | 25.8 | No parseable code |
| code | 8,192 | length | 8,192 | 8,192 | 0 | — | 110.1 | No parseable code |
| code | 16,384 | length | 16,384 | 16,384 | 0 | — | 224.7 | No parseable code |
| prose | 2,048 | length | 2,048 | 2,045 | 0 | — | 25.7 | 0 paragraphs ≥20 words |
| prose | 8,192 | length | 8,192 | 8,189 | 0 | — | 110.8 | 0 paragraphs ≥20 words |
| prose | 16,384 | length | 16,384 | 16,381 | 0 | — | 221.6 | 0 paragraphs ≥20 words |

The code check parses Python and counts test definitions. It does not run model-generated code. The essay check counts paragraphs of at least 20 words. Neither is a correctness or factuality score.

The same coding request also ran with an 8,192-token allowance at lower effort on the 24-entry serial profile.

| Code effort | Finish | Generated | Reasoning ≈ | Answer ≈ | First answer (s) | Total (s) | Parsed test functions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off | stop | 8172 | 0 | 8171 | 0.2 | 107.3 | 43 |
| low | length | 8192 | 4990 | 3200 | 64.5 | 107.5 | Syntax check failed |

For this coding workload, use reasoning off and allow 8,192 total completion tokens. Low effort spent about 4,990 tokens thinking and truncated the code. High effort exhausted 16,384 tokens before the first visible answer. For the JSON workload, the 8,192-token high-effort ceiling left enough room for all 80 records. These settings were tested at temperature zero.

## Concurrent 256-token code requests

| Clients | Studio serial aggregate tok/s | Studio batched aggregate tok/s | DGX aggregate tok/s | Studio serial median tok/s per stream | Studio batched median tok/s per stream | DGX median tok/s per stream |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 81.7 | 81.5 | 176.5 | 84.1 | 83.9 | 185.4 |
| 2 | 82.9 | 136.3 | 241.0 | 83.5 | 69.2 | 138.5 |
| 4 | 82.4 | 211.1 | 341.0 | 83.1 | 53.2 | 90.7 |
| 8 | 82.6 | 334.2 | 458.9 | 83.2 | 42.6 | 60.2 |
| 16 | 82.4 | 448.5 | 699.7 | 83.1 | 28.4 | 49.8 |
| 24 | 82.6 | 454.9 | 917.9 | 83.3 | 19.2 | 41.9 |

| Clients | Studio serial p95 TTFT (s) | Studio batched p95 TTFT (s) | DGX p95 TTFT (s) | Studio batched completed |
| --- | --- | --- | --- | --- |
| 1 | 0.101 | 0.104 | 0.061 | 1/1 |
| 2 | 3.125 | 0.071 | 0.115 | 2/2 |
| 4 | 9.330 | 0.056 | 0.091 | 4/4 |
| 8 | 21.696 | 0.140 | 0.187 | 8/8 |
| 16 | 46.629 | 0.148 | 0.215 | 16/16 |
| 24 | 68.172 | 0.200 | 0.279 | 24/24 |

Each wave synchronized request submission. Aggregate throughput divides all completed tokens by wave wall time and includes queueing and prefill. Per-stream decode uses the first and last nonempty stream events. TTFT includes queueing. The 55 serial requests all completed.

## Long-context retrieval

| PLE | Studio prompt tokens | Cold TTFT (s) | Effective cold prefill tok/s | Warm TTFT (s) | Warm decode tok/s | Warm cached tokens | Needles cold, warm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPU | 32,011 | 20.67 | 1,548 | 0.093 | 69.6 | 32,010 | 3/3, 3/3 |
| GPU | 127,869 | 93.46 | 1,368 | 12.594 | 63.7 | 127,868 | 3/3, 3/3 |
| mmap | 271,180 | 227.49 | 1,192 | 57.356 | 54.8 | 271,179 | 1/3, 1/3 |

With the same 271,180-token prompt and 1,024 tokens available for its answer, the Studio found 3/3 values. It used 758 completion tokens (`stop`), reported 0 cached prompt tokens and reached first output in 221.62 s. The 128-token run had spent part of its answer restating the instructions.

Each full prompt put three distinct values near its beginning, middle and end. Each warm run repeated the same prompt. Effective prefill divides uncached input tokens by client TTFT, which also includes dispatch and first decode. At 127,869 tokens almost the entire prefix was cached, yet the first output on the repeat took 12.59 s. This run does not isolate the cause.

The published DGX cold prefill rates were 7,482, 8,129 and 6,992 tok/s at 32K, 128K and 271K respectively. DGX warm TTFT was 0.085, 0.091 and 0.292 s. Warm decode was 193.3 tok/s at 32K and 151.6 tok/s at 128K. The DGX 271K test found three of three needles. On the ordinary Studio endpoint the 138,944-, 271,179- and 1,026,196-token boundary requests all returned HTTP 400 with `context_length_exceeded`. The Studio 1M result is an admission check only. At this model’s BF16 cache layout, ten attention layers each store two 256-wide KV heads and a 128-wide indexer key/value pair, about 24.5 GiB of state for 1,026,196 tokens before weights, snapshots, temporary buffers and the other service. Retaining one such prefix while decoding from a second copy would require roughly 49 GiB for the caches alone. We kept the shared 64 GiB Studio below that load. Upstream reported a successful 1M prefill at 6,367 tok/s on an earlier engine revision.

Across extended-profile startup, service and shutdown, the largest sampled system-wide wired-memory reading was 52.5 GiB, and the largest sampled swap-in-use reading was 32.1 GiB. The trial sampled macOS `vm_stat` and `sysctl vm.swapusage` approximately every five seconds. These are whole-host readings and can miss brief peaks. [Memory samples](extended-memory.json)

## Returning to eight conversations

| Workload | Correct first turns | Correct follow-ups | Studio return cache hit | Studio median return TTFT (s) | DGX return cache hit | DGX median return TTFT (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Eight 2K chats | 8/8 | 8/8 | 0.00% | 1.326 | 99.56% | 0.069 |
| Eight 16K chats, then two cold 127K scans | 8/8 | 8/8 | 0.00% | 11.160 | 99.6% | 0.066 |

The client rotated through all eight chats in the same order on both passes and asked for a different ledger value on each pass. The hit rate weights each follow-up by its prompt length. Both intervening 127,001-token scans began with zero cached tokens, found all three needles and took 93.27 s and 116.42 s to first output. The DGX churn numbers are from the earlier revision.

A repeat on a freshly started worker raised the entry limit from 8 to 24 and kept the same 4 GiB cache budget. The eight 2K chats returned 8/8 correct follow-ups, reused 99.04% of their prompt tokens and reached first output in a median 0.085 s. Each conversation can create more than one checkpoint.

## Mixed long prefill and short streams

With 1,024-token chunks, 4/4 short streams had started before the long submission. The MLX engine reported a fatal stream error after 126.0 s. All five requests failed. The short streams delivered 145–147 nonempty events each before failing. HTTP headers had already returned status 200. The client counted all five as failures. The error did not identify the root cause.

The retry used the same GPU-resident PLE, 24-decoder limit, context size and prompt, with 256-token prefill steps and a freshly started worker.

At the start of the long request 4/4 short requests were already streaming. The 138,945-token prompt had 0 cached tokens, took 143.07 s to first output and retrieved 3/3 values. The short requests generated 256, 256, 256, 256 tokens. Across 986 pairs of consecutive short-stream events intersecting the long prefill, the p95 gap was 0.242 s, the maximum was 0.478 s, and 0 gaps exceeded one second. The DGX report measured 0.101 s p95 and zero gaps over one second. A streaming event can contain multiple tokens.

## Tool use and structured output

| Concurrent automatic tool requests | Exactly one correct weather call | Cold requests |
| --- | --- | --- |
| 1 | 1/1 | 1/1 |
| 2 | 2/2 | 2/2 |
| 4 | 4/4 | 4/4 |
| 6 | 5/6 | 6/6 |

At six concurrent clients, the York request returned plain text and made no tool call. The other five each called the correct function with the requested city.

Forced `named` tool selection returned HTTP 400.

Forced `required` tool selection returned HTTP 400.

All 26 valid response-format requests (JSON object and schemas) received HTTP 400 with `unsupported_value`. The five malformed or unsatisfiable cases received the same unsupported-feature response. In a separate prompt-only JSON exercise, 9/13 responses exactly matched their expected JSON value after parsing. Three misses wrapped a correct scalar in an object. The fourth returned an object with different text instead of the requested newline-containing string. The DGX report passed all 26 constrained-output cases and 13 semantic checks.

## Reproduction and data

The [client and commands](../../README.md) cover the Studio profiles. The [machine-readable summary](summary.json) derives from 255 HTTP requests. The compressed raw logs include per-request completion status, usage and stream timings. [Serial waves](serial.jsonl.gz) · [Context and cache](contexts.jsonl.gz) · [Reasoning, JSON and code](reasoning.jsonl.gz) · [Reasoning, prose](reasoning-prose.jsonl.gz) · [Batched service](batch.jsonl.gz) · [Extended context](extended.jsonl.gz) · [Extended answer length](extended-output.jsonl.gz) · [24-entry cache and effort trials](cache24.jsonl.gz) · [Mixed-load retry](fair256.jsonl.gz)
