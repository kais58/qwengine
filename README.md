# qwengine for Apple Silicon

Run Qwen4-35B-A3B locally on a Mac Studio through the terminal or an OpenAI-compatible HTTP endpoint. The Mac backend uses a 4-bit MLX checkpoint. Metal kernels port qwengine’s per-layer n-gram embedding lookup and four-stream gated residual mixing. MLX-LM handles the quantized projections, Gated DeltaNet, sparse attention, mixture of experts, tokenization and generation.

## Install and chat

Use an arm64 Python 3.11 or newer with pip and Git. The first run downloads approximately 32 GB into the Hugging Face cache. Each subsequent run reuses those weights.

```bash
git clone https://github.com/kais58/qwengine.git
cd qwengine
bash setup.sh
.venv/bin/qwengine-cli --chat
```

For a single response and token rates:

```bash
.venv/bin/qwengine-cli --prompt "Why is the sky blue?" --greedy --stats
```

By default, qwengine memory-maps the roughly 11.5 GB n-gram tables, fetches the packed rows for each batch, and dequantizes them on Metal. Pass `--ple gpu` to keep those tables resident as well. Both modes use the same checkpoint and Metal hash kernel.

The default is direct answers with a 131,072-token context and up to 512 new tokens. Set `--reasoning-effort low|high|xhigh` for thinking, `--max-new` for a longer answer or `--ctx` to set the total token budget. The context covers the rendered prompt and the requested output. Interactive chat retains messages for the lifetime of the process. End it with Ctrl-D.

## Serve on the Mac

```bash
.venv/bin/qwengine-serve --port 8080
```

From a second terminal:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 + 25?"}],"temperature":0,"max_tokens":32}'
```

The server listens on loopback and admits one decoding request at a time by default. It provides `/health`, `/v1/models` and streaming chat completions (`"stream":true`). The Mac port targets text inference on one GPU. Vision, DFlash2, recurrent-depth adapters and the DGX metrics interface are outside this backend. An opt-in benchmark server adds constrained JSON and named or required tool selection. [Mac Studio benchmark results and setup](benchmarks/metal/results/2026-12-08-equivalents/)

For reasoning-enabled chat, the server and CLI give the model up to one quarter of its completion allowance for thinking, capped at 2,048 tokens by default. If the model is still thinking at that point, the decoder emits Qwen’s closing token and continues the same response. Natural early closure leaves more space for the answer. The closing token counts toward the completion limit.

For example, send `"reasoning_effort":"high","max_tokens":8192,"thinking_budget":512` to allow up to 512 thinking tokens on that request. Set `thinking_budget` to zero for a direct answer. The CLI and server accept `--thinking-budget N` to override the automatic budget. A positive override leaves at least one token after the closing delimiter. Very small total limits can still truncate the answer.

The server processes up to 1,024 prompt tokens per step with one active decoder. Configuring `--max-running` above one selects 256-token prefill steps by default. The `--prefill-step-size` option overrides either setting. It can keep up to eight prompt checkpoints under a shared 4 GiB budget, so interleaved chats can reuse their prefixes. The budget applies to retained checkpoints. Active requests and model weights use additional memory. Set `--prefill-step-size`, `--prompt-cache-entries` and `--prompt-cache-mib` to tune these limits. The CLI keeps chat history but renders and processes it again each turn.

## Mac Studio measurements

On the 64 GB M4 Max, the GPU-resident HTTP server streams a median **102.4 generated tokens/s**, up from 83.1 across 18 short-prompt runs. Larger Metal command buffers speed up serial generation through 32,768 active tokens. Longer contexts use the native MLX settings. [Decode benchmarks and raw runs](benchmarks/metal/results/2026-12-08-decode/)

The [answer-recovery measurements](benchmarks/metal/results/2026-12-08-answer-recovery/) compare the original empty answers with the budgeted decoder on the same Studio. The [M4 Max HTTP benchmark report](benchmarks/metal/results/2026-12-08-m4-max/README.md) covers single-stream throughput, reasoning budgets, concurrent requests, long-context retrieval, prefix retention, tool calls and structured output. The [benchmark client and run instructions](benchmarks/metal/) reproduce these workloads.

On a 64 GB M4 Max with MLX 0.32.5, a 38-token prompt about CPU caches produced the same 128 greedy output tokens in both modes. These are single-request CLI measurements. Peak memory is the MLX allocator's peak and excludes the operating system's file cache.

| PLE mode | Decode tokens/s | Peak MLX memory |
| --- | ---: | ---: |
| `--ple mmap` (default) | 39.4 | 19.84 GB |
| `--ple gpu` | 72.7 | 31.36 GB |

A second trial measured first-token latency over streaming HTTP on the same 64 GB M4 Max with GPU-resident PLE. Each trial opened project A, switched to project B with a different system prompt, then asked another question in project A. Across three trials, median first-token latency on the return to A fell from 1.81 s to 0.09 s. The server reused 2,416 of 2,436 prompt tokens, up from zero with the one-entry cache. Run `python3 scripts/bench-metal-cache.py` against a local server to repeat the comparison.

Long-context retrieval on the same Studio recovered three distinct passphrases near the start, middle and end of each ledger. The follow-up asked for the middle passphrase again. Times below are request start to first streamed content, one run per length. The 32K and 64K runs used a 3 GiB prompt cache. The 128K run used 4 GiB.

| Input tokens | Initial request | Cached follow-up |
| ---: | ---: | ---: |
| 32,666 | 21.01 s | 0.22 s |
| 65,422 | 44.43 s | 0.23 s |
| 130,800 | 92.80 s | 0.81 s |

## Checkpoint and verification

Both commands accept `--model-dir /path/to/checkpoint` for a local copy of the [4-bit text conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text). The default download pins revision `a273992`. The runtime pins the [Qwen4 MLX-LM implementation](https://github.com/ml-explore/mlx-lm/pull/2140) at `7b35ab5`. The Mac backend expects the MLX tensor layout. The NVIDIA NVFP4 checkpoint belongs to the CUDA backend.

Run the Metal numerical checks with `.venv/bin/python -m unittest discover -s metal/tests -v`. They exercise both prompt and single-token hash addressing, EOS boundaries, multiple batch rows, and residual mixing in BF16 and FP32.

The original [two-Spark engine](https://github.com/totally-tim/qwengine) and its results follow.

## qwengine for two DGX Sparks

This is a fork of [satellitedown/qwengine](https://github.com/satellitedown/qwengine), a C++20 and CUDA inference engine for Qwen4-35B-A3B. Upstream runs the model on one Blackwell GPU. This fork adds tensor parallelism across two NVIDIA DGX Spark machines (GB10, `sm_121a`, 128 GB unified memory each), a continuous-batching scheduler, and a 1,048,576-token context window. The single-GPU `sm_120a` path (RTX 5090, RTX PRO 6000) is kept but was not re-tested for this fork; see the upstream README for it.

## What the fork adds

- TP=2 across two Sparks over both ConnectX-7 ports. A custom `libibverbs` RoCEv2 transport does the AllReduce, and decode runs it inside CUDA graphs. Prefill AllReduce is bit-exact BF16 and pipelines the transfer behind the kernel that produces it.
- A paged K8V8 KV cache with 64-token pages, plus a radix prefix cache that also stores Gated DeltaNet state checkpoints. Eviction weighs access frequency (a TinyLFU sketch) so long one-off prompts do not flush hot multi-turn sessions.
- Continuous batching for up to 32 running requests. While other requests are decoding, prefill drops to 256-token chunks so token gaps stay short; otherwise it uses `--prefill-chunk`.
- DFlash2 speculative decoding at TP=2, with a 49,152-row draft head and a 512-token prompt supplement. At TP=2, greedy and low-temperature requests verify a Sequoia-style tree of 3 to 8 draft nodes per step instead of one chain; `QWENGINE_SPEC_TREE=off` turns this off.
- `response_format` with `json_object` and `json_schema`, enforced by a token mask during decoding. The mask is off inside `<think>` blocks, so reasoning is unconstrained.
- `tool_choice` set to `required` or a named function is enforced by logit masking. Also `repetition_penalty`, a `thinking_budget` that closes the reasoning block before the limit, and parallel tool calls.
- Recurrent-depth looping (`--loop`) at TP=2. With `--loop-xhigh-only`, requests run one pass unless they ask for `reasoning_effort: xhigh` or set `loop_depth`.
- Qwen4-VL image input with 3D mRoPE.
- FP8 activation quantization for the A8 GEMMs now uses full-range block-64 E4M3 scales and FP32 MMA accumulation. The previous FP16-accumulated path underflowed on long prefills.
- SGLang-compatible `/metrics`, `/get_server_info`, `/get_load` and `/tokenize` endpoints, and an idle heartbeat between ranks so rank 0 stops serving when rank 1 dies.

## Measured results

All numbers come from one run of each harness on two DGX Sparks (CUDA 13.0, driver 580.178), serving [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with the [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter and the launch flags shown under [Run on two Sparks](#run-on-two-sparks).

The baseline is SGLang at TP=2 on the same machines and checkpoints, with a BF16 KV cache, DFlash2 speculative decoding, at most 24 running requests and 2,048-token prefill chunks, measured on 2026-12-07. qwengine was measured at commit `e3e6e74` on 2026-12-08. Both columns come from the same benchmark script.

### Single stream, 384 output tokens

| Prompt, reasoning effort | SGLang decode tok/s | qwengine decode tok/s | Ratio |
| --- | ---: | ---: | ---: |
| JSON, off | 191.1 | 335.5 | 1.76 |
| Code, off | 100.2 | 160.4 | 1.60 |
| Prose, off | 65.9 | 121.6 | 1.85 |
| JSON, high | 126.6 | 176.6 | 1.40 |
| Code, high | 86.8 | 166.1 | 1.91 |
| Prose, high | 70.5 | 148.2 | 2.10 |
| Mean of the six | 106.9 | 184.7 | 1.73 |

### Concurrent requests

Each level sends one wave of identical code prompts with reasoning off and 256 output tokens; aggregate throughput includes time to first token. An earlier SGLang sweep with a different client and settings recorded 713.6 tok/s at 16 and 798.2 tok/s at 24 concurrent code requests. qwengine has not been run through that sweep, so those numbers are not comparable with this table.

| Concurrency | SGLang aggregate tok/s | qwengine aggregate tok/s | Ratio | SGLang per-stream median | qwengine per-stream median | SGLang p95 TTFT | qwengine p95 TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125.2 | 176.5 | 1.41 | 130.3 | 185.4 | 0.083 s | 0.061 s |
| 2 | 162.0 | 241.0 | 1.49 | 86.6 | 138.5 | 0.098 s | 0.115 s |
| 4 | 253.7 | 341.0 | 1.34 | 71.9 | 90.7 | 0.110 s | 0.091 s |
| 8 | 326.4 | 458.9 | 1.41 | 47.4 | 60.2 | 0.191 s | 0.187 s |
| 16 | 388.2 | 699.7 | 1.80 | 27.6 | 49.8 | 0.338 s | 0.215 s |
| 24 | 523.4 | 917.9 | 1.75 | 24.2 | 41.9 | 0.271 s | 0.279 s |

### Long context

| Prompt | Metric | SGLang | qwengine |
| --- | --- | ---: | ---: |
| 32,010 tokens | Cold prefill | 7,372 tok/s | 7,482 tok/s |
| | Cold needle found | no | yes |
| | Warm TTFT | 0.383 s | 0.085 s |
| | Warm decode | 87.1 tok/s | 193.3 tok/s |
| 127,868 tokens | Cold prefill | 7,843 tok/s | 8,129 tok/s |
| | Warm TTFT | 0.194 s | 0.091 s |
| | Warm decode | 101.2 tok/s | 151.6 tok/s |
| 8 agent sessions, second turn | Prefix cache hit rate | 99.56% | 99.56% |
| | Median TTFT | 0.161 s | 0.069 s |

Further checks on the same `e3e6e74` server, without an SGLang comparison:

- A 271,179-token prompt with three needles prefilled cold at 6,992 tok/s and found all three. The warm repeat hit 99.7% of the prefix cache with a TTFT of 0.292 s.
- During a cold 138,944-token prefill (5,504 tok/s), four concurrent 256-token streams had a p95 inter-token gap of 0.101 s and no gap over 1 s.
- All 26 structured-output cases produced schema-valid JSON (13 of 13 semantic checks passed), at 151 to 408 tok/s per case. Five invalid schemas were rejected with HTTP 400.
- Up to six concurrent tool-call requests on a cold cache each returned exactly one correct `get_weather` call.

The 1M-token and cache-churn runs below used the earlier commit `5b99340`, before the FP8 accumulation fix, and have not been repeated on `e3e6e74`.

| Run on `5b99340` | Result |
| --- | --- |
| 1,026,196-token prompt, cold | 6,367 tok/s prefill, 129.6 tok/s decode, 3 of 3 needles found |
| Same prompt, warm | 99.992% prefix cache hit, 0.209 s TTFT, 126.4 tok/s decode, 3 of 3 needles found |
| 8 hot 16K sessions, then two cold 127K scans | All 8 sessions kept a 99.6% hit rate after the scans, median TTFT 0.066 s, 0 tokens evicted |

## Requirements

- Two DGX Sparks connected port to port on both ConnectX-7 rails, with `rdma-core` installed. The RDMA buffers are pinned, so the server needs `LimitMEMLOCK=infinity` under systemd or `ulimit -l unlimited` in a shell.
- CUDA Toolkit 13.0 or newer with `nvcc` at `/usr/local/cuda/bin/nvcc` (the `spark` presets use that path), and an NVIDIA driver 580 or newer.
- CMake 3.24 or newer and a C++20 compiler that CUDA accepts (GCC 16 or older).

## Build and test

```bash
# DGX Spark, release build
cmake --preset spark
cmake --build --preset spark -j

# DGX Spark, with tests and benchmarks
cmake --preset spark-dev
cmake --build --preset spark-dev -j
ctest --preset spark-dev --output-on-failure

# RTX 5090 or RTX PRO 6000 (sm_120a)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

Both `spark` presets build into `build/`. The CPU-only tests are `text_and_spec`, `comm_cpu`, `radix_scheduler`, `structured_output` and `spec_tree`; select them with `ctest --preset spark-dev -R '<name>'`. `structured_output` skips its full-vocabulary check unless `QWENGINE_MODEL_DIR` or `QWENGINE_TEST_TOKENIZER` points at the tokenizer. The other tests need a GPU.

## Run on two Sparks

Rank 0 serves HTTP and hosts the rendezvous. Rank 1 connects to it and has no HTTP listener. Each rank waits up to 60 seconds for the other, so start them close together. The example addresses are the ConnectX-7 link addresses.

`QWENGINE_PLE_VRAM=0` keeps the 19 GiB PLE table in host memory through `mmap`, which leaves more unified memory for KV pages.

Rank 0:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 0 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8080
```

Rank 1:

```bash
QWENGINE_PLE_VRAM=0 ./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 --kv k8v8 \
  --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 1 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

With these flags the server sized its KV cache to 4,980,736 tokens. `--kv-pages` and `--gdn-checkpoints` override the automatic sizing. `qwengine-serve --help` lists every flag.

To add recurrent-depth looping, pass the same Open-Channel v4 adapter directory to both ranks with `--loop /path/to/adapter`, for example [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Add `--loop-xhigh-only` to keep ordinary requests at one pass.

While idle, rank 0 pings rank 1 every 3 seconds. If rank 1 does not answer within 9 seconds, rank 0 marks itself unavailable, returns 503 on `/health` for one second and exits so a supervisor can restart the pair.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI chat completions, streaming or not |
| `GET /v1/models` | Served model ID |
| `GET /health` | 200 when ready, 503 when the engine is unavailable |
| `GET /metrics` | Prometheus metrics with SGLang's `sglang:*` names |
| `GET /get_server_info`, `GET /get_model_info`, `GET /get_load` | SGLang-compatible server, model and load info |
| `POST /tokenize` | Token IDs for a string |

`/v1/chat/completions` accepts `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `thinking_budget`, `tools` and `tool_choice`, `response_format`, `repetition_penalty`, `image_url` content parts and `stream_options.include_usage`.

## Credits and license

The engine is [satellitedown/qwengine](https://github.com/satellitedown/qwengine), which is derived in part from fngine, ingine, Cinference and NInfer. [NOTICE](NOTICE) lists their sources and licenses.

- Base model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- NVFP4 quantizations: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [Integral-Inference/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
- DFlash2 drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- Recurrent-depth loop format and adapter: Jason Titus, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT).

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
