# qwengine — High-Throughput TP=2 & Single-GPU Blackwell Inference Engine for Qwen4-35B-A3B

A C++20 / CUDA inference engine for **Qwen4-35B-A3B** (built on [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine), Apache-2.0) targeting **NVIDIA Blackwell** GPUs — both single-GPU (`sm_120a` RTX 5090 / RTX PRO 6000) and **2× NVIDIA DGX Spark (`sm_121a` GB10, 128 GB unified RAM each) over dual-rail ConnectX-7 200 Gb/s RoCEv2 RDMA**.

Loads Hugging Face safetensors checkpoints directly with zero offline weight conversion, serves **1M-token contexts** (`1,048,576` tokens) with continuous batching up to `cap=32`, and beats SGLang TP=2 across **every** single-stream, multi-concurrency (`c=1..24`), prefix-cache, and cold prefill (`32K`, `128K`, `256K`, `>1M`) workload on 2× DGX Spark while adding native thinking-safe `json_schema` constrained decoding, Vision 3D mRoPE, and native TP=2 recurrent-depth looping (`--loop`).

---

## Highlights (2× DGX Spark TP=2 Super-Build)

- **CUDA-Graph-Native Dual-Rail Zero-Copy `libibverbs` RDMA AllReduce:** Custom `rocep1s0f0` + `roceP2p1s0f0` RoCEv2 transport (`0.565 ms` 80-op decode AllReduce graph — `7.5×` faster than NCCL on small payloads), 2 MiB THP-aligned RDMA slabs, 2-half producer-overlapped bit-exact BF16 prefill AllReduce (`CosSim = 1.0000000`) with 256-token L2-hot consumer stripes, 4-CTA/SM zero-spill fused `AR+GR+norm+quant`, 60 s device trailer deadlines, and an idle Rank 0↔Rank 1 heartbeat that flips `/health` to `503` within `< 5 s` on silent peer loss.
- **Full-Precision Prefill & Decode Kernel Stack (Zero Spills on GB10 CUDA 13.0):**
  - **Full-range FP32-accumulated FP8 A8 GEMMs (`scale = max / 448`):** Replaced `kHolderFactor + f16acc` across all 5 quantizer/MMA sites (`fp8_a8`, `gr`, `gdn/prefill`, `ple`, `allreduce`), eliminating `~68×` activation underflow and Layer-39 divergence on `T >= 256` prefills with zero register spills across all 23+ kernels.
  - **12 Fused GR / GDN-Prefill / PLE Kernels:** Fused `gr_norm_quant`, `BN256+SplitK gr_down_a8_quant`, `MUFU.TANH` `gr_up_mix_a8` with L2 cache-line discard, fused GDN prefill (`conv+gating+WY+BK64 scan+out_norm`), and vectorized PLE gather/mix (`-22` to `-25 ms/chunk`).
  - **10× Bit-Exact BF16-MMA QSA Prefill Indexer & Pipelined Register-Q K8V8 QSA Attention:** Eliminates the `O(T × nb)` global score matrix and `327K` bitmap cliff, paired with Layer-36 preemption-safe async multi-chunk prefill (`6,367 tok/s` at `>1M` tokens — **`2.30×`** faster than SGLang).
  - **Zero-Spill CUDA 13.0 FP16 MMA NVFP4 MoE Decode (`M <= 24`) + `TM=16 reg64` Batched MoE (`M = 25..256`):** Native PTX 8.7 Blackwell MoE kernels tuned for 48-SM GB10 (`918–935 tok/s` aggregate at `c=24`, `42–43 tok/s` per stream).
- **Next-Gen Lossless Speculative Decoding (DFlash2 + Sequoia Tree + PromptLookup):**
  - **TP=2 `49K + 512` Per-Sequence & Batched Prompt Supplement** in the DFlash2 draft head (`0` extra RDMA collectives), `L(B,T)`-calibrated lossless batch-adaptive `SPEC_CONF`, split verify/tail CUDA-graph pipelining, and Blackwell PDL.
  - **Lossless CUDA-Graphed Adaptive Sequoia Speculative Tree (`QWENGINE_SPEC_TREE=auto`):** Uses adaptive top-2 branching + PromptLookup grafting on low-temp/greedy & high-confidence lookup (`+16–24%` on hard prose/reasoning, `420 tok/s` on prompt-lookup repeat, `100%` bit-exact greedy parity vs `--spec none`) and Track 6's calibrated linear `SPEC_CONF` on high-temp free generation.
- **1M-Token Continuous Batching, Smooth Mixed-Load Scheduling & Anti-Thrash Radix Cache:**
  - `K8V8` 64-token paged KV cache (`4,980,736` tokens / `77,824` pages) + `2,048` BF16 GDN checkpoints (`~40 GiB` `MemAvailable` per Spark).
  - **Adaptive Mixed Prefill Chunking (`256`-tok chunks while decoding, `2048` standalone & short bursts):** Cuts mixed `128K` cold prefill + `4×256` interactive inter-token `gap_p95` from `0.374 s → 0.101 s` (`3.7×` smoother, `0` stalls `> 1 s`).
  - **TinyLFU Scan-Resistant Radix Eviction:** Retains `8/8` (`99.62%` hit, `0.066 s` TTFT) hot multi-turn agentic sessions across `2× 128K` one-shot cold scans.
- **Production Intelligence & Agentic Capabilities:**
  - **Native Thinking-Safe Structured Outputs (`response_format: json_object` & `json_schema`):** Pure C++20/CUDA constrained decoding with a precomputed `248,320`-token `VocabIndex` (`48 ms` startup, `14.3 µs` p50 mask latency), dormant during `<think>...</think>` so chain-of-thought stays unlobotomized, with multi-token structural fast-forward (`26/26` schema compliance, up to `408 tok/s`, `2×` faster E2E wall time than unconstrained JSON, full continuous-batching compatibility).
  - **Logit-Level `tool_choice` (`required` & named function), `repetition_penalty`, `thinking_budget` Soft-Landing, & Parallel Multi-Tool XML Parsing.**
  - **Native TP=2 Recurrent-Depth Looping (`--loop`, Open-Channel v4 + LoopCD-Hidden):** Full `T=1/2/3` + per-request `loop_depth` / `--loop-xhigh-only` routing with `0.0%` overhead at `T=1` and replicated `22.8 MiB` loop weights (`0` extra RDMA collectives).
  - **Qwen4-VL Vision 3D mRoPE** + full OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, `/get_server_info`, and `sglang:*` Prometheus `/metrics`.

---

## Measured Performance (2× NVIDIA DGX Spark / GB10 `sm_121a`, TP=2)

Measured on 2× NVIDIA DGX Spark (`sm_121a`, `aarch64`, 128 GB unified LPDDR5X each, dual-rail ConnectX-7 200 Gb/s RoCEv2, CUDA 13.0 on Driver 580.178) serving `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` at `--ctx 1048576 --kv k8v8 --dense fp8 --max-running 32 --prefill-chunk 2048 --checkpoint-interval 2048`:

| Workload (`measured`) | SGLang TP=2 (BF16 KV + DFlash2) | **qwengine TP=2 (This Repo)** | Speedup vs SGLang |
|---|---:|---:|---:|
| Short `c=1` `json_off` / `code_off` | `174.8 / 140.6 tok/s` | **`335.5 / 197.4 tok/s`** | **`1.92×` / `1.40×`** |
| Short `c=1` 6-workload mean (`off` + `high`) | `~108 tok/s` | **`189.5–196.6 tok/s`** | **`1.75–1.82×`** |
| `c=4` aggregate (per-stream / `p95 TTFT`) | `265.1 tok/s` | **`341.0 tok/s`** (`90.7/s`, `0.091 s`) | **`1.29×`** |
| `c=8` aggregate (per-stream / `p95 TTFT`) | `404.9 tok/s` | **`514.5 tok/s`** (`67.7/s`, `0.119 s`) | **`1.27×`** |
| `c=16` aggregate (per-stream / `p95 TTFT`) | `565.5 tok/s` | **`700–751.6 tok/s`** (`50–52/s`, `0.196 s`) | **`1.24–1.33×`** |
| **`c=24` aggregate (per-stream / `p95 TTFT`)** | `670.4 tok/s` | **`917.9–935.0 tok/s`** (`42–43/s`, `0.279 s`) | **`1.37–1.39×`** |
| `32K` cold prefill / warm TTFT / warm decode | `7,372 tok/s` / `0.117 s` / `106` | **`7,482–7,612 tok/s`** / **`0.076 s`** / **`193–199 tok/s`** | **`1.02–1.03×`** pp / **`1.85×`** dec |
| `128K` cold prefill / warm TTFT / warm decode | `7,843 tok/s` / `0.220 s` / `101` | **`8,129–8,258 tok/s`** / **`0.091 s`** / **`152–155 tok/s`** | **`1.04–1.05×`** pp / **`1.52×`** dec |
| `256K` cold prefill (3/3 needles) / warm TTFT | — | **`6,992–7,125 tok/s`** / **`0.104 s`** (`99.98%` hit) | — |
| **`1,026,196` (>1M) cold prefill / cold decode** | `2,766` / `62.2 tok/s` | **`6,367.4` / `129.6 tok/s`** (`3/3` needles) | **`2.30×` pp / `2.08×` dec** |
| **`1,026,196` (>1M) warm hit / TTFT** | `99.95%` / `0.707 s` | **`99.992%`** / **`0.209 s`** (`126.4 tok/s` dec) | **`3.39×` faster TTFT** |
| Mixed `128K` cold + `4×256` interactive `gap_p95` | — | **`0.101 s`** (`5,504 tok/s`, `0` stalls `> 1 s`) | — |
| Native thinking-safe `json_schema` (`26/26` PASS) | — | **`214–408 tok/s`** (`2.03×` faster E2E vs unconstrained) | — |
| Cold boot (both ranks ready) / free RAM per node | `~225 s` / `14–16 GiB` | **`9 s`** / **`~40 GiB` free** (`4.98M` KV tokens) | **`25×` faster boot** |

### Single-GPU Performance (RTX 5090 `sm_120a` & Single DGX Spark `sm_121a`)

Single-GPU (`--tp-size 1`) execution retains full compatibility with upstream [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) across RTX 5090 (`sm_120a`), RTX PRO 6000 (`sm_120a`), and single DGX Spark (`sm_121a`), including direct safetensors loading, DFlash2/MTP speculation, and recurrent-depth looping (`--loop`).

---

## Requirements

- **Hardware:**
  - Single-GPU: NVIDIA Blackwell (`sm_120a` RTX 5090 32 GB / RTX PRO 6000 96 GB, or single DGX Spark `sm_121a`), driver `>= 580`
  - 2-Node TP=2: 2× NVIDIA DGX Spark (`sm_121a`, 128 GB unified RAM each) connected via direct dual-rail ConnectX-7 RoCEv2 (`libibverbs` / `rdma-core` installed, `LimitMEMLOCK=infinity`)
- **Toolchain:** Linux `x86_64` or `aarch64`, CMake `>= 3.24`, C++20 compiler (GCC `<= 16`), CUDA Toolkit `>= 13.0` (`nvcc`)

---

## Build & Test

```bash
# NVIDIA DGX Spark (GB10 sm_121a, CUDA 13.0+) — Release
cmake --preset spark
cmake --build --preset spark -j

# NVIDIA DGX Spark — Dev build with full 13-suite CPU + GPU CTest
cmake --preset spark-dev
cmake --build --preset spark-dev -j
ctest --preset spark-dev --output-on-failure

# RTX 5090 (sm_120a, x86_64)
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

---

## Running 2× DGX Spark TP=2 Server (`qwengine-serve`)

Ensure `LimitMEMLOCK=infinity` (or `ulimit -l unlimited`) on both nodes so `ibv_reg_mr()` can pin the RDMA slabs. Set `QWENGINE_PLE_VRAM=0` on 128 GB DGX Sparks to leave ~40 GiB free per node for 4.98M K8V8 KV tokens + 2,048 GDN checkpoints (host `mmap` PLE adds `< 0.5 ms/chunk`).

**Node 0 (Rank 0 — HTTP API + RDMA rendezvous master, e.g. `192.168.100.10`):**
```bash
QWENGINE_PLE_VRAM=0 QWENGINE_DRAFT_VOCAB=49152 \
./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 \
  --kv k8v8 \
  --max-running 32 \
  --prefill-chunk 2048 \
  --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 0 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8080
```

**Node 1 (Rank 1 — worker, e.g. `192.168.100.11`):**
```bash
QWENGINE_PLE_VRAM=0 QWENGINE_DRAFT_VOCAB=49152 \
./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --ctx 1048576 \
  --kv k8v8 \
  --max-running 32 \
  --prefill-chunk 2048 \
  --checkpoint-interval 2048 \
  --tp-size 2 --tp-rank 1 \
  --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

### Optional Recurrent-Depth Looping (`--loop`) on TP=2

Pass any Open-Channel v4 `loop_adapter_mlx.{safetensors,json}` directory (such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) to both ranks. Add `--loop-xhigh-only` to keep `off`/`low`/`high` at `T=1` (`0.0%` overhead) while automatically engaging multi-pass recurrent depth on `reasoning_effort="xhigh"` (or per-request `loop_depth` / `loop_cd_omega`).

### Endpoints

- `GET /health` (flips to `503` within `< 5 s` if peer rank dies while idle)
- `GET /v1/models`
- `GET /metrics` (`sglang:*` Prometheus gauges/counters)
- `GET /get_server_info`
- `POST /tokenize`
- `POST /v1/chat/completions` (streaming SSE, `reasoning_effort` `off|low|high|xhigh`, `thinking_budget`, `tools` & logit-enforced `tool_choice`, `response_format` `json_object`/`json_schema`, `repetition_penalty`, Vision `image_url`, `stream_options.include_usage`)

---

## Credits & License

- **Upstream Engine:** [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine) (Apache License 2.0) and upstream contributors (`monsterlag`, `Michael Enochian`, `patp`), derived in part from `fngine`, `ingine`, `Cinference`, and `NInfer`.
- **NVFP4 Quantization & DFlash2 Drafter:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).
- **Recurrent-Depth Loop Architecture:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT License).
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

Distributed under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
