# Qwen4 HTTP benchmark suite

The workload matrix follows the [two-Spark report at 568aa0f](https://github.com/totally-tim/qwengine/blob/568aa0ff2a5ef2f657e7cb37a0e37305626577df/README.md#measured-results). That revision contains the C++ engine benchmark and schema fixtures. We recreated the HTTP workloads from the published descriptions. The prompts, client, precision, cache, number of devices and speculative decoding differ between platforms.

The [initial Studio run](results/2026-12-08-m4-max/) used the server at `ce5961c`; the matching client is at `d2b1f67`. The [answer-recovery run](results/2026-12-08-answer-recovery/) repeats the empty-answer cases with the new thinking budget and mixed-load prefill defaults.

## Run

Start the Mac server with the profile you intend to measure, wait for readiness, and set `CHECKPOINT` to the local MLX checkpoint directory. Run the client on the server host to minimize network timing effects. All prompts are synthetic. The default endpoint is `http://127.0.0.1:8080/v1` and the model is `qwen4`. Override them with `--url` and `--model`. The client reads `OPENAI_API_KEY` when the endpoint requires it.

```bash
.venv/bin/python benchmarks/metal/suite.py --output serial.jsonl basics sweep
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output contexts.jsonl formats bounds context sessions churn
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output reasoning.jsonl reasoning
```

The second command sends prompts above the default 128K limit as well as successful in-range requests. For the batched comparison, restart the worker with `--ple gpu --max-running 24 --ctx 147456`. The mixed workload needs space for a 138,944-token prompt and its output.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output batch.jsonl tools plain_json sweep overlap
```

For the 271K experiment, use a separate `--ple mmap --ctx 278528 --prompt-cache-mib 8192 --max-running 1` run. Return to the normal server profile afterwards.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output extended.jsonl extended
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output extended-output.jsonl extended_output
```

For the cache comparison, restart the normal serial worker with `--ple gpu --ctx 131072 --prompt-cache-entries 24 --prompt-cache-mib 4096` and repeat the eight-session workload.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output cache24.jsonl sessions code_effort
```

To compare scheduler chunk sizes on mixed traffic, repeat the batched profile with `--prefill-step-size 256`. Include its log when generating the summary.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output fair256.jsonl overlap
python3 benchmarks/metal/summarize.py serial.jsonl contexts.jsonl reasoning.jsonl \
  batch.jsonl extended.jsonl extended-output.jsonl cache24.jsonl fair256.jsonl > summary.json
```

Output files must be new. Each completed request is appended immediately, including failed requests. The summary also reads gzip-compressed JSONL. The raw rows record completion counts, server cache usage, finish reasons, synthetic final answers, HTTP errors, and monotonic arrival times for nonempty streaming events. Reasoning text is discarded.

## Metrics and checks

- TTFT runs from submitting the request to the first nonempty reasoning or content event. First-answer latency runs to the first non-whitespace content. Decode tokens/s uses (server completion tokens − 1) divided by the interval from first to last nonempty event. SSE events can bundle tokens, so per-event gaps approximate user-visible streaming gaps.
- Wave throughput includes queueing and prefill. It divides total completed tokens by wall time from the earliest submission to the last response end. Reported tail latencies use the nearest-rank percentile.
- Cold prefill is a client estimate using uncached prompt tokens divided by TTFT. Each long ledger has a fresh seed and three independent signed values near the beginning, middle and end. The warm test repeats the request immediately. Eight-session tests ask a new question in each conversation and weight prefix reuse by actual prompt tokens.
- Mixed traffic starts the long request once four short streams have emitted output (or the wait expires). The report verifies actual overlap from timestamps. Its gap statistics consider consecutive short-stream events that intersect the long request's prefill interval.
- The structured-format probes use a JSON object, 21 schema literals from the upstream unit tests, and four extra valid schemas. Five invalid cases test API behavior. An implementation that rejects the whole feature receives no schema-validation credit. Automatic tools are checked for exactly one function, the correct name, and an exact JSON argument object.
- The budget study increases the **total** completion allowance at high effort to 2,048, 8,192, then 16,384, stopping at the first natural completion per prompt. The JSON check demands 80 distinct IDs and all fields. The code check parses Python syntax and counts test functions without executing generated code. The prose check counts paragraphs of at least 20 words.

To reproduce the answer-recovery run, start the GPU-resident serial worker and run the following command. For the mixed-load repeat, run the `overlap` group against a worker with `--ple gpu --max-running 24 --ctx 147456`, using its default prefill step.

```bash
.venv/bin/python benchmarks/metal/suite.py --tokenizer "$CHECKPOINT" \
  --output high.jsonl answer_recovery
```
