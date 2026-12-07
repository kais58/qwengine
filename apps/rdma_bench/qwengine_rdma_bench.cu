#include "comm/allreduce_kernels.cuh"
#include "comm/comm_protocol.h"
#include "comm/rdma_transport.h"
#include "comm/tp_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine::comm;

constexpr std::size_t kHiddenDim = 2048;
constexpr int kStepOps           = 80;

#define BENCH_CUDA_CHECK(expr)                                                                     \
    do {                                                                                           \
        const cudaError_t err__ = (expr);                                                          \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d: CUDA error in %s: %s: %s\n", __FILE__, __LINE__, #expr,   \
                         cudaGetErrorName(err__), cudaGetErrorString(err__));                      \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

enum class GraphMode { Direct, Graph, Both };

struct BenchOptions {
    TpConfig tp{};
    int iters       = 1000;
    int warmup      = 50;
    GraphMode mode  = GraphMode::Direct;
    bool copy_in    = false;
};

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --rank 0|1 [options]\n"
        "  --rank 0|1            TP rank (required)\n"
        "  --master <addr>       Master IP/host (default: 192.168.100.10)\n"
        "  --port <port>         OOB TCP port (default: 29550)\n"
        "  --iters <n>           Timed iterations per size (default: 1000)\n"
        "  --warmup <n>          Warmup iterations per size (default: 50)\n"
        "  --graph 0|1|both      0=direct launch, 1=cudaGraphLaunch, both=run both (default: 0)\n"
        "  --rail-a <dev>        Rail A ibverbs device (default: rocep1s0f0)\n"
        "  --rail-b <dev>        Rail B ibverbs device (default: roceP2p1s0f0)\n"
        "  --gid <idx>           RoCEv2 GID index (default: 3)\n"
        "  --proxy-cpu <cpu>     Proxy thread CPU core (default: 5)\n"
        "  --threshold <bytes>   Dual-rail byte threshold (default: 8192)\n"
        "  --single-rail         Disable Rail B to benchmark single-rail\n"
        "  --copy-in             Use separate device input buffer instead of zero-copy tx_buf\n",
        prog);
}

BenchOptions parse_args(int argc, char** argv) {
    BenchOptions opt;
    opt.tp.world_size = 2;
    bool has_rank     = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val         = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                print_usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--rank") {
            opt.tp.rank = std::stoi(next_val("--rank"));
            has_rank    = true;
        } else if (arg == "--master") {
            opt.tp.master_addr = next_val("--master");
        } else if (arg == "--port") {
            opt.tp.master_port = std::stoi(next_val("--port"));
        } else if (arg == "--iters") {
            opt.iters = std::stoi(next_val("--iters"));
        } else if (arg == "--warmup") {
            opt.warmup = std::stoi(next_val("--warmup"));
        } else if (arg == "--graph") {
            const std::string v = next_val("--graph");
            if (v == "0") {
                opt.mode = GraphMode::Direct;
            } else if (v == "1") {
                opt.mode = GraphMode::Graph;
            } else if (v == "both") {
                opt.mode = GraphMode::Both;
            } else {
                std::fprintf(stderr, "Invalid --graph value '%s' (expected 0, 1, or both)\n",
                             v.c_str());
                std::exit(2);
            }
        } else if (arg == "--rail-a") {
            opt.tp.rail_a_dev = next_val("--rail-a");
        } else if (arg == "--rail-b") {
            opt.tp.rail_b_dev = next_val("--rail-b");
        } else if (arg == "--gid") {
            opt.tp.gid_index = std::stoi(next_val("--gid"));
        } else if (arg == "--proxy-cpu") {
            opt.tp.proxy_cpu = std::stoi(next_val("--proxy-cpu"));
        } else if (arg == "--threshold") {
            opt.tp.dual_rail_threshold_bytes = std::stoi(next_val("--threshold"));
        } else if (arg == "--single-rail") {
            opt.tp.rail_b_dev.clear();
            opt.tp.allow_single_rail_fallback = true;
        } else if (arg == "--copy-in") {
            opt.copy_in = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            std::exit(2);
        }
    }

    if (!has_rank) {
        std::fprintf(stderr, "Error: --rank 0|1 is required\n");
        print_usage(argv[0]);
        std::exit(2);
    }
    if (opt.iters <= 0 || opt.warmup < 0) {
        std::fprintf(stderr, "Error: --iters must be > 0 and --warmup >= 0\n");
        std::exit(2);
    }
    return opt;
}

float rank_value_f32(int rank, std::size_t idx) {
    if (rank == 0) {
        return static_cast<float>(static_cast<int>(idx % 97u) - 48) * 0.25f;
    }
    return static_cast<float>(static_cast<int>(idx % 89u) - 44) * 0.5f;
}

std::uint16_t bf16_bits(__nv_bfloat16 v) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

void verify_allreduce_size(RdmaTransport& transport,
                           cudaStream_t stream,
                           __nv_bfloat16* d_in,
                           __nv_bfloat16* d_out,
                           int T,
                           std::uint32_t slot_a,
                           std::uint32_t slot_b) {
    const std::size_t num_elems = static_cast<std::size_t>(T) * kHiddenDim;
    const std::size_t bytes     = num_elems * sizeof(__nv_bfloat16);
    const DeviceCommHandle h    = transport.device_handle();

    std::vector<__nv_bfloat16> h_local(num_elems);
    std::vector<__nv_bfloat16> h_expected(num_elems);
    std::vector<__nv_bfloat16> h_got(num_elems);

    for (std::size_t k = 0; k < num_elems; ++k) {
        const float v0   = rank_value_f32(0, k);
        const float v1   = rank_value_f32(1, k);
        const auto b0    = __float2bfloat16(v0);
        const auto b1    = __float2bfloat16(v1);
        h_local[k]       = (transport.rank() == 0) ? b0 : b1;
        h_expected[k]    = __float2bfloat16(__bfloat162float(b0) + __bfloat162float(b1));
    }

    // 1. Verify zero-copy direct-TX mode on slot_a.
    BENCH_CUDA_CHECK(cudaMemcpy(h.tx_buf(slot_a), h_local.data(), bytes, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    transport.barrier();

    launch_tp2_allreduce_bf16(stream, h, slot_a, h.tx_buf_as<__nv_bfloat16>(slot_a), d_out,
                              num_elems);
    BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    BENCH_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    for (std::size_t k = 0; k < num_elems; ++k) {
        if (bf16_bits(h_got[k]) != bf16_bits(h_expected[k])) {
            std::fprintf(stderr,
                         "[rank %d] VERIFY FAIL (zero-copy, T=%d) at idx=%zu: got=%.4f (0x%04x) "
                         "expected=%.4f (0x%04x)\n",
                         transport.rank(), T, k, __bfloat162float(h_got[k]), bf16_bits(h_got[k]),
                         __bfloat162float(h_expected[k]), bf16_bits(h_expected[k]));
            std::exit(1);
        }
    }

    // 2. Verify copy-in mode on slot_b.
    BENCH_CUDA_CHECK(cudaMemcpy(d_in, h_local.data(), bytes, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    transport.barrier();

    launch_tp2_allreduce_bf16(stream, h, slot_b, d_in, d_out, num_elems);
    BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    BENCH_CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    for (std::size_t k = 0; k < num_elems; ++k) {
        if (bf16_bits(h_got[k]) != bf16_bits(h_expected[k])) {
            std::fprintf(stderr,
                         "[rank %d] VERIFY FAIL (copy-in, T=%d) at idx=%zu: got=%.4f (0x%04x) "
                         "expected=%.4f (0x%04x)\n",
                         transport.rank(), T, k, __bfloat162float(h_got[k]), bf16_bits(h_got[k]),
                         __bfloat162float(h_expected[k]), bf16_bits(h_expected[k]));
            std::exit(1);
        }
    }

    if (transport.has_fatal_error()) {
        std::fprintf(stderr, "[rank %d] Transport fatal error: %s\n", transport.rank(),
                     transport.fatal_error_message().c_str());
        std::exit(1);
    }
}

void verify_exchange_topk(RdmaTransport& transport, cudaStream_t stream) {
    constexpr int kT = 16;
    constexpr int kK = 32;
    constexpr std::size_t count = static_cast<std::size_t>(kT) * kK;
    constexpr std::size_t bytes = count * sizeof(TopKPair);

    std::vector<TopKPair> h_local(count);
    std::vector<TopKPair> h_expected_peer(count);
    std::vector<TopKPair> h_got_peer(count);

    const int my_rank   = transport.rank();
    const int peer_rank = 1 - my_rank;
    for (std::size_t i = 0; i < count; ++i) {
        h_local[i] = TopKPair{10.0f - static_cast<float>(i) * 0.01f + static_cast<float>(my_rank),
                              static_cast<std::int32_t>(my_rank * 100000 + static_cast<int>(i))};
        h_expected_peer[i] =
            TopKPair{10.0f - static_cast<float>(i) * 0.01f + static_cast<float>(peer_rank),
                     static_cast<std::int32_t>(peer_rank * 100000 + static_cast<int>(i))};
    }

    TopKPair* d_local = nullptr;
    TopKPair* d_peer  = nullptr;
    BENCH_CUDA_CHECK(cudaMalloc(&d_local, bytes));
    BENCH_CUDA_CHECK(cudaMalloc(&d_peer, bytes));
    BENCH_CUDA_CHECK(cudaMemcpy(d_local, h_local.data(), bytes, cudaMemcpyHostToDevice));
    BENCH_CUDA_CHECK(cudaMemset(d_peer, 0, bytes));

    transport.barrier();
    launch_tp2_exchange_topk(stream, transport.device_handle(), /*slot=*/2u, d_local, d_peer, kT,
                             kK);
    BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
    BENCH_CUDA_CHECK(cudaMemcpy(h_got_peer.data(), d_peer, bytes, cudaMemcpyDeviceToHost));

    for (std::size_t i = 0; i < count; ++i) {
        if (h_got_peer[i].logit != h_expected_peer[i].logit ||
            h_got_peer[i].token_id != h_expected_peer[i].token_id) {
            std::fprintf(stderr,
                         "[rank %d] TopK VERIFY FAIL at idx=%zu: got=(%.4f,%d) exp=(%.4f,%d)\n",
                         my_rank, i, h_got_peer[i].logit, h_got_peer[i].token_id,
                         h_expected_peer[i].logit, h_expected_peer[i].token_id);
            std::exit(1);
        }
    }

    BENCH_CUDA_CHECK(cudaFree(d_local));
    BENCH_CUDA_CHECK(cudaFree(d_peer));
    transport.barrier();
}

struct BenchStats {
    double p50_us;
    double p95_us;
    double mean_us;
    double step_80x_ms;
    double graph_80op_ms; // < 0 if not measured
    double unidir_gbps;
    double bidir_gbps;
};

BenchStats summarize(std::vector<double>& samples_us, std::size_t bytes, double graph_80op_ms) {
    std::sort(samples_us.begin(), samples_us.end());
    const std::size_t n = samples_us.size();
    const double sum    = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    const double mean   = sum / static_cast<double>(n);
    const double p50    = samples_us[n / 2];
    const double p95    = samples_us[std::min(n - 1, (n * 95) / 100)];
    const double unidir = (static_cast<double>(bytes) * 8.0) / (mean * 1e3);
    return BenchStats{
        .p50_us        = p50,
        .p95_us        = p95,
        .mean_us       = mean,
        .step_80x_ms   = (p50 * static_cast<double>(kStepOps)) / 1000.0,
        .graph_80op_ms = graph_80op_ms,
        .unidir_gbps   = unidir,
        .bidir_gbps    = 2.0 * unidir,
    };
}

void run_benchmark_mode(RdmaTransport& transport,
                        cudaStream_t stream,
                        __nv_bfloat16* d_in,
                        __nv_bfloat16* d_out,
                        const BenchOptions& opt,
                        bool use_graph) {
    const std::vector<int> token_counts = {1, 4, 8, 16, 32, 64, 128, 192, 512, 2048};
    const DeviceCommHandle h            = transport.device_handle();

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;
    BENCH_CUDA_CHECK(cudaEventCreate(&ev_start));
    BENCH_CUDA_CHECK(cudaEventCreate(&ev_stop));

    if (transport.rank() == 0) {
        std::printf("\n=== qwengine-rdma-bench | mode=%s | input=%s | rails=%s | threshold=%d B "
                    "| iters=%d ===\n",
                    use_graph ? "cudaGraphLaunch" : "direct",
                    opt.copy_in ? "copy-in" : "zero-copy",
                    transport.dual_rail_active() ? "DUAL (A+B)" : "SINGLE (A)",
                    opt.tp.dual_rail_threshold_bytes, opt.iters);
        if (use_graph) {
            std::printf("%6s %10s %9s %9s %9s %11s %12s %11s %11s\n",
                        "T", "Bytes", "p50(us)", "p95(us)", "mean(us)", "80x_p50(ms)",
                        "80op_gr(ms)", "Unidir(Gb/s)", "Bidir(Gb/s)");
        } else {
            std::printf("%6s %10s %9s %9s %9s %11s %11s %11s\n",
                        "T", "Bytes", "p50(us)", "p95(us)", "mean(us)", "80x_p50(ms)",
                        "Unidir(Gb/s)", "Bidir(Gb/s)");
        }
    }

    for (int T : token_counts) {
        const std::size_t num_elems = static_cast<std::size_t>(T) * kHiddenDim;
        const std::size_t bytes     = num_elems * sizeof(__nv_bfloat16);
        const bool is_large         = (bytes > kSmallSlotBytes);
        const std::uint32_t slot_a  = is_large ? kSmallSlots : 0u;
        const std::uint32_t slot_b  = is_large ? (kSmallSlots + 1u) : 1u;

        // Exact numerical check before timing this size.
        verify_allreduce_size(transport, stream, d_in, d_out, T, slot_a, slot_b);

        auto pick_input = [&](std::uint32_t slot) -> const __nv_bfloat16* {
            return opt.copy_in ? d_in : h.tx_buf_as<__nv_bfloat16>(slot);
        };

        std::vector<double> samples_us;
        samples_us.reserve(static_cast<std::size_t>(opt.iters));
        double graph_80op_ms = -1.0;

        if (!use_graph) {
            const std::uint32_t base_slot  = is_large ? kSmallSlots : 0u;
            const std::uint32_t slot_count = is_large ? kLargeSlots : kSmallSlots;

            transport.barrier();
            for (int i = 0; i < opt.warmup; ++i) {
                const std::uint32_t slot = base_slot + (static_cast<std::uint32_t>(i) % slot_count);
                launch_tp2_allreduce_bf16(stream, h, slot, pick_input(slot), d_out, num_elems);
            }
            BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            transport.barrier();

            for (int i = 0; i < opt.iters; ++i) {
                const std::uint32_t slot = base_slot + (static_cast<std::uint32_t>(i) % slot_count);
                BENCH_CUDA_CHECK(cudaEventRecord(ev_start, stream));
                launch_tp2_allreduce_bf16(stream, h, slot, pick_input(slot), d_out, num_elems);
                BENCH_CUDA_CHECK(cudaEventRecord(ev_stop, stream));
                BENCH_CUDA_CHECK(cudaEventSynchronize(ev_stop));
                float ms = 0.0f;
                BENCH_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                samples_us.push_back(static_cast<double>(ms) * 1000.0);
            }
        } else {
            // Capture two single-op graphs (ping-pong slot_a / slot_b) for per-op distribution.
            cudaGraph_t graphs[2]     = {nullptr, nullptr};
            cudaGraphExec_t execs[2]  = {nullptr, nullptr};
            const std::uint32_t pair_slots[2] = {slot_a, slot_b};

            for (int p = 0; p < 2; ++p) {
                BENCH_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                launch_tp2_allreduce_bf16(stream, h, pair_slots[p], pick_input(pair_slots[p]),
                                          d_out, num_elems);
                BENCH_CUDA_CHECK(cudaStreamEndCapture(stream, &graphs[p]));
                BENCH_CUDA_CHECK(cudaGraphInstantiate(&execs[p], graphs[p], 0));
            }

            // Capture an 80-op back-to-back graph (matching a 40-layer TP=2 decode step).
            cudaGraph_t step_graph    = nullptr;
            cudaGraphExec_t step_exec = nullptr;
            BENCH_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int op = 0; op < kStepOps; ++op) {
                const std::uint32_t slot = is_large
                                               ? (kSmallSlots + (static_cast<std::uint32_t>(op) & 1u))
                                               : static_cast<std::uint32_t>(op);
                launch_tp2_allreduce_bf16(stream, h, slot, pick_input(slot), d_out, num_elems);
            }
            BENCH_CUDA_CHECK(cudaStreamEndCapture(stream, &step_graph));
            BENCH_CUDA_CHECK(cudaGraphInstantiate(&step_exec, step_graph, 0));

            // Warmup & time single-op ping-pong cudaGraphLaunch.
            transport.barrier();
            for (int i = 0; i < opt.warmup; ++i) {
                BENCH_CUDA_CHECK(cudaGraphLaunch(execs[i & 1], stream));
            }
            BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            transport.barrier();

            for (int i = 0; i < opt.iters; ++i) {
                BENCH_CUDA_CHECK(cudaEventRecord(ev_start, stream));
                BENCH_CUDA_CHECK(cudaGraphLaunch(execs[i & 1], stream));
                BENCH_CUDA_CHECK(cudaEventRecord(ev_stop, stream));
                BENCH_CUDA_CHECK(cudaEventSynchronize(ev_stop));
                float ms = 0.0f;
                BENCH_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                samples_us.push_back(static_cast<double>(ms) * 1000.0);
            }

            // Warmup & time back-to-back 80-op graph replay.
            const int step_iters = std::max(5, opt.iters / kStepOps);
            transport.barrier();
            for (int i = 0; i < 3; ++i) {
                BENCH_CUDA_CHECK(cudaGraphLaunch(step_exec, stream));
            }
            BENCH_CUDA_CHECK(cudaStreamSynchronize(stream));
            transport.barrier();

            BENCH_CUDA_CHECK(cudaEventRecord(ev_start, stream));
            for (int i = 0; i < step_iters; ++i) {
                BENCH_CUDA_CHECK(cudaGraphLaunch(step_exec, stream));
            }
            BENCH_CUDA_CHECK(cudaEventRecord(ev_stop, stream));
            BENCH_CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float total_step_ms = 0.0f;
            BENCH_CUDA_CHECK(cudaEventElapsedTime(&total_step_ms, ev_start, ev_stop));
            graph_80op_ms = static_cast<double>(total_step_ms) / static_cast<double>(step_iters);

            BENCH_CUDA_CHECK(cudaGraphExecDestroy(step_exec));
            BENCH_CUDA_CHECK(cudaGraphDestroy(step_graph));
            for (int p = 0; p < 2; ++p) {
                BENCH_CUDA_CHECK(cudaGraphExecDestroy(execs[p]));
                BENCH_CUDA_CHECK(cudaGraphDestroy(graphs[p]));
            }
        }

        transport.barrier();
        if (transport.has_fatal_error()) {
            std::fprintf(stderr, "[rank %d] Transport fatal error: %s\n", transport.rank(),
                         transport.fatal_error_message().c_str());
            std::exit(1);
        }

        const BenchStats st = summarize(samples_us, bytes, graph_80op_ms);
        if (transport.rank() == 0) {
            if (use_graph) {
                std::printf("%6d %10zu %9.2f %9.2f %9.2f %11.3f %12.3f %11.2f %11.2f\n",
                            T, bytes, st.p50_us, st.p95_us, st.mean_us, st.step_80x_ms,
                            st.graph_80op_ms, st.unidir_gbps, st.bidir_gbps);
            } else {
                std::printf("%6d %10zu %9.2f %9.2f %9.2f %11.3f %11.2f %11.2f\n",
                            T, bytes, st.p50_us, st.p95_us, st.mean_us, st.step_80x_ms,
                            st.unidir_gbps, st.bidir_gbps);
            }
            std::fflush(stdout);
        }
    }

    BENCH_CUDA_CHECK(cudaEventDestroy(ev_stop));
    BENCH_CUDA_CHECK(cudaEventDestroy(ev_start));
}

} // namespace

int main(int argc, char** argv) {
    try {
        const BenchOptions opt = parse_args(argc, argv);

        BENCH_CUDA_CHECK(cudaSetDevice(0));
        cudaStream_t stream = nullptr;
        BENCH_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        RdmaTransport transport(opt.tp);
        if (transport.rank() == 0) {
            std::printf("[qwengine-rdma-bench] Connected TP=2 | master=%s:%d | rail_a=%s | "
                        "rail_b=%s (%s) | slab=%.1f MiB\n",
                        opt.tp.master_addr.c_str(), opt.tp.master_port, opt.tp.rail_a_dev.c_str(),
                        opt.tp.rail_b_dev.c_str(),
                        transport.dual_rail_active() ? "ACTIVE" : "INACTIVE",
                        static_cast<double>(transport.layout().total_bytes) / (1024.0 * 1024.0));
        }

        // Verify TopK exchange first.
        verify_exchange_topk(transport, stream);
        if (transport.rank() == 0) {
            std::printf("[qwengine-rdma-bench] TopK exchange (T=16, K=32) verified bit-for-bit.\n");
        }

        // Allocate device buffers large enough for T = 2048 (8 MiB BF16).
        const std::size_t max_bytes = 2048ULL * kHiddenDim * sizeof(__nv_bfloat16);
        __nv_bfloat16* d_in         = nullptr;
        __nv_bfloat16* d_out        = nullptr;
        BENCH_CUDA_CHECK(cudaMalloc(&d_in, max_bytes));
        BENCH_CUDA_CHECK(cudaMalloc(&d_out, max_bytes));

        if (opt.mode == GraphMode::Direct || opt.mode == GraphMode::Both) {
            run_benchmark_mode(transport, stream, d_in, d_out, opt, /*use_graph=*/false);
        }
        if (opt.mode == GraphMode::Graph || opt.mode == GraphMode::Both) {
            run_benchmark_mode(transport, stream, d_in, d_out, opt, /*use_graph=*/true);
        }

        transport.barrier();
        BENCH_CUDA_CHECK(cudaFree(d_out));
        BENCH_CUDA_CHECK(cudaFree(d_in));
        BENCH_CUDA_CHECK(cudaStreamDestroy(stream));
        transport.shutdown();

        if (transport.rank() == 0) {
            std::printf("[qwengine-rdma-bench] DONE (all sizes verified bit-for-bit).\n");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
