// GPU + host kernel tests for PLE hashing/dequant/mix and GR norm_down (Qwen4-35B-A3B dims).
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_verify_penalty_order() {
    // The repeated draft drops out of the first row's top-20. Its replacement
    // must enter the verify row from outside that shortlist.
    constexpr int vocab = 32;
    constexpr int k = 20;
    float logits[2 * vocab];
    for (int i = 0; i < 2 * vocab; ++i) logits[i] = -0.05f * (i % vocab);
    SamplingConfig configs[2]{};
    for (auto& cfg : configs) cfg.presence_penalty = 1.5f;
    const int drafts[2] = {0, 0};
    LocalTopKEntry entries[2 * k];
    DeviceBuffer xs(sizeof(logits)), cs(sizeof(configs)), ds(sizeof(drafts)), ys(sizeof(entries));
    xs.copy_from_host(logits, sizeof(logits));
    cs.copy_from_host(configs, sizeof(configs));
    ds.copy_from_host(drafts, sizeof(drafts));
    head_local_topk_batched(static_cast<float*>(xs.p), 2, vocab, 0, k,
                            static_cast<SamplingConfig*>(cs.p), nullptr,
                            static_cast<LocalTopKEntry*>(ys.p), nullptr,
                            static_cast<int*>(ds.p), 2);
    ys.copy_to_host(entries, sizeof(entries));
    for (int i = 0; i < k; ++i) {
        require(entries[i].token_id == i, "unadjusted anchor row");
        require(entries[k + i].token_id == i + 1, "full-vocabulary verify penalty");
    }
}

void test_tp2_dense_bf16_registry() {
    using E = LinearEpilogue;
    for (int rows : {6144, 4608})
        require(linear_bf16_registered(rows, 2048, E::StoreBf16), "TP=2 attention projection");
    require(linear_bf16_registered(512, 2048, E::SwiGlu), "TP=2 shared gate/up");
    require(linear_bf16_registered(2048, 256, E::SharedScale), "TP=2 shared down");
    for (int rows : {124160, 49152, 32768})
        require(linear_bf16_registered(rows, 2048, E::StoreF32), "BF16 vocabulary projection");
}

void test_filtered_penalty_logits() {
    // IDs 0..27 outrank the allowed tokens before masking. Exercise both TP offsets
    // and prompt membership independent of generated multiplicity.
    constexpr int offset = 32, width = 32, k = 4;
    float logits[width];
    std::fill_n(logits, width, 100.0f);
    logits[28] = 8; logits[29] = -2; logits[30] = 6; logits[31] = 1;
    int counts[2 * width]{};
    counts[offset + 28] = kPromptSeen;
    counts[offset + 29] = kPromptSeen + 2;
    counts[offset + 30] = 1;
    SamplingConfig cfg{};
    cfg.repetition_penalty = 2;
    cfg.frequency_penalty = 0.5f;
    cfg.presence_penalty = 1;
    DeviceBuffer xs(sizeof(logits)), cs(sizeof(cfg)), hist(sizeof(counts)), ys(k * sizeof(LocalTopKEntry));
    xs.copy_from_host(logits, sizeof(logits));
    hist.copy_from_host(counts, sizeof(counts));
    cfg.token_counts = static_cast<int*>(hist.p);
    cfg.target_filter.size = k;
    for (int i = 0; i < k; ++i) cfg.target_filter.ids_inline[i] = offset + 28 + i;
    cs.copy_from_host(&cfg, sizeof(cfg));
    head_local_topk(static_cast<float*>(xs.p), 1, width, offset, k,
                    static_cast<SamplingConfig*>(cs.p), nullptr, static_cast<LocalTopKEntry*>(ys.p), nullptr);
    LocalTopKEntry got[k];
    ys.copy_to_host(got, sizeof(got));
    const int ids[k]{60, 62, 63, 61};
    const float expected[k]{4, 1.5f, 1, -6};
    for (int i = 0; i < k; ++i)
        require(got[i].token_id == ids[i] && got[i].logit == expected[i], "masked logit with repetition");
}

void test_replay_sample() {
    constexpr int vocab = 512, rows = 3;
    std::vector<float> logits(std::size_t(rows) * dims::kVocab);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < vocab; ++j) logits[std::size_t(i) * dims::kVocab + j] = 0.02f * ((i + j) % 17);
    SamplingConfig cfg{};
    cfg.temperature = 0.9f; cfg.top_p = 0.8f; cfg.replay_seed = true;
    const int pos[rows]{41, 42, 43};
    DeviceBuffer xs(logits.size() * sizeof(float)), cs(sizeof(cfg)), ps(sizeof(pos));
    DeviceBuffer ws(sampling_workspace_bytes(vocab, rows)), ys(sizeof(pos)), ref(sizeof(pos));
    DeviceBuffer vs(speculative_accept_workspace_bytes(vocab, rows - 1)), ints(5 * sizeof(int));
    xs.copy_from_host(logits.data(), xs.bytes);
    ps.copy_from_host(pos, sizeof(pos));
    auto* fields = static_cast<int*>(ints.p);
    for (int seed = 0; seed < 16; ++seed) {
        cfg.seed = seed;
        cs.copy_from_host(&cfg, sizeof(cfg));
        sample(static_cast<float*>(xs.p), rows, vocab, static_cast<SamplingConfig*>(cs.p),
               static_cast<int*>(ps.p), kSamplePurposeDecode, static_cast<int*>(ref.p), ws.p, ws.bytes, nullptr);
        int expected[rows], actual[rows];
        ref.copy_to_host(expected, sizeof(expected));
        const int setup[4]{41, 2, 0, 0};
        ints.copy_from_host(setup, sizeof(setup));
        speculative_accept(nullptr, static_cast<float*>(xs.p), static_cast<int*>(ref.p), fields + 1,
                           2, vocab, static_cast<SamplingConfig*>(cs.p), fields, fields + 2,
                           static_cast<int*>(ys.p), fields + 3, fields + 4, vs.p, vs.bytes, nullptr);
        ys.copy_to_host(actual, sizeof(actual));
        require(std::equal(actual, actual + rows, expected), "seeded verification changed target draws");
    }
}

void test_head_local_topk_vectorized_and_split() {
    // Exhaustive bit-exact verification of head_local_topk & head_local_topk_batched across
    // T={1, 8, 24}, V_local=124160, both single-CTA and multi-CTA split_ws, with:
    //   - exact ties (+0.0f vs -0.0f, equal positive logits, lower global_id wins)
    //   - NaN and -INFINITY rows
    //   - positive presence/frequency penalties (prefilter-enabled fast path)
    //   - negative penalties (fallback path)
    constexpr int32_t V_local = 124160;
    constexpr int32_t v_off   = 124160;
    constexpr int32_t K       = 20;
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 4.0f);

    DeviceBuffer split_ws(64 * 20 * sizeof(unsigned long long));
    auto check_case = [&](int32_t T, float pres, float freq, bool inject_nan_row, bool use_split) {
        std::vector<float> h_logits(std::size_t(T) * V_local);
        for (auto& v : h_logits) v = dist(rng);
        for (int t = 0; t < T; ++t) {
            h_logits[std::size_t(t) * V_local + 7]           = 42.0f;
            h_logits[std::size_t(t) * V_local + 50000]       = 42.0f;
            h_logits[std::size_t(t) * V_local + V_local - 1] = 43.25f;
            h_logits[std::size_t(t) * V_local + 1234]        = -0.0f;
            h_logits[std::size_t(t) * V_local + 123]         = +0.0f;
        }
        if (inject_nan_row && T >= 2) {
            for (int v = 0; v < V_local; ++v) h_logits[std::size_t(1) * V_local + v] = std::nanf("");
            h_logits[std::size_t(1) * V_local + 900] = -INFINITY;
            h_logits[std::size_t(1) * V_local + 12]  = -INFINITY;
        }

        std::vector<int32_t> h_counts(dims::kVocab, 0);
        if (pres != 0.0f || freq != 0.0f) {
            h_counts[v_off + V_local - 1] = 2;
            h_counts[v_off + 7]           = 1;
            h_counts[v_off + 50000]       = 3;
        }
        DeviceBuffer d_counts(h_counts.size() * sizeof(int32_t));
        d_counts.copy_from_host(h_counts.data(), d_counts.bytes);

        std::vector<SamplingConfig> h_cfgs(static_cast<std::size_t>(T));
        for (auto& c : h_cfgs) {
            c.presence_penalty  = pres;
            c.frequency_penalty = freq;
            c.token_counts      = (pres != 0.0f || freq != 0.0f)
                                      ? static_cast<int32_t*>(d_counts.p)
                                      : nullptr;
        }
        DeviceBuffer d_logits(h_logits.size() * sizeof(float));
        DeviceBuffer d_cfgs(h_cfgs.size() * sizeof(SamplingConfig));
        DeviceBuffer d_out(std::size_t(T) * K * sizeof(LocalTopKEntry));
        d_logits.copy_from_host(h_logits.data(), d_logits.bytes);
        d_cfgs.copy_from_host(h_cfgs.data(), d_cfgs.bytes);

        head_local_topk_batched(static_cast<const float*>(d_logits.p), T, V_local, v_off, K,
                                static_cast<const SamplingConfig*>(d_cfgs.p), nullptr,
                                static_cast<LocalTopKEntry*>(d_out.p), nullptr, nullptr, 1,
                                use_split ? static_cast<unsigned long long*>(split_ws.p) : nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<LocalTopKEntry> got(std::size_t(T) * K);
        d_out.copy_to_host(got.data(), d_out.bytes);

        // Verify rows 0, 1 (if present), and T-1 against exact CPU sort oracle.
        std::vector<int> rows_to_check{0};
        if (T > 1) rows_to_check.push_back(1);
        if (T > 2) rows_to_check.push_back(T - 1);
        for (int t : rows_to_check) {
            std::vector<std::pair<float, int32_t>> ref(V_local);
            for (int v = 0; v < V_local; ++v) {
                float x = h_logits[std::size_t(t) * V_local + v];
                if (std::isnan(x)) {
                    x = -INFINITY;
                } else if (pres != 0.0f || freq != 0.0f) {
                    const int cnt = h_counts[v_off + v];
                    if (cnt > 0) x -= pres;
                    if (freq != 0.0f) x -= freq * float(cnt);
                }
                if (x == 0.0f) x = 0.0f;
                ref[v] = {x, v_off + v};
            }
            std::partial_sort(ref.begin(), ref.begin() + K, ref.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (int j = 0; j < K; ++j) {
                const auto& g = got[std::size_t(t) * K + j];
                if (g.token_id != ref[j].second || g.logit != ref[j].first) {
                    std::cerr << "FAIL head_local_topk T=" << T << " split=" << use_split
                              << " pres=" << pres << " row=" << t << " rank=" << j
                              << " got=(" << g.token_id << "," << g.logit << ")"
                              << " ref=(" << ref[j].second << "," << ref[j].first << ")\n";
                    std::exit(1);
                }
            }
        }
    };

    check_case(1, 0.0f, 0.0f, false, true);
    check_case(8, 0.0f, 0.0f, true, false);
    check_case(8, 0.0f, 0.0f, true, true);
    check_case(8, 1.5f, 0.25f, true, true);
    check_case(4, -0.5f, 0.0f, false, true);
    check_case(24, 1.5f, 0.0f, false, true);
    std::cout << "  head_local_topk vectorized + split-V bit-exact ok\n";
}

void test_ngram_hashing() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 10007 + h * 13;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    const int32_t toks[4] = {10, 20, p.eos, 30};
    uint64_t ids[4 * io::kNgramHeads] = {};
    auto hist = io::NgramHistory::start(p.eos);
    io::ngram_row_ids(p, toks, 4, hist, ids);

    // Token 3 follows eos: h1 = eos, so h2 must reset to eos (not 20).
    const int64_t m2 = (int64_t(30) * p.multipliers[0]) ^ (int64_t(p.eos) * p.multipliers[1]);
    const int64_t m3 = m2 ^ (int64_t(p.eos) * p.multipliers[2]);
    for (int h = 0; h < 8; ++h) {
        const uint64_t want = uint64_t(m2 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "bigram hash mismatch after EOS");
    }
    for (int h = 8; h < 16; ++h) {
        const uint64_t want = uint64_t(m3 % p.head_sizes[h] + p.head_offsets[h]);
        require(ids[3 * io::kNgramHeads + h] == want, "trigram hash mismatch after EOS reset");
    }

    // Streaming one token at a time must match batched computation.
    uint64_t stream_ids[4 * io::kNgramHeads] = {};
    auto hcur = io::NgramHistory::start(p.eos);
    for (int t = 0; t < 4; ++t) {
        io::ngram_row_ids(p, &toks[t], 1, hcur, &stream_ids[t * io::kNgramHeads]);
        hcur = hcur.advanced(&toks[t], 1, p.eos);
    }
    for (int i = 0; i < 4 * io::kNgramHeads; ++i) {
        require(ids[i] == stream_ids[i], "streaming vs batched ngram_row_ids mismatch");
    }
    std::cout << "  ngram_row_ids ok\n";
}

void test_ple_dequant() {
    constexpr int T = 7;
    constexpr float kScale = 0.005126953125f;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_rows(std::size_t(T) * dims::kHidden);
    for (auto& b : h_rows) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    DeviceBuffer d_rows(h_rows.size());
    DeviceBuffer d_E(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_rows.p, h_rows.data(), h_rows.size(), cudaMemcpyHostToDevice));
    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E.p), nullptr);
    std::vector<__nv_bfloat16> h_E(std::size_t(T) * dims::kHidden);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E.p, h_E.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double max_err = 0.0;
    for (std::size_t i = 0; i < h_rows.size(); ++i) {
        __nv_fp8_e4m3 f8;
        f8.__x = h_rows[i];
        const float want = __bfloat162float(__float2bfloat16(float(f8) * kScale));
        const float got  = __bfloat162float(h_E[i]);
        max_err = std::max(max_err, std::fabs(double(got - want)));
    }
    std::cout << "  ple_dequant max_abs_err=" << max_err << "\n";
    require(max_err < 1e-6, "ple_dequant mismatch");
}

void test_ple_gather_dequant_device() {
    io::PleParams p{};
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 2000003LL;
    p.multipliers[2] = 3000017LL;
    p.eos            = 248046;
    p.weight_scale   = 0.005126953125f;
    int64_t off      = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 101 + h * 7;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }
    p.total_rows = uint64_t(off);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> exp_dist(1, 13);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    std::vector<uint8_t> h_table(std::size_t(p.total_rows) * io::kNgramRowBytes);
    for (auto& b : h_table) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));

    const std::vector<int32_t> h_toks = {17, 42, p.eos, 99, 1234, 5678, 7};
    const int T                       = int(h_toks.size());
    const io::NgramHistory hist{55, 88};

    // Host reference: ngram_row_ids + gather + ple_dequant
    std::vector<uint64_t> ids(std::size_t(T) * io::kNgramHeads);
    io::ngram_row_ids(p, h_toks.data(), T, hist, ids.data());
    std::vector<uint8_t> h_gathered(std::size_t(T) * dims::kHidden);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::memcpy(h_gathered.data() + i * io::kNgramRowBytes,
                    h_table.data() + ids[i] * io::kNgramRowBytes, io::kNgramRowBytes);
    }

    DeviceBuffer d_table(h_table.size());
    DeviceBuffer d_gathered(h_gathered.size());
    DeviceBuffer d_toks(h_toks.size() * sizeof(int32_t));
    DeviceBuffer d_hist(2 * sizeof(int32_t));
    DeviceBuffer d_E_ref(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_E_host(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_E_dev(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
    const int32_t h_hist[2] = {hist.prev1, hist.prev2};
    CUDA_CHECK(cudaMemcpy(d_table.p, h_table.data(), h_table.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gathered.p, h_gathered.data(), h_gathered.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_toks.p, h_toks.data(), d_toks.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist.p, h_hist, sizeof(h_hist), cudaMemcpyHostToDevice));

    PleDeviceTable dt{};
    dt.data         = static_cast<const uint8_t*>(d_table.p);
    dt.eos          = p.eos;
    dt.weight_scale = p.weight_scale;
    std::copy_n(p.multipliers, 3, dt.multipliers);
    std::copy_n(p.head_sizes, io::kNgramHeads, dt.head_sizes);
    std::copy_n(p.head_offsets, io::kNgramHeads, dt.head_offsets);

    ple_dequant(static_cast<const uint8_t*>(d_gathered.p), T, p.weight_scale,
                static_cast<__nv_bfloat16*>(d_E_ref.p), nullptr);
    ple_gather_dequant(dt, static_cast<const int32_t*>(d_toks.p), T, nullptr, hist.prev1,
                       hist.prev2, static_cast<__nv_bfloat16*>(d_E_host.p), nullptr);
    ple_gather_dequant(dt, static_cast<const int32_t*>(d_toks.p), T,
                       static_cast<const int32_t*>(d_hist.p), 0, 0,
                       static_cast<__nv_bfloat16*>(d_E_dev.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> ref_bits(std::size_t(T) * dims::kHidden);
    std::vector<uint16_t> host_bits(ref_bits.size());
    std::vector<uint16_t> dev_bits(ref_bits.size());
    CUDA_CHECK(cudaMemcpy(ref_bits.data(), d_E_ref.p, d_E_ref.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_bits.data(), d_E_host.p, d_E_host.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dev_bits.data(), d_E_dev.p, d_E_dev.bytes, cudaMemcpyDeviceToHost));
    require(ref_bits == host_bits, "ple_gather_dequant (host history) not bit-exact");
    require(ref_bits == dev_bits, "ple_gather_dequant (device history) not bit-exact");
    std::cout << "  ple_gather_dequant (device VRAM) bit-exact ok\n";
}

void test_warp_bitonic_sampling() {
    constexpr int32_t kDomain = 32768;
    constexpr int32_t kRows   = 2;
    std::mt19937 rng(12345);
    std::normal_distribution<float> ndist(0.0f, 3.0f);

    std::vector<float> h_logits(std::size_t(kRows) * kDomain);
    for (auto& v : h_logits) v = ndist(rng);
    // Inject controlled spikes so top-20 ordering and penalty adjustment are non-trivial.
    h_logits[1234]          = 14.5f;
    h_logits[20001]         = 13.8f;
    h_logits[kDomain + 777] = 15.2f;

    std::vector<int32_t> h_idmap(kDomain);
    for (int32_t i = 0; i < kDomain; ++i) h_idmap[std::size_t(i)] = i * 3 + 5;
    std::vector<int32_t> h_counts(dims::kVocab, 0);
    h_counts[std::size_t(h_idmap[1234])] = 2;
    const int32_t h_overlay[1]           = {h_idmap[20001]};
    const int32_t h_pos[kRows]           = {10, 11};
    const uint32_t h_draw                = 7u;

    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    DeviceBuffer d_idmap(h_idmap.size() * sizeof(int32_t));
    DeviceBuffer d_counts(h_counts.size() * sizeof(int32_t));
    DeviceBuffer d_overlay(sizeof(h_overlay));
    DeviceBuffer d_pos(sizeof(h_pos));
    DeviceBuffer d_draw(sizeof(h_draw));
    DeviceBuffer d_out(sizeof(int32_t) * kRows);
    DeviceBuffer d_dist(sizeof(DraftDistribution) * kRows);
    DeviceBuffer d_cfg(sizeof(SamplingConfig));
    const std::size_t ws_bytes = sampling_workspace_bytes(kDomain, kRows);
    DeviceBuffer d_ws(ws_bytes);

    CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), d_logits.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idmap.p, h_idmap.data(), d_idmap.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_counts.p, h_counts.data(), d_counts.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_overlay.p, h_overlay, sizeof(h_overlay), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_draw.p, &h_draw, sizeof(h_draw), cudaMemcpyHostToDevice));

    // 1. Greedy with presence+frequency penalty + overlay
    SamplingConfig cfg{};
    cfg.temperature       = 0.0f;
    cfg.top_k             = 20;
    cfg.top_p             = 0.95f;
    cfg.presence_penalty  = 1.5f;
    cfg.frequency_penalty = 0.5f;
    cfg.seed              = 99999ULL;
    cfg.token_counts      = static_cast<int32_t*>(d_counts.p);
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    sample_drafts(static_cast<const float*>(d_logits.p), kRows, kDomain, kDomain,
                  static_cast<const int32_t*>(d_idmap.p),
                  static_cast<const SamplingConfig*>(d_cfg.p),
                  static_cast<const int32_t*>(d_pos.p), 2, static_cast<const uint32_t*>(d_draw.p),
                  static_cast<const int32_t*>(d_overlay.p), 1, static_cast<int32_t*>(d_out.p),
                  static_cast<DraftDistribution*>(d_dist.p), d_ws.p, d_ws.bytes, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_greedy[kRows] = {};
    CUDA_CHECK(cudaMemcpy(got_greedy, d_out.p, sizeof(got_greedy), cudaMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) {
        float best_v = -1e30f;
        int best_i   = -1;
        for (int i = 0; i < kDomain; ++i) {
            int cnt = h_counts[std::size_t(h_idmap[std::size_t(i)])] +
                      (h_idmap[std::size_t(i)] == h_overlay[0] ? 1 : 0);
            float v = h_logits[std::size_t(r) * kDomain + std::size_t(i)];
            if (cnt > 0) v -= cfg.presence_penalty;
            v -= cfg.frequency_penalty * float(cnt);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        require(got_greedy[r] == h_idmap[std::size_t(best_i)],
                "sample_drafts greedy with penalties mismatch");
    }

    // 2. Stochastic top-k/top-p with penalties + DraftDistribution verification
    cfg.temperature = 0.8f;
    cfg.top_k       = 12;
    cfg.top_p       = 0.9f;
    CUDA_CHECK(cudaMemcpy(d_cfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
    sample_drafts(static_cast<const float*>(d_logits.p), kRows, kDomain, kDomain,
                  static_cast<const int32_t*>(d_idmap.p),
                  static_cast<const SamplingConfig*>(d_cfg.p),
                  static_cast<const int32_t*>(d_pos.p), 2, static_cast<const uint32_t*>(d_draw.p),
                  static_cast<const int32_t*>(d_overlay.p), 1, static_cast<int32_t*>(d_out.p),
                  static_cast<DraftDistribution*>(d_dist.p), d_ws.p, d_ws.bytes, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t got_tok[kRows]          = {};
    DraftDistribution got_dist[kRows] = {};
    CUDA_CHECK(cudaMemcpy(got_tok, d_out.p, sizeof(got_tok), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_dist, d_dist.p, sizeof(got_dist), cudaMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) {
        std::vector<std::pair<float, int>> items(kDomain);
        for (int i = 0; i < kDomain; ++i) {
            int cnt = h_counts[std::size_t(h_idmap[std::size_t(i)])] +
                      (h_idmap[std::size_t(i)] == h_overlay[0] ? 1 : 0);
            float v = h_logits[std::size_t(r) * kDomain + std::size_t(i)];
            if (cnt > 0) v -= cfg.presence_penalty;
            v -= cfg.frequency_penalty * float(cnt);
            items[std::size_t(i)] = {v, i};
        }
        std::partial_sort(items.begin(), items.begin() + cfg.top_k, items.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        require(got_dist[r].n >= 1 && got_dist[r].n <= cfg.top_k, "bad DraftDistribution support");
        float psum = 0.0f;
        bool found = false;
        for (int j = 0; j < got_dist[r].n; ++j) {
            require(got_dist[r].ids[j] == h_idmap[std::size_t(items[std::size_t(j)].second)],
                    "warp-bitonic top-k id order mismatch");
            psum += got_dist[r].probs[j];
            if (got_dist[r].ids[j] == got_tok[r]) found = true;
        }
        require(std::fabs(psum - 1.0f) < 1e-4f, "DraftDistribution probabilities do not sum to 1");
        require(found, "sampled draft token outside DraftDistribution support");
    }
    std::cout << "  warp-bitonic sampling & sample_drafts ok\n";
}

void test_gr_norm_down_equivalence() {
    // Compare fused gr_norm_down against unfused gr_norm + linear_fp8(256, 8192, SiluQuarter).
    constexpr int T = 4;
    std::mt19937 rng(99);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_X(std::size_t(T) * dims::kStreamHidden);
    std::vector<float> h_norm(dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_inj(std::size_t(dims::kStreams) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_down_bf16(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    for (auto& v : h_X) v = ndist(rng);
    for (auto& v : h_norm) v = 1.0f + 0.1f * ndist(rng);
    for (auto& v : h_inj) v = __float2bfloat16(0.05f * ndist(rng));
    for (auto& v : h_down_bf16) v = __float2bfloat16(0.03f * ndist(rng));

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_norm(h_norm.size() * sizeof(float));
    DeviceBuffer d_inj(h_inj.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_bf16(h_down_bf16.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_down_codes(std::size_t(dims::kGrLowRank) * dims::kStreamHidden);
    DeviceBuffer d_down_scales(std::size_t(dims::kGrLowRank) * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), d_X.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_bf16.p, h_down_bf16.data(), d_down_bf16.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_down_bf16.p), dims::kGrLowRank,
                             dims::kStreamHidden, static_cast<uint8_t*>(d_down_codes.p),
                             static_cast<__nv_bfloat16*>(d_down_scales.p), nullptr);

    DeviceBuffer d_Xn1(T * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_Xn2(T * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_inj1(T * dims::kStreams * sizeof(float));
    DeviceBuffer d_inj2(T * dims::kStreams * sizeof(float));
    DeviceBuffer d_r1(T * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    DeviceBuffer d_r2(T * dims::kGrLowRankPadded * sizeof(__nv_bfloat16));
    d_r1.fill(0);
    d_r2.fill(0);

    gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
            static_cast<const __nv_bfloat16*>(d_inj.p), static_cast<__nv_bfloat16*>(d_Xn1.p),
            static_cast<float*>(d_inj1.p), nullptr);
    Fp8RowWeight w{static_cast<const uint8_t*>(d_down_codes.p),
                   static_cast<const __nv_bfloat16*>(d_down_scales.p), dims::kGrLowRank,
                   dims::kStreamHidden};
    const std::size_t ws_bytes = linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, T);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn1.p), T, w,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r1.p)), d_ws.p, d_ws.bytes, nullptr);

    gr_norm_down(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_norm.p),
                 static_cast<const __nv_bfloat16*>(d_inj.p),
                 static_cast<const uint8_t*>(d_down_codes.p),
                 static_cast<const __nv_bfloat16*>(d_down_scales.p),
                 static_cast<__nv_bfloat16*>(d_Xn2.p), static_cast<float*>(d_inj2.p),
                 static_cast<__nv_bfloat16*>(d_r2.p), nullptr);

    std::vector<__nv_bfloat16> h_r1(T * dims::kGrLowRankPadded), h_r2(T * dims::kGrLowRankPadded);
    std::vector<float> h_i1(T * 4), h_i2(T * 4);
    CUDA_CHECK(cudaMemcpy(h_r1.data(), d_r1.p, d_r1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_r2.data(), d_r2.p, d_r2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_i1.data(), d_inj1.p, d_inj1.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_i2.data(), d_inj2.p, d_inj2.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double r_err = 0.0, r_ref = 0.0;
    for (std::size_t i = 0; i < h_r1.size(); ++i) {
        const double a = __bfloat162float(h_r1[i]);
        const double b = __bfloat162float(h_r2[i]);
        r_err += (a - b) * (a - b);
        r_ref += a * a;
    }
    double i_err = 0.0;
    for (std::size_t i = 0; i < h_i1.size(); ++i) i_err = std::max(i_err, std::fabs(double(h_i1[i] - h_i2[i])));
    const double rel = std::sqrt(r_err / r_ref);
    std::cout << "  gr_norm_down vs unfused rel_rmse=" << rel << " inj_max_err=" << i_err << "\n";
    require(rel < 1e-2 && i_err < 1e-4, "gr_norm_down equivalence failed");
}

void test_gdn_record_and_fold_head_batched() {
    constexpr int32_t kTp = 2;
    constexpr int32_t kB  = 6;
    constexpr int32_t kT  = 4;
    constexpr int32_t kSlots = 6;
    constexpr int32_t kLayer = 7;  // exercise non-zero layer offset
    const int32_t conv_c = gdn_dims::conv_channels(kTp);
    const int32_t qkvz_ld = gdn_dims::qkvz_ld(kTp);
    const int32_t v_heads = gdn_dims::value_heads(kTp);
    const int32_t v_dim   = gdn_dims::value_dim(kTp);

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
    std::uniform_real_distribution<float> gd(-1.5f, -0.05f);
    std::uniform_real_distribution<float> bd(0.05f, 0.8f);

    const std::size_t pool_bytes = gdn_state_pool_bytes(kSlots, kTp);
    const std::size_t rec_bytes  = gdn_records_bytes(kTp, kB);

    DeviceBuffer d_pool_ref(pool_bytes);
    DeviceBuffer d_pool_a(pool_bytes);
    DeviceBuffer d_pool_b(pool_bytes);
    DeviceBuffer d_recs(rec_bytes);
    d_pool_ref.fill(0);
    d_recs.fill(0);

    GdnStatePool pool_ref = gdn_state_pool_bind(d_pool_ref.p, d_pool_ref.bytes, kSlots, kTp);
    GdnStatePool pool_a   = gdn_state_pool_bind(d_pool_a.p, d_pool_a.bytes, kSlots, kTp);
    GdnStatePool pool_b   = gdn_state_pool_bind(d_pool_b.p, d_pool_b.bytes, kSlots, kTp);
    GdnRecords recs       = gdn_records_bind(d_recs.p, d_recs.bytes, kTp, kB);

    // Seed initial recurrent & conv state for layer kLayer across all slots.
    const std::size_t rec_elems  = gdn_dims::recurrent_layer_elems(kTp);
    const std::size_t conv_elems = gdn_dims::conv_layer_elems(kTp);
    std::vector<float> h_init_rec(rec_elems);
    std::vector<__nv_bfloat16> h_init_conv(conv_elems);
    for (int32_t s = 0; s < kSlots; ++s) {
        for (auto& v : h_init_rec) v = ud(rng);
        for (auto& v : h_init_conv) v = __float2bfloat16(ud(rng));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(pool_ref, s, kLayer), h_init_rec.data(),
                              rec_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(pool_ref, s, kLayer), h_init_conv.data(),
                              conv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_pool_a.p, d_pool_ref.p, pool_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_pool_b.p, d_pool_ref.p, pool_bytes, cudaMemcpyDeviceToDevice));

    // Random inputs [kB * kT][qkvz_ld], conv_w [conv_c][4], g/beta [kB * kT][v_heads].
    std::vector<__nv_bfloat16> h_qkvz(std::size_t(kB * kT) * qkvz_ld);
    for (auto& v : h_qkvz) v = __float2bfloat16(ud(rng));
    std::vector<float> h_conv_w(std::size_t(conv_c) * 4);
    for (auto& v : h_conv_w) v = ud(rng);
    std::vector<float> h_g(std::size_t(kB * kT) * v_heads);
    std::vector<float> h_beta(std::size_t(kB * kT) * v_heads);
    for (auto& v : h_g) v = gd(rng);
    for (auto& v : h_beta) v = bd(rng);

    const std::vector<int32_t> h_slots   = {3, 0, 5, 1, 2, -1};  // slot 5 padded (-1)
    const std::vector<int32_t> h_commits = {0, 1, 2, 3, 4, 2};

    DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_conv_w(h_conv_w.size() * sizeof(float));
    DeviceBuffer d_g(h_g.size() * sizeof(float));
    DeviceBuffer d_beta(h_beta.size() * sizeof(float));
    DeviceBuffer d_slots(h_slots.size() * sizeof(int32_t));
    DeviceBuffer d_commits(h_commits.size() * sizeof(int32_t));
    DeviceBuffer d_conv_out(std::size_t(kB * kT) * conv_c * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_rec(std::size_t(kB * kT) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_core_step(std::size_t(kB) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_qkvz_step(std::size_t(kB) * qkvz_ld * sizeof(__nv_bfloat16));
    DeviceBuffer d_g_step(std::size_t(kB) * v_heads * sizeof(float));
    DeviceBuffer d_beta_step(std::size_t(kB) * v_heads * sizeof(float));
    DeviceBuffer d_conv_step(std::size_t(kB) * conv_c * sizeof(__nv_bfloat16));
    DeviceBuffer d_slots_step(kB * sizeof(int32_t));

    CUDA_CHECK(cudaMemcpy(d_qkvz.p, h_qkvz.data(), d_qkvz.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_w.p, h_conv_w.data(), d_conv_w.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g.p, h_g.data(), d_g.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta.p, h_beta.data(), d_beta.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slots.p, h_slots.data(), d_slots.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_commits.p, h_commits.data(), d_commits.bytes, cudaMemcpyHostToDevice));

    // Path A & B: batched record + batched head-sweep fold (ctas=0 AND ctas=12 persistent).
    gdn_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                            static_cast<const float*>(d_conv_w.p), pool_a, kLayer, kB, kT,
                            static_cast<const int32_t*>(d_slots.p), recs,
                            static_cast<__nv_bfloat16*>(d_conv_out.p), nullptr);
    gdn_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                                 static_cast<const float*>(d_g.p),
                                 static_cast<const float*>(d_beta.p), pool_a, kLayer, kB, kT,
                                 static_cast<const int32_t*>(d_slots.p), recs,
                                 static_cast<__nv_bfloat16*>(d_core_rec.p), nullptr);
    gdn_fold_batched(pool_a, recs, kB, kT, static_cast<const int32_t*>(d_slots.p),
                     static_cast<const int32_t*>(d_commits.p), nullptr, /*ctas=*/0, kLayer,
                     kLayer + 1);
    gdn_fold_batched(pool_b, recs, kB, kT, static_cast<const int32_t*>(d_slots.p),
                     static_cast<const int32_t*>(d_commits.p), nullptr, /*ctas=*/12, kLayer,
                     kLayer + 1);

    // Reference: step-by-step gdn_conv_decode_batched + gdn_recurrent_decode_batched for t=0..kT-1.
    std::vector<uint16_t> h_core_rec_bits(std::size_t(kB * kT) * v_dim);
    CUDA_CHECK(cudaMemcpy(h_core_rec_bits.data(), d_core_rec.p, d_core_rec.bytes,
                          cudaMemcpyDeviceToHost));
    for (int32_t t = 0; t < kT; ++t) {
        std::vector<int32_t> step_slots(kB, -1);
        std::vector<__nv_bfloat16> step_qkvz(std::size_t(kB) * qkvz_ld);
        std::vector<float> step_g(std::size_t(kB) * v_heads);
        std::vector<float> step_beta(std::size_t(kB) * v_heads);
        for (int32_t b = 0; b < kB; ++b) {
            if (h_slots[b] >= 0 && t < h_commits[b]) step_slots[b] = h_slots[b];
            std::memcpy(step_qkvz.data() + std::size_t(b) * qkvz_ld,
                        h_qkvz.data() + std::size_t(b * kT + t) * qkvz_ld,
                        sizeof(__nv_bfloat16) * qkvz_ld);
            std::memcpy(step_g.data() + std::size_t(b) * v_heads,
                        h_g.data() + std::size_t(b * kT + t) * v_heads,
                        sizeof(float) * v_heads);
            std::memcpy(step_beta.data() + std::size_t(b) * v_heads,
                        h_beta.data() + std::size_t(b * kT + t) * v_heads,
                        sizeof(float) * v_heads);
        }
        CUDA_CHECK(cudaMemcpy(d_slots_step.p, step_slots.data(), d_slots_step.bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkvz_step.p, step_qkvz.data(), d_qkvz_step.bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g_step.p, step_g.data(), d_g_step.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_beta_step.p, step_beta.data(), d_beta_step.bytes,
                              cudaMemcpyHostToDevice));
        gdn_conv_decode_batched(static_cast<const __nv_bfloat16*>(d_qkvz_step.p),
                                static_cast<const float*>(d_conv_w.p), pool_ref, kLayer, kB,
                                static_cast<const int32_t*>(d_slots_step.p),
                                static_cast<__nv_bfloat16*>(d_conv_step.p), nullptr);
        gdn_recurrent_decode_batched(static_cast<const __nv_bfloat16*>(d_conv_step.p),
                                     static_cast<const float*>(d_g_step.p),
                                     static_cast<const float*>(d_beta_step.p), pool_ref, kLayer, kB,
                                     static_cast<const int32_t*>(d_slots_step.p),
                                     static_cast<__nv_bfloat16*>(d_core_step.p), nullptr);
        std::vector<uint16_t> h_core_step_bits(std::size_t(kB) * v_dim);
        CUDA_CHECK(cudaMemcpy(h_core_step_bits.data(), d_core_step.p, d_core_step.bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int32_t b = 0; b < kB; ++b) {
            if (step_slots[b] < 0) continue;
            for (int32_t i = 0; i < v_dim; ++i) {
                require(h_core_step_bits[std::size_t(b) * v_dim + i] ==
                            h_core_rec_bits[std::size_t(b * kT + t) * v_dim + i],
                        "gdn_recurrent_record_batched core mismatch vs decode_batched");
            }
        }
    }

    // Verify bit-exact recurrent & conv states for every active slot across both ctas=0 and ctas=12.
    std::vector<uint32_t> r_ref(rec_elems), r_a(rec_elems), r_b(rec_elems);
    std::vector<uint16_t> c_ref(conv_elems), c_a(conv_elems), c_b(conv_elems);
    for (int32_t b = 0; b < kB; ++b) {
        const int32_t s = h_slots[b];
        if (s < 0) continue;
        CUDA_CHECK(cudaMemcpy(r_ref.data(), gdn_recurrent_state(pool_ref, s, kLayer),
                              rec_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_a.data(), gdn_recurrent_state(pool_a, s, kLayer),
                              rec_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_b.data(), gdn_recurrent_state(pool_b, s, kLayer),
                              rec_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_ref.data(), gdn_conv_state(pool_ref, s, kLayer),
                              conv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_a.data(), gdn_conv_state(pool_a, s, kLayer),
                              conv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c_b.data(), gdn_conv_state(pool_b, s, kLayer),
                              conv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        require(r_ref == r_a, "gdn_fold_batched (ctas=0) recurrent state not bit-exact");
        require(r_ref == r_b, "gdn_fold_batched (ctas=12) recurrent state not bit-exact");
        require(c_ref == c_a, "gdn_fold_batched (ctas=0) conv state not bit-exact");
        require(c_ref == c_b, "gdn_fold_batched (ctas=12) conv state not bit-exact");
    }

    // Full 30-layer persistent-CTA (ctas=12, 40 iterations/CTA) stress test at B=1, T=8, valid=7:
    // exceeds L2 capacity so warp latency skew would immediately trigger any smem WAR race.
    {
        constexpr int32_t kAllLayers = gdn_dims::kLayers;
        constexpr int32_t kB1        = 1;
        constexpr int32_t kT8        = 8;
        DeviceBuffer d_p1_a(gdn_state_pool_bytes(1, kTp));
        DeviceBuffer d_p1_b(gdn_state_pool_bytes(1, kTp));
        DeviceBuffer d_rec1(gdn_records_bytes(kTp, kB1));
        GdnStatePool p1_a = gdn_state_pool_bind(d_p1_a.p, d_p1_a.bytes, 1, kTp);
        GdnStatePool p1_b = gdn_state_pool_bind(d_p1_b.p, d_p1_b.bytes, 1, kTp);
        GdnRecords rec1   = gdn_records_bind(d_rec1.p, d_rec1.bytes, kTp, kB1);

        std::vector<float> h_rec_all(std::size_t(kAllLayers) * rec_elems);
        for (auto& v : h_rec_all) v = ud(rng);
        std::vector<__nv_bfloat16> h_conv_all(std::size_t(kAllLayers) * conv_elems);
        for (auto& v : h_conv_all) v = __float2bfloat16(ud(rng));
        CUDA_CHECK(cudaMemcpy(gdn_recurrent_state(p1_a, 0, 0), h_rec_all.data(),
                              h_rec_all.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(gdn_conv_state(p1_a, 0, 0), h_conv_all.data(),
                              h_conv_all.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_p1_b.p, d_p1_a.p, d_p1_a.bytes, cudaMemcpyDeviceToDevice));

        std::vector<__nv_bfloat16> h_qkvz8(std::size_t(kT8) * qkvz_ld);
        std::vector<float> h_g8(std::size_t(kT8) * v_heads);
        std::vector<float> h_b8(std::size_t(kT8) * v_heads);
        DeviceBuffer d_qkvz8(h_qkvz8.size() * 2), d_g8(h_g8.size() * 4), d_b8(h_b8.size() * 4);
        DeviceBuffer d_co8(std::size_t(kT8) * conv_c * 2), d_cr8(std::size_t(kT8) * v_dim * 2);
        const int32_t s0 = 0, c7 = 7;
        DeviceBuffer d_s0(4), d_c7(4);
        CUDA_CHECK(cudaMemcpy(d_s0.p, &s0, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c7.p, &c7, 4, cudaMemcpyHostToDevice));
        for (int32_t l = 0; l < kAllLayers; ++l) {
            for (auto& v : h_qkvz8) v = __float2bfloat16(ud(rng));
            for (auto& v : h_g8) v = gd(rng);
            for (auto& v : h_b8) v = bd(rng);
            CUDA_CHECK(cudaMemcpy(d_qkvz8.p, h_qkvz8.data(), d_qkvz8.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), d_g8.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b8.p, h_b8.data(), d_b8.bytes, cudaMemcpyHostToDevice));
            gdn_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qkvz8.p),
                                    static_cast<const float*>(d_conv_w.p), p1_a, l, kB1, kT8,
                                    static_cast<const int32_t*>(d_s0.p), rec1,
                                    static_cast<__nv_bfloat16*>(d_co8.p), nullptr);
            gdn_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_co8.p),
                                         static_cast<const float*>(d_g8.p),
                                         static_cast<const float*>(d_b8.p), p1_a, l, kB1, kT8,
                                         static_cast<const int32_t*>(d_s0.p), rec1,
                                         static_cast<__nv_bfloat16*>(d_cr8.p), nullptr);
        }
        gdn_fold_batched(p1_a, rec1, kB1, kT8, static_cast<const int32_t*>(d_s0.p),
                         static_cast<const int32_t*>(d_c7.p), nullptr, /*ctas=*/0, 0, kAllLayers);
        gdn_fold_batched(p1_b, rec1, kB1, kT8, static_cast<const int32_t*>(d_s0.p),
                         static_cast<const int32_t*>(d_c7.p), nullptr, /*ctas=*/12, 0, kAllLayers);
        std::vector<uint32_t> full_a(std::size_t(kAllLayers) * rec_elems);
        std::vector<uint32_t> full_b(std::size_t(kAllLayers) * rec_elems);
        CUDA_CHECK(cudaMemcpy(full_a.data(), gdn_recurrent_state(p1_a, 0, 0),
                              full_a.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(full_b.data(), gdn_recurrent_state(p1_b, 0, 0),
                              full_b.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        require(full_a == full_b,
                "gdn_fold_batched 30-layer persistent ctas=12 recurrent state mismatch vs ctas=0");
    }
    std::cout << "  gdn_record_batched + gdn_fold_head_batched (ctas=0 & 30L ctas=12) bit-exact ok\n";
}

void test_qsa_attention_pair_batched() {
    constexpr int32_t kKvHeads = 1;  // TP=2
    constexpr int32_t kHeads   = 8;  // kGroup=8
    constexpr int32_t kD       = 256;
    constexpr int32_t kQkvLd   = kHeads * 2 * kD + 2 * kKvHeads * kD;  // 4608
    constexpr int32_t kOutLd   = kHeads * kD;                          // 2048
    constexpr int32_t kMaxPages = 48;                                  // 3072 tokens/seq
    constexpr int32_t kB        = 8;
    constexpr int32_t kTotalPages = 128;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    DeviceBuffer d_kv(qsa_kv_layer_bytes(QsaKvFormat::K8V8, kTotalPages * kQsaKvPageTokens, kKvHeads));
    d_kv.fill(0);
    QsaKvCache cache = qsa_kv_cache_view(QsaKvFormat::K8V8, d_kv.p,
                                         kTotalPages * kQsaKvPageTokens, kKvHeads);

    // Populate pages 0..kTotalPages-1 with quantized K/V using qsa_kv_append.
    const int32_t fill_toks = kTotalPages * kQsaKvPageTokens;
    std::vector<__nv_bfloat16> h_k(std::size_t(fill_toks) * kKvHeads * kD);
    std::vector<__nv_bfloat16> h_v(std::size_t(fill_toks) * kKvHeads * kD);
    std::vector<int32_t> h_fpos(fill_toks);
    for (auto& x : h_k) x = __float2bfloat16(nd(rng));
    for (auto& x : h_v) x = __float2bfloat16(nd(rng));
    std::iota(h_fpos.begin(), h_fpos.end(), 0);
    DeviceBuffer d_fk(h_k.size() * 2), d_fv(h_v.size() * 2), d_fpos(fill_toks * 4);
    CUDA_CHECK(cudaMemcpy(d_fk.p, h_k.data(), d_fk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fv.p, h_v.data(), d_fv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fpos.p, h_fpos.data(), d_fpos.bytes, cudaMemcpyHostToDevice));
    qsa_kv_append(cache, static_cast<const __nv_bfloat16*>(d_fk.p),
                  static_cast<const __nv_bfloat16*>(d_fv.p), kKvHeads * kD,
                  static_cast<const int32_t*>(d_fpos.p), fill_toks, nullptr);

    // Build per-sequence block tables (wrapping pages across kTotalPages).
    std::vector<int32_t> h_bt(std::size_t(kB) * kMaxPages, 0);
    for (int32_t b = 0; b < kB; ++b) {
        for (int32_t p = 0; p < kMaxPages; ++p) {
            h_bt[std::size_t(b) * kMaxPages + p] = (b * 13 + p) % kTotalPages;
        }
    }
    DeviceBuffer d_bt(h_bt.size() * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_bt.p, h_bt.data(), d_bt.bytes, cudaMemcpyHostToDevice));

    // Exercise both odd T=3 (M=24 > 16) and even T=4 (M=32 > 16), dense + sparse + padded (-1).
    for (int32_t T : {3, 4}) {
        const int32_t M = kB * T;
        std::vector<__nv_bfloat16> h_q(std::size_t(M) * kHeads * kD);
        std::vector<__nv_bfloat16> h_qkv(std::size_t(M) * kQkvLd);
        for (auto& x : h_q) x = __float2bfloat16(nd(rng));
        for (auto& x : h_qkv) x = __float2bfloat16(nd(rng));

        std::vector<int32_t> h_pos(M, -1);
        std::vector<int32_t> h_counts(M, 0);
        std::vector<int32_t> h_sel(std::size_t(M) * 512, 0);
        for (int32_t b = 0; b < kB; ++b) {
            if (b == kB - 1) continue;  // last slot padded (-1)
            const bool sparse = (b >= 3);
            const int32_t p0  = sparse ? (2500 + b * 20) : (90 + b * 30);
            for (int32_t t = 0; t < T; ++t) {
                const int32_t row = b * T + t;
                h_pos[row]        = p0 + t;
                if (sparse) {
                    const int32_t nblk = 128;
                    h_counts[row]      = nblk;
                    // Sorted unique blocks with partial overlap across t=0..T-1.
                    for (int32_t j = 0; j < nblk; ++j) {
                        h_sel[std::size_t(row) * 512 + j] = j * 3 + (t & 1) * (j == 10 ? 1 : 0);
                    }
                }
            }
        }

        DeviceBuffer d_q(h_q.size() * 2), d_qkv(h_qkv.size() * 2), d_pos(M * 4),
            d_cnt(M * 4), d_sel(h_sel.size() * 4);
        DeviceBuffer d_out_batched(std::size_t(M) * kOutLd * 2);
        DeviceBuffer d_out_ref(std::size_t(M) * kOutLd * 2);
        DeviceBuffer d_ws(std::max<std::size_t>(qsa_attention_workspace_bytes(T, kKvHeads), 256));
        d_out_batched.fill(0x55);
        d_out_ref.fill(0x55);

        CUDA_CHECK(cudaMemcpy(d_q.p, h_q.data(), d_q.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cnt.p, h_counts.data(), d_cnt.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel.p, h_sel.data(), d_sel.bytes, cudaMemcpyHostToDevice));

        qsa_attention_batched(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                              static_cast<const __nv_bfloat16*>(d_qkv.p),
                              static_cast<const int32_t*>(d_pos.p),
                              static_cast<const int32_t*>(d_sel.p),
                              static_cast<const int32_t*>(d_cnt.p),
                              static_cast<const int32_t*>(d_bt.p), kMaxPages, kB, T, d_ws.p,
                              d_ws.bytes, static_cast<__nv_bfloat16*>(d_out_batched.p), nullptr);

        // Single-sequence oracle via qsa_attention (uses splits > 1 single-query kernel).
        for (int32_t b = 0; b < kB; ++b) {
            const int32_t row0 = b * T;
            qsa_attention(cache,
                          static_cast<const __nv_bfloat16*>(d_q.p) + std::size_t(row0) * kHeads * kD,
                          static_cast<const __nv_bfloat16*>(d_qkv.p) + std::size_t(row0) * kQkvLd,
                          static_cast<const int32_t*>(d_pos.p) + row0,
                          static_cast<const int32_t*>(d_sel.p) + std::size_t(row0) * 512,
                          static_cast<const int32_t*>(d_cnt.p) + row0, T, d_ws.p, d_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out_ref.p) + std::size_t(row0) * kOutLd,
                          nullptr, static_cast<const int32_t*>(d_bt.p) + std::size_t(b) * kMaxPages);
        }

        std::vector<__nv_bfloat16> h_got(std::size_t(M) * kOutLd), h_ref(std::size_t(M) * kOutLd);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_batched.p, d_out_batched.bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref.p, d_out_ref.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());

        double max_err = 0.0;
        for (int32_t b = 0; b < kB; ++b) {
            for (int32_t t = 0; t < T; ++t) {
                const int32_t row = b * T + t;
                for (int32_t i = 0; i < kOutLd; ++i) {
                    const float g = __bfloat162float(h_got[std::size_t(row) * kOutLd + i]);
                    const float r = __bfloat162float(h_ref[std::size_t(row) * kOutLd + i]);
                    if (b == kB - 1) {
                        require(g == 0.0f, "qsa_attention_pair_batched padded slot not zero");
                    } else {
                        require(std::isfinite(g), "qsa_attention_pair_batched produced NaN/Inf");
                        max_err = std::max(max_err, std::fabs(double(g - r)));
                    }
                }
            }
        }
        require(max_err < 2.5e-2, "qsa_attention_pair_batched error exceeded tolerance");
        std::cout << "  qsa_attention_pair_batched (K8V8 B=" << kB << " T=" << T
                  << " dense+sparse+pad) max_err=" << max_err << " ok\n";
    }
}

}  // namespace

int main() {
    std::cout << "[test_ple_and_kernels]\n";
    test_ngram_hashing();
    test_verify_penalty_order();
    test_tp2_dense_bf16_registry();
    test_filtered_penalty_logits();
    test_replay_sample();
    test_head_local_topk_vectorized_and_split();
    test_ple_dequant();
    test_ple_gather_dequant_device();
    test_warp_bitonic_sampling();
    test_gr_norm_down_equivalence();
    test_gdn_record_and_fold_head_batched();
    test_qsa_attention_pair_batched();
    std::cout << "PASS\n";
    return 0;
}
