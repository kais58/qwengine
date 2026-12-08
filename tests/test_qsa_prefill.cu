// GPU correctness & microbenchmark suite for QSA indexer_score_topk, qsa_attention (K8V8),
// and GDN/PLE checkpoint save kernels across 32K -> 988K contexts.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/fp8_e4m3_row_codec.cuh"
#include "kernels/qsa/qsa.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void cpu_hadamard_256(float* x) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) x[i] *= inv;
}

std::vector<int32_t> make_permuted_block_table(int32_t num_pages, uint32_t seed) {
    std::vector<int32_t> bt(static_cast<std::size_t>(num_pages));
    std::iota(bt.begin(), bt.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(bt.begin(), bt.end(), rng);
    return bt;
}

// Reference top-512 indexer score + tie-break (exact ties -> lower block id, output sorted asc).
void cpu_indexer_reference(const std::vector<__nv_bfloat16>& q_idx,
                           const std::vector<__nv_bfloat16>& block_keys,
                           const std::vector<int32_t>& positions,
                           const std::vector<int32_t>* block_table, int32_t max_blocks,
                           int32_t token, std::vector<int32_t>& out_sel, int32_t& out_count) {
    const int32_t p  = positions[std::size_t(token)];
    const int32_t nb = std::min(max_blocks, (p + 1) / 4);
    if (nb <= 512) {
        out_count = nb;
        out_sel.resize(static_cast<std::size_t>(nb));
        std::iota(out_sel.begin(), out_sel.end(), 0);
        return;
    }
    std::vector<std::pair<float, int32_t>> scores(static_cast<std::size_t>(nb));
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t phys = block_table
                                 ? (((*block_table)[std::size_t(b >> 4)] << 4) | (b & 15))
                                 : b;
        float total = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(token) * 4 + h) * 128;
            const std::size_t k_off = static_cast<std::size_t>(phys) * 128;
            float dot               = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot += __bfloat162float(q_idx[q_off + d]) * __bfloat162float(block_keys[k_off + d]);
            }
            if (dot > 0.0f) total += dot;
        }
        scores[std::size_t(b)] = {total, b};
    }
    std::partial_sort(scores.begin(), scores.begin() + 512, scores.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    out_count = 512;
    out_sel.resize(512);
    for (int i = 0; i < 512; ++i) out_sel[std::size_t(i)] = scores[std::size_t(i)].second;
    std::sort(out_sel.begin(), out_sel.end());
}

void test_indexer_case(const char* name, int32_t tokens, int32_t pos0, int32_t num_pages,
                       bool use_bt, bool all_zero, bool inject_ties, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const int32_t total_blocks = num_pages * 16;
    const int32_t max_blocks   = std::max<int32_t>(1, (pos0 + tokens) / 4);
    require(max_blocks <= total_blocks, "max_blocks <= total_blocks");

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(tokens) * 4 * 128);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(total_blocks) * 128);
    if (all_zero) {
        for (auto& v : h_q) v = __float2bfloat16(0.0f);
        for (auto& v : h_k) v = __float2bfloat16(0.0f);
    } else {
        for (auto& v : h_q) v = __float2bfloat16(nd(rng));
        for (auto& v : h_k) v = __float2bfloat16(nd(rng));
        if (inject_ties) {
            // Make blocks 100..1500 identical to force massive score ties around the cutoff.
            for (int32_t b = 100; b < std::min(total_blocks, 1500); ++b) {
                std::memcpy(&h_k[static_cast<std::size_t>(b) * 128], &h_k[100 * 128],
                            128 * sizeof(__nv_bfloat16));
            }
            // Inject distinct strong spikes for 200 blocks so top-512 straddles the tied group.
            for (int32_t t = 0; t < std::min(tokens, 8); ++t) {
                for (int32_t d = 0; d < 128; ++d) {
                    h_q[(static_cast<std::size_t>(t) * 4) * 128 + d] = __float2bfloat16(1.0f);
                }
            }
            for (int32_t b = 0; b < std::min(total_blocks, 200); ++b) {
                for (int32_t d = 0; d < 128; ++d) {
                    h_k[static_cast<std::size_t>(b) * 128 + d] = __float2bfloat16(2.0f);
                }
            }
        }
    }

    std::vector<int32_t> h_pos(static_cast<std::size_t>(tokens));
    for (int32_t t = 0; t < tokens; ++t) h_pos[std::size_t(t)] = pos0 + t;

    std::vector<int32_t> h_bt;
    DeviceBuffer d_bt;
    if (use_bt) {
        h_bt = make_permuted_block_table(num_pages, seed + 17);
        d_bt = DeviceBuffer(h_bt.size() * sizeof(int32_t));
        d_bt.copy_from_host(h_bt.data(), d_bt.bytes);
    }

    DeviceBuffer d_q(h_q.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_k(h_k.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
    DeviceBuffer d_sel(static_cast<std::size_t>(tokens) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt(static_cast<std::size_t>(tokens) * sizeof(int32_t));
    const std::size_t ws_bytes = indexer_score_workspace_bytes(tokens, max_blocks);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    d_q.copy_from_host(h_q.data(), d_q.bytes);
    d_k.copy_from_host(h_k.data(), d_k.bytes);
    d_pos.copy_from_host(h_pos.data(), d_pos.bytes);

    indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q.p),
                       static_cast<const __nv_bfloat16*>(d_k.p),
                       static_cast<const int32_t*>(d_pos.p), tokens, max_blocks, d_ws.p, d_ws.bytes,
                       static_cast<int32_t*>(d_sel.p), static_cast<int32_t*>(d_cnt.p), nullptr,
                       use_bt ? static_cast<const int32_t*>(d_bt.p) : nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got_sel(static_cast<std::size_t>(tokens) * 512);
    std::vector<int32_t> got_cnt(static_cast<std::size_t>(tokens));
    d_sel.copy_to_host(got_sel.data(), d_sel.bytes);
    d_cnt.copy_to_host(got_cnt.data(), d_cnt.bytes);

    // Check first, middle, and last few tokens against CPU exact reference.
    std::vector<int32_t> check_toks = {0, std::min(1, tokens - 1), tokens / 2, tokens - 1};
    std::sort(check_toks.begin(), check_toks.end());
    check_toks.erase(std::unique(check_toks.begin(), check_toks.end()), check_toks.end());

    int mismatches = 0;
    for (int32_t t : check_toks) {
        std::vector<int32_t> ref_sel;
        int32_t ref_cnt = 0;
        cpu_indexer_reference(h_q, h_k, h_pos, use_bt ? &h_bt : nullptr, max_blocks, t, ref_sel,
                              ref_cnt);
        require(got_cnt[std::size_t(t)] == ref_cnt,
                std::string(name) + ": count mismatch at tok " + std::to_string(t));
        // Verify strictly ascending and within [0, nb)
        const int32_t nb = std::min(max_blocks, (h_pos[std::size_t(t)] + 1) / 4);
        for (int32_t i = 0; i < ref_cnt; ++i) {
            const int32_t g = got_sel[static_cast<std::size_t>(t) * 512 + i];
            require(g >= 0 && g < nb, std::string(name) + ": out-of-range block id");
            if (i > 0) {
                const int32_t prev = got_sel[static_cast<std::size_t>(t) * 512 + (i - 1)];
                require(prev < g, std::string(name) + ": selected blocks not strictly ascending");
            }
            if (g != ref_sel[std::size_t(i)]) {
                ++mismatches;
            }
        }
    }
    // Verify exact top-512 match against CPU reference (allowing at most 1-ULP <= 1e-4 FP32
    // Tensor-Core vs sequential-sum boundary tie on random Gaussian floats; 0 mismatches for ties/zeros/dense).
    if (all_zero || inject_ties || max_blocks <= 512) {
        require(mismatches == 0,
                std::string(name) + ": expected 0 mismatches, got " + std::to_string(mismatches));
    } else if (mismatches > 0) {
        int set_diffs      = 0;
        double max_rel_gap = 0.0;
        for (int32_t t : check_toks) {
            std::vector<int32_t> ref_sel;
            int32_t ref_cnt = 0;
            cpu_indexer_reference(h_q, h_k, h_pos, use_bt ? &h_bt : nullptr, max_blocks, t,
                                  ref_sel, ref_cnt);
            std::set<int32_t> rs(ref_sel.begin(), ref_sel.end());
            auto score_of = [&](int32_t b) -> double {
                const int32_t pb = use_bt ? ((h_bt[static_cast<std::size_t>(b >> 4)] << 4) | (b & 15)) : b;
                const std::size_t k_off = static_cast<std::size_t>(pb) * 128;
                double s = 0.0;
                for (int h = 0; h < 4; ++h) {
                    const std::size_t q_off = (static_cast<std::size_t>(t) * 4 + h) * 128;
                    float dot = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        dot += __bfloat162float(h_q[q_off + d]) * __bfloat162float(h_k[k_off + d]);
                    }
                    if (dot > 0.0f) s += dot;
                }
                return s;
            };
            double ref_min = 1e30;
            for (int32_t b : ref_sel) ref_min = std::min(ref_min, score_of(b));
            for (int32_t i = 0; i < ref_cnt; ++i) {
                const int32_t g = got_sel[static_cast<std::size_t>(t) * 512 + i];
                if (!rs.count(g)) {
                    ++set_diffs;
                    const double sg  = score_of(g);
                    const double rel = (ref_min > 1e-6) ? std::max(0.0, (ref_min - sg) / ref_min) : 0.0;
                    max_rel_gap      = std::max(max_rel_gap, rel);
                }
            }
        }
        require(set_diffs <= 2 && max_rel_gap <= 1e-4,
                std::string(name) + ": set_diffs=" + std::to_string(set_diffs) +
                    " max_rel_gap=" + std::to_string(max_rel_gap));
    }
    std::cout << "  [PASS] indexer " << name << " (T=" << tokens << ", pos0=" << pos0
              << ", bt=" << use_bt << ", mismatches=" << mismatches << ")\n";
}

// Reference QSA K8V8 attention on CPU for a single (token, kv_head).
void cpu_qsa_k8v8_reference(const std::vector<__nv_bfloat16>& h_q,
                            const std::vector<__nv_bfloat16>& h_qkv,
                            const std::vector<uint8_t>& h_k_codes,
                            const std::vector<__half>& h_k_scales,
                            const std::vector<uint8_t>& h_v_codes,
                            const std::vector<__half>& h_v_scales,
                            const std::vector<int32_t>& h_pos,
                            const std::vector<int32_t>& h_sel,
                            const std::vector<int32_t>& h_cnt,
                            const std::vector<int32_t>* h_bt, int32_t kv_heads, int32_t token,
                            int32_t kv_head, std::vector<float>& out_heads) {
    const int32_t heads  = kv_heads * 8;
    const int32_t qkv_ld = (kv_heads == 2) ? 9216 : 4608;
    const int32_t p      = h_pos[std::size_t(token)];
    const int32_t nb     = (p + 1) / 4;
    const bool dense     = nb <= 512;

    std::vector<int32_t> keys;
    if (dense) {
        keys.resize(static_cast<std::size_t>(p + 1));
        std::iota(keys.begin(), keys.end(), 0);
    } else {
        const int32_t c = h_cnt[std::size_t(token)];
        keys.reserve(static_cast<std::size_t>(c * 4 + 4));
        for (int32_t i = 0; i < c; ++i) {
            const int32_t blk = h_sel[static_cast<std::size_t>(token) * 512 + i];
            for (int j = 0; j < 4; ++j) keys.push_back(blk * 4 + j);
        }
        for (int32_t pos = nb * 4; pos <= p; ++pos) keys.push_back(pos);
    }

    auto code_off = [&](int32_t pos_k) -> std::size_t {
        const int32_t lpage = pos_k >> 6;
        const int32_t ppage = h_bt ? (*h_bt)[std::size_t(lpage)] : lpage;
        const int32_t off   = pos_k & 63;
        return static_cast<std::size_t>(256) * 64 *
                   (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(kv_heads) * ppage) +
               static_cast<std::size_t>(256) * off;
    };
    auto scale_off = [&](int32_t pos_k) -> std::size_t {
        const int32_t lpage = pos_k >> 6;
        const int32_t ppage = h_bt ? (*h_bt)[std::size_t(lpage)] : lpage;
        const int32_t off   = pos_k & 63;
        return static_cast<std::size_t>(64) *
                   (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(kv_heads) * ppage) +
               static_cast<std::size_t>(off);
    };

    out_heads.assign(8 * 256, 0.0f);
    for (int h = 0; h < 8; ++h) {
        const int32_t qh = kv_head * 8 + h;
        float q_rot[256];
        for (int d = 0; d < 256; ++d) {
            q_rot[d] = __bfloat162float(
                h_q[(static_cast<std::size_t>(token) * heads + qh) * 256 + d]);
        }
        cpu_hadamard_256(q_rot);

        std::vector<float> scores(keys.size());
        float max_s = -1e30f;
        for (std::size_t ki = 0; ki < keys.size(); ++ki) {
            const int32_t pk     = keys[ki];
            const std::size_t co = code_off(pk);
            const float ks       = __half2float(h_k_scales[scale_off(pk)]);
            float dot            = 0.0f;
            for (int d = 0; d < 256; ++d) {
                __nv_fp8_e4m3 f8;
                f8.__x = h_k_codes[co + d];
                dot += q_rot[d] * float(f8);
            }
            scores[ki] = dot * ks * (1.0f / 16.0f);
            max_s      = std::max(max_s, scores[ki]);
        }
        float sum_p = 0.0f;
        for (float& s : scores) {
            s = std::exp(s - max_s);
            sum_p += s;
        }
        float o_rot[256] = {};
        for (std::size_t ki = 0; ki < keys.size(); ++ki) {
            const float w        = scores[ki] / sum_p;
            const int32_t pk     = keys[ki];
            const std::size_t co = code_off(pk);
            const float vs       = __half2float(h_v_scales[scale_off(pk)]);
            const float wv       = w * vs;
            for (int d = 0; d < 256; ++d) {
                __nv_fp8_e4m3 f8;
                f8.__x = h_v_codes[co + d];
                o_rot[d] += wv * float(f8);
            }
        }
        cpu_hadamard_256(o_rot);
        const std::size_t gate_base =
            static_cast<std::size_t>(token) * qkv_ld + static_cast<std::size_t>(qh) * 512 + 256;
        for (int d = 0; d < 256; ++d) {
            const float g = __bfloat162float(h_qkv[gate_base + d]);
            const float sig = 1.0f / (1.0f + std::exp(-g));
            out_heads[static_cast<std::size_t>(h) * 256 + d] = o_rot[d] * sig;
        }
    }
}

void test_attention_case(const char* name, int32_t kv_heads, int32_t tokens, int32_t pos0,
                         int32_t num_pages, bool use_bt, float overlap, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> exp_dist(2, 10);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);

    const int32_t heads    = kv_heads * 8;
    const int32_t qkv_ld   = (kv_heads == 2) ? 9216 : 4608;
    const int32_t out_ld   = heads * 256;
    const int32_t cap_toks = num_pages * 64;

    const std::size_t kv_bytes = qsa_kv_layer_bytes(QsaKvFormat::K8V8, cap_toks, kv_heads);
    DeviceBuffer d_kv(kv_bytes);
    QsaKvCache cache = qsa_kv_cache_view(QsaKvFormat::K8V8, d_kv.p, cap_toks, kv_heads);

    const std::size_t n_codes  = static_cast<std::size_t>(cap_toks) * kv_heads * 256;
    const std::size_t n_scales = static_cast<std::size_t>(cap_toks) * kv_heads;
    std::vector<uint8_t> h_kc(n_codes), h_vc(n_codes);
    std::vector<__half> h_ks(n_scales), h_vs(n_scales);
    for (auto& b : h_kc) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));
    for (auto& b : h_vc) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));
    for (auto& s : h_ks) s = __float2half(0.01f + 0.02f * std::fabs(nd(rng)));
    for (auto& s : h_vs) s = __float2half(0.01f + 0.02f * std::fabs(nd(rng)));

    CUDA_CHECK(cudaMemcpy(cache.k, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.v, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.k_scale, h_ks.data(), h_ks.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cache.v_scale, h_vs.data(), h_vs.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(tokens) * heads * 256);
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(tokens) * qkv_ld);
    for (auto& v : h_q) v = __float2bfloat16(nd(rng));
    for (auto& v : h_qkv) v = __float2bfloat16(nd(rng));

    std::vector<int32_t> h_pos(static_cast<std::size_t>(tokens));
    std::vector<int32_t> h_sel(static_cast<std::size_t>(tokens) * 512, 0);
    std::vector<int32_t> h_cnt(static_cast<std::size_t>(tokens), 0);

    // Build realistic sorted top-512 block lists with configurable consecutive-token overlap.
    std::vector<int32_t> cur_blocks;
    for (int32_t t = 0; t < tokens; ++t) {
        const int32_t p  = pos0 + t;
        h_pos[std::size_t(t)] = p;
        const int32_t nb = (p + 1) / 4;
        if (nb <= 512) {
            h_cnt[std::size_t(t)] = nb;
            for (int32_t i = 0; i < nb; ++i) h_sel[static_cast<std::size_t>(t) * 512 + i] = i;
        } else {
            h_cnt[std::size_t(t)] = 512;
            if (cur_blocks.empty()) {
                std::vector<int32_t> pool(static_cast<std::size_t>(nb));
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                cur_blocks.assign(pool.begin(), pool.begin() + 512);
                std::sort(cur_blocks.begin(), cur_blocks.end());
            } else {
                const int32_t replace =
                    std::clamp<int32_t>(static_cast<int32_t>(std::round(512.0f * (1.0f - overlap))),
                                        0, 512);
                std::set<int32_t> s(cur_blocks.begin(), cur_blocks.end());
                std::uniform_int_distribution<int32_t> bdist(0, nb - 1);
                for (int32_t r = 0; r < replace; ++r) {
                    const int32_t drop_idx = rng() % 512;
                    s.erase(cur_blocks[std::size_t(drop_idx)]);
                }
                while (static_cast<int32_t>(s.size()) < 512) {
                    s.insert(bdist(rng));
                }
                cur_blocks.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[static_cast<std::size_t>(t) * 512], cur_blocks.data(),
                        512 * sizeof(int32_t));
        }
    }

    std::vector<int32_t> h_bt;
    DeviceBuffer d_bt;
    if (use_bt) {
        h_bt = make_permuted_block_table(num_pages, seed + 31);
        d_bt = DeviceBuffer(h_bt.size() * sizeof(int32_t));
        d_bt.copy_from_host(h_bt.data(), d_bt.bytes);
    }

    DeviceBuffer d_q(h_q.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_qkv(h_qkv.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(h_pos.size() * sizeof(int32_t));
    DeviceBuffer d_sel(h_sel.size() * sizeof(int32_t));
    DeviceBuffer d_cnt(h_cnt.size() * sizeof(int32_t));
    DeviceBuffer d_out(static_cast<std::size_t>(tokens) * out_ld * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes = qsa_attention_workspace_bytes(tokens, kv_heads);
    DeviceBuffer d_ws(std::max<std::size_t>(ws_bytes, 256));

    d_q.copy_from_host(h_q.data(), d_q.bytes);
    d_qkv.copy_from_host(h_qkv.data(), d_qkv.bytes);
    d_pos.copy_from_host(h_pos.data(), d_pos.bytes);
    d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
    d_cnt.copy_from_host(h_cnt.data(), d_cnt.bytes);
    d_out.fill(0);

    qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                  static_cast<const __nv_bfloat16*>(d_qkv.p),
                  static_cast<const int32_t*>(d_pos.p), static_cast<const int32_t*>(d_sel.p),
                  static_cast<const int32_t*>(d_cnt.p), tokens, d_ws.p, d_ws.bytes,
                  static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                  use_bt ? static_cast<const int32_t*>(d_bt.p) : nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_out(static_cast<std::size_t>(tokens) * out_ld);
    d_out.copy_to_host(got_out.data(), d_out.bytes);

    std::vector<int32_t> check_toks = {0, std::min(1, tokens - 1), std::min(2, tokens - 1),
                                       std::min(3, tokens - 1), tokens - 1};
    std::sort(check_toks.begin(), check_toks.end());
    check_toks.erase(std::unique(check_toks.begin(), check_toks.end()), check_toks.end());

    double err_sq = 0.0, ref_sq = 0.0;
    double max_abs = 0.0;
    for (int32_t t : check_toks) {
        for (int32_t kvh = 0; kvh < kv_heads; ++kvh) {
            std::vector<float> ref_h;
            cpu_qsa_k8v8_reference(h_q, h_qkv, h_kc, h_ks, h_vc, h_vs, h_pos, h_sel, h_cnt,
                                   use_bt ? &h_bt : nullptr, kv_heads, t, kvh, ref_h);
            for (int h = 0; h < 8; ++h) {
                const int32_t qh = kvh * 8 + h;
                for (int d = 0; d < 256; ++d) {
                    const double r = ref_h[static_cast<std::size_t>(h) * 256 + d];
                    const double g = __bfloat162float(
                        got_out[static_cast<std::size_t>(t) * out_ld + qh * 256 + d]);
                    const double diff = g - r;
                    err_sq += diff * diff;
                    ref_sq += r * r;
                    max_abs = std::max(max_abs, std::fabs(diff));
                }
            }
        }
    }
    const double rel_rmse = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
    require(std::isfinite(rel_rmse) && rel_rmse < 0.025,
            std::string(name) + ": rel_rmse=" + std::to_string(rel_rmse));
    std::cout << std::fixed << std::setprecision(5) << "  [PASS] attention " << name
              << " (kvh=" << kv_heads << ", T=" << tokens << ", pos0=" << pos0 << ", bt=" << use_bt
              << ", ov=" << overlap << ") rel_rmse=" << rel_rmse << " max_abs=" << max_abs << "\n";
}

void run_benchmarks() {
    std::cout << "\n=== QSA Prefill & Indexer Microbenchmark (T=2048, kv_heads=1, K8V8, 1 layer -> x10) ===\n";
    constexpr int32_t T        = 2048;
    constexpr int32_t kv_heads = 1;
    constexpr int32_t heads    = 8;
    constexpr int32_t qkv_ld   = 4608;
    constexpr int32_t out_ld   = 2048;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_ms = [&](int warmup, int iters, auto&& fn) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return double(ms) / double(iters);
    };

    // 1. GDN + PLE checkpoint save cost (TP=2)
    {
        const std::size_t gdn_pool_b = gdn_state_pool_bytes(4, 2);
        const std::size_t gdn_ckpt_b = gdn_checkpoint_pool_bytes(4, 2);
        const std::size_t ple_pool_b = 4u * dims::kPleConvState * dims::kStreamHidden * sizeof(__nv_bfloat16);
        const std::size_t ring_b     = dims::kQsaLayers * 4u * dims::kIndexerRawRing * dims::kIndexerHeadDim * sizeof(__nv_bfloat16);
        const std::size_t ple_ckpt_b = ple_checkpoint_pool_bytes(4, dims::kQsaLayers);
        DeviceBuffer d_gp(gdn_pool_b), d_gc(gdn_ckpt_b), d_pp(ple_pool_b), d_rg(ring_b), d_pc(ple_ckpt_b);
        d_gp.fill(0); d_gc.fill(0); d_pp.fill(0); d_rg.fill(0); d_pc.fill(0);
        auto gp = gdn_state_pool_bind(d_gp.p, d_gp.bytes, 4, 2);
        auto gc = gdn_checkpoint_pool_bind(d_gc.p, d_gc.bytes, 4, 2);
        auto pc = ple_checkpoint_pool_bind(d_pc.p, d_pc.bytes, 4, dims::kQsaLayers);
        const double ckpt_ms = time_ms(5, 20, [&] {
            gdn_checkpoint_save_bf16(gp, 0, gc, 1, nullptr);
            ple_checkpoint_save(static_cast<const __nv_bfloat16*>(d_pp.p),
                                static_cast<const __nv_bfloat16*>(d_rg.p), 0, pc, 1, nullptr, 4);
        });
        std::cout << std::fixed << std::setprecision(3)
                  << "GDN+PLE checkpoint save (TP=2): " << ckpt_ms << " ms ("
                  << (ckpt_ms * 1000.0) << " us)\n";
    }

    // 2. Allocate max capacity once (1M tokens = 16384 pages; K8V8 1 layer = ~541 MiB, block_keys = 64 MiB).
    constexpr int32_t kMaxCap   = 1048576;
    constexpr int32_t kMaxPages = kMaxCap / 64;
    constexpr int32_t kMaxBlks  = kMaxCap / 4;

    DeviceBuffer d_kv(qsa_kv_layer_bytes(QsaKvFormat::K8V8, kMaxCap, kv_heads));
    d_kv.fill(0x3c);  // valid non-zero FP8/FP16 bit pattern
    QsaKvCache cache = qsa_kv_cache_view(QsaKvFormat::K8V8, d_kv.p, kMaxCap, kv_heads);

    DeviceBuffer d_q_idx(std::size_t(T) * 4 * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer d_bkeys(std::size_t(kMaxBlks) * 128 * sizeof(__nv_bfloat16));
    DeviceBuffer d_q(std::size_t(T) * heads * 256 * sizeof(__nv_bfloat16));
    DeviceBuffer d_qkv(std::size_t(T) * qkv_ld * sizeof(__nv_bfloat16));
    DeviceBuffer d_out(std::size_t(T) * out_ld * sizeof(__nv_bfloat16));
    DeviceBuffer d_pos(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_sel(std::size_t(T) * 512 * sizeof(int32_t));
    DeviceBuffer d_cnt(std::size_t(T) * sizeof(int32_t));
    DeviceBuffer d_score_ws(indexer_score_workspace_bytes(T, kMaxBlks));
    DeviceBuffer d_attn_ws(std::max<std::size_t>(qsa_attention_workspace_bytes(T, kv_heads), 256));

    // Fill q_idx & bkeys with pseudo-random non-degenerate BF16 values on host (first 64K blocks repeated).
    {
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<__nv_bfloat16> hq(std::size_t(T) * 4 * 128);
        for (auto& v : hq) v = __float2bfloat16(nd(rng));
        d_q_idx.copy_from_host(hq.data(), d_q_idx.bytes);

        std::vector<__nv_bfloat16> hk_chunk(std::size_t(65536) * 128);
        for (auto& v : hk_chunk) v = __float2bfloat16(nd(rng));
        auto* dst = static_cast<__nv_bfloat16*>(d_bkeys.p);
        for (int c = 0; c < 4; ++c) {
            CUDA_CHECK(cudaMemcpy(dst + std::size_t(c) * 65536 * 128, hk_chunk.data(),
                                  hk_chunk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        std::vector<__nv_bfloat16> hqa(std::size_t(T) * heads * 256);
        for (auto& v : hqa) v = __float2bfloat16(nd(rng));
        d_q.copy_from_host(hqa.data(), d_q.bytes);
        d_qkv.fill(0x3c);
    }

    auto h_bt = make_permuted_block_table(kMaxPages, 999);
    DeviceBuffer d_bt(h_bt.size() * sizeof(int32_t));
    d_bt.copy_from_host(h_bt.data(), d_bt.bytes);

    const int32_t positions_sweep[] = {32768, 131072, 262144, 524288, 988000};
    for (int32_t pos0 : positions_sweep) {
        std::vector<int32_t> h_pos(T);
        for (int32_t t = 0; t < T; ++t) h_pos[std::size_t(t)] = pos0 + t;
        d_pos.copy_from_host(h_pos.data(), d_pos.bytes);
        const int32_t max_blocks = (pos0 + T) / 4;

        const double idx_id_ms = time_ms(2, 6, [&] {
            indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q_idx.p),
                               static_cast<const __nv_bfloat16*>(d_bkeys.p),
                               static_cast<const int32_t*>(d_pos.p), T, max_blocks, d_score_ws.p,
                               d_score_ws.bytes, static_cast<int32_t*>(d_sel.p),
                               static_cast<int32_t*>(d_cnt.p), nullptr, nullptr);
        });
        const double idx_bt_ms = time_ms(2, 6, [&] {
            indexer_score_topk(static_cast<const __nv_bfloat16*>(d_q_idx.p),
                               static_cast<const __nv_bfloat16*>(d_bkeys.p),
                               static_cast<const int32_t*>(d_pos.p), T, max_blocks, d_score_ws.p,
                               d_score_ws.bytes, static_cast<int32_t*>(d_sel.p),
                               static_cast<int32_t*>(d_cnt.p), nullptr,
                               static_cast<const int32_t*>(d_bt.p));
        });

        // Build realistic 80% consecutive-token overlap selection list at this context length.
        std::mt19937 rng{static_cast<uint32_t>(pos0)};
        const int32_t nb = (pos0 + 1) / 4;
        std::vector<int32_t> h_sel(std::size_t(T) * 512);
        std::vector<int32_t> h_cnt(T, 512);
        std::vector<int32_t> cur(512);
        for (int i = 0; i < 512; ++i) cur[std::size_t(i)] = int32_t((int64_t(i) * nb) / 512);
        for (int32_t t = 0; t < T; ++t) {
            if (t > 0) {
                std::set<int32_t> s(cur.begin(), cur.end());
                for (int r = 0; r < 100; ++r) s.erase(cur[rng() % 512]);
                while (s.size() < 512) s.insert(int32_t(rng() % nb));
                cur.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[std::size_t(t) * 512], cur.data(), 512 * sizeof(int32_t));
        }
        d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
        d_cnt.copy_from_host(h_cnt.data(), d_cnt.bytes);

        const double attn_id_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr, nullptr);
        });
        const double attn_bt_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                          static_cast<const int32_t*>(d_bt.p));
        });

        // Also benchmark ~50% overlap (|U2| ~ 768 blocks, matching measured live Qwen4 text overlap).
        for (int32_t t = 0; t < T; ++t) {
            if (t > 0) {
                std::set<int32_t> s(cur.begin(), cur.end());
                for (int r = 0; r < 256; ++r) s.erase(cur[rng() % 512]);
                while (s.size() < 512) s.insert(int32_t(rng() % nb));
                cur.assign(s.begin(), s.end());
            }
            std::memcpy(&h_sel[std::size_t(t) * 512], cur.data(), 512 * sizeof(int32_t));
        }
        d_sel.copy_from_host(h_sel.data(), d_sel.bytes);
        const double attn_bt50_ms = time_ms(2, 6, [&] {
            qsa_attention(cache, static_cast<const __nv_bfloat16*>(d_q.p),
                          static_cast<const __nv_bfloat16*>(d_qkv.p),
                          static_cast<const int32_t*>(d_pos.p),
                          static_cast<const int32_t*>(d_sel.p),
                          static_cast<const int32_t*>(d_cnt.p), T, d_attn_ws.p, d_attn_ws.bytes,
                          static_cast<__nv_bfloat16*>(d_out.p), nullptr,
                          static_cast<const int32_t*>(d_bt.p));
        });

        std::cout << std::fixed << std::setprecision(3) << "pos=" << std::setw(7) << pos0
                  << " | idx_10L: id=" << std::setw(7) << (idx_id_ms * 10.0)
                  << "ms bt=" << std::setw(7) << (idx_bt_ms * 10.0)
                  << "ms | attn_10L(ov80%): id=" << std::setw(7) << (attn_id_ms * 10.0)
                  << "ms bt=" << std::setw(7) << (attn_bt_ms * 10.0)
                  << "ms ov50_bt=" << std::setw(7) << (attn_bt50_ms * 10.0)
                  << "ms | QSA_10L_bt=" << std::setw(7) << ((idx_bt_ms + attn_bt_ms) * 10.0)
                  << "ms\n";
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") bench = true;
    }

    std::cout << "[test_qsa_prefill]\n";
    // Indexer correctness tests (dense, sparse, permuted block_table, ties, all-zero, >81920 blocks)
    test_indexer_case("dense_512", 64, 512, 32, false, false, false, 1);
    test_indexer_case("sparse_8k_id", 256, 32768, 544, false, false, false, 2);
    test_indexer_case("sparse_8k_bt", 256, 32768, 544, true, false, false, 3);
    test_indexer_case("sparse_8k_zeros", 128, 32768, 544, true, true, false, 4);
    test_indexer_case("sparse_8k_ties", 64, 32768, 544, true, false, true, 5);
    test_indexer_case("sparse_360k_over_bitmap", 32, 360000, 5664, true, false, false, 6);
    test_indexer_case("sparse_360k_fused", 128, 360000, 5664, true, false, false, 8);
    test_indexer_case("sparse_360k_zeros", 16, 360000, 5664, true, true, false, 7);

    // Attention K8V8 correctness tests (dense, sparse, pair & quad paths, odd T, kv_heads=1/2)
    test_attention_case("dense_kvh1", 1, 17, 512, 32, true, 1.0f, 10);
    test_attention_case("sparse_kvh1_ov0", 1, 16, 8192, 160, true, 0.0f, 11);
    test_attention_case("sparse_kvh1_ov80", 1, 65, 32768, 544, true, 0.80f, 12);
    test_attention_case("sparse_kvh2_ov80", 2, 19, 8192, 160, true, 0.80f, 13);
    test_attention_case("decode_t1_kvh1", 1, 1, 32768, 544, true, 0.80f, 14);
    test_attention_case("quad_dense_kvh1", 1, 205, 512, 32, true, 1.0f, 15);
    test_attention_case("quad_sparse_kvh1_ov0", 1, 197, 8192, 160, true, 0.0f, 16);
    test_attention_case("quad_sparse_kvh1_ov50", 1, 199, 32768, 544, true, 0.50f, 17);
    test_attention_case("quad_sparse_kvh2_ov80", 2, 195, 8192, 160, true, 0.80f, 18);
    std::cout << "PASS\n";

    if (bench) {
        run_benchmarks();
    }
    return 0;
}
