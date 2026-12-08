// GPU + CPU correctness tests and micro-benchmark for V3 Track 8 prefill kernel fusions:
//   1. GR: gr_norm_quant, gr_down_a8_quant (BN256+SplitK & BN64), gr_up_mix_a8, gr_read_a8_prequantized
//   2. GDN: gdn_prefill_fused (conv + gating + L2-norm + WY + BK=64 scan + cluster out_norm + A8 quant)
//   3. PLE: ple_dequant / ple_gather_dequant (+ A8 quant), ple_mix (vectorized + discard), ple_mix_gr_norm
//   4. PleStore 128-bit fast-divmod bit-exactness
//
// Pass `--bench` to print per-kernel CUDA-event timings (us) comparing baseline vs fused paths.

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/linear/fp8/fp8_a8.h"
#include "kernels/linear/linear.h"
#include "kernels/ple/ple.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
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

constexpr std::size_t align256(std::size_t v) { return (v + 255u) & ~std::size_t(255u); }

struct ErrStats {
    double max_abs = 0.0;
    double rms     = 0.0;
    double rel_rms = 0.0;
    double cos     = 1.0;
};

ErrStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    require(a.size() == b.size(), "compare_bf16 size mismatch");
    double max_abs = 0.0;
    double sq_err  = 0.0;
    double sq_a    = 0.0;
    double sq_ref  = 0.0;
    double dot     = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = __bfloat162float(a[i]);
        const double vb = __bfloat162float(b[i]);
        require(std::isfinite(va) && std::isfinite(vb), "non-finite BF16 value");
        const double d = std::fabs(va - vb);
        max_abs        = std::max(max_abs, d);
        sq_err += d * d;
        sq_a += va * va;
        sq_ref += vb * vb;
        dot += va * vb;
    }
    const double rms = std::sqrt(sq_err / std::max<std::size_t>(1, a.size()));
    const double rel = sq_ref > 0.0 ? std::sqrt(sq_err / sq_ref) : rms;
    const double cos = (sq_a > 0.0 && sq_ref > 0.0) ? (dot / std::sqrt(sq_a * sq_ref)) : 1.0;
    return {max_abs, rms, rel, cos};
}

ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "compare_f32 size mismatch");
    double max_abs = 0.0;
    double sq_err  = 0.0;
    double sq_ref  = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = a[i];
        const double vb = b[i];
        require(std::isfinite(va) && std::isfinite(vb), "non-finite FP32 value");
        const double d = std::fabs(va - vb);
        max_abs        = std::max(max_abs, d);
        sq_err += d * d;
        sq_ref += vb * vb;
    }
    const double rms = std::sqrt(sq_err / std::max<std::size_t>(1, a.size()));
    const double rel = sq_ref > 0.0 ? std::sqrt(sq_err / sq_ref) : rms;
    return {max_abs, rms, rel};
}

std::vector<float> rand_f32(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<__nv_bfloat16> rand_bf16(std::size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
    return v;
}

std::vector<uint8_t> rand_e4m3(std::size_t n, std::mt19937& rng) {
    // Exponents 2..11 keep values well-conditioned without NaN/Inf.
    std::uniform_int_distribution<int> exp_dist(2, 11);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_int_distribution<int> sgn_dist(0, 1);
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = uint8_t((sgn_dist(rng) << 7) | (exp_dist(rng) << 3) | man_dist(rng));
    return v;
}

template <class Fn>
double bench_us(Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, nullptr));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, nullptr));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return double(ms) * 1000.0 / double(iters);
}

// =================================================================================================
// 1. GR tests
// =================================================================================================

void test_gr_norm_quant_case(int32_t T, bool with_inject) {
    std::mt19937 rng(101 + T + (with_inject ? 17 : 0));
    const auto h_X   = rand_f32(std::size_t(T) * dims::kStreamHidden, rng, -2.0f, 2.0f);
    const auto h_hc  = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
    const auto h_inj = rand_bf16(std::size_t(dims::kStreams) * dims::kStreamHidden, rng, -0.2f, 0.2f);

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_hc(h_hc.size() * sizeof(float));
    DeviceBuffer d_inj_w(h_inj.size() * sizeof(__nv_bfloat16));
    d_X.copy_from_host(h_X.data(), d_X.bytes);
    d_hc.copy_from_host(h_hc.data(), d_hc.bytes);
    d_inj_w.copy_from_host(h_inj.data(), d_inj_w.bytes);

    const std::size_t xn_bytes  = std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16);
    const std::size_t inj_bytes = std::size_t(T) * dims::kStreams * sizeof(float);
    const std::size_t ws_bytes  = detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden);

    DeviceBuffer d_xn_ref(xn_bytes), d_xn_fused(xn_bytes);
    DeviceBuffer d_inj_ref(inj_bytes), d_inj_fused(inj_bytes);
    DeviceBuffer d_q_ref(ws_bytes), d_q_fused(ws_bytes);

    gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
            with_inject ? static_cast<const __nv_bfloat16*>(d_inj_w.p) : nullptr,
            static_cast<__nv_bfloat16*>(d_xn_ref.p),
            with_inject ? static_cast<float*>(d_inj_ref.p) : nullptr, nullptr);
    auto q_ref_ws = detail::fp8_a8_workspace(d_q_ref.p, ws_bytes, T, dims::kStreamHidden);
    detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_xn_ref.p), T,
                                   dims::kStreamHidden, q_ref_ws, nullptr);

    auto q_fused_ws = detail::fp8_a8_workspace(d_q_fused.p, ws_bytes, T, dims::kStreamHidden);
    gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                  with_inject ? static_cast<const __nv_bfloat16*>(d_inj_w.p) : nullptr,
                  static_cast<__nv_bfloat16*>(d_xn_fused.p),
                  with_inject ? static_cast<float*>(d_inj_fused.p) : nullptr, q_fused_ws.codes,
                  q_fused_ws.scales, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> xn_ref(std::size_t(T) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> xn_fused(xn_ref.size());
    d_xn_ref.copy_to_host(xn_ref.data(), xn_bytes);
    d_xn_fused.copy_to_host(xn_fused.data(), xn_bytes);
    const auto xn_err = compare_bf16(xn_fused, xn_ref);
    require(xn_err.max_abs == 0.0, "gr_norm_quant Xn not bit-identical");

    if (with_inject) {
        std::vector<float> inj_ref(std::size_t(T) * dims::kStreams);
        std::vector<float> inj_fused(inj_ref.size());
        d_inj_ref.copy_to_host(inj_ref.data(), inj_bytes);
        d_inj_fused.copy_to_host(inj_fused.data(), inj_bytes);
        const auto inj_err = compare_f32(inj_fused, inj_ref);
        require(inj_err.max_abs < 1e-6, "gr_norm_quant inj mismatch");
    }

    const std::size_t q_code_n  = std::size_t(T) * dims::kStreamHidden;
    const std::size_t q_scale_n = std::size_t(T) * (dims::kStreamHidden / 64);
    std::vector<uint8_t> qc_ref(q_code_n), qc_fused(q_code_n);
    std::vector<float> qs_ref(q_scale_n), qs_fused(q_scale_n);
    CUDA_CHECK(cudaMemcpy(qc_ref.data(), q_ref_ws.codes, q_code_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qc_fused.data(), q_fused_ws.codes, q_code_n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qs_ref.data(), q_ref_ws.scales, q_scale_n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(qs_fused.data(), q_fused_ws.scales, q_scale_n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    require(qc_ref == qc_fused, "gr_norm_quant q_codes not bit-identical");
    require(compare_f32(qs_fused, qs_ref).max_abs == 0.0, "gr_norm_quant q_scales not bit-identical");
}

void test_gr_read_fused_case(int32_t T) {
    std::mt19937 rng(202 + T);
    const auto h_Xn     = rand_bf16(std::size_t(T) * dims::kStreamHidden, rng, -2.0f, 2.0f);
    const auto h_dw_c   = rand_e4m3(std::size_t(dims::kGrLowRank) * dims::kStreamHidden, rng);
    const auto h_dw_s   = rand_bf16(dims::kGrLowRank, rng, 1e-4f, 5e-4f);
    const auto h_uw_c   = rand_e4m3(std::size_t(dims::kStreamHidden) * dims::kGrLowRank, rng);
    const auto h_uw_s   = rand_bf16(dims::kStreamHidden, rng, 1e-4f, 5e-4f);

    DeviceBuffer d_Xn(h_Xn.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_dw_c(h_dw_c.size()), d_dw_s(h_dw_s.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_uw_c(h_uw_c.size()), d_uw_s(h_uw_s.size() * sizeof(__nv_bfloat16));
    d_Xn.copy_from_host(h_Xn.data(), d_Xn.bytes);
    d_dw_c.copy_from_host(h_dw_c.data(), d_dw_c.bytes);
    d_dw_s.copy_from_host(h_dw_s.data(), d_dw_s.bytes);
    d_uw_c.copy_from_host(h_uw_c.data(), d_uw_c.bytes);
    d_uw_s.copy_from_host(h_uw_s.data(), d_uw_s.bytes);

    const Fp8RowWeight w_down{static_cast<const uint8_t*>(d_dw_c.p),
                              static_cast<const __nv_bfloat16*>(d_dw_s.p), dims::kGrLowRank,
                              dims::kStreamHidden};
    const Fp8RowWeight w_up{static_cast<const uint8_t*>(d_uw_c.p),
                            static_cast<const __nv_bfloat16*>(d_uw_s.p), dims::kStreamHidden,
                            dims::kGrLowRank};

    const std::size_t q_bytes = detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden);
    const std::size_t r_bytes = std::size_t(T) * dims::kGrLowRank * sizeof(__nv_bfloat16);
    const std::size_t m_bytes = std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16);

    DeviceBuffer d_lin_ws(std::max<std::size_t>(q_bytes, linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, T)));
    DeviceBuffer d_r_ref(r_bytes);
    DeviceBuffer d_mix_ref(m_bytes);

    // Reference: baseline linear_fp8(down, A8) -> linear_fp8(up, A8)
    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), T, w_down,
               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r_ref.p)), d_lin_ws.p,
               d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
    linear_fp8(static_cast<const __nv_bfloat16*>(d_r_ref.p), T, w_up,
               linear_gr_mix(static_cast<__nv_bfloat16*>(d_mix_ref.p),
                             static_cast<const __nv_bfloat16*>(d_Xn.p)),
               d_lin_ws.p, d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> mix_ref(std::size_t(T) * dims::kHidden);
    d_mix_ref.copy_to_host(mix_ref.data(), m_bytes);

    // Pre-quantize Xn once into d_xq_backup (since discard_xn_q tests may discard L2 lines).
    DeviceBuffer d_xq(q_bytes);
    auto xq = detail::fp8_a8_workspace(d_xq.p, q_bytes, T, dims::kStreamHidden);
    detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                   dims::kStreamHidden, xq, nullptr);

    const std::size_t rq_bytes = align256(std::size_t(T) * dims::kGrLowRank) +
                                 align256(std::size_t(T) * 4u * sizeof(float));
    const std::size_t full_scratch = gr_read_a8_scratch_bytes(T);
    DeviceBuffer d_scratch(std::max<std::size_t>(full_scratch, rq_bytes + 256));
    DeviceBuffer d_mix_got(m_bytes);

    // Test discard=false/true with BN256+SplitK and row_fast=true
    for (bool discard : {false, true}) {
        if (discard) {
            d_Xn.copy_from_host(h_Xn.data(), d_Xn.bytes);
            detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                           dims::kStreamHidden, xq, nullptr);
        }
        auto* sc_base   = static_cast<uint8_t*>(d_scratch.p);
        auto* rq_codes  = sc_base;
        auto* rq_scales = reinterpret_cast<float*>(sc_base + align256(std::size_t(T) * dims::kGrLowRank));
        void* down_ws   = sc_base + rq_bytes;
        const std::size_t down_ws_bytes = d_scratch.bytes - rq_bytes;

        gr_down_a8_quant(xq.codes, xq.scales, T, w_down.codes, w_down.scales, rq_codes,
                         rq_scales, down_ws, down_ws_bytes, nullptr, discard);
        gr_up_mix_a8(rq_codes, rq_scales, T, w_up.codes, w_up.scales,
                     static_cast<const __nv_bfloat16*>(d_Xn.p),
                     static_cast<__nv_bfloat16*>(d_mix_got.p), nullptr, discard);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> mix_got(mix_ref.size());
        d_mix_got.copy_to_host(mix_got.data(), m_bytes);
        const auto err = compare_bf16(mix_got, mix_ref);
        if (err.max_abs >= 5e-2 || err.rms >= 1e-3) {
            std::cerr << "GR mismatch T=" << T << " disc=" << discard
                      << " max_abs=" << err.max_abs << " rms=" << err.rms << "\n";
            std::exit(1);
        }
    }

    // Also test gr_read_a8_prequantized with both full scratch and minimal (ws.r-sized) scratch.
    for (std::size_t sb : {full_scratch, rq_bytes}) {
        d_Xn.copy_from_host(h_Xn.data(), d_Xn.bytes);
        detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                       dims::kStreamHidden, xq, nullptr);
        gr_read_a8_prequantized(xq.codes, xq.scales, static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                w_down.codes, w_down.scales, w_up.codes, w_up.scales,
                                static_cast<__nv_bfloat16*>(d_mix_got.p), d_scratch.p, sb, nullptr,
                                /*discard_xn_q=*/true, /*discard_xn=*/true);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> mix_got(mix_ref.size());
        d_mix_got.copy_to_host(mix_got.data(), m_bytes);
        const auto err = compare_bf16(mix_got, mix_ref);
        require(err.rms < 1e-3, "gr_read_a8_prequantized rms mismatch");
    }
    std::cout << "  GR fused T=" << T << " ok\n";
}

void test_a8_vs_a16_precision_regression() {
    constexpr int32_t T = 525;
    std::mt19937 rng(777);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // 1. fp8_a8 (N=2048, K=2048 StoreBf16) vs A16 BF16/FP32 reference at T=525.
    //    Includes block-64 channel outliers + small channels (where Holder L1 scaling inflated
    //    scales by 3.35x-68x and caused ~2.5-5% relL2) AND a full-scale product guard that would
    //    overflow FP16 accumulation (>65504) if f16acc were ever reintroduced.
    {
        constexpr int32_t N = dims::kHidden;
        constexpr int32_t K = dims::kHidden;
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * K);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < K; ++k) {
                const float v = ((k & 63) == 0) ? ((t & 1) ? 10.0f : -10.0f)
                                                : (0.05f * gauss(rng));
                h_x[std::size_t(t) * K + k] = __float2bfloat16_rn(v);
            }
        }
        const auto h_wc = rand_e4m3(std::size_t(N) * K, rng);
        const auto h_ws = rand_bf16(N, rng, 1e-4f, 5e-4f);

        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_wc(h_wc.size());
        DeviceBuffer d_ws(h_ws.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_y_a16(std::size_t(T) * N * sizeof(__nv_bfloat16));
        DeviceBuffer d_y_a8(std::size_t(T) * N * sizeof(__nv_bfloat16));
        DeviceBuffer d_lin_ws(std::max<std::size_t>(
            detail::fp8_a8_workspace_bytes(T, K), linear_fp8_workspace_bytes(N, K, T)));
        d_x.copy_from_host(h_x.data(), d_x.bytes);
        d_wc.copy_from_host(h_wc.data(), d_wc.bytes);
        d_ws.copy_from_host(h_ws.data(), d_ws.bytes);

        const Fp8RowWeight w{static_cast<const uint8_t*>(d_wc.p),
                             static_cast<const __nv_bfloat16*>(d_ws.p), N, K};

        // Verify quantizer uses full dynamic range (scale == max/448, no Holder L1 inflation).
        auto qws = detail::fp8_a8_workspace(d_lin_ws.p, d_lin_ws.bytes, T, K);
        detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_x.p), T, K, qws, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_scales(std::size_t(T) * (K / 64));
        CUDA_CHECK(cudaMemcpy(h_scales.data(), qws.scales, h_scales.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        const float expected_scale = 10.0f * (1.0f / 448.0f);
        for (float sc : h_scales) {
            require(std::fabs(sc - expected_scale) <= 1e-6f,
                    "fp8_a8_quantize scale deviated from full-range max/448");
        }

        linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                   linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_a16.p)), d_lin_ws.p,
                   d_lin_ws.bytes, nullptr, Fp8LinearPath::A16);
        linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                   linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_a8.p)), d_lin_ws.p,
                   d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> y_a16(std::size_t(T) * N), y_a8(std::size_t(T) * N);
        d_y_a16.copy_to_host(y_a16.data(), d_y_a16.bytes);
        d_y_a8.copy_to_host(y_a8.data(), d_y_a8.bytes);
        const auto err = compare_bf16(y_a8, y_a16);
        if (!(err.cos > 0.999 && err.rel_rms < 0.015)) {
            std::cerr << "fp8_a8 vs A16 precision regression T=" << T
                      << " cos=" << err.cos << " relL2=" << err.rel_rms << "\n";
            std::exit(1);
        }

        // Full-scale non-overflow check (64 * 448 * 448 = 12.8M >> 65504 FP16 max).
        std::vector<__nv_bfloat16> h_ones(std::size_t(T) * K, __float2bfloat16_rn(1.0f));
        std::vector<uint8_t> h_wmax(std::size_t(N) * K, uint8_t(0x7e));  // +448.0 in E4M3FN
        std::vector<__nv_bfloat16> h_wsc(N, __float2bfloat16_rn(1e-4f));
        d_x.copy_from_host(h_ones.data(), d_x.bytes);
        d_wc.copy_from_host(h_wmax.data(), d_wc.bytes);
        d_ws.copy_from_host(h_wsc.data(), d_ws.bytes);

        linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                   linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_a16.p)), d_lin_ws.p,
                   d_lin_ws.bytes, nullptr, Fp8LinearPath::A16);
        linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), T, w,
                   linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_a8.p)), d_lin_ws.p,
                   d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
        CUDA_CHECK(cudaDeviceSynchronize());
        d_y_a16.copy_to_host(y_a16.data(), d_y_a16.bytes);
        d_y_a8.copy_to_host(y_a8.data(), d_y_a8.bytes);
        const auto ovf_err = compare_bf16(y_a8, y_a16);
        if (!(ovf_err.cos > 0.9999 && ovf_err.rel_rms < 0.005)) {
            std::cerr << "fp8_a8 f32acc overflow regression T=" << T
                      << " cos=" << ovf_err.cos << " relL2=" << ovf_err.rel_rms << "\n";
            std::exit(1);
        }
        std::cout << "  fp8_a8 vs A16 precision T=" << T << " cos=" << err.cos
                  << " relL2=" << err.rel_rms << " (f32acc-fullscale relL2=" << ovf_err.rel_rms
                  << ") ok\n";
    }

    // 2. gr_read_a8_prequantized vs A16 FP32-accumulating reference at T=525.
    {
        std::vector<__nv_bfloat16> h_Xn(std::size_t(T) * dims::kStreamHidden);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t k = 0; k < dims::kStreamHidden; ++k) {
                const float v = ((k & 63) == 0) ? (8.0f * gauss(rng)) : gauss(rng);
                h_Xn[std::size_t(t) * dims::kStreamHidden + k] = __float2bfloat16_rn(v);
            }
        }
        const auto h_dw_c = rand_e4m3(std::size_t(dims::kGrLowRank) * dims::kStreamHidden, rng);
        const auto h_dw_s = rand_bf16(dims::kGrLowRank, rng, 1e-4f, 5e-4f);
        const auto h_uw_c = rand_e4m3(std::size_t(dims::kStreamHidden) * dims::kGrLowRank, rng);
        const auto h_uw_s = rand_bf16(dims::kStreamHidden, rng, 1e-4f, 5e-4f);

        DeviceBuffer d_Xn(h_Xn.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_dw_c(h_dw_c.size()), d_dw_s(h_dw_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_uw_c(h_uw_c.size()), d_uw_s(h_uw_s.size() * sizeof(__nv_bfloat16));
        d_Xn.copy_from_host(h_Xn.data(), d_Xn.bytes);
        d_dw_c.copy_from_host(h_dw_c.data(), d_dw_c.bytes);
        d_dw_s.copy_from_host(h_dw_s.data(), d_dw_s.bytes);
        d_uw_c.copy_from_host(h_uw_c.data(), d_uw_c.bytes);
        d_uw_s.copy_from_host(h_uw_s.data(), d_uw_s.bytes);

        const Fp8RowWeight w_down{static_cast<const uint8_t*>(d_dw_c.p),
                                  static_cast<const __nv_bfloat16*>(d_dw_s.p), dims::kGrLowRank,
                                  dims::kStreamHidden};
        const Fp8RowWeight w_up{static_cast<const uint8_t*>(d_uw_c.p),
                                static_cast<const __nv_bfloat16*>(d_uw_s.p), dims::kStreamHidden,
                                dims::kGrLowRank};

        const std::size_t q_bytes = detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden);
        const std::size_t r_bytes = std::size_t(T) * dims::kGrLowRank * sizeof(__nv_bfloat16);
        const std::size_t m_bytes = std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16);
        DeviceBuffer d_lin_ws(std::max<std::size_t>(
            q_bytes, linear_fp8_workspace_bytes(dims::kGrLowRank, dims::kStreamHidden, T)));
        DeviceBuffer d_r_ref(r_bytes);
        DeviceBuffer d_mix_a16(m_bytes);
        DeviceBuffer d_mix_a8(m_bytes);
        DeviceBuffer d_xq(q_bytes);
        DeviceBuffer d_scratch(gr_read_a8_scratch_bytes(T));

        // BF16 / A16 FP32-accumulating reference
        linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), T, w_down,
                   linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r_ref.p)), d_lin_ws.p,
                   d_lin_ws.bytes, nullptr, Fp8LinearPath::A16);
        linear_fp8(static_cast<const __nv_bfloat16*>(d_r_ref.p), T, w_up,
                   linear_gr_mix(static_cast<__nv_bfloat16*>(d_mix_a16.p),
                                 static_cast<const __nv_bfloat16*>(d_Xn.p)),
                   d_lin_ws.p, d_lin_ws.bytes, nullptr, Fp8LinearPath::A16);

        // Fused A8 prequantized GR read
        auto xq = detail::fp8_a8_workspace(d_xq.p, q_bytes, T, dims::kStreamHidden);
        detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                       dims::kStreamHidden, xq, nullptr);
        gr_read_a8_prequantized(xq.codes, xq.scales, static_cast<const __nv_bfloat16*>(d_Xn.p), T,
                                w_down.codes, w_down.scales, w_up.codes, w_up.scales,
                                static_cast<__nv_bfloat16*>(d_mix_a8.p), d_scratch.p,
                                d_scratch.bytes, nullptr, /*discard_xn_q=*/false,
                                /*discard_xn=*/false);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> mix_a16(std::size_t(T) * dims::kHidden);
        std::vector<__nv_bfloat16> mix_a8(mix_a16.size());
        d_mix_a16.copy_to_host(mix_a16.data(), m_bytes);
        d_mix_a8.copy_to_host(mix_a8.data(), m_bytes);
        const auto err = compare_bf16(mix_a8, mix_a16);
        if (!(err.cos > 0.999 && err.rel_rms < 0.015)) {
            std::cerr << "gr_read_a8_prequantized vs A16 precision regression T=" << T
                      << " cos=" << err.cos << " relL2=" << err.rel_rms << "\n";
            std::exit(1);
        }
        std::cout << "  gr_read_a8_prequantized vs A16 precision T=" << T << " cos=" << err.cos
                  << " relL2=" << err.rel_rms << " ok\n";
    }
}

// =================================================================================================
// 2. GDN prefill fused tests
// =================================================================================================

void test_gdn_prefill_fused_case(int32_t T, int32_t tp_size, bool cold_start, bool test_quant) {
    std::mt19937 rng(303 + T * 7 + tp_size * 13 + (cold_start ? 1 : 0));
    const int32_t qkvz_ld  = gdn_dims::qkvz_ld(tp_size);
    const int32_t conv_c   = gdn_dims::conv_channels(tp_size);
    const int32_t v_heads  = gdn_dims::value_heads(tp_size);
    const int32_t v_dim    = gdn_dims::value_dim(tp_size);
    const int32_t ab_ld    = gdn_dims::ab_ld(tp_size);

    const auto h_qkvz    = rand_bf16(std::size_t(T) * qkvz_ld, rng, -1.0f, 1.0f);
    const auto h_conv_w  = rand_f32(std::size_t(conv_c) * 4, rng, -0.5f, 0.5f);
    const auto h_ab      = rand_f32(std::size_t(T) * ab_ld, rng, -2.0f, 2.0f);
    const auto h_A_log   = rand_f32(v_heads, rng, -3.0f, -0.5f);
    const auto h_dt_bias = rand_f32(v_heads, rng, -1.0f, 1.0f);
    const auto h_norm_w  = rand_f32(gdn_dims::kHeadDim, rng, 0.5f, 1.5f);
    const auto h_cs_init = rand_bf16(gdn_dims::conv_layer_elems(tp_size), rng, -0.5f, 0.5f);
    const auto h_rs_init = rand_f32(gdn_dims::recurrent_layer_elems(tp_size), rng, -0.25f, 0.25f);

    DeviceBuffer d_qkvz(h_qkvz.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_conv_w(h_conv_w.size() * sizeof(float));
    DeviceBuffer d_ab(h_ab.size() * sizeof(float));
    DeviceBuffer d_A_log(h_A_log.size() * sizeof(float));
    DeviceBuffer d_dt_bias(h_dt_bias.size() * sizeof(float));
    DeviceBuffer d_norm_w(h_norm_w.size() * sizeof(float));
    d_qkvz.copy_from_host(h_qkvz.data(), d_qkvz.bytes);
    d_conv_w.copy_from_host(h_conv_w.data(), d_conv_w.bytes);
    d_ab.copy_from_host(h_ab.data(), d_ab.bytes);
    d_A_log.copy_from_host(h_A_log.data(), d_A_log.bytes);
    d_dt_bias.copy_from_host(h_dt_bias.data(), d_dt_bias.bytes);
    d_norm_w.copy_from_host(h_norm_w.data(), d_norm_w.bytes);

    DeviceBuffer d_cs_ref(h_cs_init.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_cs_fus(h_cs_init.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_rs_ref(h_rs_init.size() * sizeof(float));
    DeviceBuffer d_rs_fus(h_rs_init.size() * sizeof(float));
    if (!cold_start) {
        d_cs_ref.copy_from_host(h_cs_init.data(), d_cs_ref.bytes);
        d_cs_fus.copy_from_host(h_cs_init.data(), d_cs_fus.bytes);
        d_rs_ref.copy_from_host(h_rs_init.data(), d_rs_ref.bytes);
        d_rs_fus.copy_from_host(h_rs_init.data(), d_rs_fus.bytes);
    } else {
        d_cs_ref.fill(0); d_cs_fus.fill(0);
        d_rs_ref.fill(0); d_rs_fus.fill(0);
    }

    DeviceBuffer d_conv_out(std::size_t(T) * conv_c * sizeof(__nv_bfloat16));
    DeviceBuffer d_g(std::size_t(T) * v_heads * sizeof(float));
    DeviceBuffer d_beta(std::size_t(T) * v_heads * sizeof(float));
    DeviceBuffer d_core(std::size_t(T) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_normed_ref(std::size_t(T) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_normed_fus(std::size_t(T) * v_dim * sizeof(__nv_bfloat16));
    DeviceBuffer d_gdn_ws(gdn_prefill_workspace_bytes(T, tp_size));

    // Reference: unfused conv + gating + prefill + out_norm
    gdn_conv_prefill(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                     static_cast<const float*>(d_conv_w.p),
                     cold_start ? nullptr : static_cast<const __nv_bfloat16*>(d_cs_ref.p),
                     static_cast<__nv_bfloat16*>(d_cs_ref.p),
                     static_cast<__nv_bfloat16*>(d_conv_out.p), T, nullptr, tp_size);
    gdn_gating(static_cast<const float*>(d_ab.p), static_cast<const float*>(d_A_log.p),
               static_cast<const float*>(d_dt_bias.p), static_cast<float*>(d_g.p),
               static_cast<float*>(d_beta.p), T, nullptr, tp_size);
    gdn_prefill(static_cast<const __nv_bfloat16*>(d_conv_out.p), static_cast<const float*>(d_g.p),
                static_cast<const float*>(d_beta.p),
                cold_start ? nullptr : static_cast<const float*>(d_rs_ref.p),
                static_cast<float*>(d_rs_ref.p), static_cast<__nv_bfloat16*>(d_core.p), T,
                d_gdn_ws.p, d_gdn_ws.bytes, nullptr, tp_size);
    gdn_out_norm(static_cast<const __nv_bfloat16*>(d_core.p),
                 static_cast<const __nv_bfloat16*>(d_qkvz.p) + conv_c, qkvz_ld,
                 static_cast<const float*>(d_norm_w.p), static_cast<__nv_bfloat16*>(d_normed_ref.p),
                 T, nullptr, tp_size);

    // Fused (BF16 output)
    GdnPrefillFusedOut fout{};
    fout.normed_bf16 = static_cast<__nv_bfloat16*>(d_normed_fus.p);
    gdn_prefill_fused(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                      static_cast<const float*>(d_conv_w.p), static_cast<const float*>(d_ab.p),
                      static_cast<const float*>(d_A_log.p), static_cast<const float*>(d_dt_bias.p),
                      static_cast<const float*>(d_norm_w.p),
                      cold_start ? nullptr : static_cast<const __nv_bfloat16*>(d_cs_fus.p),
                      static_cast<__nv_bfloat16*>(d_cs_fus.p),
                      cold_start ? nullptr : static_cast<const float*>(d_rs_fus.p),
                      static_cast<float*>(d_rs_fus.p), fout, T,
                      static_cast<__nv_bfloat16*>(d_conv_out.p), static_cast<float*>(d_g.p),
                      static_cast<float*>(d_beta.p), static_cast<__nv_bfloat16*>(d_core.p),
                      d_gdn_ws.p, d_gdn_ws.bytes, nullptr, tp_size);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> n_ref(std::size_t(T) * v_dim), n_fus(std::size_t(T) * v_dim);
    std::vector<__nv_bfloat16> cs_ref(h_cs_init.size()), cs_fus(h_cs_init.size());
    std::vector<float> rs_ref(h_rs_init.size()), rs_fus(h_rs_init.size());
    d_normed_ref.copy_to_host(n_ref.data(), d_normed_ref.bytes);
    d_normed_fus.copy_to_host(n_fus.data(), d_normed_fus.bytes);
    d_cs_ref.copy_to_host(cs_ref.data(), d_cs_ref.bytes);
    d_cs_fus.copy_to_host(cs_fus.data(), d_cs_fus.bytes);
    d_rs_ref.copy_to_host(rs_ref.data(), d_rs_ref.bytes);
    d_rs_fus.copy_to_host(rs_fus.data(), d_rs_fus.bytes);

    const auto n_err  = compare_bf16(n_fus, n_ref);
    const auto cs_err = compare_bf16(cs_fus, cs_ref);
    const auto rs_err = compare_f32(rs_fus, rs_ref);
    if (cs_err.max_abs != 0.0 || n_err.rms >= 1e-3 || rs_err.rms >= 1e-3) {
        std::cerr << "GDN mismatch T=" << T << " tp=" << tp_size << " cold=" << cold_start
                  << " normed(max=" << n_err.max_abs << ",rms=" << n_err.rms
                  << ") cs(max=" << cs_err.max_abs << ") rs(max=" << rs_err.max_abs
                  << ",rms=" << rs_err.rms << ")\n";
        std::exit(1);
    }

    // Also test quant-only output -> linear_fp8(w.out, A8Prequantized) vs unfused A8!
    if (test_quant && (T % 64) == 0) {
        if (!cold_start) {
            d_cs_fus.copy_from_host(h_cs_init.data(), d_cs_fus.bytes);
            d_rs_fus.copy_from_host(h_rs_init.data(), d_rs_fus.bytes);
        }
        const std::size_t lin_ws_bytes = linear_fp8_workspace_bytes(dims::kHidden, v_dim, T);
        DeviceBuffer d_lin_ws(lin_ws_bytes);
        auto a8_ws = detail::fp8_a8_workspace(d_lin_ws.p, lin_ws_bytes, T, v_dim);

        GdnPrefillFusedOut qout{nullptr, a8_ws.codes, a8_ws.scales};
        gdn_prefill_fused(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                          static_cast<const float*>(d_conv_w.p), static_cast<const float*>(d_ab.p),
                          static_cast<const float*>(d_A_log.p),
                          static_cast<const float*>(d_dt_bias.p),
                          static_cast<const float*>(d_norm_w.p),
                          cold_start ? nullptr : static_cast<const __nv_bfloat16*>(d_cs_fus.p),
                          static_cast<__nv_bfloat16*>(d_cs_fus.p),
                          cold_start ? nullptr : static_cast<const float*>(d_rs_fus.p),
                          static_cast<float*>(d_rs_fus.p), qout, T, nullptr, nullptr, nullptr,
                          nullptr, d_gdn_ws.p, d_gdn_ws.bytes, nullptr, tp_size);

        const auto h_wout_c = rand_e4m3(std::size_t(dims::kHidden) * v_dim, rng);
        const auto h_wout_s = rand_bf16(dims::kHidden, rng, 1e-4f, 5e-4f);
        DeviceBuffer d_wc(h_wout_c.size()), d_ws(h_wout_s.size() * sizeof(__nv_bfloat16));
        d_wc.copy_from_host(h_wout_c.data(), d_wc.bytes);
        d_ws.copy_from_host(h_wout_s.data(), d_ws.bytes);
        const Fp8RowWeight w_out{static_cast<const uint8_t*>(d_wc.p),
                                 static_cast<const __nv_bfloat16*>(d_ws.p), dims::kHidden, v_dim};

        DeviceBuffer d_y_fus(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_y_ref(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        if (tp_size == 2) {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_normed_fus.p), T, w_out,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_fus.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8Prequantized);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_normed_ref.p), T, w_out,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_y_ref.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> y_fus(std::size_t(T) * dims::kHidden);
            std::vector<__nv_bfloat16> y_ref(y_fus.size());
            d_y_fus.copy_to_host(y_fus.data(), d_y_fus.bytes);
            d_y_ref.copy_to_host(y_ref.data(), d_y_ref.bytes);
            const auto y_err = compare_bf16(y_fus, y_ref);
            require(y_err.rms < 1e-3, "GDN quant -> w.out A8Prequantized rms mismatch");
        } else {
            // Check quantized codes + scales directly against fp8_a8_quantize(d_normed_ref).
            DeviceBuffer d_q_ref(lin_ws_bytes);
            auto q_ref = detail::fp8_a8_workspace(d_q_ref.p, lin_ws_bytes, T, v_dim);
            detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_normed_ref.p), T,
                                           v_dim, q_ref, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> sc_fus(std::size_t(T) * (v_dim / 64));
            std::vector<float> sc_ref(sc_fus.size());
            CUDA_CHECK(cudaMemcpy(sc_fus.data(), a8_ws.scales, sc_fus.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sc_ref.data(), q_ref.scales, sc_ref.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            require(compare_f32(sc_fus, sc_ref).rms < 1e-4, "GDN tp=1 quant scales mismatch");
        }
    }
    std::cout << "  GDN fused T=" << T << " tp=" << tp_size << " cold=" << cold_start
              << " quant=" << test_quant << " (normed_rms=" << n_err.rms << ") ok\n";
}

// =================================================================================================
// 3. PLE fused tests
// =================================================================================================

void test_ple_fusions(int32_t T) {
    std::mt19937 rng(404 + T);
    constexpr float kScale = 0.005126953125f;
    const auto h_rows = rand_e4m3(std::size_t(T) * dims::kHidden, rng);
    DeviceBuffer d_rows(h_rows.size());
    d_rows.copy_from_host(h_rows.data(), d_rows.bytes);

    const std::size_t e_bytes  = std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16);
    const std::size_t eq_bytes = detail::fp8_a8_workspace_bytes(T, dims::kHidden);
    DeviceBuffer d_E_ref(e_bytes), d_E_fus(e_bytes);
    DeviceBuffer d_eq_ref(eq_bytes), d_eq_fus(eq_bytes);

    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E_ref.p), nullptr);
    auto eq_ref = detail::fp8_a8_workspace(d_eq_ref.p, eq_bytes, T, dims::kHidden);
    detail::launch_fp8_a8_quantize(static_cast<const __nv_bfloat16*>(d_E_ref.p), T, dims::kHidden,
                                   eq_ref, nullptr);

    auto eq_fus = detail::fp8_a8_workspace(d_eq_fus.p, eq_bytes, T, dims::kHidden);
    ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, kScale,
                static_cast<__nv_bfloat16*>(d_E_fus.p), nullptr, eq_fus.codes, eq_fus.scales);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> c_ref(std::size_t(T) * dims::kHidden), c_fus(std::size_t(T) * dims::kHidden);
    std::vector<float> s_ref(std::size_t(T) * 32), s_fus(std::size_t(T) * 32);
    CUDA_CHECK(cudaMemcpy(c_ref.data(), eq_ref.codes, c_ref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(c_fus.data(), eq_fus.codes, c_fus.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_ref.data(), eq_ref.scales, s_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_fus.data(), eq_fus.scales, s_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
    require(c_ref == c_fus, "ple_dequant quant codes not bit-identical");
    require(compare_f32(s_fus, s_ref).max_abs == 0.0, "ple_dequant quant scales not bit-identical");

    // Test ple_mix_gr_norm vs unfused ple_mix + gr_norm_quant
    const auto h_X     = rand_f32(std::size_t(T) * dims::kStreamHidden, rng, -1.5f, 1.5f);
    const auto h_K     = rand_bf16(std::size_t(T) * dims::kStreamHidden, rng, -1.0f, 1.0f);
    const auto h_V     = rand_bf16(std::size_t(T) * dims::kHidden, rng, -1.0f, 1.0f);
    const auto h_nk    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
    const auto h_nq    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
    const auto h_nc    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
    const auto h_cw    = rand_f32(std::size_t(dims::kStreamHidden) * 4, rng, -0.4f, 0.4f);
    const auto h_cs    = rand_bf16(std::size_t(9) * dims::kStreamHidden, rng, -0.5f, 0.5f);
    const auto h_hc    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
    const auto h_inj_w = rand_bf16(std::size_t(dims::kStreams) * dims::kStreamHidden, rng, -0.2f, 0.2f);

    DeviceBuffer d_X_ref(h_X.size() * sizeof(float)), d_X_fus(h_X.size() * sizeof(float));
    DeviceBuffer d_K(h_K.size() * sizeof(__nv_bfloat16)), d_V(h_V.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_nk(h_nk.size() * sizeof(float)), d_nq(h_nq.size() * sizeof(float));
    DeviceBuffer d_nc(h_nc.size() * sizeof(float)), d_cw(h_cw.size() * sizeof(float));
    DeviceBuffer d_cs_ref(h_cs.size() * sizeof(__nv_bfloat16)), d_cs_fus(h_cs.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_crec(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
    DeviceBuffer d_ple_ws(ple_mix_workspace_bytes(T));
    DeviceBuffer d_hc(h_hc.size() * sizeof(float));
    DeviceBuffer d_inj_w(h_inj_w.size() * sizeof(__nv_bfloat16));

    d_X_ref.copy_from_host(h_X.data(), d_X_ref.bytes);
    d_X_fus.copy_from_host(h_X.data(), d_X_fus.bytes);
    d_K.copy_from_host(h_K.data(), d_K.bytes);
    d_V.copy_from_host(h_V.data(), d_V.bytes);
    d_nk.copy_from_host(h_nk.data(), d_nk.bytes);
    d_nq.copy_from_host(h_nq.data(), d_nq.bytes);
    d_nc.copy_from_host(h_nc.data(), d_nc.bytes);
    d_cw.copy_from_host(h_cw.data(), d_cw.bytes);
    d_cs_ref.copy_from_host(h_cs.data(), d_cs_ref.bytes);
    d_cs_fus.copy_from_host(h_cs.data(), d_cs_fus.bytes);
    d_hc.copy_from_host(h_hc.data(), d_hc.bytes);
    d_inj_w.copy_from_host(h_inj_w.data(), d_inj_w.bytes);

    const PleMixWeights mw{static_cast<const float*>(d_nk.p), static_cast<const float*>(d_nq.p),
                           static_cast<const float*>(d_nc.p), static_cast<const float*>(d_cw.p)};

    const std::size_t xn_bytes  = std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16);
    const std::size_t inj_bytes = std::size_t(T) * dims::kStreams * sizeof(float);
    const std::size_t xq_bytes  = detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden);
    DeviceBuffer d_xn_ref(xn_bytes), d_xn_fus(xn_bytes);
    DeviceBuffer d_inj_ref(inj_bytes), d_inj_fus(inj_bytes);
    DeviceBuffer d_xq_ref(xq_bytes), d_xq_fus(xq_bytes);
    auto xq_ref = detail::fp8_a8_workspace(d_xq_ref.p, xq_bytes, T, dims::kStreamHidden);
    auto xq_fus = detail::fp8_a8_workspace(d_xq_fus.p, xq_bytes, T, dims::kStreamHidden);

    ple_mix(static_cast<float*>(d_X_ref.p), static_cast<const __nv_bfloat16*>(d_K.p),
            static_cast<const __nv_bfloat16*>(d_V.p), mw, static_cast<__nv_bfloat16*>(d_cs_ref.p),
            static_cast<__nv_bfloat16*>(d_crec.p), T, true, d_ple_ws.p, d_ple_ws.bytes, nullptr,
            /*discard_k=*/false);
    gr_norm_quant(static_cast<const float*>(d_X_ref.p), T, static_cast<const float*>(d_hc.p),
                  static_cast<const __nv_bfloat16*>(d_inj_w.p),
                  static_cast<__nv_bfloat16*>(d_xn_ref.p), static_cast<float*>(d_inj_ref.p),
                  xq_ref.codes, xq_ref.scales, nullptr);

    PleNextGrNormParams np{static_cast<const float*>(d_hc.p),
                           static_cast<const __nv_bfloat16*>(d_inj_w.p),
                           static_cast<__nv_bfloat16*>(d_xn_fus.p), static_cast<float*>(d_inj_fus.p),
                           xq_fus.codes, xq_fus.scales};
    ple_mix_gr_norm(static_cast<float*>(d_X_fus.p), static_cast<const __nv_bfloat16*>(d_K.p),
                    static_cast<const __nv_bfloat16*>(d_V.p), mw,
                    static_cast<__nv_bfloat16*>(d_cs_fus.p), static_cast<__nv_bfloat16*>(d_crec.p),
                    T, np, d_ple_ws.p, d_ple_ws.bytes, nullptr, /*discard_k=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> X_ref(h_X.size()), X_fus(h_X.size());
    std::vector<__nv_bfloat16> xn_ref(std::size_t(T) * dims::kStreamHidden), xn_fus(xn_ref.size());
    std::vector<float> inj_ref(std::size_t(T) * dims::kStreams), inj_fus(inj_ref.size());
    std::vector<__nv_bfloat16> cs_ref(h_cs.size()), cs_fus(h_cs.size());
    d_X_ref.copy_to_host(X_ref.data(), d_X_ref.bytes);
    d_X_fus.copy_to_host(X_fus.data(), d_X_fus.bytes);
    d_xn_ref.copy_to_host(xn_ref.data(), xn_bytes);
    d_xn_fus.copy_to_host(xn_fus.data(), xn_bytes);
    d_inj_ref.copy_to_host(inj_ref.data(), inj_bytes);
    d_inj_fus.copy_to_host(inj_fus.data(), inj_bytes);
    d_cs_ref.copy_to_host(cs_ref.data(), d_cs_ref.bytes);
    d_cs_fus.copy_to_host(cs_fus.data(), d_cs_fus.bytes);

    require(compare_f32(X_fus, X_ref).max_abs < 1e-6, "ple_mix_gr_norm X mismatch");
    require(compare_bf16(xn_fus, xn_ref).max_abs == 0.0, "ple_mix_gr_norm Xn mismatch");
    require(compare_f32(inj_fus, inj_ref).max_abs < 1e-6, "ple_mix_gr_norm inj mismatch");
    require(compare_bf16(cs_fus, cs_ref).max_abs == 0.0, "ple_mix_gr_norm conv_state mismatch");

    std::vector<uint8_t> xc_ref(std::size_t(T) * dims::kStreamHidden), xc_fus(xc_ref.size());
    CUDA_CHECK(cudaMemcpy(xc_ref.data(), xq_ref.codes, xc_ref.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(xc_fus.data(), xq_fus.codes, xc_fus.size(), cudaMemcpyDeviceToHost));
    require(xc_ref == xc_fus, "ple_mix_gr_norm xn_q_codes mismatch");
    std::cout << "  PLE fused T=" << T << " bit-exact ok\n";
}

// =================================================================================================
// 4. PleStore 128-bit fast-divmod CPU proof
// =================================================================================================

void test_fast_divmod_cpu() {
    auto make_inv = [](uint64_t d) -> uint64_t {
        return d >= 2 ? static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) / d) : 0;
    };
    auto fast_rem_signed = [](int64_t v, uint64_t d, uint64_t inv) -> int64_t {
        if (d <= 1) return 0;
        const bool neg  = v < 0;
        const uint64_t av = neg ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        const uint64_t q  = static_cast<uint64_t>((static_cast<unsigned __int128>(av) * inv) >> 64);
        uint64_t r        = av - q * d;
        if (r >= d) r -= d;
        return neg ? -static_cast<int64_t>(r) : static_cast<int64_t>(r);
    };
    const uint64_t divs[] = {1, 2, 3, 7, 10007, 1250028, 10000019, 160003584};
    std::mt19937_64 rng(99991);
    for (uint64_t d : divs) {
        const uint64_t inv = make_inv(d);
        const int64_t edges[] = {0, 1, -1, int64_t(d), -int64_t(d), int64_t(d - 1),
                                 std::numeric_limits<int64_t>::max(),
                                 std::numeric_limits<int64_t>::min() + 1};
        for (int64_t v : edges) {
            require(fast_rem_signed(v, d, inv) == (v % static_cast<int64_t>(d)),
                    "fast_rem_signed edge mismatch");
        }
        for (int i = 0; i < 10000; ++i) {
            const int64_t v = static_cast<int64_t>(rng());
            if (v == std::numeric_limits<int64_t>::min()) continue;
            require(fast_rem_signed(v, d, inv) == (v % static_cast<int64_t>(d)),
                    "fast_rem_signed random mismatch");
        }
        if (d >= 2) {
            for (int i = 0; i < 10000; ++i) {
                const uint64_t a = rng();
                uint64_t q       = static_cast<uint64_t>((static_cast<unsigned __int128>(a) * inv) >> 64);
                uint64_t r       = a - q * d;
                if (r >= d) {
                    r -= d;
                    ++q;
                }
                require(q == a / d && r == a % d, "fast_divmod_u64 mismatch");
            }
        }
    }
    std::cout << "  PleStore 128-bit fast-divmod ok\n";
}

// =================================================================================================
// 5. Micro-benchmark suite (--bench)
// =================================================================================================

void run_benchmarks() {
    std::cout << std::fixed << std::setprecision(1);
    std::mt19937 rng(777);

    // --- GR prefill micro-bench at T=512 (stripe) and T=2048 ---
    for (int32_t T : {512, 2048}) {
        const auto h_X     = rand_f32(std::size_t(T) * dims::kStreamHidden, rng, -1.0f, 1.0f);
        const auto h_hc    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
        const auto h_inj_w = rand_bf16(std::size_t(dims::kStreams) * dims::kStreamHidden, rng, -0.2f, 0.2f);
        const auto h_dw_c  = rand_e4m3(std::size_t(dims::kGrLowRank) * dims::kStreamHidden, rng);
        const auto h_dw_s  = rand_bf16(dims::kGrLowRank, rng, 1e-4f, 5e-4f);
        const auto h_uw_c  = rand_e4m3(std::size_t(dims::kStreamHidden) * dims::kGrLowRank, rng);
        const auto h_uw_s  = rand_bf16(dims::kStreamHidden, rng, 1e-4f, 5e-4f);

        DeviceBuffer d_X(h_X.size() * sizeof(float)), d_hc(h_hc.size() * sizeof(float));
        DeviceBuffer d_inj_w(h_inj_w.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_dw_c(h_dw_c.size()), d_dw_s(h_dw_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_uw_c(h_uw_c.size()), d_uw_s(h_uw_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_Xn(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_inj(std::size_t(T) * dims::kStreams * sizeof(float));
        DeviceBuffer d_r(std::size_t(T) * dims::kGrLowRank * sizeof(__nv_bfloat16));
        DeviceBuffer d_mix(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        const std::size_t q_bytes = detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden);
        DeviceBuffer d_xq(q_bytes);
        DeviceBuffer d_lin_ws(std::max<std::size_t>(q_bytes, 4u << 20));
        const std::size_t scratch_bytes = gr_read_a8_scratch_bytes(T);
        DeviceBuffer d_scratch(std::max<std::size_t>(scratch_bytes, 4u << 20));

        d_X.copy_from_host(h_X.data(), d_X.bytes);
        d_hc.copy_from_host(h_hc.data(), d_hc.bytes);
        d_inj_w.copy_from_host(h_inj_w.data(), d_inj_w.bytes);
        d_dw_c.copy_from_host(h_dw_c.data(), d_dw_c.bytes);
        d_dw_s.copy_from_host(h_dw_s.data(), d_dw_s.bytes);
        d_uw_c.copy_from_host(h_uw_c.data(), d_uw_c.bytes);
        d_uw_s.copy_from_host(h_uw_s.data(), d_uw_s.bytes);

        const Fp8RowWeight w_down{static_cast<const uint8_t*>(d_dw_c.p),
                                  static_cast<const __nv_bfloat16*>(d_dw_s.p), dims::kGrLowRank,
                                  dims::kStreamHidden};
        const Fp8RowWeight w_up{static_cast<const uint8_t*>(d_uw_c.p),
                                static_cast<const __nv_bfloat16*>(d_uw_s.p), dims::kStreamHidden,
                                dims::kGrLowRank};
        auto xq = detail::fp8_a8_workspace(d_xq.p, q_bytes, T, dims::kStreamHidden);
        auto* sc_base   = static_cast<uint8_t*>(d_scratch.p);
        auto* rq_codes  = sc_base;
        const std::size_t rq_c_b = align256(std::size_t(T) * dims::kGrLowRank);
        const std::size_t rq_s_b = align256(std::size_t(T) * 4u * sizeof(float));
        auto* rq_scales = reinterpret_cast<float*>(sc_base + rq_c_b);
        void* down_ws   = sc_base + rq_c_b + rq_s_b;
        const std::size_t down_ws_b = d_scratch.bytes - (rq_c_b + rq_s_b);

        gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                      static_cast<const __nv_bfloat16*>(d_inj_w.p),
                      static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                      xq.codes, xq.scales, nullptr);

        const double t_norm_base = bench_us([&] {
            gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                    static_cast<const __nv_bfloat16*>(d_inj_w.p),
                    static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p), nullptr);
        });
        const double t_norm_quant = bench_us([&] {
            gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                          static_cast<const __nv_bfloat16*>(d_inj_w.p),
                          static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                          xq.codes, xq.scales, nullptr);
        });
        const double t_down_base_preq = bench_us([&] {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), T, w_down,
                       linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r.p)), d_xq.p, d_xq.bytes,
                       nullptr, Fp8LinearPath::A8Prequantized);
        });
        const double t_down_v1_sk = bench_us([&] {
            gr_down_a8_quant(xq.codes, xq.scales, T, w_down.codes, w_down.scales, rq_codes,
                             rq_scales, down_ws, down_ws_b, nullptr, false);
        });
        const double t_down_v1_nosk = bench_us([&] {
            gr_down_a8_quant(xq.codes, xq.scales, T, w_down.codes, w_down.scales, rq_codes,
                             rq_scales, nullptr, 0, nullptr, false);
        });
        const double t_up_base = bench_us([&] {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_r.p), T, w_up,
                       linear_gr_mix(static_cast<__nv_bfloat16*>(d_mix.p),
                                     static_cast<const __nv_bfloat16*>(d_Xn.p)),
                       d_lin_ws.p, d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
        });
        const double t_up_fus = bench_us([&] {
            gr_up_mix_a8(rq_codes, rq_scales, T, w_up.codes, w_up.scales,
                         static_cast<const __nv_bfloat16*>(d_Xn.p),
                         static_cast<__nv_bfloat16*>(d_mix.p), nullptr, false);
        });

        // Full chain (warm L2 Xn + Xn_q, testing L2 discard impact realistically!)
        const double t_chain_base = bench_us([&] {
            gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                          static_cast<const __nv_bfloat16*>(d_inj_w.p),
                          static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                          xq.codes, xq.scales, nullptr);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), T, w_down,
                       linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r.p)), d_xq.p, d_xq.bytes,
                       nullptr, Fp8LinearPath::A8Prequantized);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_r.p), T, w_up,
                       linear_gr_mix(static_cast<__nv_bfloat16*>(d_mix.p),
                                     static_cast<const __nv_bfloat16*>(d_Xn.p)),
                       d_lin_ws.p, d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
        });
        const double t_chain_fus_nodisc = bench_us([&] {
            gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                          static_cast<const __nv_bfloat16*>(d_inj_w.p),
                          static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                          xq.codes, xq.scales, nullptr);
            gr_read_a8_prequantized(xq.codes, xq.scales, static_cast<const __nv_bfloat16*>(d_Xn.p),
                                    T, w_down.codes, w_down.scales, w_up.codes, w_up.scales,
                                    static_cast<__nv_bfloat16*>(d_mix.p), d_scratch.p,
                                    d_scratch.bytes, nullptr, false, false);
        });
        const double t_chain_fus_disc = bench_us([&] {
            gr_norm_quant(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                          static_cast<const __nv_bfloat16*>(d_inj_w.p),
                          static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                          xq.codes, xq.scales, nullptr);
            gr_read_a8_prequantized(xq.codes, xq.scales, static_cast<const __nv_bfloat16*>(d_Xn.p),
                                    T, w_down.codes, w_down.scales, w_up.codes, w_up.scales,
                                    static_cast<__nv_bfloat16*>(d_mix.p), d_scratch.p,
                                    d_scratch.bytes, nullptr, true, true);
        });

        std::cout << "\n=== GR Bench T=" << T << " ===\n"
                  << "  gr_norm (base)                : " << t_norm_base << " us\n"
                  << "  gr_norm_quant (fused)         : " << t_norm_quant << " us\n"
                  << "  gr_down base (A8Prequant)     : " << t_down_base_preq << " us\n"
                  << "  gr_down_a8 (BN256+SplitK)     : " << t_down_v1_sk << " us\n"
                  << "  gr_down_a8 (BN256 no-SK)      : " << t_down_v1_nosk << " us\n"
                  << "  gr_up base (quant+GEMM+mix)   : " << t_up_base << " us\n"
                  << "  gr_up_mix_a8 (row_fast)       : " << t_up_fus << " us\n"
                  << "  FULL CHAIN (norm+down+up):\n"
                  << "    baseline (preq down + up)   : " << t_chain_base << " us\n"
                  << "    fused (no L2 discard)       : " << t_chain_fus_nodisc << " us\n"
                  << "    fused (with L2 discard)     : " << t_chain_fus_disc << " us\n";
    }

    // --- GR Decode micro-bench M = 1, 8, 16, 24, 64, 192 ---
    std::cout << "\n=== GR Decode Bench (M=1..192) ===\n";
    {
        constexpr int32_t kMaxM = 192;
        const auto h_X     = rand_f32(std::size_t(kMaxM) * dims::kStreamHidden, rng, -1.0f, 1.0f);
        const auto h_hc    = rand_f32(dims::kStreamHidden, rng, 0.5f, 1.5f);
        const auto h_inj_w = rand_bf16(std::size_t(dims::kStreams) * dims::kStreamHidden, rng, -0.2f, 0.2f);
        const auto h_dw_c  = rand_e4m3(std::size_t(dims::kGrLowRank) * dims::kStreamHidden, rng);
        const auto h_dw_s  = rand_bf16(dims::kGrLowRank, rng, 1e-4f, 5e-4f);
        const auto h_uw_c  = rand_e4m3(std::size_t(dims::kStreamHidden) * dims::kGrLowRank, rng);
        const auto h_uw_s  = rand_bf16(dims::kStreamHidden, rng, 1e-4f, 5e-4f);
        DeviceBuffer d_X(h_X.size() * sizeof(float)), d_hc(h_hc.size() * sizeof(float));
        DeviceBuffer d_inj_w(h_inj_w.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_dw_c(h_dw_c.size()), d_dw_s(h_dw_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_uw_c(h_uw_c.size()), d_uw_s(h_uw_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_Xn(std::size_t(kMaxM) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_inj(std::size_t(kMaxM) * dims::kStreams * sizeof(float));
        DeviceBuffer d_r(std::size_t(kMaxM) * dims::kGrLowRank * sizeof(__nv_bfloat16));
        DeviceBuffer d_mix(std::size_t(kMaxM) * dims::kHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_ws(4u << 20), d_sc(4u << 20);
        d_X.copy_from_host(h_X.data(), d_X.bytes);
        d_hc.copy_from_host(h_hc.data(), d_hc.bytes);
        d_inj_w.copy_from_host(h_inj_w.data(), d_inj_w.bytes);
        d_dw_c.copy_from_host(h_dw_c.data(), d_dw_c.bytes);
        d_dw_s.copy_from_host(h_dw_s.data(), d_dw_s.bytes);
        d_uw_c.copy_from_host(h_uw_c.data(), d_uw_c.bytes);
        d_uw_s.copy_from_host(h_uw_s.data(), d_uw_s.bytes);
        const Fp8RowWeight w_down{static_cast<const uint8_t*>(d_dw_c.p),
                                  static_cast<const __nv_bfloat16*>(d_dw_s.p), dims::kGrLowRank,
                                  dims::kStreamHidden};
        const Fp8RowWeight w_up{static_cast<const uint8_t*>(d_uw_c.p),
                                static_cast<const __nv_bfloat16*>(d_uw_s.p), dims::kStreamHidden,
                                dims::kGrLowRank};
        for (int32_t M : {1, 8, 16, 24, 64, 192}) {
            const double t_base = bench_us([&] {
                if (M <= kGrNormDownMaxTokens) {
                    gr_norm_down(static_cast<const float*>(d_X.p), M, static_cast<const float*>(d_hc.p),
                                 static_cast<const __nv_bfloat16*>(d_inj_w.p), w_down.codes,
                                 w_down.scales, static_cast<__nv_bfloat16*>(d_Xn.p),
                                 static_cast<float*>(d_inj.p), static_cast<__nv_bfloat16*>(d_r.p),
                                 nullptr);
                } else {
                    gr_norm(static_cast<const float*>(d_X.p), M, static_cast<const float*>(d_hc.p),
                            static_cast<const __nv_bfloat16*>(d_inj_w.p),
                            static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p), nullptr);
                    linear_fp8(static_cast<const __nv_bfloat16*>(d_Xn.p), M, w_down,
                               linear_silu_quarter(static_cast<__nv_bfloat16*>(d_r.p)), d_ws.p,
                               d_ws.bytes, nullptr, Fp8LinearPath::Auto);
                }
                linear_fp8(static_cast<const __nv_bfloat16*>(d_r.p), M, w_up,
                           linear_gr_mix(static_cast<__nv_bfloat16*>(d_mix.p),
                                         static_cast<const __nv_bfloat16*>(d_Xn.p)),
                           d_ws.p, d_ws.bytes, nullptr, Fp8LinearPath::Auto);
            });
            auto xq = detail::fp8_a8_workspace(d_ws.p, d_ws.bytes, M, dims::kStreamHidden);
            const double t_fus_a8 = bench_us([&] {
                gr_norm_quant(static_cast<const float*>(d_X.p), M, static_cast<const float*>(d_hc.p),
                              static_cast<const __nv_bfloat16*>(d_inj_w.p),
                              static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p),
                              xq.codes, xq.scales, nullptr);
                gr_read_a8_prequantized(xq.codes, xq.scales, static_cast<const __nv_bfloat16*>(d_Xn.p),
                                        M, w_down.codes, w_down.scales, w_up.codes, w_up.scales,
                                        static_cast<__nv_bfloat16*>(d_mix.p), d_sc.p, d_sc.bytes,
                                        nullptr, true, true);
            });
            std::cout << "  M=" << std::setw(3) << M << " base=" << t_base
                      << " us   fused_a8=" << t_fus_a8 << " us\n";
        }
    }

    // --- GDN Prefill micro-bench (T=2048, tp=2) ---
    {
        constexpr int32_t T  = 2048;
        constexpr int32_t tp = 2;
        const int32_t qkvz_ld = gdn_dims::qkvz_ld(tp);
        const int32_t conv_c  = gdn_dims::conv_channels(tp);
        const int32_t v_heads = gdn_dims::value_heads(tp);
        const int32_t v_dim   = gdn_dims::value_dim(tp);
        const int32_t ab_ld   = gdn_dims::ab_ld(tp);

        DeviceBuffer d_qkvz(std::size_t(T) * qkvz_ld * sizeof(__nv_bfloat16));
        DeviceBuffer d_conv_w(std::size_t(conv_c) * 4 * sizeof(float));
        DeviceBuffer d_ab(std::size_t(T) * ab_ld * sizeof(float));
        DeviceBuffer d_A_log(v_heads * sizeof(float));
        DeviceBuffer d_dt_bias(v_heads * sizeof(float));
        DeviceBuffer d_norm_w(gdn_dims::kHeadDim * sizeof(float));
        DeviceBuffer d_cs(gdn_dims::conv_layer_elems(tp) * sizeof(__nv_bfloat16));
        DeviceBuffer d_rs(gdn_dims::recurrent_layer_elems(tp) * sizeof(float));
        DeviceBuffer d_conv_out(std::size_t(T) * conv_c * sizeof(__nv_bfloat16));
        DeviceBuffer d_g(std::size_t(T) * v_heads * sizeof(float));
        DeviceBuffer d_beta(std::size_t(T) * v_heads * sizeof(float));
        DeviceBuffer d_core(std::size_t(T) * v_dim * sizeof(__nv_bfloat16));
        DeviceBuffer d_normed(std::size_t(T) * v_dim * sizeof(__nv_bfloat16));
        DeviceBuffer d_gdn_ws(gdn_prefill_workspace_bytes(T, tp));
        DeviceBuffer d_lin_ws(linear_fp8_workspace_bytes(dims::kHidden, v_dim, T));
        DeviceBuffer d_wc(std::size_t(dims::kHidden) * v_dim);
        DeviceBuffer d_ws(dims::kHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_out(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        d_qkvz.fill(0); d_conv_w.fill(0); d_ab.fill(0); d_A_log.fill(0); d_dt_bias.fill(0);
        d_norm_w.fill(0); d_cs.fill(0); d_rs.fill(0); d_wc.fill(0); d_ws.fill(0);

        const Fp8RowWeight w_out{static_cast<const uint8_t*>(d_wc.p),
                                 static_cast<const __nv_bfloat16*>(d_ws.p), dims::kHidden, v_dim};
        auto a8_ws = detail::fp8_a8_workspace(d_lin_ws.p, d_lin_ws.bytes, T, v_dim);

        const double t_conv_gate = bench_us([&] {
            gdn_conv_prefill(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                             static_cast<const float*>(d_conv_w.p),
                             static_cast<const __nv_bfloat16*>(d_cs.p),
                             static_cast<__nv_bfloat16*>(d_cs.p),
                             static_cast<__nv_bfloat16*>(d_conv_out.p), T, nullptr, tp);
            gdn_gating(static_cast<const float*>(d_ab.p), static_cast<const float*>(d_A_log.p),
                       static_cast<const float*>(d_dt_bias.p), static_cast<float*>(d_g.p),
                       static_cast<float*>(d_beta.p), T, nullptr, tp);
        });
        const double t_rec = bench_us([&] {
            gdn_prefill(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                        static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                        static_cast<const float*>(d_rs.p), static_cast<float*>(d_rs.p),
                        static_cast<__nv_bfloat16*>(d_core.p), T, d_gdn_ws.p, d_gdn_ws.bytes,
                        nullptr, tp);
        });
        const double t_onorm = bench_us([&] {
            gdn_out_norm(static_cast<const __nv_bfloat16*>(d_core.p),
                         static_cast<const __nv_bfloat16*>(d_qkvz.p) + conv_c, qkvz_ld,
                         static_cast<const float*>(d_norm_w.p),
                         static_cast<__nv_bfloat16*>(d_normed.p), T, nullptr, tp);
        });
        const double t_wout_a8 = bench_us([&] {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_normed.p), T, w_out,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
        });
        const double t_wout_preq = bench_us([&] {
            linear_fp8(static_cast<const __nv_bfloat16*>(d_normed.p), T, w_out,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8Prequantized);
        });
        const double t_fus_bf16 = bench_us([&] {
            GdnPrefillFusedOut fo{static_cast<__nv_bfloat16*>(d_normed.p), nullptr, nullptr};
            gdn_prefill_fused(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                              static_cast<const float*>(d_conv_w.p),
                              static_cast<const float*>(d_ab.p),
                              static_cast<const float*>(d_A_log.p),
                              static_cast<const float*>(d_dt_bias.p),
                              static_cast<const float*>(d_norm_w.p),
                              static_cast<const __nv_bfloat16*>(d_cs.p),
                              static_cast<__nv_bfloat16*>(d_cs.p),
                              static_cast<const float*>(d_rs.p), static_cast<float*>(d_rs.p), fo, T,
                              nullptr, nullptr, nullptr, nullptr, d_gdn_ws.p, d_gdn_ws.bytes,
                              nullptr, tp);
        });
        const double t_fus_quant = bench_us([&] {
            GdnPrefillFusedOut fo{nullptr, a8_ws.codes, a8_ws.scales};
            gdn_prefill_fused(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                              static_cast<const float*>(d_conv_w.p),
                              static_cast<const float*>(d_ab.p),
                              static_cast<const float*>(d_A_log.p),
                              static_cast<const float*>(d_dt_bias.p),
                              static_cast<const float*>(d_norm_w.p),
                              static_cast<const __nv_bfloat16*>(d_cs.p),
                              static_cast<__nv_bfloat16*>(d_cs.p),
                              static_cast<const float*>(d_rs.p), static_cast<float*>(d_rs.p), fo, T,
                              nullptr, nullptr, nullptr, nullptr, d_gdn_ws.p, d_gdn_ws.bytes,
                              nullptr, tp);
        });
        const double t_gdn_base_e2e = t_conv_gate + t_rec + t_onorm + t_wout_a8;
        const double t_gdn_fus_e2e  = bench_us([&] {
            GdnPrefillFusedOut fo{nullptr, a8_ws.codes, a8_ws.scales};
            gdn_prefill_fused(static_cast<const __nv_bfloat16*>(d_qkvz.p),
                              static_cast<const float*>(d_conv_w.p),
                              static_cast<const float*>(d_ab.p),
                              static_cast<const float*>(d_A_log.p),
                              static_cast<const float*>(d_dt_bias.p),
                              static_cast<const float*>(d_norm_w.p),
                              static_cast<const __nv_bfloat16*>(d_cs.p),
                              static_cast<__nv_bfloat16*>(d_cs.p),
                              static_cast<const float*>(d_rs.p), static_cast<float*>(d_rs.p), fo, T,
                              nullptr, nullptr, nullptr, nullptr, d_gdn_ws.p, d_gdn_ws.bytes,
                              nullptr, tp);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_normed.p), T, w_out,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_out.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8Prequantized);
        });
        std::cout << "\n=== GDN Prefill Bench (T=2048, tp=2, x30 layers) ===\n"
                  << "  conv + gating (base)     : " << t_conv_gate << " us (" << t_conv_gate * 0.03 << " ms x30)\n"
                  << "  gdn_prefill (base)       : " << t_rec << " us (" << t_rec * 0.03 << " ms x30)\n"
                  << "  gdn_out_norm (base)      : " << t_onorm << " us (" << t_onorm * 0.03 << " ms x30)\n"
                  << "  w.out A8 (base)          : " << t_wout_a8 << " us (" << t_wout_a8 * 0.03 << " ms x30)\n"
                  << "  w.out A8Prequant         : " << t_wout_preq << " us (" << t_wout_preq * 0.03 << " ms x30)\n"
                  << "  gdn_prefill_fused (BF16) : " << t_fus_bf16 << " us (" << t_fus_bf16 * 0.03 << " ms x30)\n"
                  << "  gdn_prefill_fused (Quant): " << t_fus_quant << " us (" << t_fus_quant * 0.03 << " ms x30)\n"
                  << "  TOTAL (conv..w.out) base : " << t_gdn_base_e2e << " us (" << t_gdn_base_e2e * 0.03 << " ms x30)\n"
                  << "  TOTAL (conv..w.out) fused: " << t_gdn_fus_e2e << " us (" << t_gdn_fus_e2e * 0.03 << " ms x30)\n";
    }

    // --- PLE Prefill micro-bench (T=2048) ---
    {
        constexpr int32_t T = 2048;
        DeviceBuffer d_rows(std::size_t(T) * dims::kHidden);
        DeviceBuffer d_E(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_K(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_V(std::size_t(T) * dims::kHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_X(std::size_t(T) * dims::kStreamHidden * sizeof(float));
        DeviceBuffer d_Xn(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_inj(std::size_t(T) * dims::kStreams * sizeof(float));
        DeviceBuffer d_nk(dims::kStreamHidden * sizeof(float)), d_nq(dims::kStreamHidden * sizeof(float));
        DeviceBuffer d_nc(dims::kStreamHidden * sizeof(float)), d_cw(std::size_t(dims::kStreamHidden) * 4 * sizeof(float));
        DeviceBuffer d_cs(std::size_t(9) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_crec(std::size_t(T) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_ple_ws(ple_mix_workspace_bytes(T));
        DeviceBuffer d_hc(dims::kStreamHidden * sizeof(float));
        DeviceBuffer d_inj_w(std::size_t(dims::kStreams) * dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_lin_ws(detail::fp8_a8_workspace_bytes(T, dims::kStreamHidden));
        DeviceBuffer d_kw_c(std::size_t(dims::kStreamHidden) * dims::kHidden);
        DeviceBuffer d_kw_s(dims::kStreamHidden * sizeof(__nv_bfloat16));
        DeviceBuffer d_vw_c(std::size_t(dims::kHidden) * dims::kHidden);
        DeviceBuffer d_vw_s(dims::kHidden * sizeof(__nv_bfloat16));
        d_rows.fill(0); d_X.fill(0); d_nk.fill(0); d_nq.fill(0); d_nc.fill(0); d_cw.fill(0);
        d_cs.fill(0); d_hc.fill(0); d_inj_w.fill(0); d_kw_c.fill(0); d_kw_s.fill(0); d_vw_c.fill(0); d_vw_s.fill(0);

        const Fp8RowWeight w_key{static_cast<const uint8_t*>(d_kw_c.p),
                                 static_cast<const __nv_bfloat16*>(d_kw_s.p), dims::kStreamHidden,
                                 dims::kHidden};
        const Fp8RowWeight w_val{static_cast<const uint8_t*>(d_vw_c.p),
                                 static_cast<const __nv_bfloat16*>(d_vw_s.p), dims::kHidden,
                                 dims::kHidden};
        const PleMixWeights mw{static_cast<const float*>(d_nk.p), static_cast<const float*>(d_nq.p),
                               static_cast<const float*>(d_nc.p), static_cast<const float*>(d_cw.p)};
        auto eq = detail::fp8_a8_workspace(d_lin_ws.p, d_lin_ws.bytes, T, dims::kHidden);
        auto xq = detail::fp8_a8_workspace(d_lin_ws.p, d_lin_ws.bytes, T, dims::kStreamHidden);

        const double t_ple_base = bench_us([&] {
            ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, 0.005f,
                        static_cast<__nv_bfloat16*>(d_E.p), nullptr);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_E.p), T, w_key,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_K.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_E.p), T, w_val,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_V.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8);
            ple_mix(static_cast<float*>(d_X.p), static_cast<const __nv_bfloat16*>(d_K.p),
                    static_cast<const __nv_bfloat16*>(d_V.p), mw,
                    static_cast<__nv_bfloat16*>(d_cs.p), static_cast<__nv_bfloat16*>(d_crec.p), T,
                    true, d_ple_ws.p, d_ple_ws.bytes, nullptr, false);
            gr_norm(static_cast<const float*>(d_X.p), T, static_cast<const float*>(d_hc.p),
                    static_cast<const __nv_bfloat16*>(d_inj_w.p),
                    static_cast<__nv_bfloat16*>(d_Xn.p), static_cast<float*>(d_inj.p), nullptr);
        });
        const double t_ple_fus = bench_us([&] {
            ple_dequant(static_cast<const uint8_t*>(d_rows.p), T, 0.005f,
                        static_cast<__nv_bfloat16*>(d_E.p), nullptr, eq.codes, eq.scales);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_E.p), T, w_key,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_K.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8Prequantized);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_E.p), T, w_val,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_V.p)), d_lin_ws.p,
                       d_lin_ws.bytes, nullptr, Fp8LinearPath::A8Prequantized);
            PleNextGrNormParams np{static_cast<const float*>(d_hc.p),
                                   static_cast<const __nv_bfloat16*>(d_inj_w.p),
                                   static_cast<__nv_bfloat16*>(d_Xn.p),
                                   static_cast<float*>(d_inj.p), xq.codes, xq.scales};
            ple_mix_gr_norm(static_cast<float*>(d_X.p), static_cast<const __nv_bfloat16*>(d_K.p),
                            static_cast<const __nv_bfloat16*>(d_V.p), mw,
                            static_cast<__nv_bfloat16*>(d_cs.p),
                            static_cast<__nv_bfloat16*>(d_crec.p), T, np, d_ple_ws.p,
                            d_ple_ws.bytes, nullptr, true);
        });
        std::cout << "\n=== PLE + L1 attn_gr_norm Bench (T=2048) ===\n"
                  << "  baseline (deq+K+V+mix+gr_norm): " << t_ple_base << " us\n"
                  << "  fused (deq_q+K+V+mix_gr_norm) : " << t_ple_fus << " us\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    std::cout << "Running V3 Track 8 GR/GDN/PLE fusion tests...\n";
    test_fast_divmod_cpu();

    test_gr_norm_quant_case(301, true);
    test_gr_norm_quant_case(512, true);
    test_gr_norm_quant_case(512, false);
    test_gr_norm_quant_case(2048, true);
    std::cout << "  gr_norm_quant bit-exact ok\n";

    test_gr_read_fused_case(301);
    test_gr_read_fused_case(512);
    test_gr_read_fused_case(2048);

    test_a8_vs_a16_precision_regression();

    test_gdn_prefill_fused_case(17, 2, false, false);
    test_gdn_prefill_fused_case(137, 2, false, false);
    test_gdn_prefill_fused_case(137, 1, true, false);
    test_gdn_prefill_fused_case(512, 2, true, true);
    test_gdn_prefill_fused_case(512, 2, false, true);
    test_gdn_prefill_fused_case(2048, 2, false, true);
    test_gdn_prefill_fused_case(512, 1, false, true);

    test_ple_fusions(7);
    test_ple_fusions(256);
    test_ple_fusions(2048);

    std::cout << "ALL V3 TRACK 8 FUSION TESTS PASSED.\n";

    if (do_bench) run_benchmarks();
    return 0;
}
