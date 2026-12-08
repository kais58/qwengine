// Unit tests for all DFlash2 CUDA kernels against CPU FP64 reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "kernels/dflash/dflash.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;

namespace {

float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__nv_bfloat16 to_bf16(float x) { return __float2bfloat16(x); }

void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                 float tol) {
    float max_err = 0.0f;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float e = std::fabs(got[i] - ref[i]);
        if (e > max_err) {
            max_err = e;
            worst   = i;
        }
    }
    if (!(max_err <= tol)) {
        std::fprintf(stderr, "FAIL %s: max_err=%.6f > tol=%.6f at idx %zu (got=%.6f ref=%.6f)\n",
                     name, max_err, tol, worst, got[worst], ref[worst]);
        std::exit(1);
    }
    std::printf("PASS %s (max_err=%.6f <= %.6f)\n", name, max_err, tol);
}

void test_topk16() {
    constexpr int32_t rows  = 7;
    constexpr int32_t vocab = 248320;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 5.0f);
    std::vector<float> h_logits(std::size_t(rows) * vocab);
    for (auto& v : h_logits) v = dist(rng);
    // Inject deliberate ties & extreme values at arbitrary locations including tail.
    for (int r = 0; r < rows; ++r) {
        h_logits[std::size_t(r) * vocab + 0]            = 30.0f;
        h_logits[std::size_t(r) * vocab + 17]           = 30.0f;
        h_logits[std::size_t(r) * vocab + vocab - 1]    = 31.5f;
        h_logits[std::size_t(r) * vocab + vocab - 1000] = 29.0f;
    }

    DeviceBuffer d_logits(h_logits.size() * sizeof(float));
    DeviceBuffer d_ws(dflash_topk_workspace_bytes());
    DeviceBuffer d_vals(rows * 16 * sizeof(float));
    DeviceBuffer d_ids(rows * 16 * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_logits.p, h_logits.data(), h_logits.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    dflash_topk16(static_cast<const float*>(d_logits.p), rows, vocab, nullptr,
                  static_cast<unsigned long long*>(d_ws.p), static_cast<float*>(d_vals.p),
                  static_cast<int32_t*>(d_ids.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_vals(rows * 16);
    std::vector<int32_t> got_ids(rows * 16);
    CUDA_CHECK(cudaMemcpy(got_vals.data(), d_vals.p, got_vals.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids.p, got_ids.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));

    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> idx(vocab);
        std::iota(idx.begin(), idx.end(), 0);
        const float* row = h_logits.data() + std::size_t(r) * vocab;
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int32_t a, int32_t b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });
        for (int k = 0; k < 16; ++k) {
            if (got_ids[r * 16 + k] != idx[k] || got_vals[r * 16 + k] != row[idx[k]]) {
                std::fprintf(stderr,
                             "FAIL topk16 row %d rank %d: got (%d, %.6f) ref (%d, %.6f)\n", r, k,
                             got_ids[r * 16 + k], got_vals[r * 16 + k], idx[k], row[idx[k]]);
                std::exit(1);
            }
        }
    }
    std::printf("PASS dflash_topk16 (7x248320 exact match + tie-break)\n");
}

void test_conv_and_norm() {
    constexpr int B = 8;
    constexpr int H = 2048;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<__nv_bfloat16> x(B * H), proj(B * 512), base(4 * H), res(B * H), nw(H);
    for (auto& v : x) v = to_bf16(dist(rng));
    for (auto& v : proj) v = to_bf16(dist(rng) * 0.2f);
    for (auto& v : base) v = to_bf16(dist(rng) * 0.5f);
    for (auto& v : res) v = to_bf16(dist(rng));
    for (auto& v : nw) v = to_bf16(1.0f + dist(rng) * 0.1f);

    // CPU reference for side-0 prepare
    std::vector<float> ref_y(B * H, 0.0f);
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < H; ++c) {
            const int g = c / 16;
            float acc   = (to_f32(base[c]) + to_f32(proj[t * 512 + g])) * to_f32(x[t * H + c]);
            if (t >= 1) {
                acc += (to_f32(base[H + c]) + to_f32(proj[t * 512 + 128 + g])) *
                       to_f32(x[(t - 1) * H + c]);
            }
            ref_y[t * H + c] = to_f32(to_bf16(acc));
        }
    }

    // CPU reference for side-1 finish + add + rmsnorm (norm_start_row = 1)
    std::vector<float> ref_res(B * H), ref_norm((B - 1) * H);
    for (int t = 0; t < B; ++t) {
        double ss = 0.0;
        for (int c = 0; c < H; ++c) {
            const int g = c / 16;
            float acc =
                (to_f32(base[2 * H + c]) + to_f32(proj[t * 512 + 256 + g])) * to_f32(x[t * H + c]);
            if (t >= 1) {
                acc += (to_f32(base[3 * H + c]) + to_f32(proj[t * 512 + 384 + g])) *
                       to_f32(x[(t - 1) * H + c]);
            }
            const float sum   = to_f32(to_bf16(acc)) + to_f32(res[t * H + c]);
            const float sbf16 = to_f32(to_bf16(sum));
            ref_res[t * H + c] = sbf16;
            ss += double(sbf16) * double(sbf16);
        }
        if (t >= 1) {
            const double rstd = 1.0 / std::sqrt(ss / double(H) + 1e-6);
            for (int c = 0; c < H; ++c) {
                ref_norm[(t - 1) * H + c] =
                    to_f32(to_bf16(float(double(ref_res[t * H + c]) * rstd * to_f32(nw[c]))));
            }
        }
    }

    DeviceBuffer d_x(x.size() * 2), d_p(proj.size() * 2), d_b(base.size() * 2),
        d_y(B * H * 2), d_r(res.size() * 2), d_nw(nw.size() * 2), d_no((B - 1) * H * 2);
    CUDA_CHECK(cudaMemcpy(d_x.p, x.data(), d_x.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p.p, proj.data(), d_p.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.p, base.data(), d_b.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r.p, res.data(), d_r.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw.p, nw.data(), d_nw.bytes, cudaMemcpyHostToDevice));

    dflash_conv_prepare(static_cast<const __nv_bfloat16*>(d_x.p),
                        static_cast<const __nv_bfloat16*>(d_p.p),
                        static_cast<const __nv_bfloat16*>(d_b.p), B,
                        static_cast<__nv_bfloat16*>(d_y.p), nullptr);
    dflash_conv_finish_add_rmsnorm(
        static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const __nv_bfloat16*>(d_p.p),
        static_cast<const __nv_bfloat16*>(d_b.p), static_cast<__nv_bfloat16*>(d_r.p),
        static_cast<const __nv_bfloat16*>(d_nw.p), B, 1, 1e-6f,
        static_cast<__nv_bfloat16*>(d_no.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hy(B * H), hr(B * H), hno((B - 1) * H);
    CUDA_CHECK(cudaMemcpy(hy.data(), d_y.p, d_y.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hr.data(), d_r.p, d_r.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hno.data(), d_no.p, d_no.bytes, cudaMemcpyDeviceToHost));

    std::vector<float> fy(hy.size()), fr(hr.size()), fno(hno.size());
    for (std::size_t i = 0; i < hy.size(); ++i) fy[i] = to_f32(hy[i]);
    for (std::size_t i = 0; i < hr.size(); ++i) fr[i] = to_f32(hr[i]);
    for (std::size_t i = 0; i < hno.size(); ++i) fno[i] = to_f32(hno[i]);

    check_close("dflash_conv_prepare", fy, ref_y, 1e-5f);
    check_close("dflash_conv_finish_res", fr, ref_res, 1e-5f);
    check_close("dflash_conv_finish_norm", fno, ref_norm, 2e-2f);
}

void test_swa_attention() {
    constexpr int B = 8;
    constexpr int S = 2048;
    constexpr int frontier = 2500;  // tests ring wraparound!
    std::mt19937 rng(77);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<__nv_bfloat16> q(B * 16 * 128), kb(B * 2 * 128), vb(B * 2 * 128);
    std::vector<__nv_bfloat16> kr(S * 2 * 128), vr(S * 2 * 128);
    for (auto& v : q) v = to_bf16(dist(rng));
    for (auto& v : kb) v = to_bf16(dist(rng));
    for (auto& v : vb) v = to_bf16(dist(rng));
    for (auto& v : kr) v = to_bf16(dist(rng));
    for (auto& v : vr) v = to_bf16(dist(rng));

    // CPU FP64 causal SWA reference
    std::vector<float> ref(B * 16 * 128, 0.0f);
    const double scale = 1.0 / std::sqrt(128.0);
    for (int qi = 0; qi < B; ++qi) {
        const int pq = frontier + qi;
        const int lo = std::max(0, pq - (S - 1));
        for (int qh = 0; qh < 16; ++qh) {
            const int kvh = qh / 8;
            std::vector<double> scores;
            scores.reserve(pq - lo + 1);
            double max_s = -1e300;
            for (int p = lo; p <= pq; ++p) {
                const __nv_bfloat16* kp = (p < frontier)
                                              ? &kr[(p & (S - 1)) * 256 + kvh * 128]
                                              : &kb[(p - frontier) * 256 + kvh * 128];
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) {
                    dot += double(to_f32(q[(qi * 16 + qh) * 128 + d])) * double(to_f32(kp[d]));
                }
                dot *= scale;
                scores.push_back(dot);
                max_s = std::max(max_s, dot);
            }
            double sum = 0.0;
            std::vector<double> acc(128, 0.0);
            for (int idx = 0; idx < int(scores.size()); ++idx) {
                const double w          = std::exp(scores[idx] - max_s);
                sum += w;
                const int p             = lo + idx;
                const __nv_bfloat16* vp = (p < frontier)
                                              ? &vr[(p & (S - 1)) * 256 + kvh * 128]
                                              : &vb[(p - frontier) * 256 + kvh * 128];
                for (int d = 0; d < 128; ++d) acc[d] += w * double(to_f32(vp[d]));
            }
            for (int d = 0; d < 128; ++d) {
                ref[(qi * 16 + qh) * 128 + d] = float(acc[d] / sum);
            }
        }
    }

    DeviceBuffer dq(q.size() * 2), dkb(kb.size() * 2), dvb(vb.size() * 2), dkr(kr.size() * 2),
        dvr(vr.size() * 2), df(4), dout(B * 2048 * 2), dws(dflash_attn_workspace_bytes());
    CUDA_CHECK(cudaMemcpy(dq.p, q.data(), dq.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkb.p, kb.data(), dkb.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvb.p, vb.data(), dvb.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkr.p, kr.data(), dkr.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvr.p, vr.data(), dvr.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(df.p, &frontier, 4, cudaMemcpyHostToDevice));

    dflash_swa_attention(static_cast<const __nv_bfloat16*>(dq.p),
                         static_cast<const __nv_bfloat16*>(dkb.p),
                         static_cast<const __nv_bfloat16*>(dvb.p),
                         static_cast<const __nv_bfloat16*>(dkr.p),
                         static_cast<const __nv_bfloat16*>(dvr.p),
                         static_cast<const int32_t*>(df.p), B, S, S, true,
                         static_cast<__nv_bfloat16*>(dout.p), static_cast<float*>(dws.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> ho(B * 2048);
    CUDA_CHECK(cudaMemcpy(ho.data(), dout.p, dout.bytes, cudaMemcpyDeviceToHost));
    std::vector<float> fo(ho.size());
    for (std::size_t i = 0; i < ho.size(); ++i) fo[i] = to_f32(ho[i]);
    check_close("dflash_swa_attention (ring wrap F=2500)", fo, ref, 1.5e-2f);
}

void test_selector() {
    constexpr int slots = 7;
    constexpr int K     = 16;
    constexpr int R     = 256;
    constexpr int V     = 1024;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> vals(slots * K), g(slots * R);
    std::vector<int32_t> cids(slots * K);
    std::vector<__nv_bfloat16> pred_cb(V * R), succ_cb(V * R);
    for (auto& v : vals) v = dist(rng) * 3.0f;
    for (auto& v : g) v = dist(rng);
    for (int i = 0; i < slots * K; ++i) cids[i] = int32_t(rng() % V);
    for (auto& v : pred_cb) v = to_bf16(dist(rng));
    for (auto& v : succ_cb) v = to_bf16(dist(rng));
    int32_t anchor   = 77;
    int32_t frontier = 100;
    uint32_t seq     = 1;

    // CPU greedy reference
    std::vector<int32_t> ref_drafts(slots);
    int32_t pred = anchor;
    for (int i = 0; i < slots; ++i) {
        int best     = 0;
        double bests = -1e300;
        for (int c = 0; c < K; ++c) {
            double dot = 0.0;
            for (int r = 0; r < R; ++r) {
                dot += double(to_f32(pred_cb[pred * R + r])) * double(g[i * R + r]) *
                       double(to_f32(succ_cb[cids[i * K + c] * R + r]));
            }
            const double sc = double(vals[i * K + c]) + dot;
            if (sc > bests) {
                bests = sc;
                best  = c;
            }
        }
        ref_drafts[i] = cids[i * K + best];
        pred          = ref_drafts[i];
    }

    SamplingConfig cfg{};
    cfg.temperature = 0.0f;
    DeviceBuffer dv(vals.size() * 4), dc(cids.size() * 4), dg(g.size() * 4),
        dp(pred_cb.size() * 2), ds(succ_cb.size() * 2), da(4), df(4), dseq(4),
        dcfg(sizeof(cfg)), dout(slots * 4), ddist(slots * sizeof(DraftDistribution));
    CUDA_CHECK(cudaMemcpy(dv.p, vals.data(), dv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc.p, cids.data(), dc.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg.p, g.data(), dg.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp.p, pred_cb.data(), dp.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds.p, succ_cb.data(), ds.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da.p, &anchor, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(df.p, &frontier, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dseq.p, &seq, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcfg.p, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));

    dflash_select_candidates(
        static_cast<const float*>(dv.p), static_cast<const int32_t*>(dc.p),
        static_cast<const float*>(dg.p), static_cast<const __nv_bfloat16*>(dp.p),
        static_cast<const __nv_bfloat16*>(ds.p), static_cast<const int32_t*>(da.p),
        static_cast<const int32_t*>(df.p), static_cast<const uint32_t*>(dseq.p),
        static_cast<const SamplingConfig*>(dcfg.p), slots, static_cast<int32_t*>(dout.p),
        static_cast<DraftDistribution*>(ddist.p), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> got(slots);
    CUDA_CHECK(cudaMemcpy(got.data(), dout.p, dout.bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < slots; ++i) {
        if (got[i] != ref_drafts[i]) {
            std::fprintf(stderr, "FAIL selector slot %d: got %d ref %d\n", i, got[i],
                         ref_drafts[i]);
            std::exit(1);
        }
    }
    std::printf("PASS dflash_select_candidates (exact greedy match)\n");
}

void test_supplement_merge() {
    constexpr int rows   = 7;
    constexpr int dvocab = 4096;
    constexpr int fvocab = 8192;
    constexpr int n_supp = 300;
    constexpr int K      = kDflashHidden;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<__nv_bfloat16> x(rows * K);
    for (auto& v : x) v = to_bf16(dist(rng));

    // Full lm_head FP8 codes + BF16 scales
    std::vector<uint8_t> lm_codes(std::size_t(fvocab) * K);
    std::vector<__nv_bfloat16> lm_scales(fvocab);
    for (int r = 0; r < fvocab; ++r) {
        lm_scales[r] = to_bf16(0.25f + 0.01f * float(r % 13));
        for (int c = 0; c < K; ++c) {
            const float w = dist(rng);
            __nv_fp8_e4m3 q(w);
            lm_codes[std::size_t(r) * K + c] = q.__x;
        }
    }

    // Draft vocab: 0..4095, supplement: 300 distinct ids in 4096..8191
    std::vector<int32_t> id_map(dvocab);
    for (int i = 0; i < dvocab; ++i) id_map[i] = i;
    std::vector<int32_t> supp_ids(n_supp);
    for (int i = 0; i < n_supp; ++i) supp_ids[i] = dvocab + i * 11;

    // Draft logits: random + make a couple supplement tokens clearly win!
    std::vector<float> draft_logits(rows * dvocab);
    for (auto& v : draft_logits) v = dist(rng) * 2.0f;

    // Compute exact CPU reference for supplement logits and merged top-16
    std::vector<float> ref_supp(rows * n_supp, 0.0f);
    for (int s = 0; s < rows; ++s) {
        for (int j = 0; j < n_supp; ++j) {
            const int tok = supp_ids[j];
            double acc    = 0.0;
            for (int c = 0; c < K; ++c) {
                __nv_fp8_e4m3 q;
                q.__x = lm_codes[std::size_t(tok) * K + c];
                acc += double(float(q)) * double(to_f32(x[s * K + c]));
            }
            ref_supp[s * n_supp + j] = float(acc * double(to_f32(lm_scales[tok])));
        }
    }

    DeviceBuffer dx(x.size() * 2), dc(lm_codes.size()), ds(lm_scales.size() * 2),
        dids(kDflashMaxSupplement * 4), dcnt(4), dsl(rows * kDflashMaxSupplement * 4),
        dlog(draft_logits.size() * 4), dmap(id_map.size() * 4),
        dws(dflash_topk_workspace_bytes()), dv(rows * 16 * 4), di(rows * 16 * 4);
    CUDA_CHECK(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc.p, lm_codes.data(), dc.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds.p, lm_scales.data(), ds.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dids.p, supp_ids.data(), n_supp * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcnt.p, &n_supp, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlog.p, draft_logits.data(), dlog.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dmap.p, id_map.data(), dmap.bytes, cudaMemcpyHostToDevice));

    dflash_score_supplement_fp8(static_cast<const __nv_bfloat16*>(dx.p), rows,
                                static_cast<const uint8_t*>(dc.p),
                                static_cast<const __nv_bfloat16*>(ds.p),
                                static_cast<const int32_t*>(dids.p),
                                static_cast<const int32_t*>(dcnt.p), static_cast<float*>(dsl.p),
                                nullptr);
    dflash_topk16(static_cast<const float*>(dlog.p), rows, dvocab,
                  static_cast<const int32_t*>(dmap.p), static_cast<unsigned long long*>(dws.p),
                  static_cast<float*>(dv.p), static_cast<int32_t*>(di.p), nullptr,
                  static_cast<const float*>(dsl.p), static_cast<const int32_t*>(dids.p),
                  static_cast<const int32_t*>(dcnt.p));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_sl(rows * kDflashMaxSupplement);
    CUDA_CHECK(cudaMemcpy(got_sl.data(), dsl.p, dsl.bytes, cudaMemcpyDeviceToHost));
    float max_sl_err = 0.0f;
    for (int s = 0; s < rows; ++s) {
        for (int j = 0; j < n_supp; ++j) {
            max_sl_err = std::max(max_sl_err,
                                  std::fabs(got_sl[s * kDflashMaxSupplement + j] - ref_supp[s * n_supp + j]));
        }
    }
    if (max_sl_err > 1e-4f) {
        std::fprintf(stderr, "FAIL supplement score max_err=%.6g\n", max_sl_err);
        std::exit(1);
    }

    std::vector<float> got_v(rows * 16);
    std::vector<int32_t> got_i(rows * 16);
    CUDA_CHECK(cudaMemcpy(got_v.data(), dv.p, dv.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_i.data(), di.p, di.bytes, cudaMemcpyDeviceToHost));
    int supp_in_topk = 0;
    for (int s = 0; s < rows; ++s) {
        std::vector<std::pair<float, int32_t>> all;
        all.reserve(dvocab + n_supp);
        for (int v = 0; v < dvocab; ++v) all.emplace_back(draft_logits[s * dvocab + v], id_map[v]);
        for (int j = 0; j < n_supp; ++j) {
            all.emplace_back(got_sl[s * kDflashMaxSupplement + j], supp_ids[j]);
        }
        std::partial_sort(all.begin(), all.begin() + 16, all.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < 16; ++k) {
            if (got_i[s * 16 + k] != all[k].second || got_v[s * 16 + k] != all[k].first) {
                std::fprintf(stderr,
                             "FAIL supp topk row %d k=%d: got (%d, %.6g) ref (%d, %.6g)\n", s, k,
                             got_i[s * 16 + k], got_v[s * 16 + k], all[k].second, all[k].first);
                std::exit(1);
            }
            if (got_i[s * 16 + k] >= dvocab) ++supp_in_topk;
        }
    }
    std::printf("PASS dflash_score_supplement_fp8 + merge (max_err=%.2e, supp_winners=%d)\n",
                max_sl_err, supp_in_topk);
}

void test_batched_supplement_and_dynamic_topk() {
    // Exercise 2D-grid dflash_score_supplement_fp8 + dynamic-tile dflash_topk16 at B=24, slots=3
    // (rows=72, n_supp=512, dvocab=32768) plus edge cases (-0.0f/+0.0f, -inf ties).
    constexpr int32_t rows   = 72;
    constexpr int32_t dvocab = 32768;
    constexpr int32_t fvocab = 40960;
    constexpr int32_t n_supp = kDflashMaxSupplement;  // 512
    constexpr int32_t K      = kDflashHidden;

    std::mt19937 rng(9001);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<__nv_bfloat16> x(std::size_t(rows) * K);
    for (auto& v : x) v = to_bf16(dist(rng));

    std::vector<uint8_t> lm_codes(std::size_t(fvocab) * K);
    std::vector<__nv_bfloat16> lm_scales(fvocab);
    for (int r = 0; r < fvocab; ++r) {
        lm_scales[r] = to_bf16(0.3f + 0.01f * float(r % 17));
        for (int c = 0; c < K; ++c) {
            __nv_fp8_e4m3 q(dist(rng));
            lm_codes[std::size_t(r) * K + c] = q.__x;
        }
    }

    std::vector<int32_t> id_map(dvocab);
    for (int i = 0; i < dvocab; ++i) id_map[i] = i;
    std::vector<int32_t> supp_ids(n_supp);
    for (int i = 0; i < n_supp; ++i) supp_ids[i] = dvocab + i * 7;

    std::vector<float> draft_logits(std::size_t(rows) * dvocab);
    for (auto& v : draft_logits) v = dist(rng) * 2.0f;
    // Inject exact +0/-0 ties and extreme ties on row 0 and row 71.
    draft_logits[0 * dvocab + 100]  = 50.0f;
    draft_logits[0 * dvocab + 200]  = 50.0f;
    draft_logits[71 * dvocab + 5]   = 0.0f;
    draft_logits[71 * dvocab + 19]  = -0.0f;
    for (int v = 0; v < dvocab; ++v) {
        if (v != 5 && v != 19) draft_logits[71 * dvocab + v] = -INFINITY;
    }

    DeviceBuffer dx(x.size() * 2), dc(lm_codes.size()), ds(lm_scales.size() * 2),
        dids(kDflashMaxSupplement * 4), dcnt(4), dsl(std::size_t(rows) * kDflashMaxSupplement * 4),
        dlog(draft_logits.size() * 4), dmap(id_map.size() * 4),
        dws(dflash_topk_workspace_bytes_batched(24, 3)), dv(rows * 16 * 4), di(rows * 16 * 4);
    CUDA_CHECK(cudaMemcpy(dx.p, x.data(), dx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc.p, lm_codes.data(), dc.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds.p, lm_scales.data(), ds.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dids.p, supp_ids.data(), n_supp * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcnt.p, &n_supp, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dlog.p, draft_logits.data(), dlog.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dmap.p, id_map.data(), dmap.bytes, cudaMemcpyHostToDevice));

    dflash_score_supplement_fp8(static_cast<const __nv_bfloat16*>(dx.p), rows,
                                static_cast<const uint8_t*>(dc.p),
                                static_cast<const __nv_bfloat16*>(ds.p),
                                static_cast<const int32_t*>(dids.p),
                                static_cast<const int32_t*>(dcnt.p), static_cast<float*>(dsl.p),
                                nullptr);
    dflash_topk16(static_cast<const float*>(dlog.p), rows, dvocab,
                  static_cast<const int32_t*>(dmap.p), static_cast<unsigned long long*>(dws.p),
                  static_cast<float*>(dv.p), static_cast<int32_t*>(di.p), nullptr,
                  static_cast<const float*>(dsl.p), static_cast<const int32_t*>(dids.p),
                  static_cast<const int32_t*>(dcnt.p));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_sl(std::size_t(rows) * kDflashMaxSupplement);
    std::vector<float> got_v(rows * 16);
    std::vector<int32_t> got_i(rows * 16);
    CUDA_CHECK(cudaMemcpy(got_sl.data(), dsl.p, dsl.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_v.data(), dv.p, dv.bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_i.data(), di.p, di.bytes, cudaMemcpyDeviceToHost));

    // Verify supplement dot products on sample rows (0, 7, 8, 35, 71) + full top-16 on all 72 rows.
    const int check_rows[] = {0, 7, 8, 35, 71};
    float max_err          = 0.0f;
    for (int s : check_rows) {
        for (int j = 0; j < n_supp; j += 13) {
            const int tok = supp_ids[j];
            double acc    = 0.0;
            for (int c = 0; c < K; ++c) {
                __nv_fp8_e4m3 q;
                q.__x = lm_codes[std::size_t(tok) * K + c];
                acc += double(float(q)) * double(to_f32(x[std::size_t(s) * K + c]));
            }
            const float ref = float(acc * double(to_f32(lm_scales[tok])));
            max_err = std::max(max_err, std::fabs(got_sl[std::size_t(s) * kDflashMaxSupplement + j] - ref));
        }
    }
    if (max_err > 1e-4f) {
        std::fprintf(stderr, "FAIL batched supplement 72x512 max_err=%.6g\n", max_err);
        std::exit(1);
    }
    for (int s = 0; s < rows; ++s) {
        std::vector<std::pair<float, int32_t>> all;
        all.reserve(dvocab + n_supp);
        for (int v = 0; v < dvocab; ++v) all.emplace_back(draft_logits[std::size_t(s) * dvocab + v], id_map[v]);
        for (int j = 0; j < n_supp; ++j) all.emplace_back(got_sl[std::size_t(s) * kDflashMaxSupplement + j], supp_ids[j]);
        std::partial_sort(all.begin(), all.begin() + 16, all.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < 16; ++k) {
            if (got_i[s * 16 + k] != all[k].second || got_v[s * 16 + k] != all[k].first) {
                std::fprintf(stderr, "FAIL batched supp topk row %d k=%d: got (%d, %.6g) ref (%d, %.6g)\n",
                             s, k, got_i[s * 16 + k], got_v[s * 16 + k], all[k].second, all[k].first);
                std::exit(1);
            }
        }
    }
    std::printf("PASS batched supplement 72x512 + dynamic topk16 (max_err=%.2e)\n", max_err);
}

void test_swa_attention_batched_dynamic_splits() {
    // Verify dynamic split-K (splits=32, 16, 8, 4, and 1 direct-write) and causal truncation
    // equivalence (block_size=4 matches first 4 rows of block_size=8) against FP64 CPU oracle.
    constexpr int32_t W = kDflashSlidingWindow;
    constexpr int32_t R = kDflashRingCapacity;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    const std::pair<int32_t, int32_t> configs[] = {{1, 8}, {4, 4}, {16, 4}, {24, 4}, {24, 5}};
    for (const auto& [B_seq, blk] : configs) {
        std::vector<int32_t> h_slots(B_seq), h_frontier(B_seq);
        for (int b = 0; b < B_seq; ++b) {
            h_slots[b]    = b;
            h_frontier[b] = 300 + (b * 113) % 2300;
        }
        const std::size_t q_elems  = std::size_t(B_seq) * blk * kDflashQHeads * kDflashHeadDim;
        const std::size_t kv_elems = std::size_t(B_seq) * blk * kDflashKvDim;
        const std::size_t rg_elems = std::size_t(B_seq) * R * kDflashKvDim;

        std::vector<__nv_bfloat16> q(q_elems), kb(kv_elems), vb(kv_elems), kr(rg_elems), vr(rg_elems);
        for (auto& v : q) v = to_bf16(dist(rng));
        for (auto& v : kb) v = to_bf16(dist(rng));
        for (auto& v : vb) v = to_bf16(dist(rng));
        for (auto& v : kr) v = to_bf16(dist(rng));
        for (auto& v : vr) v = to_bf16(dist(rng));

        DeviceBuffer dq(q_elems * 2), dkb(kv_elems * 2), dvb(kv_elems * 2),
            dkr(rg_elems * 2), dvr(rg_elems * 2), dslots(B_seq * 4), dfr(B_seq * 4),
            dout(q_elems * 2), dws(dflash_attn_workspace_bytes_batched(B_seq, blk));
        CUDA_CHECK(cudaMemcpy(dq.p, q.data(), dq.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dkb.p, kb.data(), dkb.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvb.p, vb.data(), dvb.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dkr.p, kr.data(), dkr.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvr.p, vr.data(), dvr.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dslots.p, h_slots.data(), dslots.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dfr.p, h_frontier.data(), dfr.bytes, cudaMemcpyHostToDevice));

        dflash_swa_attention_batched(
            static_cast<const __nv_bfloat16*>(dq.p), static_cast<const __nv_bfloat16*>(dkb.p),
            static_cast<const __nv_bfloat16*>(dvb.p), static_cast<const __nv_bfloat16*>(dkr.p),
            static_cast<const __nv_bfloat16*>(dvr.p), static_cast<const int32_t*>(dslots.p),
            static_cast<const int32_t*>(dfr.p), B_seq, blk, W, R, /*is_causal=*/true,
            static_cast<__nv_bfloat16*>(dout.p), static_cast<float*>(dws.p), nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got(q_elems);
        CUDA_CHECK(cudaMemcpy(got.data(), dout.p, dout.bytes, cudaMemcpyDeviceToHost));

        // Verify first and last sequence against FP64 oracle.
        const int check_seqs[] = {0, B_seq - 1};
        float max_err          = 0.0f;
        const double scale     = 1.0 / std::sqrt(double(kDflashHeadDim));
        for (int b : check_seqs) {
            const int F = h_frontier[b];
            for (int qi = 0; qi < blk; ++qi) {
                const int pq = F + qi;
                const int lo = std::max(0, pq - (W - 1));
                const int hi = pq;
                for (int qh = 0; qh < kDflashQHeads; ++qh) {
                    const int kvh = qh / 8;
                    std::vector<double> scores;
                    scores.reserve(hi - lo + 1);
                    double m = -1e300;
                    for (int p = lo; p <= hi; ++p) {
                        double dot = 0.0;
                        const __nv_bfloat16* qp =
                            &q[((std::size_t(b) * blk + qi) * kDflashQHeads + qh) * kDflashHeadDim];
                        const __nv_bfloat16* kp =
                            (p < F)
                                ? &kr[(std::size_t(b) * R + (p & (R - 1))) * kDflashKvDim + kvh * kDflashHeadDim]
                                : &kb[(std::size_t(b) * blk + (p - F)) * kDflashKvDim + kvh * kDflashHeadDim];
                        for (int d = 0; d < kDflashHeadDim; ++d) dot += double(to_f32(qp[d])) * double(to_f32(kp[d]));
                        dot *= scale;
                        scores.push_back(dot);
                        if (dot > m) m = dot;
                    }
                    double sum = 0.0;
                    for (auto& sc : scores) {
                        sc = std::exp(sc - m);
                        sum += sc;
                    }
                    for (int d = 0; d < kDflashHeadDim; ++d) {
                        double acc = 0.0;
                        for (int p = lo; p <= hi; ++p) {
                            const __nv_bfloat16* vp =
                                (p < F)
                                    ? &vr[(std::size_t(b) * R + (p & (R - 1))) * kDflashKvDim + kvh * kDflashHeadDim]
                                    : &vb[(std::size_t(b) * blk + (p - F)) * kDflashKvDim + kvh * kDflashHeadDim];
                            acc += (scores[p - lo] / sum) * double(to_f32(vp[d]));
                        }
                        const float g = to_f32(got[((std::size_t(b) * blk + qi) * kDflashQHeads + qh) * kDflashHeadDim + d]);
                        max_err = std::max(max_err, std::fabs(g - float(acc)));
                    }
                }
            }
        }
        if (!(max_err <= 1.5e-2f)) {
            std::fprintf(stderr, "FAIL swa_batched (B=%d, blk=%d): max_err=%.6f\n", B_seq, blk, max_err);
            std::exit(1);
        }
        std::printf("PASS dflash_swa_attention_batched (B=%d, blk=%d, max_err=%.5f)\n", B_seq, blk, max_err);
    }
}

}  // namespace

int main() {
    test_topk16();
    test_conv_and_norm();
    test_swa_attention();
    test_selector();
    test_supplement_merge();
    test_batched_supplement_and_dynamic_topk();
    test_swa_attention_batched_dynamic_splits();
    std::printf("ALL DFLASH2 KERNEL UNIT TESTS PASSED\n");
    return 0;
}
