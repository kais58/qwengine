#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/gdn/gdn.h"
#include "kernels/linear/linear.h"
#include "kernels/loop/loop_ops.h"
#include "model/loop_weights.h"
#include "model/state.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }

void cpu_rms_norm_1p(const std::vector<float>& x, const std::vector<float>& w1p, int T,
                     std::vector<float>& out) {
    out.resize(x.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double s2 = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                double v = x[off + d];
                s2 += v * v;
            }
            const float inv = 1.0f / std::sqrt(float(s2 / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) {
                out[off + d] = x[off + d] * inv * w1p[std::size_t(h) * dims::kHidden + d];
            }
        }
    }
}

void cpu_rms_match_stream(std::vector<float>& src, const std::vector<float>& ref, int T) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double ss = 0.0, sr = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                ss += double(src[off + d]) * double(src[off + d]);
                sr += double(ref[off + d]) * double(ref[off + d]);
            }
            const float scale = std::sqrt(float(sr / dims::kHidden) + dims::kRmsEps) /
                                std::sqrt(float(ss / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) src[off + d] *= scale;
        }
    }
}

void test_workspace_entry(cudaStream_t s) {
    const int T = 5;
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> gdist(-0.05f, 0.05f);

    std::vector<float> h_anchor(T * S), h_sprev(T * S), h_ns1p(S), h_na1p(S), h_gs(S), h_gm(S);
    std::vector<__nv_bfloat16> h_delta(T * S);
    for (float& v : h_anchor) v = dist(rng);
    for (float& v : h_sprev) v = dist(rng);
    for (float& v : h_ns1p) v = 1.0f + gdist(rng);
    for (float& v : h_na1p) v = 1.0f + gdist(rng);
    for (float& v : h_gs) v = gdist(rng);
    for (float& v : h_gm) v = gdist(rng);
    for (auto& v : h_delta) v = __float2bfloat16(gdist(rng));

    DeviceBuffer d_a(h_anchor.size() * 4), d_s(h_sprev.size() * 4), d_ns1p(S * 4), d_na1p(S * 4),
        d_gs(S * 4), d_gm(S * 4), d_cat(std::size_t(T) * 2 * S * 2), d_delta(T * S * 2),
        d_out(T * S * 4);
    CUDA_CHECK(cudaMemcpy(d_a.p, h_anchor.data(), d_a.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s.p, h_sprev.data(), d_s.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ns1p.p, h_ns1p.data(), d_ns1p.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_na1p.p, h_na1p.data(), d_na1p.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

    for (bool mul_ref : {false, true}) {
        for (bool delta_rm : {false, true}) {
            loop_workspace_entry_prep(static_cast<const float*>(d_a.p),
                                      static_cast<const float*>(d_s.p),
                                      static_cast<const float*>(d_ns1p.p),
                                      static_cast<const float*>(d_na1p.p),
                                      static_cast<const float*>(d_gs.p), mul_ref, T,
                                      static_cast<__nv_bfloat16*>(d_cat.p),
                                      static_cast<float*>(d_out.p), s);
            loop_workspace_entry_finish(static_cast<const float*>(d_a.p),
                                        static_cast<const float*>(d_out.p),
                                        static_cast<const __nv_bfloat16*>(d_delta.p),
                                        static_cast<const float*>(d_gm.p), delta_rm, T,
                                        static_cast<float*>(d_out.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));

            std::vector<__nv_bfloat16> got_cat(std::size_t(T) * 2 * S);
            std::vector<float> got_out(T * S);
            CUDA_CHECK(cudaMemcpy(got_cat.data(), d_cat.p, d_cat.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));

            // CPU reference
            std::vector<float> ns, na;
            cpu_rms_norm_1p(h_sprev, h_ns1p, T, ns);
            cpu_rms_norm_1p(h_anchor, h_na1p, T, na);
            std::vector<float> s_hat = ns;
            if (mul_ref) {
                for (int t = 0; t < T; ++t) {
                    for (int h = 0; h < dims::kStreams; ++h) {
                        const std::size_t off = std::size_t(t) * S + std::size_t(h) * dims::kHidden;
                        double sa = 0.0;
                        for (int d = 0; d < dims::kHidden; ++d) sa += double(h_anchor[off + d]) * h_anchor[off + d];
                        float ra = std::sqrt(float(sa / dims::kHidden) + dims::kRmsEps);
                        for (int d = 0; d < dims::kHidden; ++d) s_hat[off + d] *= ra;
                    }
                }
            } else {
                cpu_rms_match_stream(s_hat, h_anchor, T);
            }
            std::vector<float> d_ref(T * S);
            for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(h_delta[i]);
            if (delta_rm) cpu_rms_match_stream(d_ref, h_anchor, T);

            float max_cat = 0.0f, max_out = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < S; ++j) {
                    const float c0 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + j]) -
                                              bf16_round(ns[std::size_t(t) * S + j]));
                    const float c1 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + S + j]) -
                                              bf16_round(na[std::size_t(t) * S + j]));
                    max_cat = std::max(max_cat, std::max(c0, c1));
                    const float ref = h_anchor[std::size_t(t) * S + j] +
                                      h_gs[j] * (s_hat[std::size_t(t) * S + j] - h_anchor[std::size_t(t) * S + j]) +
                                      h_gm[j] * d_ref[std::size_t(t) * S + j];
                    max_out = std::max(max_out, std::abs(got_out[std::size_t(t) * S + j] - ref));
                }
            }
            if (max_cat > 2e-2f || max_out > 2e-5f) {
                std::fprintf(stderr, "FAIL workspace_entry (mul_ref=%d delta_rm=%d): max_cat=%g max_out=%g\n",
                             int(mul_ref), int(delta_rm), max_cat, max_out);
                std::exit(1);
            }
        }
    }
    std::printf("PASS test_workspace_entry\n");
}

void test_mixer_and_cd(cudaStream_t s) {
    const int T = 4;
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> gdist(-0.02f, 0.02f);

    std::vector<float> h_x(T * S), h_m(T * S), h_nw(S), h_dk(S), h_gm(S);
    std::vector<__nv_bfloat16> h_delta(T * S);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_m) v = dist(rng);
    for (float& v : h_nw) v = 1.0f + gdist(rng);
    for (float& v : h_dk) v = 1.0f + gdist(rng);
    for (float& v : h_gm) v = gdist(rng);
    for (auto& v : h_delta) v = __float2bfloat16(gdist(rng));

    DeviceBuffer d_x(T * S * 4), d_m(T * S * 4), d_nw(S * 4), d_dk(S * 4), d_gm(S * 4),
        d_u(T * S * 2), d_delta(T * S * 2);
    CUDA_CHECK(cudaMemcpy(d_m.p, h_m.data(), d_m.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw.p, h_nw.data(), d_nw.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

    loop_mixer_norm(static_cast<const float*>(d_m.p), static_cast<const float*>(d_nw.p), T,
                    static_cast<__nv_bfloat16*>(d_u.p), s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> u_ref;
    cpu_rms_norm_1p(h_m, h_nw, T, u_ref);
    std::vector<__nv_bfloat16> got_u(T * S);
    CUDA_CHECK(cudaMemcpy(got_u.data(), d_u.p, d_u.bytes, cudaMemcpyDeviceToHost));
    float max_u = 0.0f;
    for (std::size_t i = 0; i < got_u.size(); ++i) {
        max_u = std::max(max_u, std::abs(__bfloat162float(got_u[i]) - bf16_round(u_ref[i])));
    }
    if (max_u > 2e-2f) {
        std::fprintf(stderr, "FAIL mixer_norm: max_u=%g\n", max_u);
        std::exit(1);
    }

    for (bool delta_rm : {false, true}) {
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        loop_mixer_finish(static_cast<float*>(d_x.p), static_cast<const __nv_bfloat16*>(d_delta.p),
                          static_cast<const float*>(d_dk.p), static_cast<const float*>(d_gm.p),
                          delta_rm, T, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> got_x(T * S);
        CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));

        std::vector<float> d_ref(T * S);
        for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(h_delta[i]);
        if (delta_rm) cpu_rms_match_stream(d_ref, h_x, T);

        float max_e = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < S; ++j) {
                const float ref = h_dk[j] * h_x[std::size_t(t) * S + j] +
                                  h_gm[j] * d_ref[std::size_t(t) * S + j];
                max_e = std::max(max_e, std::abs(got_x[std::size_t(t) * S + j] - ref));
            }
        }
        if (max_e > 2e-5f) {
            std::fprintf(stderr, "FAIL mixer_finish (delta_rm=%d): max_e=%g\n", int(delta_rm), max_e);
            std::exit(1);
        }
    }

    // LoopCD-Hidden per-stream and global.
    const float omega = 0.15f;
    for (bool global_rms : {false, true}) {
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
        loop_cd_hidden(static_cast<float*>(d_x.p), static_cast<const float*>(d_m.p), omega,
                       global_rms, T, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> got_cd(T * S);
        CUDA_CHECK(cudaMemcpy(got_cd.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));

        std::vector<float> ref_cd(T * S);
        for (std::size_t i = 0; i < ref_cd.size(); ++i) {
            ref_cd[i] = h_x[i] + omega * (h_x[i] - h_m[i]);
        }
        if (!global_rms) {
            cpu_rms_match_stream(ref_cd, h_x, T);
        } else {
            for (int t = 0; t < T; ++t) {
                double sm = 0.0, sr = 0.0;
                for (int j = 0; j < S; ++j) {
                    sm += double(h_x[std::size_t(t) * S + j]) * h_x[std::size_t(t) * S + j];
                    sr += double(ref_cd[std::size_t(t) * S + j]) * ref_cd[std::size_t(t) * S + j];
                }
                const float sc = std::sqrt(float(sm / S) + dims::kRmsEps) /
                                 std::sqrt(float(sr / S) + dims::kRmsEps);
                for (int j = 0; j < S; ++j) ref_cd[std::size_t(t) * S + j] *= sc;
            }
        }
        float max_cd = 0.0f;
        for (std::size_t i = 0; i < got_cd.size(); ++i) {
            max_cd = std::max(max_cd, std::abs(got_cd[i] - ref_cd[i]));
        }
        if (max_cd > 2e-5f) {
            std::fprintf(stderr, "FAIL loop_cd (global=%d): max_cd=%g\n", int(global_rms), max_cd);
            std::exit(1);
        }
    }
    std::printf("PASS test_mixer_and_cd\n");
}

void test_state_and_weights(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context     = 256;
    opt.kv_format       = QsaKvFormat::K8V8;
    opt.has_mtp         = true;
    opt.has_dflash      = false;
    opt.loop_passes     = 3;
    opt.loop_core_start = 12;
    opt.loop_core_end   = 28;
    model::ModelState st(opt);
    st.reset(s);
    if (st.num_loop_passes() != 3) {
        std::fprintf(stderr, "FAIL state num_loop_passes\n");
        std::exit(1);
    }
    // Check QSA cache indices are unique across pass 0, 1, 2 for core QSA layers 15, 19, 23, 27.
    if (st.qsa_cache_index(15, 0) != 3 || st.qsa_cache_index(27, 0) != 6 ||
        st.qsa_cache_index(15, 1) != 11 || st.qsa_cache_index(27, 1) != 14 ||
        st.qsa_cache_index(15, 2) != 15 || st.qsa_cache_index(27, 2) != 18) {
        std::fprintf(stderr, "FAIL state qsa_cache_index mapping\n");
        std::exit(1);
    }
    // Verify GDN recurrent/conv pointers differ per pass.
    if (st.gdn_recurrent(9, 0) == st.gdn_recurrent(9, 1) ||
        st.gdn_recurrent(9, 1) == st.gdn_recurrent(9, 2)) {
        std::fprintf(stderr, "FAIL state gdn_recurrent aliasing across passes\n");
        std::exit(1);
    }
    std::printf("PASS test_state_multi_pass\n");

    const std::filesystem::path adapter_dir = "/mnt/data/qwen4/loop-adapter";
    if (std::filesystem::exists(adapter_dir / "mlx/default_t3/loop_adapter_mlx.safetensors") &&
        std::filesystem::exists(adapter_dir / "sushi/default_t3/loop_adapter_mlx.safetensors")) {
        auto w_mlx   = model::LoopWeights::load(adapter_dir / "mlx/default_t3", s);
        auto w_sushi = model::LoopWeights::load(adapter_dir / "sushi/default_t3", s);
        if (!w_mlx.loaded() || !w_sushi.loaded() || w_mlx.num_passes() != 3 ||
            w_mlx.config().entry_rank != 128 || !w_mlx.mixer_for_layer(15) ||
            !w_mlx.mixer_for_layer(27) || w_mlx.mixer_for_layer(14) != nullptr) {
            std::fprintf(stderr, "FAIL LoopWeights load metadata\n");
            std::exit(1);
        }
        // Check pre-folded gm_eff matches between mlx (gm_tanh) and sushi (folded gm).
        std::vector<float> a(dims::kStreamHidden), b(dims::kStreamHidden);
        CUDA_CHECK(cudaMemcpy(a.data(), w_mlx.entry_pass(1).gm_eff, a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b.data(), w_sushi.entry_pass(1).gm_eff, b.size() * 4, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
        if (max_diff > 1e-6f) {
            std::fprintf(stderr, "FAIL mlx vs sushi gm_eff mismatch: %g\n", max_diff);
            std::exit(1);
        }
        std::printf("PASS test_loop_weights_real_sidecar (mlx == sushi max_diff=%g)\n", max_diff);
    }
}

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const char* prefix) {
        std::string tmpl = std::string("/tmp/") + prefix + "_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* dir = mkdtemp(buf.data());
        if (!dir) {
            std::fprintf(stderr, "FAIL mkdtemp\n");
            std::exit(1);
        }
        path = dir;
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Writes a valid Open-Channel v4 synthetic loop adapter (loop_adapter_mlx.{json,safetensors})
// matching the exact sliderforthewin/Looped-Qwen4-35B-A3B schema.
void write_synthetic_loop_adapter(const std::filesystem::path& dir, int32_t num_passes,
                                  int32_t rank, float gate_scale, uint32_t seed) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wdist(-0.08f, 0.08f);
    std::uniform_real_distribution<float> ndist(-0.05f, 0.05f);
    std::uniform_real_distribution<float> gdist(-gate_scale, gate_scale);

    struct TensorRec {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<TensorRec> recs;

    auto add_f32 = [&](std::string name, std::vector<int64_t> shape, const std::vector<float>& v) {
        TensorRec r{std::move(name), "F32", std::move(shape), {}};
        r.bytes.resize(v.size() * sizeof(float));
        std::memcpy(r.bytes.data(), v.data(), r.bytes.size());
        recs.push_back(std::move(r));
    };
    auto add_bf16 = [&](std::string name, std::vector<int64_t> shape,
                        const std::vector<float>& v) {
        TensorRec r{std::move(name), "BF16", std::move(shape), {}};
        r.bytes.resize(v.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(r.bytes.data());
        for (std::size_t i = 0; i < v.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16(v[i]);
            std::memcpy(&dst[i], &b, sizeof(uint16_t));
        }
        recs.push_back(std::move(r));
    };

    constexpr int S = dims::kStreamHidden;
    auto rand_vec = [&](std::size_t n, auto& dist) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    add_f32("workspace_entry.norm_s.weight", {S}, rand_vec(S, ndist));
    add_f32("workspace_entry.norm_a.weight", {S}, rand_vec(S, ndist));
    add_bf16("workspace_entry.entry_a_t", {2 * S, rank}, rand_vec(std::size_t(2 * S) * rank, wdist));
    add_bf16("workspace_entry.entry_b_t", {rank, S}, rand_vec(std::size_t(rank) * S, wdist));
    for (int p = 1; p < num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        add_f32(pfx + "gs_tanh", {S}, rand_vec(S, gdist));
        add_f32(pfx + "gm_tanh", {S}, rand_vec(S, gdist));
    }

    const int mixer_layers[] = {15, 19, 23, 27};
    for (int lid : mixer_layers) {
        const std::string mpfx = "mixer." + std::to_string(lid) + ".";
        add_f32(mpfx + "norm.weight", {S}, rand_vec(S, ndist));
        add_bf16(mpfx + "mix_a_t", {S, rank}, rand_vec(std::size_t(S) * rank, wdist));
        add_bf16(mpfx + "mix_b_t", {rank, S}, rand_vec(std::size_t(rank) * S, wdist));
        for (int p = 1; p < num_passes; ++p) {
            const std::string ppfx =
                "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            add_f32(ppfx + "gamma_tanh", {S}, rand_vec(S, gdist));
            std::vector<float> dk = rand_vec(S, gdist);
            for (float& x : dk) x = 1.0f + x;
            add_f32(ppfx + "one_plus_dkappa_tanh", {S}, dk);
        }
    }

    // Serialize safetensors header + payload.
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (std::size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        if (i > 0) hdr << ",";
        hdr << "\"" << r.name << "\":{\"dtype\":\"" << r.dtype << "\",\"shape\":[";
        for (std::size_t j = 0; j < r.shape.size(); ++j) {
            if (j > 0) hdr << ",";
            hdr << r.shape[j];
        }
        const uint64_t end = offset + r.bytes.size();
        hdr << "],\"data_offsets\":[" << offset << "," << end << "]}";
        offset = end;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len    = hdr_str.size();

    {
        std::ofstream sf(dir / "loop_adapter_mlx.safetensors", std::ios::binary);
        sf.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        sf.write(hdr_str.data(), std::streamsize(hdr_str.size()));
        for (const auto& r : recs) {
            sf.write(reinterpret_cast<const char*>(r.bytes.data()), std::streamsize(r.bytes.size()));
        }
        if (!sf) {
            std::fprintf(stderr, "FAIL writing synthetic safetensors\n");
            std::exit(1);
        }
    }
    {
        std::ofstream js(dir / "loop_adapter_mlx.json");
        js << "{\n"
           << "  \"format\": \"mlx_serve_looped_qwen4_exp_v1\",\n"
           << "  \"num_passes\": " << num_passes << ",\n"
           << "  \"core_start\": 12,\n"
           << "  \"core_end\": 28,\n"
           << "  \"hc_count\": 4,\n"
           << "  \"hidden_size\": 2048,\n"
           << "  \"mixer_layers\": [15, 19, 23, 27],\n"
           << "  \"mixer_source\": \"core_exit\",\n"
           << "  \"s_hat_mode\": \"rms_match\",\n"
           << "  \"delta_rms_match\": true,\n"
           << "  \"sushi_compat\": false,\n"
           << "  \"loop_cd_omega\": 0.0,\n"
           << "  \"loop_cd_ref\": \"first\",\n"
           << "  \"loop_cd_rms_mode\": \"per_stream\"\n"
           << "}\n";
    }
}

void test_loop_cd_omega_dev_and_graph(cudaStream_t s) {
    const int T     = 4;
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_x(T * S), h_ref(T * S);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_ref) v = dist(rng);

    DeviceBuffer d_x_host(T * S * 4), d_x_dev(T * S * 4), d_ref(T * S * 4), d_omega(sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_ref.p, h_ref.data(), d_ref.bytes, cudaMemcpyHostToDevice));

    for (bool global_rms : {false, true}) {
        // Capture one graph reading runtime omega from d_omega.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        loop_cd_hidden(static_cast<float*>(d_x_dev.p), static_cast<const float*>(d_ref.p), 1.0f,
                       global_rms, T, s, static_cast<const float*>(d_omega.p));
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (float omega : {0.0f, 0.15f, 0.40f}) {
            CUDA_CHECK(cudaMemcpyAsync(d_x_host.p, h_x.data(), d_x_host.bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_x_dev.p, h_x.data(), d_x_dev.bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_omega.p, &omega, sizeof(float), cudaMemcpyHostToDevice, s));

            loop_cd_hidden(static_cast<float*>(d_x_host.p), static_cast<const float*>(d_ref.p),
                           omega, global_rms, T, s, nullptr);
            CUDA_CHECK(cudaGraphLaunch(exec, s));
            CUDA_CHECK(cudaStreamSynchronize(s));

            std::vector<float> got_host(T * S), got_dev(T * S);
            CUDA_CHECK(cudaMemcpy(got_host.data(), d_x_host.p, d_x_host.bytes,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_dev.data(), d_x_dev.p, d_x_dev.bytes, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < got_host.size(); ++i) {
                if (got_host[i] != got_dev[i]) {
                    std::fprintf(stderr,
                                 "FAIL loop_cd_omega_dev (global=%d omega=%g) mismatch at %zu: %g vs %g\n",
                                 int(global_rms), omega, i, got_host[i], got_dev[i]);
                    std::exit(1);
                }
                if (omega == 0.0f && got_dev[i] != h_x[i]) {
                    std::fprintf(stderr, "FAIL loop_cd_omega_dev omega==0 must be exact no-op\n");
                    std::exit(1);
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    std::printf("PASS test_loop_cd_omega_dev_and_graph\n");
}

void test_synthetic_adapter_probe_and_load(cudaStream_t s) {
    ScopedTempDir tmp("qwengine_test_loop_synth");
    write_synthetic_loop_adapter(tmp.path / "mlx" / "default_t3", /*num_passes=*/3, /*rank=*/128,
                                 /*gate_scale=*/0.05f, /*seed=*/2026);

    const auto cfg_def = model::LoopWeights::probe_config(tmp.path);
    if (cfg_def.num_passes != 3 || cfg_def.core_start != 12 || cfg_def.core_end != 28 ||
        cfg_def.mixer_layers.size() != 4 || !cfg_def.delta_rms_match) {
        std::fprintf(stderr, "FAIL probe_config default metadata\n");
        std::exit(1);
    }
    model::LoopLoadOptions ov;
    ov.depth_override        = 2;
    ov.cd_omega_override     = 0.25f;
    ov.cd_ref_first_override = false;
    const auto cfg_ov = model::LoopWeights::probe_config(tmp.path, ov);
    if (cfg_ov.num_passes != 2 || std::abs(cfg_ov.loop_cd_omega - 0.25f) > 1e-6f ||
        cfg_ov.loop_cd_ref_first) {
        std::fprintf(stderr, "FAIL probe_config overrides\n");
        std::exit(1);
    }

    auto lw3 = model::LoopWeights::load(tmp.path, s);
    if (!lw3.loaded() || lw3.num_passes() != 3 || lw3.config().entry_rank != 128 ||
        lw3.config().mixer_rank != 128 || lw3.mixer_for_layer(15) == nullptr ||
        lw3.mixer_for_layer(27) == nullptr || lw3.mixer_for_layer(16) != nullptr) {
        std::fprintf(stderr, "FAIL LoopWeights::load T=3\n");
        std::exit(1);
    }
    auto lw2 = model::LoopWeights::load(tmp.path, s, ov);
    if (!lw2.loaded() || lw2.num_passes() != 2 || std::abs(lw2.config().loop_cd_omega - 0.25f) > 1e-6f) {
        std::fprintf(stderr, "FAIL LoopWeights::load T=2 override\n");
        std::exit(1);
    }
    model::LoopLoadOptions ov1;
    ov1.depth_override = 1;
    auto lw1 = model::LoopWeights::load(tmp.path, s, ov1);
    if (lw1.loaded() || lw1.num_passes() != 1) {
        std::fprintf(stderr, "FAIL LoopWeights::load T=1 should disable looping\n");
        std::exit(1);
    }
    std::printf("PASS test_synthetic_adapter_probe_and_load (vram=%.2f MiB)\n",
                double(lw3.vram_bytes()) / (1024.0 * 1024.0));
}

void test_state_tp2_multipass_checkpoint(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context      = 256;
    opt.kv_format        = QsaKvFormat::K8V8;
    opt.has_mtp          = false;
    opt.has_dflash       = true;
    opt.tp_size          = 2;
    opt.max_running      = 4;
    opt.kv_pages         = 32;
    opt.gdn_ckpt_slots   = 4;
    opt.dflash_tip_slots = 2;
    opt.loop_passes      = 3;
    opt.loop_core_start  = 12;
    opt.loop_core_end    = 28;
    model::ModelState st(opt);
    st.reset(s);

    if (st.num_loop_passes() != 3 || st.num_qsa_caches() != 18 || st.core_gdn_first() != 9 ||
        st.core_gdn_count() != 12) {
        std::fprintf(stderr, "FAIL TP=2 ModelState loop dimensions (%d, %d, %d, %d)\n",
                     st.num_loop_passes(), st.num_qsa_caches(), st.core_gdn_first(),
                     st.core_gdn_count());
        std::exit(1);
    }
    if (st.qsa_cache_index(15, 0) != 3 || st.qsa_cache_index(27, 0) != 6 ||
        st.qsa_cache_index(15, 1) != 10 || st.qsa_cache_index(27, 1) != 13 ||
        st.qsa_cache_index(15, 2) != 14 || st.qsa_cache_index(27, 2) != 17) {
        std::fprintf(stderr, "FAIL TP=2 qsa_cache_index mapping\n");
        std::exit(1);
    }

    const std::size_t rec_layer_elems  = gdn_dims::recurrent_layer_elems(/*tp_size=*/2);
    const std::size_t conv_layer_elems = gdn_dims::conv_layer_elems(/*tp_size=*/2);
    const std::size_t ring_elems =
        std::size_t(dims::kIndexerRawRing) * dims::kIndexerHeadDim;

    // Populate unique patterns in active_slot = 1 for pass 0 (layer 0 & 29), pass 1 (layer 9),
    // pass 2 (layer 20), and all 18 QSA indexer rings.
    auto fill_rec = [&](int32_t layer, int32_t pass, int32_t slot, float base) {
        std::vector<float> v(rec_layer_elems);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = bf16_round(base + float(i % 17) * 0.125f);
        }
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_recurrent(layer, pass, slot), v.data(),
                                   v.size() * sizeof(float), cudaMemcpyHostToDevice, s));
        return v;
    };
    auto fill_conv = [&](int32_t layer, int32_t pass, int32_t slot, float base) {
        std::vector<__nv_bfloat16> v(conv_layer_elems);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = __float2bfloat16(base + float(i % 13) * 0.25f);
        }
        CUDA_CHECK(cudaMemcpyAsync(st.gdn_conv(layer, pass, slot), v.data(),
                                   v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        return v;
    };

    const auto p0_rec_0   = fill_rec(0, 0, 1, 1.0f);
    const auto p0_rec_29  = fill_rec(29, 0, 1, 2.0f);
    const auto p1_rec_9   = fill_rec(9, 1, 1, 3.0f);
    const auto p2_rec_20  = fill_rec(20, 2, 1, 4.0f);
    const auto p1_conv_9  = fill_conv(9, 1, 1, -1.5f);
    const auto p2_conv_20 = fill_conv(20, 2, 1, -2.5f);

    std::vector<__nv_bfloat16> ring17_ref(ring_elems);
    for (std::size_t i = 0; i < ring_elems; ++i) {
        ring17_ref[i] = __float2bfloat16(0.5f + float(i % 11) * 0.125f);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.indexer_ring_slot(17, 1), ring17_ref.data(),
                               ring_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));

    // Save all 3 passes from slot 1 -> ckpt 2, clear slot 3, restore all 3 passes -> slot 3.
    st.save_checkpoint(1, 2, s, /*active_loop_passes=*/3);
    st.clear_active_slot(3, s);
    st.restore_checkpoint(2, 3, s, /*active_loop_passes=*/3);
    CUDA_CHECK(cudaStreamSynchronize(s));

    auto check_rec = [&](int32_t layer, int32_t pass, int32_t slot, const std::vector<float>& ref,
                         const char* tag) {
        std::vector<float> got(rec_layer_elems);
        CUDA_CHECK(cudaMemcpy(got.data(), st.gdn_recurrent(layer, pass, slot),
                              got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (std::abs(got[i] - ref[i]) > 1e-4f) {
                std::fprintf(stderr, "FAIL %s rec mismatch at %zu: %g vs %g\n", tag, i, got[i],
                             ref[i]);
                std::exit(1);
            }
        }
    };
    auto check_conv = [&](int32_t layer, int32_t pass, int32_t slot,
                          const std::vector<__nv_bfloat16>& ref, const char* tag) {
        std::vector<__nv_bfloat16> got(conv_layer_elems);
        CUDA_CHECK(cudaMemcpy(got.data(), st.gdn_conv(layer, pass, slot),
                              got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(__nv_bfloat16)) != 0) {
            std::fprintf(stderr, "FAIL %s conv mismatch\n", tag);
            std::exit(1);
        }
    };

    check_rec(0, 0, 3, p0_rec_0, "pass0_L0");
    check_rec(29, 0, 3, p0_rec_29, "pass0_L29");
    check_rec(9, 1, 3, p1_rec_9, "pass1_L9");
    check_rec(20, 2, 3, p2_rec_20, "pass2_L20");
    check_conv(9, 1, 3, p1_conv_9, "pass1_conv9");
    check_conv(20, 2, 3, p2_conv_20, "pass2_conv20");

    std::vector<__nv_bfloat16> got_ring17(ring_elems);
    CUDA_CHECK(cudaMemcpy(got_ring17.data(), st.indexer_ring_slot(17, 3),
                          ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    if (std::memcmp(got_ring17.data(), ring17_ref.data(),
                    ring_elems * sizeof(__nv_bfloat16)) != 0) {
        std::fprintf(stderr, "FAIL pass2 QSA indexer ring 17 restore mismatch\n");
        std::exit(1);
    }

    // Verify active_loop_passes=1 fast path touches only pass 0 and leaves pass 1/2 untouched.
    const auto sentinel_p1 = fill_rec(9, 1, 3, 9.0f);
    const auto sentinel_p2 = fill_rec(20, 2, 3, 11.0f);
    st.save_checkpoint(1, 0, s, /*active_loop_passes=*/1);
    st.restore_checkpoint(0, 3, s, /*active_loop_passes=*/1);
    CUDA_CHECK(cudaStreamSynchronize(s));
    check_rec(0, 0, 3, p0_rec_0, "t1_fast_pass0");
    check_rec(9, 1, 3, sentinel_p1, "t1_fast_pass1_untouched");
    check_rec(20, 2, 3, sentinel_p2, "t1_fast_pass2_untouched");

    std::printf("PASS test_state_tp2_multipass_checkpoint\n");
}

// Simulates exact TP=2 BF16 AllReduce + GR residual write:
//   y[t,d] = bf16(bf16(y0[t,d]) + bf16(y1[t,d])),  X[t, s*2048 + d] += inj[t,s] * y[t,d]
__global__ void sim_tp2_allreduce_gr_write_kernel(const __nv_bfloat16* y0,
                                                  const __nv_bfloat16* y1,
                                                  const float* inj, float* X, int32_t T) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = T * dims::kHidden;
    if (idx >= total) return;
    const int32_t t = idx / dims::kHidden;
    const int32_t d = idx % dims::kHidden;
    const float sum = __bfloat162float(__hadd(y0[idx], y1[idx]));
    for (int32_t st = 0; st < dims::kStreams; ++st) {
        X[std::size_t(t) * dims::kStreamHidden + std::size_t(st) * dims::kHidden + d] +=
            inj[t * dims::kStreams + st] * sum;
    }
}

__global__ void x_to_mix_bf16_kernel(const float* X, __nv_bfloat16* mix, int32_t T) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = T * dims::kHidden;
    if (idx >= total) return;
    const int32_t t = idx / dims::kHidden;
    const int32_t d = idx % dims::kHidden;
    float acc = 0.0f;
    for (int32_t st = 0; st < dims::kStreams; ++st) {
        acc += 0.25f * X[std::size_t(t) * dims::kStreamHidden + std::size_t(st) * dims::kHidden + d];
    }
    mix[idx] = __float2bfloat16(acc);
}

// End-to-end GPU TP=1 vs TP=2 parity test for multi-pass GDN + replicated Open-Channel v4
// WorkspaceEntry + CrossPassMixer + LoopCD-Hidden across prefill, batched speculative verify
// with core-layer gdn_fold_batched, and T=2 / T=3 / LoopCD (first & prev).
void test_loop_tp1_vs_tp2_parity(cudaStream_t s) {
    ScopedTempDir tmp("qwengine_test_loop_tp2_parity");
    write_synthetic_loop_adapter(tmp.path / "mlx" / "default_t3", /*num_passes=*/3, /*rank=*/128,
                                 /*gate_scale=*/0.04f, /*seed=*/31415);
    auto lw = model::LoopWeights::load(tmp.path, s);
    CublasLtContext cublas;

    constexpr int S        = dims::kStreamHidden;
    constexpr int H        = dims::kHidden;
    constexpr int T_pref   = 6;
    constexpr int T_ver    = 4;
    constexpr int T_max    = T_pref;
    constexpr int kCoreGdn = 9;   // layer 12 -> gdn_index(12) == 9
    constexpr int kCoreMix = 15;  // mixer layer 15

    std::mt19937 rng(98765);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wdist(-0.04f, 0.04f);

    // Full TP=1 GDN weights (layer 12): qkvz[12288, 2048], ab[64, 2048], conv[8192, 4],
    // A_log[32], dt_bias[32], norm[128], out[2048, 4096].
    std::vector<__nv_bfloat16> h_qkvz(std::size_t(gdn_dims::kQkvzLd) * H);
    std::vector<__nv_bfloat16> h_ab(std::size_t(gdn_dims::kAbLd) * H);
    std::vector<float> h_conv(std::size_t(gdn_dims::kConvChannels) * 4);
    std::vector<float> h_alog(gdn_dims::kValueHeads), h_dtbias(gdn_dims::kValueHeads),
        h_norm(gdn_dims::kHeadDim);
    std::vector<__nv_bfloat16> h_out(std::size_t(H) * gdn_dims::kValueDim);
    for (auto& v : h_qkvz) v = __float2bfloat16(wdist(rng));
    for (auto& v : h_ab) v = __float2bfloat16(wdist(rng));
    for (float& v : h_conv) v = wdist(rng);
    for (float& v : h_alog) v = -0.5f + wdist(rng);
    for (float& v : h_dtbias) v = wdist(rng);
    for (float& v : h_norm) v = 1.0f + wdist(rng);
    for (auto& v : h_out) v = __float2bfloat16(wdist(rng));

    // Shard GDN weights for TP=2 ranks r in {0, 1} using production head sharding.
    auto shard_qkvz = [&](int r) {
        std::vector<__nv_bfloat16> out(std::size_t(gdn_dims::qkvz_ld(2)) * H);
        auto copy_rows = [&](int dst_row, int src_row, int count) {
            std::memcpy(out.data() + std::size_t(dst_row) * H,
                        h_qkvz.data() + std::size_t(src_row) * H,
                        std::size_t(count) * H * sizeof(__nv_bfloat16));
        };
        const int kd = gdn_dims::key_dim(2);    // 1024
        const int vd = gdn_dims::value_dim(2);  // 2048
        copy_rows(0, r * kd, kd);                                   // q
        copy_rows(kd, gdn_dims::kKeyDim + r * kd, kd);              // k
        copy_rows(2 * kd, 2 * gdn_dims::kKeyDim + r * vd, vd);      // v
        copy_rows(2 * kd + vd, gdn_dims::kConvChannels + r * vd, vd);  // z
        return out;
    };
    auto shard_ab = [&](int r) {
        std::vector<__nv_bfloat16> out(std::size_t(gdn_dims::ab_ld(2)) * H);
        const int vh = gdn_dims::value_heads(2);  // 16
        std::memcpy(out.data(), h_ab.data() + std::size_t(r * vh) * H,
                    std::size_t(vh) * H * sizeof(__nv_bfloat16));
        std::memcpy(out.data() + std::size_t(vh) * H,
                    h_ab.data() + std::size_t(gdn_dims::kValueHeads + r * vh) * H,
                    std::size_t(vh) * H * sizeof(__nv_bfloat16));
        return out;
    };
    auto shard_conv = [&](int r) {
        std::vector<float> out(std::size_t(gdn_dims::conv_channels(2)) * 4);
        const int kd = gdn_dims::key_dim(2);
        const int vd = gdn_dims::value_dim(2);
        auto cp = [&](int d, int src, int n) {
            std::memcpy(out.data() + std::size_t(d) * 4, h_conv.data() + std::size_t(src) * 4,
                        std::size_t(n) * 4 * sizeof(float));
        };
        cp(0, r * kd, kd);
        cp(kd, gdn_dims::kKeyDim + r * kd, kd);
        cp(2 * kd, 2 * gdn_dims::kKeyDim + r * vd, vd);
        return out;
    };
    auto shard_out = [&](int r) {
        const int vd = gdn_dims::value_dim(2);  // 2048
        std::vector<__nv_bfloat16> out(std::size_t(H) * vd);
        for (int row = 0; row < H; ++row) {
            std::memcpy(out.data() + std::size_t(row) * vd,
                        h_out.data() + std::size_t(row) * gdn_dims::kValueDim + std::size_t(r * vd),
                        std::size_t(vd) * sizeof(__nv_bfloat16));
        }
        return out;
    };

    // Upload TP=1 and TP=2 weights.
    auto upload = [](const auto& vec) {
        DeviceBuffer buf(vec.size() * sizeof(vec[0]));
        CUDA_CHECK(cudaMemcpy(buf.p, vec.data(), buf.bytes, cudaMemcpyHostToDevice));
        return buf;
    };
    DeviceBuffer d_qkvz1_bf16 = upload(h_qkvz), d_ab1 = upload(h_ab), d_conv1 = upload(h_conv),
                 d_alog1 = upload(h_alog), d_dt1 = upload(h_dtbias), d_norm = upload(h_norm),
                 d_out1 = upload(h_out);
    DeviceBuffer d_qkvz1_c(std::size_t(gdn_dims::kQkvzLd) * H),
        d_qkvz1_s(std::size_t(gdn_dims::kQkvzLd) * 2);
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_qkvz1_bf16.p), gdn_dims::kQkvzLd, H,
                             static_cast<uint8_t*>(d_qkvz1_c.p),
                             static_cast<__nv_bfloat16*>(d_qkvz1_s.p), s);

    DeviceBuffer d_qkvz2_bf16[2] = {upload(shard_qkvz(0)), upload(shard_qkvz(1))};
    DeviceBuffer d_qkvz2_c[2]    = {DeviceBuffer(std::size_t(gdn_dims::qkvz_ld(2)) * H),
                                    DeviceBuffer(std::size_t(gdn_dims::qkvz_ld(2)) * H)};
    DeviceBuffer d_qkvz2_s[2]    = {DeviceBuffer(std::size_t(gdn_dims::qkvz_ld(2)) * 2),
                                    DeviceBuffer(std::size_t(gdn_dims::qkvz_ld(2)) * 2)};
    for (int r = 0; r < 2; ++r) {
        quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_qkvz2_bf16[r].p),
                                 gdn_dims::qkvz_ld(2), H, static_cast<uint8_t*>(d_qkvz2_c[r].p),
                                 static_cast<__nv_bfloat16*>(d_qkvz2_s[r].p), s);
    }
    DeviceBuffer d_ab2[2]   = {upload(shard_ab(0)), upload(shard_ab(1))};
    DeviceBuffer d_conv2[2] = {upload(shard_conv(0)), upload(shard_conv(1))};
    DeviceBuffer d_out2[2]  = {upload(shard_out(0)), upload(shard_out(1))};
    std::vector<float> h_alog2[2], h_dt2[2];
    for (int r = 0; r < 2; ++r) {
        const int vh = gdn_dims::value_heads(2);
        h_alog2[r].assign(h_alog.begin() + r * vh, h_alog.begin() + (r + 1) * vh);
        h_dt2[r].assign(h_dtbias.begin() + r * vh, h_dtbias.begin() + (r + 1) * vh);
    }
    DeviceBuffer d_alog2[2] = {upload(h_alog2[0]), upload(h_alog2[1])};
    DeviceBuffer d_dt2[2]   = {upload(h_dt2[0]), upload(h_dt2[1])};

    // Input activations & GR injection weights.
    std::vector<float> h_x_pref(T_pref * S), h_x_ver(T_ver * S), h_inj(T_max * dims::kStreams);
    for (float& v : h_x_pref) v = xdist(rng);
    for (float& v : h_x_ver) v = xdist(rng);
    for (float& v : h_inj) v = 0.5f + 0.1f * xdist(rng);
    DeviceBuffer d_inj = upload(h_inj);

    // Scratch buffers shared across steps.
    DeviceBuffer d_X(T_max * S * 4), d_anchor(T_max * S * 4), d_sprev(T_max * S * 4),
        d_sref(T_max * S * 4), d_cat(std::size_t(T_max) * 2 * S * 2),
        d_lmid(std::size_t(T_max) * 256 * 2), d_ldelta(std::size_t(T_max) * S * 2),
        d_mix(T_max * H * 2), d_qkvz_buf(std::size_t(T_max) * gdn_dims::kQkvzLd * 2),
        d_ab_buf(std::size_t(T_max) * gdn_dims::kAbLd * 4),
        d_conv_out(std::size_t(T_max) * gdn_dims::kConvChannels * 2),
        d_g(std::size_t(T_max) * gdn_dims::kValueHeads * 4),
        d_beta(std::size_t(T_max) * gdn_dims::kValueHeads * 4),
        d_core(std::size_t(T_max) * gdn_dims::kValueDim * 2),
        d_normed(std::size_t(T_max) * gdn_dims::kValueDim * 2),
        d_y_part0(T_max * H * 2), d_y_part1(T_max * H * 2),
        d_gdn_ws(std::max<std::size_t>(256, gdn_prefill_workspace_bytes(T_max, 1))),
        d_lin_ws(std::max<std::size_t>(
            4096, linear_bf16_workspace_bytes(128, 2 * S, LinearEpilogue::StoreBf16, T_max)));

    const int32_t h_slot0 = 0;
    const int32_t h_commit2 = 2;
    DeviceBuffer d_active_slots(sizeof(int32_t)), d_commits(sizeof(int32_t));
    CUDA_CHECK(cudaMemcpy(d_active_slots.p, &h_slot0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_commits.p, &h_commit2, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Allocate TP=1 and TP=2 ModelStates (3 loop passes, 1 active slot).
    auto make_state = [&](int32_t tp) {
        model::StateOptions so;
        so.max_context     = 128;
        so.kv_format       = QsaKvFormat::K8V8;
        so.tp_size         = tp;
        so.max_running     = 1;
        so.kv_pages        = 4;
        so.loop_passes     = 3;
        so.loop_core_start = 12;
        so.loop_core_end   = 28;
        return model::ModelState(so);
    };
    model::ModelState st1 = make_state(1);
    model::ModelState st2_r0 = make_state(2);
    model::ModelState st2_r1 = make_state(2);

    auto to_kbf16 = [](const model::Bf16Weight& w) {
        return kernels::Bf16Weight{w.data, w.n, w.k};
    };
    auto run_loop_bridge_entry = [&](int32_t p, int32_t T) {
        const auto& ep = lw.entry_pass(p);
        loop_workspace_entry_prep(static_cast<const float*>(d_anchor.p),
                                  static_cast<const float*>(d_sprev.p), lw.entry_norm_s_1p(),
                                  lw.entry_norm_a_1p(), ep.gs_tanh, lw.config().mul_ref_rms, T,
                                  static_cast<__nv_bfloat16*>(d_cat.p),
                                  static_cast<float*>(d_X.p), s);
        linear_bf16(static_cast<const __nv_bfloat16*>(d_cat.p), T, to_kbf16(lw.entry_a()),
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_lmid.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, s);
        linear_bf16(static_cast<const __nv_bfloat16*>(d_lmid.p), T, to_kbf16(lw.entry_b()),
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_ldelta.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, s);
        loop_workspace_entry_finish(static_cast<const float*>(d_anchor.p),
                                    static_cast<const float*>(d_X.p),
                                    static_cast<const __nv_bfloat16*>(d_ldelta.p), ep.gm_eff,
                                    lw.config().delta_rms_match, T, static_cast<float*>(d_X.p), s);
    };
    auto run_loop_mixer = [&](int32_t p, int32_t T) {
        const auto* m = lw.mixer_for_layer(kCoreMix);
        const auto& mp = m->passes[std::size_t(p - 1)];
        loop_mixer_norm(static_cast<const float*>(d_sprev.p), m->norm_1p, T,
                        static_cast<__nv_bfloat16*>(d_cat.p), s);
        linear_bf16(static_cast<const __nv_bfloat16*>(d_cat.p), T, to_kbf16(m->mix_a),
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_lmid.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, s);
        linear_bf16(static_cast<const __nv_bfloat16*>(d_lmid.p), T, to_kbf16(m->mix_b),
                    linear_store_bf16(static_cast<__nv_bfloat16*>(d_ldelta.p)), &cublas, d_lin_ws.p,
                    d_lin_ws.bytes, s);
        loop_mixer_finish(static_cast<float*>(d_X.p),
                          static_cast<const __nv_bfloat16*>(d_ldelta.p), mp.one_plus_dkappa_eff,
                          mp.gamma_eff, lw.config().delta_rms_match, T, s);
    };

    // Runs one core GDN layer on `d_X` for pass `p` either as TP=1 or sharded TP=2.
    auto run_core_gdn_step = [&](bool is_tp2, bool is_prefill, int32_t p, int32_t T) {
        const int blocks = (T * H + 255) / 256;
        x_to_mix_bf16_kernel<<<blocks, 256, 0, s>>>(static_cast<const float*>(d_X.p),
                                                    static_cast<__nv_bfloat16*>(d_mix.p), T);
        if (!is_tp2) {
            const Fp8RowWeight w_qkvz{static_cast<const uint8_t*>(d_qkvz1_c.p),
                                      static_cast<const __nv_bfloat16*>(d_qkvz1_s.p),
                                      gdn_dims::kQkvzLd, H};
            const Bf16Weight w_ab{static_cast<const __nv_bfloat16*>(d_ab1.p), gdn_dims::kAbLd, H};
            const Bf16Weight w_o{static_cast<const __nv_bfloat16*>(d_out1.p), H,
                                 gdn_dims::kValueDim};
            linear_fp8(static_cast<const __nv_bfloat16*>(d_mix.p), T, w_qkvz,
                       linear_store_bf16(static_cast<__nv_bfloat16*>(d_qkvz_buf.p)), d_lin_ws.p,
                       d_lin_ws.bytes, s, Fp8LinearPath::A16);
            linear_bf16(static_cast<const __nv_bfloat16*>(d_mix.p), T, w_ab,
                        linear_store_f32(static_cast<float*>(d_ab_buf.p)), &cublas, d_lin_ws.p,
                        d_lin_ws.bytes, s);
            gdn_gating(static_cast<const float*>(d_ab_buf.p), static_cast<const float*>(d_alog1.p),
                       static_cast<const float*>(d_dt1.p), static_cast<float*>(d_g.p),
                       static_cast<float*>(d_beta.p), T, s, 1);
            if (is_prefill) {
                gdn_conv_prefill(static_cast<const __nv_bfloat16*>(d_qkvz_buf.p),
                                 static_cast<const float*>(d_conv1.p), nullptr,
                                 st1.gdn_conv(kCoreGdn, p, 0),
                                 static_cast<__nv_bfloat16*>(d_conv_out.p), T, s, 1);
                gdn_prefill(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                            static_cast<const float*>(d_g.p), static_cast<const float*>(d_beta.p),
                            nullptr, st1.gdn_recurrent(kCoreGdn, p, 0),
                            static_cast<__nv_bfloat16*>(d_core.p), T, d_gdn_ws.p, d_gdn_ws.bytes, s,
                            1);
            } else {
                gdn_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qkvz_buf.p),
                                        static_cast<const float*>(d_conv1.p), st1.gdn_pool(p),
                                        kCoreGdn, 1, T,
                                        static_cast<const int32_t*>(d_active_slots.p),
                                        st1.gdn_records(p),
                                        static_cast<__nv_bfloat16*>(d_conv_out.p), s);
                gdn_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                                             static_cast<const float*>(d_g.p),
                                             static_cast<const float*>(d_beta.p), st1.gdn_pool(p),
                                             kCoreGdn, 1, T,
                                             static_cast<const int32_t*>(d_active_slots.p),
                                             st1.gdn_records(p),
                                             static_cast<__nv_bfloat16*>(d_core.p), s);
            }
            gdn_out_norm(static_cast<const __nv_bfloat16*>(d_core.p),
                         static_cast<const __nv_bfloat16*>(d_qkvz_buf.p) + gdn_dims::kConvChannels,
                         gdn_dims::kQkvzLd, static_cast<const float*>(d_norm.p),
                         static_cast<__nv_bfloat16*>(d_normed.p), T, s, 1);
            linear_bf16(static_cast<const __nv_bfloat16*>(d_normed.p), T, w_o,
                        linear_gr_write(static_cast<float*>(d_X.p),
                                        static_cast<const float*>(d_inj.p)),
                        &cublas, d_lin_ws.p, d_lin_ws.bytes, s);
        } else {
            model::ModelState* sts[2] = {&st2_r0, &st2_r1};
            void* y_parts[2]          = {d_y_part0.p, d_y_part1.p};
            for (int r = 0; r < 2; ++r) {
                const Fp8RowWeight w_qkvz{static_cast<const uint8_t*>(d_qkvz2_c[r].p),
                                          static_cast<const __nv_bfloat16*>(d_qkvz2_s[r].p),
                                          gdn_dims::qkvz_ld(2), H};
                const Bf16Weight w_ab{static_cast<const __nv_bfloat16*>(d_ab2[r].p),
                                      gdn_dims::ab_ld(2), H};
                const Bf16Weight w_o{static_cast<const __nv_bfloat16*>(d_out2[r].p), H,
                                     gdn_dims::value_dim(2)};
                linear_fp8(static_cast<const __nv_bfloat16*>(d_mix.p), T, w_qkvz,
                           linear_store_bf16(static_cast<__nv_bfloat16*>(d_qkvz_buf.p)), d_lin_ws.p,
                           d_lin_ws.bytes, s, Fp8LinearPath::A16);
                linear_bf16(static_cast<const __nv_bfloat16*>(d_mix.p), T, w_ab,
                            linear_store_f32(static_cast<float*>(d_ab_buf.p)), &cublas, d_lin_ws.p,
                            d_lin_ws.bytes, s);
                gdn_gating(static_cast<const float*>(d_ab_buf.p),
                           static_cast<const float*>(d_alog2[r].p),
                           static_cast<const float*>(d_dt2[r].p), static_cast<float*>(d_g.p),
                           static_cast<float*>(d_beta.p), T, s, 2);
                if (is_prefill) {
                    gdn_conv_prefill(static_cast<const __nv_bfloat16*>(d_qkvz_buf.p),
                                     static_cast<const float*>(d_conv2[r].p), nullptr,
                                     sts[r]->gdn_conv(kCoreGdn, p, 0),
                                     static_cast<__nv_bfloat16*>(d_conv_out.p), T, s, 2);
                    gdn_prefill(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                                static_cast<const float*>(d_g.p),
                                static_cast<const float*>(d_beta.p), nullptr,
                                sts[r]->gdn_recurrent(kCoreGdn, p, 0),
                                static_cast<__nv_bfloat16*>(d_core.p), T, d_gdn_ws.p,
                                d_gdn_ws.bytes, s, 2);
                } else {
                    gdn_conv_record_batched(static_cast<const __nv_bfloat16*>(d_qkvz_buf.p),
                                            static_cast<const float*>(d_conv2[r].p),
                                            sts[r]->gdn_pool(p), kCoreGdn, 1, T,
                                            static_cast<const int32_t*>(d_active_slots.p),
                                            sts[r]->gdn_records(p),
                                            static_cast<__nv_bfloat16*>(d_conv_out.p), s);
                    gdn_recurrent_record_batched(static_cast<const __nv_bfloat16*>(d_conv_out.p),
                                                 static_cast<const float*>(d_g.p),
                                                 static_cast<const float*>(d_beta.p),
                                                 sts[r]->gdn_pool(p), kCoreGdn, 1, T,
                                                 static_cast<const int32_t*>(d_active_slots.p),
                                                 sts[r]->gdn_records(p),
                                                 static_cast<__nv_bfloat16*>(d_core.p), s);
                }
                gdn_out_norm(
                    static_cast<const __nv_bfloat16*>(d_core.p),
                    static_cast<const __nv_bfloat16*>(d_qkvz_buf.p) + gdn_dims::conv_channels(2),
                    gdn_dims::qkvz_ld(2), static_cast<const float*>(d_norm.p),
                    static_cast<__nv_bfloat16*>(d_normed.p), T, s, 2);
                linear_bf16(static_cast<const __nv_bfloat16*>(d_normed.p), T, w_o,
                            linear_store_bf16(static_cast<__nv_bfloat16*>(y_parts[r])), &cublas,
                            d_lin_ws.p, d_lin_ws.bytes, s);
            }
            sim_tp2_allreduce_gr_write_kernel<<<blocks, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(d_y_part0.p),
                static_cast<const __nv_bfloat16*>(d_y_part1.p),
                static_cast<const float*>(d_inj.p), static_cast<float*>(d_X.p), T);
        }
    };

    auto run_pipeline = [&](bool is_tp2, int32_t P, float omega, bool ref_first,
                            std::vector<float>& out_pref, std::vector<float>& out_ver) {
        if (!is_tp2) {
            st1.reset(s);
        } else {
            st2_r0.reset(s);
            st2_r1.reset(s);
        }
        auto exec_step = [&](bool is_prefill, const std::vector<float>& x_in, int32_t T,
                             std::vector<float>& out_vec) {
            const std::size_t xb = std::size_t(T) * S * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(d_X.p, x_in.data(), xb, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_anchor.p, d_X.p, xb, cudaMemcpyDeviceToDevice, s));
            run_core_gdn_step(is_tp2, is_prefill, 0, T);
            CUDA_CHECK(cudaMemcpyAsync(d_sprev.p, d_X.p, xb, cudaMemcpyDeviceToDevice, s));
            if (omega > 0.0f && ref_first && P > 2) {
                CUDA_CHECK(cudaMemcpyAsync(d_sref.p, d_X.p, xb, cudaMemcpyDeviceToDevice, s));
            }
            for (int32_t p = 1; p < P; ++p) {
                run_loop_bridge_entry(p, T);
                run_loop_mixer(p, T);
                run_core_gdn_step(is_tp2, is_prefill, p, T);
                if (p + 1 < P) {
                    CUDA_CHECK(cudaMemcpyAsync(d_sprev.p, d_X.p, xb, cudaMemcpyDeviceToDevice, s));
                }
            }
            if (omega > 0.0f) {
                const float* sref =
                    (ref_first && P > 2) ? static_cast<const float*>(d_sref.p)
                                         : static_cast<const float*>(d_sprev.p);
                loop_cd_hidden(static_cast<float*>(d_X.p), sref, omega, false, T, s);
            }
            if (!is_prefill) {
                // Fold all P core passes (mirroring BatchStepRunner::enqueue_batch_step).
                if (!is_tp2) {
                    for (int32_t p = 0; p < P; ++p) {
                        gdn_fold_batched(st1.gdn_pool(p), st1.gdn_records(p), 1, T,
                                         static_cast<const int32_t*>(d_active_slots.p),
                                         static_cast<const int32_t*>(d_commits.p), s, 0,
                                         kCoreGdn, kCoreGdn + 1);
                    }
                } else {
                    for (int32_t p = 0; p < P; ++p) {
                        gdn_fold_batched(st2_r0.gdn_pool(p), st2_r0.gdn_records(p), 1, T,
                                         static_cast<const int32_t*>(d_active_slots.p),
                                         static_cast<const int32_t*>(d_commits.p), s, 0,
                                         kCoreGdn, kCoreGdn + 1);
                        gdn_fold_batched(st2_r1.gdn_pool(p), st2_r1.gdn_records(p), 1, T,
                                         static_cast<const int32_t*>(d_active_slots.p),
                                         static_cast<const int32_t*>(d_commits.p), s, 0,
                                         kCoreGdn, kCoreGdn + 1);
                    }
                }
            }
            out_vec.resize(std::size_t(T) * S);
            CUDA_CHECK(cudaMemcpyAsync(out_vec.data(), d_X.p, xb, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
        };
        exec_step(/*is_prefill=*/true, h_x_pref, T_pref, out_pref);
        // Run two verify+fold rounds so round 2 reads the folded pass 0..P-1 states.
        std::vector<float> tmp_ver;
        exec_step(/*is_prefill=*/false, h_x_ver, T_ver, tmp_ver);
        exec_step(/*is_prefill=*/false, h_x_ver, T_ver, out_ver);
    };

    struct Case {
        int32_t P;
        float omega;
        bool ref_first;
        const char* name;
    };
    const Case cases[] = {
        {2, 0.0f, true, "T=2"},
        {3, 0.0f, true, "T=3"},
        {3, 0.15f, true, "T=3+CD(first)"},
        {3, 0.15f, false, "T=3+CD(prev)"},
    };
    for (const auto& tc : cases) {
        std::vector<float> p1, v1, p2, v2;
        run_pipeline(false, tc.P, tc.omega, tc.ref_first, p1, v1);
        run_pipeline(true, tc.P, tc.omega, tc.ref_first, p2, v2);
        float max_p = 0.0f, max_v = 0.0f;
        for (std::size_t i = 0; i < p1.size(); ++i) max_p = std::max(max_p, std::abs(p1[i] - p2[i]));
        for (std::size_t i = 0; i < v1.size(); ++i) max_v = std::max(max_v, std::abs(v1[i] - v2[i]));
        if (max_p > 5e-3f || max_v > 5e-3f) {
            std::fprintf(stderr, "FAIL TP=1 vs TP=2 parity [%s]: max_prefill=%g max_verify=%g\n",
                         tc.name, max_p, max_v);
            std::exit(1);
        }
        std::printf("  parity [%s]: max_prefill_diff=%g max_verify_fold_diff=%g\n", tc.name,
                    max_p, max_v);
    }
    std::printf("PASS test_loop_tp1_vs_tp2_parity\n");
}

}  // namespace

int main() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    test_workspace_entry(s);
    test_mixer_and_cd(s);
    test_loop_cd_omega_dev_and_graph(s);
    test_state_and_weights(s);
    test_synthetic_adapter_probe_and_load(s);
    test_state_tp2_multipass_checkpoint(s);
    test_loop_tp1_vs_tp2_parity(s);
    CUDA_CHECK(cudaStreamDestroy(s));
    return 0;
}
