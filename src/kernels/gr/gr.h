#pragma once

// Gated-residual (hyper-connection) read side: the grouped RMSNorm of the four residual streams
// and the fused 4-row inject GEMV. The down / up projections and the residual write are FP8
// linears with the SiluQuarter / GrMix / GrWrite epilogues (kernels/linear/linear.h).
//
//   Xn[t][s*2560 + d] = bf16(X[t][s][d] * rsqrt(mean_d X[t][s][d]^2 + 1e-6) * hc_norm[s*2560 + d])
//   inj[t][s]         = 2 * sigmoid((sum_j inject[s][j] * Xn[t][j]) / 4)    (BF16-rounded Xn)
//
// Graphs: `tokens` is a host scalar baked into the launch (one CUDA graph per step width, prefill
// is eager), the same convention as the linear kernels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

// X FP32 [T][4][2560]; hc_norm FP32 [10240] (effective 1 + w multipliers); inject BF16 [4][10240]
// or null (final mixer: inj is then not written and may be null); Xn BF16 [T][10240];
// inj FP32 [T][4]. All pointers 16-byte aligned.
void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm,
             const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj, cudaStream_t stream);

// Decode/verify GR read front half (1 <= tokens <= kGrNormDownMaxTokens) in one launch: gr_norm
// (Xn, inj exactly as above) fused with the GR down projection
//   r[t][j] = bf16(silu(scale[j] * sum_k down[j][k] * Xn[t][k] / 4)),  j < 320,
// down = FP8 E4M3 codes [320][10240] plus BF16 row scales; r has leading dimension 384 and its
// columns 320..383 are not written. 40 clusters of four CTAs: CTA rank s normalizes stream s and
// reduces the stream-s slice of eight down rows; the four stream partials of each row meet in
// rank 0 over distributed shared memory. Deterministic, and each token's results are independent
// of `tokens`. Versus gr_norm + the SiluQuarter linear, only FP32 summation orders differ.
inline constexpr std::int32_t kGrNormDownMaxTokens = 16;
void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const __nv_bfloat16* inject, const std::uint8_t* down_codes,
                  const __nv_bfloat16* down_scales, __nv_bfloat16* Xn, float* inj,
                  __nv_bfloat16* r, cudaStream_t stream);

// Prefill fused GR norm + inject GEMV + block-64 dynamic E4M3 activation quantization of Xn
// (full-range max/448 scale, bit-identical to gr_norm + fp8_a8_quantize_block64). Uses streaming loads
// on FP32 X so the 64 MiB residual does not evict hot L2 state.
// xn_q_codes: E4M3FN [T][8192] (16B aligned); xn_q_scales: FP32 [128][T] (4B aligned).
void gr_norm_quant(const float* X, std::int32_t tokens, const float* hc_norm,
                   const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj,
                   std::uint8_t* xn_q_codes, float* xn_q_scales, cudaStream_t stream);

// Prefill GR down (N=256, K=8192) from prequantized block-64 E4M3 Xn -> SiluQuarter + fused
// block-64 E4M3 quantization of r (eliminating BF16 r write/read and fp8_a8_quantize launch).
// Single-read BN=256 (+SplitK=3 for T<=768): when `discard_xn_q` is true (128B-aligned xn_q_codes
// dead after this call), discards Xn_q lines from L2 after reading to eliminate dirty writebacks.
// `scratch` (256B aligned) must hold at least `gr_down_a8_scratch_bytes(tokens)` bytes for SplitK.
std::size_t gr_down_a8_scratch_bytes(std::int32_t tokens);
void gr_down_a8_quant(const std::uint8_t* xn_q_codes, const float* xn_q_scales, std::int32_t tokens,
                      const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                      std::uint8_t* r_q_codes, float* r_q_scales, void* scratch,
                      std::size_t scratch_bytes, cudaStream_t stream, bool discard_xn_q = false);

// Prefill GR up (N=8192, K=256) + GrMix from prequantized block-64 E4M3 r -> BF16 mix [T][2048].
// Uses BN=256 (64 dims = 128B L2 cache line per stream), row-fast L2 weight reuse, conflict-free
// stream-major epilogue, hardware MUFU.TANH sigmoid, coalesced 128B Xn loads & mix stores, and
// optional L2 discard of dead Xn lines.
void gr_up_mix_a8(const std::uint8_t* r_q_codes, const float* r_q_scales, std::int32_t tokens,
                  const std::uint8_t* up_codes, const __nv_bfloat16* up_scales,
                  const __nv_bfloat16* Xn, __nv_bfloat16* mix, cudaStream_t stream,
                  bool discard_xn = false);

// Full prefill GR down + up + mix from prequantized Xn_q and BF16 Xn in two tightly coupled
// launches using `scratch` (256B aligned, >= gr_read_a8_scratch_bytes(tokens) bytes).
std::size_t gr_read_a8_scratch_bytes(std::int32_t tokens);
void gr_read_a8_prequantized(const std::uint8_t* xn_q_codes, const float* xn_q_scales,
                             const __nv_bfloat16* Xn, std::int32_t tokens,
                             const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                             const std::uint8_t* up_codes, const __nv_bfloat16* up_scales,
                             __nv_bfloat16* mix, void* scratch, std::size_t scratch_bytes,
                             cudaStream_t stream, bool discard_xn_q = false,
                             bool discard_xn = false);

}  // namespace qwengine::kernels
