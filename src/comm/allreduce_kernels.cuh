#pragma once

#include "comm/comm_protocol.h"
#include "comm/rdma_transport.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::comm {

// TP=2 BF16 AllReduce (sum) over coherent dual-rail RDMA.
// - 100% CUDA-Graph-native (zero host callbacks, zero parameter updates across replays).
// - Zero-copy TX when partial_in == handle.tx_buf(slot).
// - Uses a single fused CTA for bytes <= kFusedSingleCtaMaxBytes (64 KiB, T <= 16 @ H=2048),
//   and a deadlock-free 2/3-kernel multi-CTA pipeline for larger prefill payloads up to 16 MiB.
// - In world_size <= 1 mode, copies partial_in -> reduced_out if pointers differ, else no-op.
void launch_tp2_allreduce_bf16(cudaStream_t stream,
                               const DeviceCommHandle& handle,
                               std::uint32_t slot,
                               const __nv_bfloat16* partial_in,
                               __nv_bfloat16* reduced_out,
                               std::size_t num_elems);

// Optional fused TP=2 BF16 AllReduce + scale + residual add:
//   reduced_out[i] = bf16(scale * (float(partial_in[i]) + float(peer_in[i]))
//                         + (residual_in ? float(residual_in[i]) : 0.0f))
// In world_size <= 1 mode, computes bf16(scale * float(partial_in[i]) + residual).
void launch_tp2_allreduce_bf16_add_scale(cudaStream_t stream,
                                         const DeviceCommHandle& handle,
                                         std::uint32_t slot,
                                         const __nv_bfloat16* partial_in,
                                         const __nv_bfloat16* residual_in,
                                         __nv_bfloat16* reduced_out,
                                         float scale,
                                         std::size_t num_elems);

// TP=2 exchange of T * K TopKPair entries via RDMA so both ranks hold local_topk and peer_topk
// in GPU memory. 100% CUDA-Graph-native. No-op when world_size <= 1 or T * K == 0.
void launch_tp2_exchange_topk(cudaStream_t stream,
                              const DeviceCommHandle& handle,
                              std::uint32_t slot,
                              const TopKPair* local_topk,
                              TopKPair* peer_topk,
                              int T,
                              int K);

// Fused TP=2 BF16 AllReduce + 4-stream GR residual write:
//   y[t, d] = float(tx[t, d]) + float(rx[t, d])
//   X[(t * 4 + s) * 2048 + d] += inj[t * 4 + s] * y[t, d]   for s in 0..3, d in [0, 2048).
// Payload is T * 2048 BF16 elements (T * 4096 bytes). Skips TX copy when partial_in == tx_buf(slot).
// Uses a single-CTA 512-thread fused kernel for T <= 16 (<= 64 KiB) and a 2/3-kernel multi-CTA
// pipeline for T > 16 (up to T = 4096). 100% CUDA-Graph-native.
void launch_tp2_allreduce_gr_write(cudaStream_t stream,
                                   const DeviceCommHandle& handle,
                                   std::uint32_t slot,
                                   const __nv_bfloat16* partial_in,
                                   const float* inj,
                                   float* X,
                                   std::int32_t T);

// Parameters for fusing the next layer's gr_norm into launch_tp2_allreduce_gr_write_norm.
struct GrNormNextParams {
    const float* hc_norm        = nullptr;  // [8192] effective (1+w)
    const __nv_bfloat16* inject = nullptr;  // [4][8192] or null (final mixer)
    __nv_bfloat16* Xn           = nullptr;  // [T][8192]
    float* inj_out              = nullptr;  // [T][4] or null when inject == null (may alias inj)
};

// Fused TP=2 BF16 AllReduce + 4-stream GR residual write + next-layer gr_norm:
// Eliminates the full DRAM re-read of FP32 X [T][4][2048] between AllReduce+GrWrite and gr_norm.
// Bit-accurate with gr_norm (rms_eps = 1e-6f, BF16-rounded Xn used for inject dot products).
// 100% CUDA-Graph-native. Supports both TP=2 and world_size <= 1.
void launch_tp2_allreduce_gr_write_norm(cudaStream_t stream,
                                        const DeviceCommHandle& handle,
                                        std::uint32_t slot,
                                        const __nv_bfloat16* partial_in,
                                        const float* inj,
                                        float* X,
                                        std::int32_t T,
                                        const GrNormNextParams& next_norm);

} // namespace qwengine::comm
