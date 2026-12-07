// MTP/DFlash2 draft head [N,2048] -> FP32 logits (draft-vocabulary rows of lm_head).
// Supports both small single-stream widths (T <= 16) and batched DFlash2 (T up to 32*7 = 224+).
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
constexpr auto kKind = LinearEpilogue::StoreF32;
using Gemv     = Fp8GemvSchedule<8, 2, 8, 4, Fp8CodeCache::Default, 2, 2>;
using KSplit8  = Fp8A16KSplitSchedule<8, 8, 1>;
using KSplit16 = Fp8A16KSplitSchedule<8, 16, 1>;
using KSplit24 = Fp8A16KSplitSchedule<8, 24, 2>;
using KSplit32 = Fp8A16KSplitSchedule<4, 32, 2>;
using Tail64   = Fp8A16GemmSchedule<128, 64, 64, 64, 16, 2, 2>;
using Tail96   = Fp8A16GemmSchedule<64, 96, 64, 64, 16, 2, 2>;
using Main128  = Fp8A16GemmSchedule<64, 128, 64, 64, 16, 2, 2>;

template <std::int32_t N>
void launch_small_n(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    if (call.tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>(call);
    if (call.tokens <= 8) return launch_fp8_ksplit<Geometry, kKind, 8, KSplit8>(call);
    if (call.tokens <= 16) return launch_fp8_ksplit<Geometry, kKind, 16, KSplit16>(call);
    if (call.tokens <= 24) return launch_fp8_ksplit<Geometry, kKind, 24, KSplit24>(call);
    return launch_fp8_ksplit<Geometry, kKind, 32, KSplit32>(call);
}

template <std::int32_t N>
void launch_a16_n(const Fp8Call& call) {
    using Geometry = Fp8Geometry<N, 2048>;
    const std::int32_t tokens = call.tokens;
    if (tokens <= 32) return launch_small_n<N>(call);
    if (tokens <= Tail64::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail64>(call);
    if (tokens <= Tail96::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail96>(call);
    if (tokens <= Main128::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Main128>(call);
    const std::int32_t tail = tokens % Main128::kBlockTokens;
    if (tail == 0 || tail > Tail96::kBlockTokens) {
        return launch_fp8_a16_gemm<Geometry, kKind, Main128>(call);
    }
    Fp8Call prefix = call;
    prefix.tokens  = tokens - tail;
    launch_fp8_a16_gemm<Geometry, kKind, Main128>(prefix);

    const LinearEpilogueParams epilogue =
        offset_epilogue_tokens(*call.epilogue, prefix.tokens, Geometry::kOutputRows);
    Fp8Call rest  = call;
    rest.x        = call.x + static_cast<std::int64_t>(prefix.tokens) * Geometry::kInputRows;
    rest.tokens   = tail;
    rest.epilogue = &epilogue;
    if (tail <= 32) return launch_small_n<N>(rest);
    if (tail <= Tail64::kBlockTokens) return launch_fp8_a16_gemm<Geometry, kKind, Tail64>(rest);
    launch_fp8_a16_gemm<Geometry, kKind, Tail96>(rest);
}
} // namespace

const Fp8ShapeEntry kFp8N8192K2048Head{8192, 2048, kKind, launch_a16_n<8192>, nullptr, kFp8AutoNeverA8};
const Fp8ShapeEntry kFp8N16384K2048{16384, 2048, kKind, launch_a16_n<16384>, nullptr, kFp8AutoNeverA8};
const Fp8ShapeEntry kFp8N32768K2048{32768, 2048, kKind, launch_a16_n<32768>, nullptr, kFp8AutoNeverA8};
const Fp8ShapeEntry kFp8N49152K2048{49152, 2048, kKind, launch_a16_n<49152>, nullptr, kFp8AutoNeverA8};
} // namespace qwengine::kernels::detail
