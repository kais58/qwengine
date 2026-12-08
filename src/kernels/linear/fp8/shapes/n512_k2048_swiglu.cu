// TP=2 shared-expert gate|up [512,2048] with the SwiGLU pair epilogue -> h bf16 [T][256].
#include "kernels/linear/fp8/fp8_a8_schedule.cuh"
#include "kernels/linear/fp8/fp8_launch.cuh"

namespace qwengine::kernels::detail {
namespace {
using Geometry       = Fp8Geometry<512, 2048>;
constexpr auto kKind = LinearEpilogue::SwiGlu;
// 1 row-warp x 2 rows (1 SwiGLU pair) x KSplit=2 -> 256 CTAs (64 threads, 2 phases of 512).
using Gemv = Fp8GemvSchedule<1, 2, 16, 1, Fp8CodeCache::Default, 2, 4, 2>;
using C2   = Fp8SimtSchedule<1, 2, 16, 2, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C4   = Fp8SimtSchedule<1, 2, 16, 4, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C8   = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 4, 2>;
using C16  = Fp8SimtSchedule<1, 2, 16, 8, 1, Fp8SimtActivationAccess::TokenPacked,
                             Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::TokenTilesContiguous, 2, 2>;

Fp8LaunchFn select_a16(std::int32_t tokens) {
    if (tokens == 1) return launch_fp8_gemv<Geometry, kKind, Gemv>;
    if (tokens <= 2) return launch_fp8_simt<Geometry, kKind, 2, C2>;
    if (tokens <= 4) return launch_fp8_simt<Geometry, kKind, 4, C4>;
    if (tokens <= 8) return launch_fp8_simt<Geometry, kKind, 8, C8>;
    return launch_fp8_simt<Geometry, kKind, 16, C16>;
}
void launch_a16(const Fp8Call& call) {
    constexpr auto small = launch_fp8_a16_chunks<16, select_a16, Geometry>;
#ifdef QWENGINE_GB10_SHARED_GATE_TILE
    // At 17–32 tokens, the standard tile launches just 16 CTAs on 48 SMs.
    if (call.tokens > 16 && call.tokens <= 32) {
        using Tile = Fp8A16GemmSchedule<16, 16, 128, 16, 8, 2, 4>;
        return launch_fp8_a16_gemm<Geometry, kKind, Tile>(call);
    }
#endif
    launch_fp8_a16_narrow<Geometry, kKind, small>(call);
}
} // namespace

const Fp8ShapeEntry kFp8N512K2048SwiGlu{
    512, 2048, kKind,
    launch_a16,
    launch_fp8_a8<Geometry, kKind, Fp8A8SmallTokenSchedule, 256, Fp8A8DefaultSchedule>,
    256};
} // namespace qwengine::kernels::detail
