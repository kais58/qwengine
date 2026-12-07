// TP=2 [6144,2048] BF16-store projection (gdn.qkvz); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N6144K2048{6144, 2048, k2048_store::kKind, k2048_store::launch_a16<6144>,
                                   k2048_store::launch_a8<6144, 32>, 256};
} // namespace qwengine::kernels::detail
