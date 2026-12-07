// TP=2 [4608,2048] BF16-store projection (qsa.qkv); schedules in k2048_store.cuh.
#include "kernels/linear/fp8/shapes/k2048_store.cuh"
namespace qwengine::kernels::detail {
const Fp8ShapeEntry kFp8N4608K2048{4608, 2048, k2048_store::kKind, k2048_store::launch_a16<4608>,
                                   k2048_store::launch_a8<4608, 32>, 256};
} // namespace qwengine::kernels::detail
