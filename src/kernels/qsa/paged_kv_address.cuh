// Modified for qwengine from cinference:src/ops/kernel/paged_kv_address.cuh @ 383e5db. See NOTICE.
#pragma once

// qwengine serves one sequence, so the page table is the identity: position p lives in physical
// page p >> 6 at page offset p & 63. The PageMajor plane layout [page][head][64][Leading] is kept
// so a real block table could be reintroduced by changing paged_kv_physical_page only.

#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

inline constexpr int kPagedKVPageSize  = 64;
inline constexpr int kPagedKVPageShift = 6;
inline constexpr int kPagedKVPageMask  = kPagedKVPageSize - 1;

inline constexpr int kPagedIndexerBlocksPerPage      = 16;
inline constexpr int kPagedIndexerBlocksPerPageShift = 4;
inline constexpr int kPagedIndexerBlocksPerPageMask  = kPagedIndexerBlocksPerPage - 1;

static_assert(kPagedKVPageSize == (1 << kPagedKVPageShift));
static_assert(kPagedIndexerBlocksPerPage == (1 << kPagedIndexerBlocksPerPageShift));

__device__ __forceinline__ std::int32_t paged_kv_physical_page(
    std::int32_t position, const std::int32_t* block_table = nullptr) {
    const std::int32_t logical_page = position >> kPagedKVPageShift;
    return block_table != nullptr ? block_table[logical_page] : logical_page;
}

// Each 64-token physical KV page holds 16 four-token indexer blocks: logical block `logical_block`
// lives at physical block `(block_table[logical_block >> 4] << 4) | (logical_block & 15)`.
__device__ __forceinline__ std::int32_t paged_indexer_physical_block(
    std::int32_t logical_block, const std::int32_t* block_table = nullptr) {
    if (block_table == nullptr) return logical_block;
    return (block_table[logical_block >> kPagedIndexerBlocksPerPageShift]
            << kPagedIndexerBlocksPerPageShift) |
           (logical_block & kPagedIndexerBlocksPerPageMask);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_page_head_offset(std::int32_t physical_page,
                                                                  std::int32_t head) {
    return static_cast<std::int64_t>(LeadingExtent) * kPagedKVPageSize *
           (static_cast<std::int64_t>(head) +
            static_cast<std::int64_t>(HeadExtent) * physical_page);
}

template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t
paged_kv_element_offset(std::int32_t physical_page, std::int32_t head, std::int32_t page_offset,
                        std::int32_t leading) {
    return paged_kv_page_head_offset<LeadingExtent, HeadExtent>(physical_page, head) +
           static_cast<std::int64_t>(LeadingExtent) * page_offset + leading;
}

// Offset of element `leading` of `head` at absolute `position` (identity when block_table == nullptr).
template <int LeadingExtent, int HeadExtent>
__device__ __forceinline__ std::int64_t paged_kv_position_offset(
    std::int32_t head, std::int32_t position, std::int32_t leading,
    const std::int32_t* block_table = nullptr) {
    return paged_kv_element_offset<LeadingExtent, HeadExtent>(
        paged_kv_physical_page(position, block_table), head, position & kPagedKVPageMask, leading);
}

} // namespace qwengine::kernels
