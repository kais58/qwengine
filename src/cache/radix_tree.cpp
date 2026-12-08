#include "cache/radix_tree.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::cache {

namespace {

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint64_t hash_page_tokens(const std::array<TokenId, kPageSize>& tokens,
                                      std::uint64_t vision_hash,
                                      std::uint64_t loop_key = 0) noexcept {
    std::uint64_t h = splitmix64(vision_hash ^ 0x517cc1b727220a95ULL);
    for (int i = 0; i < kPageSize; i += 2) {
        const std::uint64_t lo = static_cast<std::uint32_t>(tokens[static_cast<std::size_t>(i)]);
        const std::uint64_t hi =
            static_cast<std::uint32_t>(tokens[static_cast<std::size_t>(i + 1)]);
        const std::uint64_t packed = lo | (hi << 32);
        h = splitmix64(h ^ packed);
    }
    if (loop_key != 0ULL) {
        h = splitmix64(h ^ splitmix64(loop_key ^ 0xa0761d6478bd642fULL));
    }
    return h;
}

inline std::uint64_t vision_hash_at(std::span<const std::uint64_t> hashes,
                                    std::size_t page_idx) noexcept {
    return hashes.empty() ? 0ULL : hashes[page_idx];
}

}  // namespace

PageKey PageKey::make(std::span<const TokenId> page_tokens, std::uint64_t vision_hash,
                      std::uint64_t loop_key) {
    if (page_tokens.size() != static_cast<std::size_t>(kPageSize)) {
        throw std::invalid_argument("PageKey::make: expected exactly kPageSize (64) tokens");
    }
    PageKey key;
    std::copy(page_tokens.begin(), page_tokens.end(), key.tokens.begin());
    key.vision_hash = vision_hash;
    key.loop_key = loop_key;
    key.hash = hash_page_tokens(key.tokens, key.vision_hash, key.loop_key);
    return key;
}

PageKey PageKey::make_with_vision_spans(
    std::span<const std::pair<TokenId, std::uint64_t>> token_image_pairs,
    std::uint64_t loop_key) {
    if (token_image_pairs.size() != static_cast<std::size_t>(kPageSize)) {
        throw std::invalid_argument(
            "PageKey::make_with_vision_spans: expected exactly kPageSize (64) pairs");
    }
    PageKey key;
    std::uint64_t vhash = 0;
    bool has_vision = false;
    for (std::size_t i = 0; i < static_cast<std::size_t>(kPageSize); ++i) {
        key.tokens[i] = token_image_pairs[i].first;
        const std::uint64_t img_hash = token_image_pairs[i].second;
        if (img_hash != 0) {
            has_vision = true;
            const std::uint64_t pos_tag = (static_cast<std::uint64_t>(i) << 32) |
                                          static_cast<std::uint32_t>(token_image_pairs[i].first);
            vhash = splitmix64(vhash ^ splitmix64(img_hash ^ pos_tag));
        }
    }
    key.vision_hash = has_vision ? (vhash == 0 ? 1ULL : vhash) : 0ULL;
    key.loop_key = loop_key;
    key.hash = hash_page_tokens(key.tokens, key.vision_hash, key.loop_key);
    return key;
}

RadixTree::RadixTree(KvBlockAllocator& kv_alloc, GdnCheckpointPool& gdn_pool,
                     DFlashTipCache* dflash_tips, std::uint32_t checkpoint_interval_tokens)
    : kv_alloc_(kv_alloc),
      gdn_pool_(gdn_pool),
      dflash_tips_(dflash_tips),
      checkpoint_interval_tokens_(checkpoint_interval_tokens) {
    if (checkpoint_interval_tokens_ == 0 || (checkpoint_interval_tokens_ % kPageSize) != 0) {
        throw std::invalid_argument(
            "RadixTree: checkpoint_interval_tokens must be a positive multiple of kPageSize (64)");
    }
    auto root = std::make_unique<RadixNode>();
    root->id = kRootNodeId;
    root->parent = kInvalidNodeId;
    root->depth_tokens = 0;
    nodes_.emplace(kRootNodeId, std::move(root));
}

RadixTree::~RadixTree() {
    for (auto& [id, node] : nodes_) {
        if (id == kRootNodeId) {
            continue;
        }
        if (dflash_tips_ != nullptr) {
            dflash_tips_->invalidate(id);
        }
        if (node->gdn_ckpt_slot >= 0) {
            gdn_pool_.free(node->gdn_ckpt_slot);
            node->gdn_ckpt_slot = -1;
        }
        kv_alloc_.decref_many(node->kv_pages);
        node->kv_pages.clear();
    }
    nodes_.clear();
}

RadixNode* RadixTree::get_node_mut(RadixNodeId node_id, const char* op) {
    const auto it = nodes_.find(node_id);
    if (it == nodes_.end()) {
        throw std::logic_error(std::string("RadixTree::") + op + ": unknown node id " +
                               std::to_string(node_id));
    }
    return it->second.get();
}

const RadixNode* RadixTree::get_node_const(RadixNodeId node_id, const char* op) const {
    const auto it = nodes_.find(node_id);
    if (it == nodes_.end()) {
        throw std::logic_error(std::string("RadixTree::") + op + ": unknown node id " +
                               std::to_string(node_id));
    }
    return it->second.get();
}

PageKey RadixTree::make_node_page_key(const RadixNode& node, std::size_t page_idx) const {
    const auto tok_span = std::span<const TokenId>(node.tokens)
                              .subspan(page_idx * static_cast<std::size_t>(kPageSize),
                                       static_cast<std::size_t>(kPageSize));
    return PageKey::make(tok_span, node.page_vision_hashes[page_idx], node.loop_key);
}

void RadixTree::touch_path(RadixNodeId node_id, std::uint64_t seq) {
    RadixNodeId cur = node_id;
    while (cur != kInvalidNodeId) {
        RadixNode* node = get_node_mut(cur, "touch_path");
        node->last_access_seq = seq;
        cur = node->parent;
    }
}

void RadixTree::adjust_subtree_ckpts(RadixNodeId node_id, std::int32_t delta) {
    if (delta == 0) {
        return;
    }
    RadixNodeId cur = node_id;
    while (cur != kInvalidNodeId) {
        RadixNode* node = get_node_mut(cur, "adjust_subtree_ckpts");
        if (delta < 0 && node->subtree_ckpts < static_cast<std::uint32_t>(-delta)) {
            throw std::logic_error("RadixTree::adjust_subtree_ckpts: underflow");
        }
        node->subtree_ckpts =
            static_cast<std::uint32_t>(static_cast<std::int64_t>(node->subtree_ckpts) + delta);
        cur = node->parent;
    }
}

void RadixTree::attach_checkpoint(RadixNode* node, std::int32_t gdn_ckpt_slot) {
    if (gdn_ckpt_slot < 0) {
        return;
    }
    if (node->id == kRootNodeId) {
        gdn_pool_.free(gdn_ckpt_slot);
        return;
    }
    if (node->gdn_ckpt_slot < 0) {
        node->gdn_ckpt_slot = gdn_ckpt_slot;
        adjust_subtree_ckpts(node->id, +1);
    } else if (node->gdn_ckpt_slot != gdn_ckpt_slot) {
        // Node already has a valid GDN checkpoint; release duplicate slot to avoid leaks.
        gdn_pool_.free(gdn_ckpt_slot);
    }
}

MatchResult RadixTree::match_prefix(std::span<const TokenId> prompt_tokens,
                                    std::span<const std::uint64_t> page_vision_hashes,
                                    bool reserve_last_token, bool record_metrics,
                                    std::uint64_t loop_key) {
    const std::size_t total_pages = prompt_tokens.size() / static_cast<std::size_t>(kPageSize);
    if (!page_vision_hashes.empty() && page_vision_hashes.size() < total_pages) {
        throw std::invalid_argument(
            "RadixTree::match_prefix: page_vision_hashes smaller than full page count");
    }

    const std::size_t matchable_tokens =
        (reserve_last_token && !prompt_tokens.empty()) ? (prompt_tokens.size() - 1)
                                                       : prompt_tokens.size();
    const std::size_t matchable_pages = matchable_tokens / static_cast<std::size_t>(kPageSize);

    if (record_metrics) {
        prompt_tokens_total_ += prompt_tokens.size();
    }

    if (matchable_pages == 0) {
        return MatchResult{};
    }

    std::vector<RadixNode*> matched_nodes;
    RadixNode* best_ckpt_node = nullptr;
    std::size_t best_ckpt_index = 0;

    RadixNode* cur = get_node_mut(kRootNodeId, "match_prefix");
    std::size_t page_off = 0;

    while (page_off < matchable_pages) {
        const PageKey key = PageKey::make(
            prompt_tokens.subspan(page_off * static_cast<std::size_t>(kPageSize),
                                  static_cast<std::size_t>(kPageSize)),
            vision_hash_at(page_vision_hashes, page_off), loop_key);

        const auto it = cur->children.find(key);
        if (it == cur->children.end()) {
            break;
        }
        RadixNode* child = get_node_mut(it->second, "match_prefix");
        const std::size_t child_pages = child->num_pages();
        const std::size_t remaining = matchable_pages - page_off;
        if (remaining < child_pages) {
            // Cannot reach the end of this compressed edge, where its checkpoint resides.
            break;
        }

        // Page 0 matched via unordered_map lookup with exact PageKey equality; verify pages 1..N-1.
        bool full_edge_match = true;
        for (std::size_t p = 1; p < child_pages; ++p) {
            const PageKey expected = make_node_page_key(*child, p);
            const PageKey actual = PageKey::make(
                prompt_tokens.subspan((page_off + p) * static_cast<std::size_t>(kPageSize),
                                      static_cast<std::size_t>(kPageSize)),
                vision_hash_at(page_vision_hashes, page_off + p), loop_key);
            if (!(expected == actual)) {
                full_edge_match = false;
                break;
            }
        }
        if (!full_edge_match) {
            break;
        }

        matched_nodes.push_back(child);
        if (child->gdn_ckpt_slot >= 0) {
            best_ckpt_node = child;
            best_ckpt_index = matched_nodes.size();
        }
        cur = child;
        page_off += child_pages;
    }

    if (best_ckpt_node == nullptr) {
        return MatchResult{};
    }

    matched_nodes.resize(best_ckpt_index);
    const std::uint64_t now = ++access_clock_;

    MatchResult result;
    result.matched_tokens = best_ckpt_node->depth_tokens;
    result.gdn_ckpt_slot = best_ckpt_node->gdn_ckpt_slot;
    result.locked_node_id = best_ckpt_node->id;
    result.matched_kv_pages.reserve(best_ckpt_node->depth_tokens /
                                    static_cast<std::size_t>(kPageSize));

    RadixNode* root = get_node_mut(kRootNodeId, "match_prefix");
    root->last_access_seq = now;
    ++root->lock_ref;

    for (RadixNode* node : matched_nodes) {
        node->last_access_seq = now;
        ++node->hit_count;
        ++node->lock_ref;
        result.matched_kv_pages.insert(result.matched_kv_pages.end(), node->kv_pages.begin(),
                                       node->kv_pages.end());
    }
    ++best_ckpt_node->direct_locks;

    if (record_metrics) {
        cached_tokens_total_ += result.matched_tokens;
    }

    return result;
}

void RadixTree::record_match_metrics(std::size_t prompt_tokens,
                                     std::size_t matched_tokens) noexcept {
    prompt_tokens_total_ += prompt_tokens;
    cached_tokens_total_ += matched_tokens;
}

RadixNodeId RadixTree::insert_or_attach(RadixNodeId parent_or_root,
                                        std::span<const TokenId> new_tokens_aligned64,
                                        std::span<const std::int32_t> new_kv_pages,
                                        std::int32_t gdn_ckpt_slot,
                                        std::span<const std::uint64_t> page_vision_hashes,
                                        std::uint64_t loop_key) {
    if ((new_tokens_aligned64.size() % static_cast<std::size_t>(kPageSize)) != 0) {
        throw std::invalid_argument(
            "RadixTree::insert_or_attach: new_tokens_aligned64 must be a multiple of kPageSize");
    }
    const std::size_t num_pages =
        new_tokens_aligned64.size() / static_cast<std::size_t>(kPageSize);
    if (new_kv_pages.size() != num_pages) {
        throw std::invalid_argument(
            "RadixTree::insert_or_attach: new_kv_pages size mismatch with token pages");
    }
    if (!page_vision_hashes.empty() && page_vision_hashes.size() != num_pages) {
        throw std::invalid_argument(
            "RadixTree::insert_or_attach: page_vision_hashes size mismatch with token pages");
    }

    const RadixNodeId start_id =
        (parent_or_root == kInvalidNodeId) ? kRootNodeId : parent_or_root;
    RadixNode* cur = get_node_mut(start_id, "insert_or_attach");
    const std::uint64_t now = ++access_clock_;

    if (num_pages == 0) {
        attach_checkpoint(cur, gdn_ckpt_slot);
        touch_path(cur->id, now);
        return cur->id;
    }

    std::size_t page_off = 0;
    while (page_off < num_pages) {
        const PageKey first_key = PageKey::make(
            new_tokens_aligned64.subspan(page_off * static_cast<std::size_t>(kPageSize),
                                         static_cast<std::size_t>(kPageSize)),
            vision_hash_at(page_vision_hashes, page_off), loop_key);

        const auto child_it = cur->children.find(first_key);
        if (child_it == cur->children.end()) {
            // Extending `cur`: if `cur` was a leaf with a DFlash2 tip ring, invalidate it so
            // interior checkpoints stay ring-free (zero cross-session leak).
            if (dflash_tips_ != nullptr && cur->is_leaf() && cur->id != kRootNodeId) {
                dflash_tips_->invalidate(cur->id);
            }

            const std::size_t add_pages = num_pages - page_off;
            const std::size_t add_tokens = add_pages * static_cast<std::size_t>(kPageSize);

            auto child = std::make_unique<RadixNode>();
            const RadixNodeId child_id = next_node_id_++;
            child->id = child_id;
            child->parent = cur->id;
            child->loop_key = loop_key;
            child->tokens.assign(
                new_tokens_aligned64.begin() +
                    static_cast<std::ptrdiff_t>(page_off * static_cast<std::size_t>(kPageSize)),
                new_tokens_aligned64.end());
            child->page_vision_hashes.reserve(add_pages);
            for (std::size_t p = page_off; p < num_pages; ++p) {
                child->page_vision_hashes.push_back(vision_hash_at(page_vision_hashes, p));
            }
            child->kv_pages.assign(new_kv_pages.begin() + static_cast<std::ptrdiff_t>(page_off),
                                   new_kv_pages.end());
            kv_alloc_.incref_many(child->kv_pages);
            child->depth_tokens = cur->depth_tokens + static_cast<std::uint32_t>(add_tokens);
            child->last_access_seq = now;

            RadixNode* child_ptr = child.get();
            nodes_.emplace(child_id, std::move(child));
            cur->children.emplace(first_key, child_id);

            attach_checkpoint(child_ptr, gdn_ckpt_slot);
            touch_path(child_id, now);
            return child_id;
        }

        RadixNode* child = get_node_mut(child_it->second, "insert_or_attach");
        const std::size_t child_pages = child->num_pages();
        const std::size_t remaining = num_pages - page_off;
        const std::size_t max_cmp = std::min(child_pages, remaining);

        std::size_t common_pages = 1;  // Page 0 already matched via map lookup.
        while (common_pages < max_cmp) {
            const PageKey child_k = make_node_page_key(*child, common_pages);
            const PageKey new_k = PageKey::make(
                new_tokens_aligned64.subspan((page_off + common_pages) *
                                                 static_cast<std::size_t>(kPageSize),
                                             static_cast<std::size_t>(kPageSize)),
                vision_hash_at(page_vision_hashes, page_off + common_pages), loop_key);
            if (!(child_k == new_k)) {
                break;
            }
            ++common_pages;
        }

        if (common_pages == child_pages) {
            // Matched the entire child edge.
            cur = child;
            page_off += child_pages;
            if (page_off == num_pages) {
                attach_checkpoint(cur, gdn_ckpt_slot);
                touch_path(cur->id, now);
                return cur->id;
            }
            continue;
        }

        // Mid-edge divergence: split `child` into `split` (prefix) -> `child` (suffix).
        const std::size_t split_tokens = common_pages * static_cast<std::size_t>(kPageSize);
        auto split = std::make_unique<RadixNode>();
        const RadixNodeId split_id = next_node_id_++;
        split->id = split_id;
        split->parent = cur->id;
        split->loop_key = child->loop_key;
        split->tokens.assign(child->tokens.begin(),
                             child->tokens.begin() + static_cast<std::ptrdiff_t>(split_tokens));
        split->page_vision_hashes.assign(
            child->page_vision_hashes.begin(),
            child->page_vision_hashes.begin() + static_cast<std::ptrdiff_t>(common_pages));
        // Transfer KV page ownership from `child` prefix to `split` (no refcount change).
        split->kv_pages.assign(child->kv_pages.begin(),
                               child->kv_pages.begin() + static_cast<std::ptrdiff_t>(common_pages));
        split->gdn_ckpt_slot = -1;  // Original checkpoint belongs at the end of `child`.
        // Preserve lock & checkpoint subtree invariants across the newly inserted interior node.
        split->lock_ref = child->lock_ref;
        split->direct_locks = 0;
        split->subtree_ckpts = child->subtree_ckpts;
        split->last_access_seq = std::max(child->last_access_seq, now);
        split->hit_count = child->hit_count;
        split->depth_tokens = cur->depth_tokens + static_cast<std::uint32_t>(split_tokens);

        // Trim `child` to its remaining suffix.
        child->tokens.erase(child->tokens.begin(),
                            child->tokens.begin() + static_cast<std::ptrdiff_t>(split_tokens));
        child->page_vision_hashes.erase(
            child->page_vision_hashes.begin(),
            child->page_vision_hashes.begin() + static_cast<std::ptrdiff_t>(common_pages));
        child->kv_pages.erase(child->kv_pages.begin(),
                              child->kv_pages.begin() + static_cast<std::ptrdiff_t>(common_pages));
        child->parent = split_id;

        const PageKey child_suffix_key = make_node_page_key(*child, 0);
        split->children.emplace(child_suffix_key, child->id);

        RadixNode* split_ptr = split.get();
        nodes_.emplace(split_id, std::move(split));
        cur->children[first_key] = split_id;

        page_off += common_pages;
        if (page_off == num_pages) {
            attach_checkpoint(split_ptr, gdn_ckpt_slot);
            touch_path(split_id, now);
            return split_id;
        }

        // Attach the diverging branch under `split`.
        const std::size_t branch_pages = num_pages - page_off;
        const std::size_t branch_tokens = branch_pages * static_cast<std::size_t>(kPageSize);
        auto branch = std::make_unique<RadixNode>();
        const RadixNodeId branch_id = next_node_id_++;
        branch->id = branch_id;
        branch->parent = split_id;
        branch->loop_key = loop_key;
        branch->tokens.assign(
            new_tokens_aligned64.begin() +
                static_cast<std::ptrdiff_t>(page_off * static_cast<std::size_t>(kPageSize)),
            new_tokens_aligned64.end());
        branch->page_vision_hashes.reserve(branch_pages);
        for (std::size_t p = page_off; p < num_pages; ++p) {
            branch->page_vision_hashes.push_back(vision_hash_at(page_vision_hashes, p));
        }
        branch->kv_pages.assign(new_kv_pages.begin() + static_cast<std::ptrdiff_t>(page_off),
                                new_kv_pages.end());
        kv_alloc_.incref_many(branch->kv_pages);
        branch->depth_tokens = split_ptr->depth_tokens + static_cast<std::uint32_t>(branch_tokens);
        branch->last_access_seq = now;

        const PageKey branch_key = make_node_page_key(*branch, 0);
        RadixNode* branch_ptr = branch.get();
        nodes_.emplace(branch_id, std::move(branch));
        split_ptr->children.emplace(branch_key, branch_id);

        attach_checkpoint(branch_ptr, gdn_ckpt_slot);
        touch_path(branch_id, now);
        return branch_id;
    }

    return cur->id;
}

void RadixTree::lock_path(RadixNodeId node_id) {
    if (node_id == kInvalidNodeId) {
        return;
    }
    RadixNode* target = get_node_mut(node_id, "lock_path");
    ++target->direct_locks;
    RadixNodeId cur = node_id;
    while (cur != kInvalidNodeId) {
        RadixNode* node = get_node_mut(cur, "lock_path");
        ++node->lock_ref;
        cur = node->parent;
    }
}

void RadixTree::unlock_path(RadixNodeId node_id) {
    if (node_id == kInvalidNodeId) {
        return;
    }
    RadixNode* target = get_node_mut(node_id, "unlock_path");
    if (target->direct_locks == 0) {
        throw std::logic_error("RadixTree::unlock_path: direct_locks underflow on node " +
                               std::to_string(node_id));
    }
    --target->direct_locks;
    RadixNodeId cur = node_id;
    while (cur != kInvalidNodeId) {
        RadixNode* node = get_node_mut(cur, "unlock_path");
        if (node->lock_ref == 0) {
            throw std::logic_error("RadixTree::unlock_path: lock_ref underflow on node " +
                                   std::to_string(cur));
        }
        --node->lock_ref;
        cur = node->parent;
    }
}

std::uint32_t RadixTree::nearest_ancestor_ckpt_depth(const RadixNode* node) const noexcept {
    RadixNodeId cur = node->parent;
    while (cur != kInvalidNodeId && cur != kRootNodeId) {
        const auto it = nodes_.find(cur);
        if (it == nodes_.end()) {
            break;
        }
        if (it->second->gdn_ckpt_slot >= 0) {
            return it->second->depth_tokens;
        }
        cur = it->second->parent;
    }
    return 0;
}

void RadixTree::erase_leaf_node(RadixNode* leaf) {
    if (leaf->id == kRootNodeId || !leaf->is_leaf() || leaf->lock_ref != 0) {
        throw std::logic_error("RadixTree::erase_leaf_node: invalid leaf state");
    }
    if (dflash_tips_ != nullptr) {
        dflash_tips_->invalidate(leaf->id);
    }
    if (leaf->gdn_ckpt_slot >= 0) {
        gdn_pool_.free(leaf->gdn_ckpt_slot);
        leaf->gdn_ckpt_slot = -1;
        adjust_subtree_ckpts(leaf->id, -1);
        ++evicted_gdn_slots_total_;
    }
    kv_alloc_.decref_many(leaf->kv_pages);
    evicted_tokens_total_ += leaf->tokens.size();

    RadixNode* parent = get_node_mut(leaf->parent, "erase_leaf_node");
    const PageKey key = make_node_page_key(*leaf, 0);
    parent->children.erase(key);
    nodes_.erase(leaf->id);
}

void RadixTree::remove_leaf_and_cascade(RadixNodeId leaf_id) {
    RadixNode* leaf = get_node_mut(leaf_id, "remove_leaf_and_cascade");
    RadixNodeId parent_id = leaf->parent;
    erase_leaf_node(leaf);

    // Cascade upward through parents that became unlocked checkpointless leaves (their KV pages
    // are now unreachable without a checkpoint at or below them).
    while (parent_id != kInvalidNodeId && parent_id != kRootNodeId) {
        RadixNode* parent = get_node_mut(parent_id, "remove_leaf_and_cascade");
        if (!parent->is_leaf() || parent->lock_ref != 0 || parent->has_checkpoint()) {
            break;
        }
        const RadixNodeId next_parent = parent->parent;
        erase_leaf_node(parent);
        parent_id = next_parent;
    }
}

std::size_t RadixTree::evict_gdn_checkpoints(std::size_t target_free) {
    std::size_t freed = 0;
    while (gdn_pool_.free_slots() < target_free) {
        RadixNode* best = nullptr;
        double best_score = -1.0;

        for (const auto& [id, uptr] : nodes_) {
            if (id == kRootNodeId) {
                continue;
            }
            RadixNode* node = uptr.get();
            if (node->lock_ref != 0 || node->gdn_ckpt_slot < 0) {
                continue;
            }
            const double age =
                static_cast<double>((access_clock_ >= node->last_access_seq)
                                        ? (access_clock_ - node->last_access_seq + 1)
                                        : 1ULL);
            double protected_recompute_tokens = 0.0;
            if (node->has_descendant_checkpoint() || !node->is_leaf()) {
                const std::uint32_t anc_depth = nearest_ancestor_ckpt_depth(node);
                protected_recompute_tokens =
                    static_cast<double>(node->depth_tokens - anc_depth);
            } else {
                protected_recompute_tokens = static_cast<double>(node->depth_tokens);
            }
            const double score = age / std::max(1.0, protected_recompute_tokens);
            if (best == nullptr || score > best_score ||
                (score == best_score &&
                 (node->last_access_seq < best->last_access_seq ||
                  (node->last_access_seq == best->last_access_seq && node->id < best->id)))) {
                best = node;
                best_score = score;
            }
        }

        if (best == nullptr) {
            break;
        }

        if (best->is_leaf()) {
            // Leaf checkpoint eviction cascades to its unshared KV pages (and any unlocked
            // checkpointless ancestor leaves).
            remove_leaf_and_cascade(best->id);
            ++freed;
        } else {
            // Interior checkpoint eviction frees ONLY the GDN checkpoint slot and preserves KV
            // pages so descendants remain reachable.
            gdn_pool_.free(best->gdn_ckpt_slot);
            best->gdn_ckpt_slot = -1;
            adjust_subtree_ckpts(best->id, -1);
            ++evicted_gdn_slots_total_;
            if (dflash_tips_ != nullptr) {
                dflash_tips_->invalidate(best->id);
            }
            ++freed;
        }
    }
    return freed;
}

std::size_t RadixTree::evict_kv_pages(std::size_t target_free) {
    const std::size_t free_before = kv_alloc_.free_pages();
    while (kv_alloc_.free_pages() < target_free) {
        RadixNode* best = nullptr;
        double best_score = -1.0;

        for (const auto& [id, uptr] : nodes_) {
            if (id == kRootNodeId) {
                continue;
            }
            RadixNode* node = uptr.get();
            if (!node->is_leaf() || node->lock_ref != 0) {
                continue;
            }
            const double age =
                static_cast<double>((access_clock_ >= node->last_access_seq)
                                        ? (access_clock_ - node->last_access_seq + 1)
                                        : 1ULL);
            const double score =
                age / std::max(1.0, static_cast<double>(node->depth_tokens));
            if (best == nullptr || score > best_score ||
                (score == best_score &&
                 (node->last_access_seq < best->last_access_seq ||
                  (node->last_access_seq == best->last_access_seq && node->id < best->id)))) {
                best = node;
                best_score = score;
            }
        }

        if (best == nullptr) {
            break;
        }
        remove_leaf_and_cascade(best->id);
    }
    return kv_alloc_.free_pages() >= free_before ? (kv_alloc_.free_pages() - free_before) : 0;
}

std::size_t RadixTree::evict_all_unlocked() {
    std::size_t removed = 0;
    while (true) {
        std::vector<RadixNodeId> unlocked_leaves;
        for (const auto& [id, uptr] : nodes_) {
            if (id != kRootNodeId && uptr->is_leaf() && uptr->lock_ref == 0) {
                unlocked_leaves.push_back(id);
            }
        }
        if (unlocked_leaves.empty()) {
            break;
        }
        for (RadixNodeId id : unlocked_leaves) {
            if (nodes_.contains(id)) {
                const std::size_t before = nodes_.size();
                remove_leaf_and_cascade(id);
                removed += (before - nodes_.size());
            }
        }
    }
    return removed;
}

const RadixNode* RadixTree::find_node(RadixNodeId node_id) const noexcept {
    const auto it = nodes_.find(node_id);
    return it == nodes_.end() ? nullptr : it->second.get();
}

bool RadixTree::all_locks_released() const noexcept {
    for (const auto& [id, uptr] : nodes_) {
        if (uptr->lock_ref != 0 || uptr->direct_locks != 0) {
            return false;
        }
    }
    return true;
}

RadixMetrics RadixTree::metrics() const noexcept {
    RadixMetrics m;
    m.cached_tokens_total = cached_tokens_total_;
    m.prompt_tokens_total = prompt_tokens_total_;
    m.evicted_tokens_total = evicted_tokens_total_;
    m.evicted_gdn_slots_total = evicted_gdn_slots_total_;
    m.used_kv_pages = kv_alloc_.used_pages();
    m.capacity_kv_pages = kv_alloc_.capacity_pages();
    m.used_gdn_slots = gdn_pool_.used_slots();
    m.capacity_gdn_slots = gdn_pool_.capacity();
    return m;
}

void RadixTree::reset_metrics() noexcept {
    cached_tokens_total_ = 0;
    prompt_tokens_total_ = 0;
    evicted_tokens_total_ = 0;
    evicted_gdn_slots_total_ = 0;
}

void RadixTree::validate_invariants() const {
    const RadixNode* root = get_node_const(kRootNodeId, "validate_invariants");
    if (root->parent != kInvalidNodeId || !root->tokens.empty() || !root->kv_pages.empty() ||
        root->gdn_ckpt_slot >= 0 || root->depth_tokens != 0) {
        throw std::logic_error("RadixTree invariant: corrupt root node");
    }

    std::size_t total_tree_ckpts = 0;
    for (const auto& [id, uptr] : nodes_) {
        const RadixNode* node = uptr.get();
        if (node->id != id) {
            throw std::logic_error("RadixTree invariant: node id mismatch");
        }
        if (id != kRootNodeId) {
            if (node->tokens.empty() ||
                (node->tokens.size() % static_cast<std::size_t>(kPageSize)) != 0) {
                throw std::logic_error("RadixTree invariant: non-root tokens not positive multiple of 64");
            }
            const std::size_t pages = node->tokens.size() / static_cast<std::size_t>(kPageSize);
            if (node->kv_pages.size() != pages || node->page_vision_hashes.size() != pages) {
                throw std::logic_error("RadixTree invariant: page vector length mismatch");
            }
            const RadixNode* parent = get_node_const(node->parent, "validate_invariants");
            if (node->depth_tokens !=
                parent->depth_tokens + static_cast<std::uint32_t>(node->tokens.size())) {
                throw std::logic_error("RadixTree invariant: depth_tokens mismatch");
            }
            const PageKey expected_key = make_node_page_key(*node, 0);
            const auto cit = parent->children.find(expected_key);
            if (cit == parent->children.end() || cit->second != id) {
                throw std::logic_error("RadixTree invariant: parent->children missing/mismatched");
            }
            for (std::int32_t page : node->kv_pages) {
                if (kv_alloc_.ref_count(page) == 0) {
                    throw std::logic_error("RadixTree invariant: node references free KV page");
                }
            }
            if (node->gdn_ckpt_slot >= 0) {
                ++total_tree_ckpts;
                if (!gdn_pool_.is_allocated(node->gdn_ckpt_slot)) {
                    throw std::logic_error("RadixTree invariant: node references free GDN slot");
                }
            }
            if (dflash_tips_ != nullptr && !node->is_leaf() && dflash_tips_->peek(id) >= 0) {
                throw std::logic_error("RadixTree invariant: interior node holds DFlash tip slot");
            }
        }

        std::uint32_t child_lock_sum = 0;
        std::uint32_t child_ckpt_sum = 0;
        for (const auto& [key, child_id] : node->children) {
            const RadixNode* child = get_node_const(child_id, "validate_invariants");
            if (child->parent != id) {
                throw std::logic_error("RadixTree invariant: child->parent mismatch");
            }
            if (!(make_node_page_key(*child, 0) == key)) {
                throw std::logic_error("RadixTree invariant: child map key mismatch");
            }
            child_lock_sum += child->lock_ref;
            child_ckpt_sum += child->subtree_ckpts;
        }
        if (node->lock_ref != node->direct_locks + child_lock_sum) {
            throw std::logic_error("RadixTree invariant: lock_ref != direct_locks + child sum");
        }
        const std::uint32_t expected_subtree_ckpts =
            child_ckpt_sum + (node->gdn_ckpt_slot >= 0 ? 1u : 0u);
        if (node->subtree_ckpts != expected_subtree_ckpts) {
            throw std::logic_error("RadixTree invariant: subtree_ckpts mismatch");
        }
    }

    if (root->subtree_ckpts != total_tree_ckpts) {
        throw std::logic_error("RadixTree invariant: root subtree_ckpts != total_tree_ckpts");
    }
}

}  // namespace qwengine::cache
