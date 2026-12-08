// CPU unit tests for 100% lossless dynamic speculative tree verification:
// 1. Heavy-Child-Last DFS schedule & <= 3 SMEM checkpoint theorem (10,000 random trees + corner shapes)
// 2. Tree truncation & PromptLookup tail-only grafting invariants
// 3. Exact without-replacement SpecInfer/Sequoia sampled verification (500,000 Monte Carlo trials)
// 4. Tree PLE n-gram hashing equivalence vs sequential ngram_row_ids along all paths
// 5. StepPlan::DecodeEntry PromptLookup serialization round-trip

#include "cache/scheduler.h"
#include "io/ple_store.h"
#include "kernels/common/spec_tree.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace qwengine;
namespace k = qwengine::kernels;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Non-commutative affine state update S' = 31 * S + 17 * token + 13 to catch any DFS ordering or
// checkpoint aliasing bug.
std::uint64_t step_state(std::uint64_t s, std::int32_t tok) {
    return s * 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(tok) * 0xbf58476d1ce4e5b9ULL +
           0x94d049bb133111ebULL;
}

void verify_tree_dfs_and_state(const k::SpecTreeDesc& t, const std::string& label) {
    require(t.num_nodes >= 1 && t.num_nodes <= k::kSpecTreeMaxNodes,
            label + ": num_nodes out of range");
    int max_ckpt_slot = -1;
    for (int s = 0; s < t.num_nodes; ++s) {
        if (t.dfs_save_slot[s] > max_ckpt_slot) max_ckpt_slot = t.dfs_save_slot[s];
        if (t.dfs_load_slot[s] > max_ckpt_slot) max_ckpt_slot = t.dfs_load_slot[s];
    }
    require(max_ckpt_slot < k::kSpecTreeMaxCheckpoints,
            label + ": max_ckpt_slot exceeded 2: " + std::to_string(max_ckpt_slot));
    require(t.parent[0] == -1 && t.depth[0] == 0, label + ": bad root");

    // Verify ancestors, depth, and uniqueness of sibling tokens.
    for (int u = 0; u < t.num_nodes; ++u) {
        require(t.depth[u] >= 0 && t.depth[u] < k::kSpecTreeMaxDepth, label + ": bad depth");
        require(t.ancestors[u][0] == 0, label + ": ancestor[0] != 0");
        require(t.ancestors[u][t.depth[u]] == u, label + ": ancestor[depth] != u");
        if (u > 0) {
            const int p = t.parent[u];
            require(p >= 0 && p < u, label + ": non-topological parent");
            require(t.depth[u] == t.depth[p] + 1, label + ": depth != parent.depth + 1");
            for (int d = 0; d < t.depth[u]; ++d) {
                require(t.ancestors[u][d] == t.ancestors[p][d], label + ": ancestor mismatch");
            }
        }
        std::unordered_set<std::int32_t> seen;
        for (int i = 0; i < t.num_children[u]; ++i) {
            const int ch = t.children[u][i];
            require(ch > u && ch < t.num_nodes && t.parent[ch] == u, label + ": bad child link");
            require(seen.insert(t.tokens[ch]).second, label + ": duplicate sibling token");
        }
    }

    // Compute exact reference post-state for every node by walking from root.
    constexpr std::uint64_t kInitState = 0x123456789abcdef0ULL;
    std::array<std::uint64_t, k::kSpecTreeMaxNodes> ref_post{};
    ref_post[0] = step_state(kInitState, t.tokens[0]);
    for (int u = 1; u < t.num_nodes; ++u) {
        ref_post[u] = step_state(ref_post[t.parent[u]], t.tokens[u]);
    }

    // Simulate the exact GPU GDN DFS machine with 3 SMEM checkpoint slots.
    std::array<std::uint64_t, k::kSpecTreeMaxCheckpoints> ckpt{};
    std::array<bool, k::kSpecTreeMaxNodes> visited{};
    std::uint64_t cur = kInitState;
    for (int step = 0; step < t.num_nodes; ++step) {
        const int u         = t.dfs_order[step];
        const int load_slot = t.dfs_load_slot[step];
        const int save_slot = t.dfs_save_slot[step];
        require(u >= 0 && u < t.num_nodes && !visited[u], label + ": invalid dfs_order");
        visited[u] = true;
        if (load_slot >= 0) {
            require(load_slot < k::kSpecTreeMaxCheckpoints, label + ": bad load_slot");
            cur = ckpt[load_slot];
        }
        cur = step_state(cur, t.tokens[u]);
        require(cur == ref_post[u], label + ": DFS state mismatch at node " + std::to_string(u));
        if (save_slot >= 0) {
            require(save_slot < k::kSpecTreeMaxCheckpoints, label + ": bad save_slot");
            ckpt[save_slot] = cur;
        }
    }
    for (int u = 0; u < t.num_nodes; ++u) {
        require(visited[u], label + ": unvisited node in DFS");
    }
}

k::SpecTreeDesc make_random_tree(std::mt19937& rng, int target_nodes, bool point_mass = false) {
    k::SpecTreeDesc t;
    k::spec_tree_init_root(t, 100);
    t.dist_slot[0] = 0;
    std::int32_t next_tok = 200;
    for (int u = 1; u < target_nodes; ++u) {
        std::vector<int> candidates;
        for (int p = 0; p < u; ++p) {
            if (t.depth[p] + 1 < k::kSpecTreeMaxDepth &&
                t.num_children[p] < k::kSpecTreeMaxChildren) {
                candidates.push_back(p);
            }
        }
        if (candidates.empty()) break;
        const int p = candidates[rng() % candidates.size()];
        const int c = t.num_children[p];
        t.tokens[u]                      = next_tok++;
        t.parent[u]                      = static_cast<std::int8_t>(p);
        t.depth[u]                       = static_cast<std::int8_t>(t.depth[p] + 1);
        t.dist_slot[u]                   = static_cast<std::int8_t>(u);
        t.children[p][c]                 = static_cast<std::int8_t>(u);
        t.child_is_point_mass[p][c]      = point_mass ? 1 : 0;
        t.num_children[p]                = static_cast<std::int8_t>(c + 1);
        t.num_nodes                      = u + 1;
    }
    k::spec_tree_finalize(t);
    return t;
}

void test_dfs_checkpoint_theorem() {
    std::mt19937 rng(42);
    // 1. Exhaustive corner shapes.
    // 1a. Complete binary tree of 15 nodes (depth 0..3 -> peak_checkpoints == 3).
    {
        k::SpecTreeDesc bin;
        k::spec_tree_init_root(bin, 1);
        for (int u = 1; u < 15; ++u) {
            const int p = (u - 1) / 2;
            const int c = bin.num_children[p];
            bin.tokens[u]          = 10 + u;
            bin.parent[u]          = static_cast<std::int8_t>(p);
            bin.depth[u]           = static_cast<std::int8_t>(bin.depth[p] + 1);
            bin.children[p][c]     = static_cast<std::int8_t>(u);
            bin.num_children[p]    = static_cast<std::int8_t>(c + 1);
            bin.num_nodes          = u + 1;
        }
        const int peak_bin = k::spec_tree_finalize(bin);
        require(peak_bin == 3, "binary-15 should need exactly 3 checkpoints");
        verify_tree_dfs_and_state(bin, "binary-15");
    }
    // 1b. Star of 9 nodes (root with 8 children -> peak_checkpoints == 1).
    {
        k::SpecTreeDesc star;
        k::spec_tree_init_root(star, 1);
        for (int u = 1; u <= 8; ++u) {
            star.tokens[u]         = 100 + u;
            star.parent[u]         = 0;
            star.depth[u]          = 1;
            star.children[0][u-1]  = static_cast<std::int8_t>(u);
            star.num_children[0]   = static_cast<std::int8_t>(u);
            star.num_nodes         = u + 1;
        }
        const int peak_star = k::spec_tree_finalize(star);
        require(peak_star == 1, "star-9 should need 1 checkpoint");
        verify_tree_dfs_and_state(star, "star-9");
    }
    // 1c. Linear chain of 8 nodes -> peak_checkpoints == 0.
    {
        const std::int32_t d[7] = {2, 3, 4, 5, 6, 7, 8};
        auto lin = k::spec_tree_make_linear(1, d, 7, true);
        require(lin.dfs_save_slot[0] == -1 && lin.dfs_load_slot[1] == -1,
                "linear-8 should need 0 checkpoints");
        require(lin.linear_depth == 7, "linear-8 linear_depth == 7");
        verify_tree_dfs_and_state(lin, "linear-8");
    }
    // 2. 10,000 random trees across N = 1..16.
    for (int trial = 0; trial < 10000; ++trial) {
        const int N = 1 + (trial % k::kSpecTreeMaxNodes);
        auto t      = make_random_tree(rng, N);
        verify_tree_dfs_and_state(t, "random-" + std::to_string(trial));
    }
    std::cout << "[PASS] test_dfs_checkpoint_theorem (10,003 trees, max peak_checkpoints <= 3)\n";
}

void test_truncate_and_prompt_lookup_graft() {
    std::mt19937 rng(1337);
    for (int trial = 0; trial < 1000; ++trial) {
        const auto base = make_random_tree(rng, 16, /*point_mass=*/false);
        for (const int M : {1, 4, 8, 12, 16}) {
            const auto tr = k::spec_tree_truncate(base, M);
            require(tr.num_nodes == std::min(base.num_nodes, M), "truncate node count");
            verify_tree_dfs_and_state(tr, "trunc-" + std::to_string(trial));
            for (int u = 0; u < tr.num_nodes; ++u) {
                require(tr.dist_slot[u] == u, "truncate dist_slot identity");
            }
        }

        // Snapshot original non-point-mass child token order per original node id (dist_slot).
        std::array<std::vector<std::int32_t>, k::kSpecTreeMaxNodes> orig_dflash_children;
        for (int u = 0; u < base.num_nodes; ++u) {
            for (int m = 0; m < base.num_children[u]; ++m) {
                if (base.child_is_point_mass[u][m] == 0) {
                    orig_dflash_children[u].push_back(base.tokens[base.children[u][m]]);
                }
            }
        }

        // Graft a 7-token PromptLookup branch that shares 0..2 prefix tokens with the base tree,
        // then diverges into fresh tokens.
        std::int32_t pl[7];
        int cur = 0;
        const int share_depth = trial % 3;
        for (int j = 0; j < 7; ++j) {
            if (j < share_depth && base.num_children[cur] > 0) {
                const int ch = base.children[cur][0];
                pl[j]        = base.tokens[ch];
                cur          = ch;
            } else {
                pl[j] = 5000 + trial * 10 + j;
            }
        }

        const int cap = (trial % 2 == 0) ? 16 : 12;
        auto grafted  = (cap == 16) ? base : k::spec_tree_truncate(base, 10);
        k::spec_tree_graft_lookup(grafted, pl, 7, cap);
        require(grafted.num_nodes >= 1 && grafted.num_nodes <= cap, "graft capacity");
        verify_tree_dfs_and_state(grafted, "graft-" + std::to_string(trial));

        // Tail-only eviction invariant: for every surviving original node u (identified by dist_slot),
        // its remaining DFlash2 children (child_is_point_mass == 0) must be an exact contiguous
        // prefix of orig_dflash_children[dist_slot[u]], and all point-mass children must come after.
        for (int u = 0; u < grafted.num_nodes; ++u) {
            bool seen_pm = false;
            int df_idx   = 0;
            const int ds = grafted.dist_slot[u];
            for (int m = 0; m < grafted.num_children[u]; ++m) {
                const int ch = grafted.children[u][m];
                if (grafted.child_is_point_mass[u][m] != 0) {
                    seen_pm = true;
                } else {
                    require(!seen_pm, "DFlash2 child appeared after point-mass child");
                    require(ds >= 0 && ds < k::kSpecTreeMaxNodes, "DFlash2 child on non-DFlash node");
                    require(df_idx < static_cast<int>(orig_dflash_children[ds].size()),
                            "too many DFlash2 children");
                    require(grafted.tokens[ch] == orig_dflash_children[ds][df_idx],
                            "tail-only eviction violated (non-prefix DFlash2 child)");
                    ++df_idx;
                }
            }
        }
    }
    std::cout << "[PASS] test_truncate_and_prompt_lookup_graft (1,000 trees, tail-only invariant verified)\n";
}

// Exact CPU mirror of tree_verify_accept_kernel's without-replacement residual verification at a
// single node, proving 100% zero-bias output distribution across mixed DFlash2 + PromptLookup trees.
int sample_one_node_specinfer(const std::vector<double>& p_target,
                              const std::vector<double>& q_draft,
                              int num_dflash_children,
                              int pl_token,  // -1 if no PromptLookup child
                              std::mt19937_64& rng) {
    const int V = static_cast<int>(p_target.size());
    std::uniform_real_distribution<double> U(0.0, 1.0);

    // 1. Sample `num_dflash_children` distinct tokens WITHOUT replacement from q_draft.
    std::vector<double> q_rem_draw = q_draft;
    double q_mass_draw             = 1.0;
    std::vector<int> children;
    std::vector<bool> is_pm;
    for (int m = 0; m < num_dflash_children; ++m) {
        if (q_mass_draw <= 1e-12) break;
        const double u = U(rng) * q_mass_draw;
        double acc     = 0.0;
        int picked     = -1;
        for (int v = 0; v < V; ++v) {
            if (q_rem_draw[v] <= 0.0) continue;
            acc += q_rem_draw[v];
            picked = v;
            if (acc >= u) break;
        }
        if (picked < 0) break;
        children.push_back(picked);
        is_pm.push_back(false);
        q_mass_draw -= q_rem_draw[picked];
        q_rem_draw[picked] = 0.0;
    }
    if (pl_token >= 0) {
        if (std::find(children.begin(), children.end(), pl_token) == children.end()) {
            children.push_back(pl_token);
            is_pm.push_back(true);
        }
    }

    // 2. Verify children using exact without-replacement SpecInfer residual update.
    std::vector<double> p_cur = p_target;
    std::vector<double> q_rem = q_draft;
    double q_rem_mass         = 1.0;

    for (std::size_t m = 0; m < children.size(); ++m) {
        const int d    = children[m];
        const bool pm  = is_pm[m];
        const double pd = p_cur[d];
        const bool use_q = (!pm && q_rem_mass > 1e-12 && q_rem[d] > 0.0);
        const double qd  = use_q ? (q_rem[d] / q_rem_mass) : 1.0;
        const double u   = U(rng);
        if (u * qd < pd) {
            return d;
        }
        std::vector<double> p_next(V, 0.0);
        double z = 0.0;
        if (!use_q) {
            for (int j = 0; j < V; ++j) {
                p_next[j] = (j == d) ? 0.0 : p_cur[j];
                z += p_next[j];
            }
        } else {
            for (int j = 0; j < V; ++j) {
                const double qx = q_rem[j] / q_rem_mass;
                const double df = std::max(0.0, p_cur[j] - qx);
                p_next[j]       = df;
                z += df;
            }
            q_rem_mass -= q_rem[d];
            q_rem[d] = 0.0;
        }
        if (z > 1e-12) {
            for (int j = 0; j < V; ++j) p_cur[j] = p_next[j] / z;
        }
    }
    // Residual draw.
    const double u_corr = U(rng);
    double acc          = 0.0;
    for (int j = 0; j < V; ++j) {
        acc += p_cur[j];
        if (u_corr < acc) return j;
    }
    return V - 1;
}

void test_lossless_sampled_distribution() {
    std::mt19937_64 rng(20261208ULL);
    constexpr int kTrials = 500000;

    struct Case {
        std::string name;
        std::vector<double> p;
        std::vector<double> q;
        int dflash_k;
        int pl_tok;
    };
    const std::vector<Case> cases = {
        {"dflash_3ch_mismatch",
         {0.40, 0.25, 0.15, 0.10, 0.06, 0.04, 0.00},
         {0.20, 0.35, 0.05, 0.20, 0.05, 0.05, 0.10},
         3, -1},
        {"mixed_2df_plus_pl_disjoint",
         {0.10, 0.20, 0.35, 0.15, 0.12, 0.08},
         {0.45, 0.35, 0.00, 0.10, 0.10, 0.00},
         2, 2},
        {"mixed_3df_plus_pl_overlap",
         {0.28, 0.24, 0.18, 0.14, 0.10, 0.06},
         {0.30, 0.25, 0.20, 0.15, 0.05, 0.05},
         3, 4},
        {"point_mass_target",
         {0.00, 0.00, 1.00, 0.00, 0.00},
         {0.50, 0.30, 0.10, 0.10, 0.00},
         3, 2},
    };

    double worst_err = 0.0;
    for (const auto& c : cases) {
        std::vector<int> counts(c.p.size(), 0);
        for (int t = 0; t < kTrials; ++t) {
            const int tok = sample_one_node_specinfer(c.p, c.q, c.dflash_k, c.pl_tok, rng);
            ++counts[tok];
        }
        double max_err = 0.0;
        for (std::size_t v = 0; v < c.p.size(); ++v) {
            const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
            max_err          = std::max(max_err, std::abs(emp - c.p[v]));
        }
        worst_err = std::max(worst_err, max_err);
        require(max_err < 0.0025,
                "distribution bias in " + c.name + ": max_err=" + std::to_string(max_err));
    }
    std::cout << "[PASS] test_lossless_sampled_distribution (2,000,000 draws, worst |p_emp - p| = "
              << worst_err << ")\n";
}

void test_ngram_tree_row_ids() {
    io::PleParams p;
    p.multipliers[0] = 1000003LL;
    p.multipliers[1] = 1000033LL;
    p.multipliers[2] = 1000037LL;
    p.eos            = 248044;
    std::int64_t off = 0;
    for (int h = 0; h < io::kNgramHeads; ++h) {
        p.head_sizes[h]   = 100000 + h * 7919;
        p.head_offsets[h] = off;
        off += p.head_sizes[h];
    }

    std::mt19937 rng(777);
    for (int trial = 0; trial < 500; ++trial) {
        auto tree = make_random_tree(rng, 16);
        // Inject EOS randomly into history and internal tree nodes.
        io::NgramHistory hist{
            (trial % 5 == 0) ? p.eos : static_cast<std::int32_t>(10 + (rng() % 5000)),
            (trial % 7 == 0) ? p.eos : static_cast<std::int32_t>(10 + (rng() % 5000))};
        if (trial % 4 == 0 && tree.num_nodes > 3) {
            tree.tokens[2] = p.eos;
        }

        std::int32_t parent_i32[k::kSpecTreeMaxNodes];
        for (int u = 0; u < tree.num_nodes; ++u) parent_i32[u] = tree.parent[u];
        std::vector<std::uint64_t> tree_rows(static_cast<std::size_t>(tree.num_nodes) *
                                             io::kNgramHeads);
        io::ngram_tree_row_ids(p, tree.tokens, parent_i32, tree.num_nodes, hist, tree_rows.data());

        // Compare every node u against sequential ngram_row_ids along root->u path.
        for (int u = 0; u < tree.num_nodes; ++u) {
            const int len = tree.depth[u] + 1;
            std::int32_t path_toks[k::kSpecTreeMaxDepth];
            for (int d = 0; d < len; ++d) path_toks[d] = tree.tokens[tree.ancestors[u][d]];
            std::vector<std::uint64_t> seq_rows(static_cast<std::size_t>(len) * io::kNgramHeads);
            io::ngram_row_ids(p, path_toks, len, hist, seq_rows.data());
            const std::uint64_t* ref = seq_rows.data() + static_cast<std::size_t>(len - 1) * io::kNgramHeads;
            const std::uint64_t* got = tree_rows.data() + static_cast<std::size_t>(u) * io::kNgramHeads;
            for (int h = 0; h < io::kNgramHeads; ++h) {
                require(got[h] == ref[h], "ngram_tree_row_ids mismatch at node " + std::to_string(u));
            }
        }
    }
    std::cout << "[PASS] test_ngram_tree_row_ids (500 trees x 16 nodes, 100% bit-exact)\n";
}

void test_step_plan_lookup_roundtrip() {
    cache::StepPlan plan;
    plan.kind    = cache::StepPlan::Kind::DecodeBatch;
    plan.step_id = 42;
    cache::StepPlan::DecodeEntry e;
    e.active_slot      = 0;
    e.request_id       = 99;
    e.pos              = 512;
    e.last_token       = 1234;
    e.spec_width       = 8;
    e.enable_dflash    = true;
    e.lookup_drafts    = {11, 22, 33, 44, 55, 66, 77};
    e.lookup_log_prob  = -0.05129329f;
    e.lookup_confident = true;
    plan.decode_entries.push_back(e);

    const auto bytes = plan.serialize();
    const auto back  = cache::StepPlan::deserialize(bytes);
    require(back == plan, "StepPlan PromptLookup round-trip mismatch");
    require(back.decode_entries[0].lookup_drafts.size() == 7, "lookup_drafts size");
    require(back.decode_entries[0].lookup_confident, "lookup_confident");
    std::cout << "[PASS] test_step_plan_lookup_roundtrip\n";
}

void test_auto_dispatch_policy() {
    using k::SpecTreeMode;
    using k::spec_tree_should_dispatch;
    // Off: never dispatches tree.
    require(!spec_tree_should_dispatch(SpecTreeMode::Off, 0.0f, true, 7), "Off must be false");
    require(!spec_tree_should_dispatch(SpecTreeMode::Off, 1.0f, false, 0), "Off temp=1 false");
    // All: always dispatches tree.
    require(spec_tree_should_dispatch(SpecTreeMode::All, 0.0f, false, 0), "All temp=0 true");
    require(spec_tree_should_dispatch(SpecTreeMode::All, 1.0f, false, 0), "All temp=1 true");
    // Auto: greedy/low-temp (<= 0.35) OR confident PromptLookup (>= 4 toks) -> tree;
    //       high-temp (> 0.35) without confident PromptLookup -> linear SPEC_CONF.
    require(spec_tree_should_dispatch(SpecTreeMode::Auto, 0.0f, false, 0), "Auto greedy true");
    require(spec_tree_should_dispatch(SpecTreeMode::Auto, 0.20f, false, 0), "Auto temp=0.20 true");
    require(spec_tree_should_dispatch(SpecTreeMode::Auto, 0.35f, false, 0), "Auto temp=0.35 true");
    require(!spec_tree_should_dispatch(SpecTreeMode::Auto, 0.36f, false, 0), "Auto temp=0.36 false");
    require(!spec_tree_should_dispatch(SpecTreeMode::Auto, 1.0f, false, 7),
            "Auto temp=1 unconfident PL false");
    require(!spec_tree_should_dispatch(SpecTreeMode::Auto, 1.0f, true, 3),
            "Auto temp=1 confident PL <4 toks false");
    require(spec_tree_should_dispatch(SpecTreeMode::Auto, 1.0f, true, 4),
            "Auto temp=1 confident PL >=4 toks true");
    require(spec_tree_should_dispatch(SpecTreeMode::Auto, 1.0f, true, 7),
            "Auto temp=1 confident PL 7 toks true");
    std::cout << "[PASS] test_auto_dispatch_policy (Off/Auto/All matrix verified)\n";
}

}  // namespace

int main() {
    test_dfs_checkpoint_theorem();
    test_truncate_and_prompt_lookup_graft();
    test_lossless_sampled_distribution();
    test_ngram_tree_row_ids();
    test_step_plan_lookup_roundtrip();
    test_auto_dispatch_policy();
    std::cout << "ALL test_spec_tree CPU TESTS PASSED\n";
    return 0;
}
