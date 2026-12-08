#include "text/structured_output.h"

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace qwengine::text {
namespace {

using Json        = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::size_t kMaxStackDepth       = 64;
constexpr std::size_t kMaxActiveThreads    = 128;
constexpr std::uint8_t kMaxWsBytes         = 32;
constexpr std::uint8_t kMaxIntDigits       = 22;
constexpr std::uint8_t kMaxFracDigits      = 24;
constexpr std::uint8_t kMaxExpDigits       = 3;
constexpr std::string_view kThinkClose     = "</think>";

constexpr std::uint32_t kNodeAnyJson    = 0;
constexpr std::uint32_t kNodeOpenObject = 1;
constexpr std::uint32_t kNodeAnyArray   = 2;
constexpr std::uint32_t kNodeAnyString  = 3;
constexpr std::uint32_t kNodeAnyNumber  = 4;
constexpr std::uint32_t kNodeBoolean    = 5;
constexpr std::uint32_t kNodeNull       = 6;
constexpr std::uint32_t kBuiltinNodes   = 7;

constexpr bool is_json_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

constexpr bool is_digit(unsigned char c) noexcept { return c >= '0' && c <= '9'; }

constexpr bool is_hex(unsigned char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

constexpr bool is_simple_escape(unsigned char c) noexcept {
    return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' ||
           c == 't';
}

constexpr bool is_json_post_value_byte(unsigned char c) noexcept {
    return is_json_ws(c) || c == ',' || c == '}' || c == ']';
}

inline void set_bit(std::uint32_t* mask, std::size_t id) noexcept {
    mask[id >> 5] |= (1u << (id & 31u));
}

inline void or_masks(std::uint32_t* dst, const std::uint32_t* src, std::size_t words) noexcept {
    for (std::size_t i = 0; i < words; ++i) { dst[i] |= src[i]; }
}

inline std::size_t count_mask_bits(const std::uint32_t* mask, std::size_t words) noexcept {
    std::size_t total = 0;
    for (std::size_t i = 0; i < words; ++i) { total += static_cast<std::size_t>(std::popcount(mask[i])); }
    return total;
}

// Classifies a UTF-8 lead byte; returns false if invalid or continuation byte.
bool utf8_lead_info(unsigned char b, std::uint8_t& rem, std::uint8_t& min1,
                    std::uint8_t& max1) noexcept {
    if (b >= 0xC2 && b <= 0xDF) {
        rem  = 1;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xE0) {
        rem  = 2;
        min1 = 0xA0;
        max1 = 0xBF;
        return true;
    }
    if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
        rem  = 2;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xED) {
        rem  = 2;
        min1 = 0x80;
        max1 = 0x9F;
        return true;
    }
    if (b == 0xF0) {
        rem  = 3;
        min1 = 0x90;
        max1 = 0xBF;
        return true;
    }
    if (b >= 0xF1 && b <= 0xF3) {
        rem  = 3;
        min1 = 0x80;
        max1 = 0xBF;
        return true;
    }
    if (b == 0xF4) {
        rem  = 3;
        min1 = 0x80;
        max1 = 0x8F;
        return true;
    }
    return false;
}

// -----------------------------------------------------------------------------------------------
// Integer range feasibility helpers using __int128 (zero overflow for full int64 range).

bool parse_int128(std::string_view s, __int128& out) noexcept {
    if (s.empty()) return false;
    std::size_t i = 0;
    bool neg      = false;
    if (s[0] == '-') {
        neg = true;
        i   = 1;
        if (i == s.size()) return false;
    }
    __int128 val = 0;
    for (; i < s.size(); ++i) {
        if (!is_digit(static_cast<unsigned char>(s[i]))) return false;
        val = val * 10 + (s[i] - '0');
        if (val > (__int128(1) << 100)) return false;
    }
    out = neg ? -val : val;
    return true;
}

bool int_value_in_range(std::string_view s, std::optional<std::int64_t> lo,
                        std::optional<std::int64_t> hi) noexcept {
    if (!lo && !hi) return true;
    __int128 val = 0;
    if (!parse_int128(s, val)) return false;
    if (lo && val < static_cast<__int128>(*lo)) return false;
    if (hi && val > static_cast<__int128>(*hi)) return false;
    return true;
}

// Returns true iff `prefix` (one of "-", "0", "-0", "d...", "-d...") can be extended by 0 or more
// digits (respecting RFC 8259 no-leading-zero rules) to reach an integer in [lo, hi].
bool int_prefix_can_reach(std::string_view prefix, std::optional<std::int64_t> lo,
                          std::optional<std::int64_t> hi) noexcept {
    if (!lo && !hi) return true;
    const __int128 min_v = lo ? static_cast<__int128>(*lo) : static_cast<__int128>(std::numeric_limits<std::int64_t>::min());
    const __int128 max_v = hi ? static_cast<__int128>(*hi) : static_cast<__int128>(std::numeric_limits<std::int64_t>::max());
    if (min_v > max_v) return false;

    if (prefix == "-") {
        // Can produce any integer <= 0 (RFC 8259 allows -0, which equals 0).
        return min_v <= 0;
    }
    if (prefix == "0" || prefix == "-0") {
        // Cannot append digits to leading 0; value is exactly 0.
        return min_v <= 0 && 0 <= max_v;
    }

    __int128 base = 0;
    if (!parse_int128(prefix, base)) return false;

    // Check k = 0 (terminating right now) and k >= 1 additional digits.
    const bool neg     = prefix[0] == '-';
    __int128 pow10     = 1;
    const std::size_t max_add = (prefix.size() < kMaxIntDigits) ? (kMaxIntDigits - prefix.size()) : 0;
    for (std::size_t k = 0; k <= max_add; ++k) {
        __int128 r_lo, r_hi;
        if (!neg) {
            r_lo = base * pow10;
            r_hi = r_lo + (pow10 - 1);
            if (r_lo > max_v) return false;
        } else {
            r_hi = base * pow10;
            r_lo = r_hi - (pow10 - 1);
            if (r_hi < min_v) return false;
        }
        if (r_lo <= max_v && r_hi >= min_v) return true;
        if (pow10 > (__int128(1) << 90)) break;
        pow10 *= 10;
    }
    return false;
}

// -----------------------------------------------------------------------------------------------
// Permissive string/number analyzers for VocabIndex startup classification.

enum class StrTokenOutcome : std::uint8_t {
    Invalid,
    StayNormal,   // stays in normal string state, utf8_rem == 0, never closed
    EndEscape,    // ends in Escape or UnicodeHex
    EndUtf8,      // ends with utf8_rem > 0
    CloseOnly,    // closes '"' at the very last byte
    CloseSuffix,  // closes '"' before the last byte
};

struct StrTokenAnalysis {
    StrTokenOutcome outcome = StrTokenOutcome::Invalid;
    std::uint16_t cp_len    = 0;
};

StrTokenAnalysis simulate_string_from(std::string_view bytes,
                                      StructuredOutputMatcher::Frame::StringMode mode,
                                      std::uint8_t hex_rem) noexcept {
    using Mode = StructuredOutputMatcher::Frame::StringMode;
    std::uint8_t utf8_rem = 0;
    std::uint8_t utf8_min = 0x80;
    std::uint8_t utf8_max = 0xBF;
    std::uint16_t cp      = 0;

    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const auto b = static_cast<unsigned char>(bytes[i]);
        if (b < 0x20) return {};

        if (utf8_rem > 0) {
            if (b < utf8_min || b > utf8_max) return {};
            --utf8_rem;
            utf8_min = 0x80;
            utf8_max = 0xBF;
            continue;
        }

        if (mode == Mode::Escape) {
            if (is_simple_escape(b)) {
                mode = Mode::Normal;
            } else if (b == 'u') {
                mode    = Mode::UnicodeHex;
                hex_rem = 4;
            } else {
                return {};
            }
            continue;
        }

        if (mode == Mode::UnicodeHex) {
            if (!is_hex(b)) return {};
            if (--hex_rem == 0) mode = Mode::Normal;
            continue;
        }

        // Mode::Normal, utf8_rem == 0
        if (b == '"') {
            if (i + 1 == bytes.size()) {
                return {StrTokenOutcome::CloseOnly, cp};
            }
            return {StrTokenOutcome::CloseSuffix, cp};
        }
        if (b == '\\') {
            mode = Mode::Escape;
            ++cp;
            continue;
        }
        if (b < 0x80) {
            ++cp;
            continue;
        }
        if (!utf8_lead_info(b, utf8_rem, utf8_min, utf8_max)) return {};
        ++cp;
    }

    if (utf8_rem > 0) return {StrTokenOutcome::EndUtf8, cp};
    if (mode != Mode::Normal) return {StrTokenOutcome::EndEscape, cp};
    return {StrTokenOutcome::StayNormal, cp};
}

bool number_dfa_can_consume(std::string_view bytes,
                            StructuredOutputMatcher::Frame::NumState st) noexcept {
    using NS = StructuredOutputMatcher::Frame::NumState;
    auto accepting = [](NS s) noexcept {
        return s == NS::Zero || s == NS::IntDigits || s == NS::FracDigits || s == NS::ExpDigits;
    };
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const auto c = static_cast<unsigned char>(bytes[i]);
        switch (st) {
        case NS::Start:
            if (c == '-') {
                st = NS::AfterMinus;
            } else if (c == '0') {
                st = NS::Zero;
            } else if (c >= '1' && c <= '9') {
                st = NS::IntDigits;
            } else {
                return false;
            }
            break;
        case NS::AfterMinus:
            if (c == '0') {
                st = NS::Zero;
            } else if (c >= '1' && c <= '9') {
                st = NS::IntDigits;
            } else {
                return false;
            }
            break;
        case NS::Zero:
            if (c == '.') {
                st = NS::AfterDot;
            } else if (c == 'e' || c == 'E') {
                st = NS::AfterExp;
            } else {
                return is_json_post_value_byte(c);
            }
            break;
        case NS::IntDigits:
            if (is_digit(c)) {
                // stay
            } else if (c == '.') {
                st = NS::AfterDot;
            } else if (c == 'e' || c == 'E') {
                st = NS::AfterExp;
            } else {
                return is_json_post_value_byte(c);
            }
            break;
        case NS::AfterDot:
            if (is_digit(c)) {
                st = NS::FracDigits;
            } else {
                return false;
            }
            break;
        case NS::FracDigits:
            if (is_digit(c)) {
                // stay
            } else if (c == 'e' || c == 'E') {
                st = NS::AfterExp;
            } else {
                return is_json_post_value_byte(c);
            }
            break;
        case NS::AfterExp:
            if (c == '+' || c == '-') {
                st = NS::AfterExpSign;
            } else if (is_digit(c)) {
                st = NS::ExpDigits;
            } else {
                return false;
            }
            break;
        case NS::AfterExpSign:
            if (is_digit(c)) {
                st = NS::ExpDigits;
            } else {
                return false;
            }
            break;
        case NS::ExpDigits:
            if (is_digit(c)) {
                // stay
            } else {
                return is_json_post_value_byte(c);
            }
            break;
        }
    }
    (void)accepting;
    return true;
}

bool matches_keyword_token(std::string_view tail, std::string_view kw) noexcept {
    if (tail.size() <= kw.size()) {
        return kw.starts_with(tail);
    }
    return tail.starts_with(kw) && is_json_post_value_byte(static_cast<unsigned char>(tail[kw.size()]));
}

// -----------------------------------------------------------------------------------------------
// Schema compilation helpers

std::string unescape_json_pointer_segment(std::string_view seg) {
    std::string out;
    out.reserve(seg.size());
    for (std::size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '~' && i + 1 < seg.size()) {
            if (seg[i + 1] == '1') {
                out.push_back('/');
                ++i;
                continue;
            }
            if (seg[i + 1] == '0') {
                out.push_back('~');
                ++i;
                continue;
            }
        }
        out.push_back(seg[i]);
    }
    return out;
}

const OrderedJson* resolve_json_pointer(const OrderedJson& root, std::string_view ref) {
    if (ref == "#") return &root;
    if (!ref.starts_with("#/")) return nullptr;
    const OrderedJson* cur = &root;
    std::size_t pos        = 2;
    while (pos <= ref.size()) {
        const std::size_t slash = ref.find('/', pos);
        const std::string_view raw_seg =
            (slash == std::string_view::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
        const std::string seg = unescape_json_pointer_segment(raw_seg);
        if (cur->is_object()) {
            auto it = cur->find(seg);
            if (it == cur->end()) return nullptr;
            cur = &(*it);
        } else if (cur->is_array()) {
            std::size_t idx = 0;
            try {
                idx = std::stoull(seg);
            } catch (...) {
                return nullptr;
            }
            if (idx >= cur->size()) return nullptr;
            cur = &(*cur)[idx];
        } else {
            return nullptr;
        }
        if (slash == std::string_view::npos) break;
        pos = slash + 1;
    }
    return cur;
}

bool json_matches_declared_type(const OrderedJson& v, std::string_view type_name) noexcept {
    if (type_name == "null") return v.is_null();
    if (type_name == "boolean") return v.is_boolean();
    if (type_name == "integer") {
        if (v.is_number_integer()) return true;
        if (v.is_number_float()) {
            const double d = v.get<double>();
            return std::isfinite(d) && std::trunc(d) == d;
        }
        return false;
    }
    if (type_name == "number") return v.is_number();
    if (type_name == "string") return v.is_string();
    if (type_name == "array") return v.is_array();
    if (type_name == "object") return v.is_object();
    return false;
}

std::string canonical_json_literal(const OrderedJson& v) {
    return v.dump(-1, ' ', false, OrderedJson::error_handler_t::replace);
}

std::uint32_t parse_nonneg_u32(const OrderedJson& v, const char* name) {
    if (!v.is_number_integer()) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be an integer");
    }
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument(std::string("JSON schema '") + name + "' out of range");
        }
        return static_cast<std::uint32_t>(u);
    }
    const auto s = v.get<std::int64_t>();
    if (s < 0 || s > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be nonnegative");
    }
    return static_cast<std::uint32_t>(s);
}

double parse_finite_number(const OrderedJson& v, const char* name) {
    if (!v.is_number()) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be a number");
    }
    const double d = v.get<double>();
    if (!std::isfinite(d)) {
        throw std::invalid_argument(std::string("JSON schema '") + name + "' must be finite");
    }
    return d;
}

class SchemaCompiler {
public:
    explicit SchemaCompiler(const OrderedJson& root) : root_(root) {
        nodes_.resize(kBuiltinNodes);
        nodes_[kNodeAnyJson].kind = CompiledSchema::NodeKind::AnyJson;

        nodes_[kNodeOpenObject].kind                 = CompiledSchema::NodeKind::Object;
        nodes_[kNodeOpenObject].allow_additional     = true;
        nodes_[kNodeOpenObject].additional_schema_id = kNodeAnyJson;

        nodes_[kNodeAnyArray].kind           = CompiledSchema::NodeKind::Array;
        nodes_[kNodeAnyArray].item_schema_id = kNodeAnyJson;

        nodes_[kNodeAnyString].kind = CompiledSchema::NodeKind::String;
        nodes_[kNodeAnyNumber].kind = CompiledSchema::NodeKind::Number;

        nodes_[kNodeBoolean].kind     = CompiledSchema::NodeKind::LiteralSet;
        nodes_[kNodeBoolean].literals = {"false", "true"};

        nodes_[kNodeNull].kind     = CompiledSchema::NodeKind::LiteralSet;
        nodes_[kNodeNull].literals = {"null"};
    }

    std::uint32_t compile(const OrderedJson& schema) {
        const std::uint32_t root_id = compile_node(schema, 0);
        // Verify no unguarded direct cycle (a node that reaches itself without consuming a token).
        std::vector<std::uint8_t> state(nodes_.size(), 0);  // 0=unvisited, 1=visiting, 2=done
        check_nonguarded_cycles(root_id, state);
        return root_id;
    }

    std::vector<CompiledSchema::Node> take_nodes() { return std::move(nodes_); }

private:
    std::uint32_t alloc_node() {
        const auto id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.emplace_back();
        return id;
    }

    void check_nonguarded_cycles(std::uint32_t id, std::vector<std::uint8_t>& state) const {
        if (state[id] == 2) return;
        if (state[id] == 1) {
            throw std::invalid_argument("JSON schema contains an unguarded direct $ref/anyOf cycle");
        }
        state[id] = 1;
        const auto& n = nodes_[id];
        if (n.kind == CompiledSchema::NodeKind::AnyOf) {
            for (std::uint32_t b : n.branches) check_nonguarded_cycles(b, state);
        }
        state[id] = 2;
    }

    std::uint32_t compile_node(const OrderedJson& schema, int depth) {
        if (depth > 128) {
            throw std::invalid_argument("JSON schema exceeds maximum compilation nesting depth");
        }
        if (schema.is_boolean()) {
            if (schema.get<bool>()) return kNodeAnyJson;
            throw std::invalid_argument("JSON schema 'false' is unsatisfiable");
        }
        if (!schema.is_object()) {
            throw std::invalid_argument("JSON schema must be an object or boolean");
        }

        // Handle $ref
        if (schema.contains("$ref")) {
            if (!schema.at("$ref").is_string()) {
                throw std::invalid_argument("JSON schema '$ref' must be a string");
            }
            const std::string ref = schema.at("$ref").get<std::string>();
            if (auto act_it = active_ref_container_depth_.find(ref);
                act_it != active_ref_container_depth_.end()) {
                if (act_it->second == container_depth_) {
                    throw std::invalid_argument(
                        "JSON schema contains an unguarded direct $ref cycle: " + ref);
                }
                return ref_ids_.at(ref);
            }
            if (auto it = ref_ids_.find(ref); it != ref_ids_.end()) {
                return it->second;
            }
            const OrderedJson* target = resolve_json_pointer(root_, ref);
            if (target == nullptr) {
                throw std::invalid_argument("JSON schema unresolved $ref: " + ref);
            }
            // Pre-allocate slot before recursing so mutually/self-recursive object/array schemas
            // resolve cleanly to a fixed node ID.
            const std::uint32_t slot = alloc_node();
            ref_ids_.emplace(ref, slot);
            active_ref_container_depth_.emplace(ref, container_depth_);
            const std::uint32_t compiled = compile_node(*target, depth + 1);
            active_ref_container_depth_.erase(ref);
            if (compiled == slot) {
                throw std::invalid_argument("JSON schema has unguarded direct $ref cycle: " + ref);
            }
            nodes_[slot] = nodes_[compiled];
            return slot;
        }

        // Handle allOf
        if (schema.contains("allOf")) {
            const auto& arr = schema.at("allOf");
            if (!arr.is_array() || arr.empty()) {
                throw std::invalid_argument("JSON schema 'allOf' must be a non-empty array");
            }
            if (arr.size() == 1 && !schema.contains("properties") && !schema.contains("type")) {
                return compile_node(arr[0], depth + 1);
            }
            // Merge object schemas in allOf (common in Pydantic/OpenAPI models).
            OrderedJson merged = OrderedJson::object();
            merged["type"]     = "object";
            OrderedJson props  = OrderedJson::object();
            OrderedJson req    = OrderedJson::array();
            std::unordered_set<std::string> req_set;
            bool has_add_false = false;
            for (const auto& sub_raw : arr) {
                const OrderedJson* sub = &sub_raw;
                if (sub->is_object() && sub->contains("$ref") && sub->at("$ref").is_string()) {
                    const OrderedJson* resolved =
                        resolve_json_pointer(root_, sub->at("$ref").get<std::string>());
                    if (!resolved) {
                        throw std::invalid_argument("JSON schema unresolved $ref inside allOf");
                    }
                    sub = resolved;
                }
                if (!sub->is_object()) {
                    throw std::invalid_argument("JSON schema allOf entries must be objects");
                }
                if (sub->contains("properties") && sub->at("properties").is_object()) {
                    for (const auto& [k, v] : sub->at("properties").items()) props[k] = v;
                }
                if (sub->contains("required") && sub->at("required").is_array()) {
                    for (const auto& r : sub->at("required")) {
                        if (!r.is_string()) {
                            throw std::invalid_argument("JSON schema required items must be strings");
                        }
                        if (req_set.insert(r.get<std::string>()).second) req.push_back(r);
                    }
                }
                if (sub->contains("additionalProperties") &&
                    sub->at("additionalProperties").is_boolean() &&
                    !sub->at("additionalProperties").get<bool>()) {
                    has_add_false = true;
                }
            }
            if (schema.contains("properties") && schema.at("properties").is_object()) {
                for (const auto& [k, v] : schema.at("properties").items()) props[k] = v;
            }
            if (schema.contains("required") && schema.at("required").is_array()) {
                for (const auto& r : schema.at("required")) {
                    if (!r.is_string()) {
                        throw std::invalid_argument("JSON schema required items must be strings");
                    }
                    if (req_set.insert(r.get<std::string>()).second) req.push_back(r);
                }
            }
            merged["properties"] = std::move(props);
            if (!req.empty()) merged["required"] = std::move(req);
            if (schema.contains("additionalProperties")) {
                merged["additionalProperties"] = schema.at("additionalProperties");
            } else if (has_add_false) {
                merged["additionalProperties"] = false;
            }
            return compile_object(merged, depth + 1);
        }

        // Validate optional declared type list up front so const/enum/branches check against it.
        std::vector<std::string> declared_types;
        if (schema.contains("type")) {
            const auto& tv = schema.at("type");
            auto check_type_name = [](const std::string& t) {
                if (t != "object" && t != "array" && t != "string" && t != "integer" &&
                    t != "number" && t != "boolean" && t != "null") {
                    throw std::invalid_argument("JSON schema unsupported type: " + t);
                }
            };
            if (tv.is_string()) {
                const std::string t = tv.get<std::string>();
                check_type_name(t);
                declared_types.push_back(t);
            } else if (tv.is_array()) {
                if (tv.empty()) {
                    throw std::invalid_argument("JSON schema 'type' array must not be empty");
                }
                for (const auto& item : tv) {
                    if (!item.is_string()) {
                        throw std::invalid_argument("JSON schema 'type' array entries must be strings");
                    }
                    const std::string t = item.get<std::string>();
                    check_type_name(t);
                    if (std::find(declared_types.begin(), declared_types.end(), t) ==
                        declared_types.end()) {
                        declared_types.push_back(t);
                    }
                }
            } else {
                throw std::invalid_argument("JSON schema 'type' must be a string or array of strings");
            }
        }

        auto matches_any_declared_type = [&](const OrderedJson& val) {
            if (declared_types.empty()) return true;
            for (const auto& t : declared_types) {
                if (json_matches_declared_type(val, t)) return true;
            }
            return false;
        };

        // Handle const
        if (schema.contains("const")) {
            const auto& val = schema.at("const");
            if (!matches_any_declared_type(val)) {
                throw std::invalid_argument("JSON schema 'const' value conflicts with declared 'type'");
            }
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::LiteralSet;
            nodes_[id].literals    = {canonical_json_literal(val)};
            return id;
        }

        // Handle enum
        if (schema.contains("enum")) {
            const auto& arr = schema.at("enum");
            if (!arr.is_array() || arr.empty()) {
                throw std::invalid_argument("JSON schema 'enum' must be a non-empty array");
            }
            std::vector<std::string> lits;
            lits.reserve(arr.size());
            for (const auto& item : arr) {
                if (!matches_any_declared_type(item)) continue;
                lits.push_back(canonical_json_literal(item));
            }
            if (lits.empty()) {
                throw std::invalid_argument("JSON schema 'enum' has no values matching declared 'type'");
            }
            std::sort(lits.begin(), lits.end());
            lits.erase(std::unique(lits.begin(), lits.end()), lits.end());
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::LiteralSet;
            nodes_[id].literals    = std::move(lits);
            return id;
        }

        // Handle anyOf / oneOf
        const bool has_any_of = schema.contains("anyOf");
        const bool has_one_of = schema.contains("oneOf");
        if (has_any_of || has_one_of) {
            const char* key = has_any_of ? "anyOf" : "oneOf";
            const auto& arr = schema.at(key);
            if (!arr.is_array() || arr.empty()) {
                throw std::invalid_argument(std::string("JSON schema '") + key +
                                            "' must be a non-empty array");
            }
            std::vector<std::uint32_t> branches;
            branches.reserve(arr.size());
            for (const auto& b : arr) {
                branches.push_back(compile_node(b, depth + 1));
            }
            if (branches.size() == 1) return branches[0];
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::AnyOf;
            nodes_[id].branches    = std::move(branches);
            return id;
        }

        // Handle multi-type array (e.g. ["string", "null"])
        if (declared_types.size() > 1) {
            std::vector<std::uint32_t> branches;
            branches.reserve(declared_types.size());
            for (const auto& t : declared_types) {
                branches.push_back(compile_typed(schema, t, depth + 1));
            }
            const std::uint32_t id = alloc_node();
            nodes_[id].kind        = CompiledSchema::NodeKind::AnyOf;
            nodes_[id].branches    = std::move(branches);
            return id;
        }

        if (declared_types.size() == 1) {
            return compile_typed(schema, declared_types[0], depth + 1);
        }

        // Type omitted: infer from structural keywords if present.
        if (schema.contains("properties") || schema.contains("required") ||
            schema.contains("additionalProperties") || schema.contains("minProperties") ||
            schema.contains("maxProperties")) {
            return compile_object(schema, depth + 1);
        }
        if (schema.contains("items") || schema.contains("prefixItems") ||
            schema.contains("minItems") || schema.contains("maxItems")) {
            return compile_array(schema, depth + 1);
        }
        if (schema.contains("minLength") || schema.contains("maxLength")) {
            return compile_string(schema);
        }
        if (schema.contains("minimum") || schema.contains("maximum") ||
            schema.contains("exclusiveMinimum") || schema.contains("exclusiveMaximum")) {
            return compile_number(schema, /*is_integer=*/false);
        }
        return kNodeAnyJson;
    }

    std::uint32_t compile_typed(const OrderedJson& schema, std::string_view type_name, int depth) {
        if (type_name == "object") return compile_object(schema, depth);
        if (type_name == "array") return compile_array(schema, depth);
        if (type_name == "string") return compile_string(schema);
        if (type_name == "integer") return compile_number(schema, /*is_integer=*/true);
        if (type_name == "number") return compile_number(schema, /*is_integer=*/false);
        if (type_name == "boolean") return kNodeBoolean;
        if (type_name == "null") return kNodeNull;
        throw std::invalid_argument("JSON schema unsupported type: " + std::string(type_name));
    }

    std::uint32_t compile_string(const OrderedJson& schema) {
        std::uint32_t min_len = 0;
        std::optional<std::uint32_t> max_len;
        if (schema.contains("minLength")) {
            min_len = parse_nonneg_u32(schema.at("minLength"), "minLength");
        }
        if (schema.contains("maxLength")) {
            max_len = parse_nonneg_u32(schema.at("maxLength"), "maxLength");
        }
        if (max_len && *max_len < min_len) {
            throw std::invalid_argument("JSON schema maxLength < minLength");
        }
        if (min_len == 0 && !max_len) return kNodeAnyString;
        const std::uint32_t id = alloc_node();
        nodes_[id].kind        = CompiledSchema::NodeKind::String;
        nodes_[id].min_length  = min_len;
        nodes_[id].max_length  = max_len;
        return id;
    }

    std::uint32_t compile_number(const OrderedJson& schema, bool is_integer) {
        std::optional<double> min_d, max_d;
        bool excl_min = false, excl_max = false;
        if (schema.contains("minimum")) min_d = parse_finite_number(schema.at("minimum"), "minimum");
        if (schema.contains("maximum")) max_d = parse_finite_number(schema.at("maximum"), "maximum");
        if (schema.contains("exclusiveMinimum")) {
            const double em = parse_finite_number(schema.at("exclusiveMinimum"), "exclusiveMinimum");
            if (!min_d || em >= *min_d) {
                min_d    = em;
                excl_min = true;
            }
        }
        if (schema.contains("exclusiveMaximum")) {
            const double ex = parse_finite_number(schema.at("exclusiveMaximum"), "exclusiveMaximum");
            if (!max_d || ex <= *max_d) {
                max_d    = ex;
                excl_max = true;
            }
        }
        if (min_d && max_d) {
            if (*min_d > *max_d || ((excl_min || excl_max) && *min_d >= *max_d)) {
                throw std::invalid_argument("JSON schema numeric bounds are unsatisfiable");
            }
        }

        const std::uint32_t id = alloc_node();
        if (is_integer) {
            nodes_[id].kind = CompiledSchema::NodeKind::Integer;
            if (min_d) {
                double lo = excl_min ? (std::floor(*min_d) + 1.0) : std::ceil(*min_d);
                if (lo > static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
                    throw std::invalid_argument("JSON schema integer minimum exceeds int64");
                }
                if (lo >= static_cast<double>(std::numeric_limits<std::int64_t>::min())) {
                    nodes_[id].min_int = static_cast<std::int64_t>(lo);
                }
            }
            if (max_d) {
                double hi = excl_max ? (std::ceil(*max_d) - 1.0) : std::floor(*max_d);
                if (hi < static_cast<double>(std::numeric_limits<std::int64_t>::min())) {
                    throw std::invalid_argument("JSON schema integer maximum below int64");
                }
                if (hi <= static_cast<double>(std::numeric_limits<std::int64_t>::max())) {
                    nodes_[id].max_int = static_cast<std::int64_t>(hi);
                }
            }
            if (nodes_[id].min_int && nodes_[id].max_int && *nodes_[id].min_int > *nodes_[id].max_int) {
                throw std::invalid_argument("JSON schema integer bounds contain no integers");
            }
        } else {
            nodes_[id].kind              = CompiledSchema::NodeKind::Number;
            nodes_[id].disallow_negative = min_d && (*min_d >= 0.0);
        }
        return id;
    }

    std::uint32_t compile_array(const OrderedJson& schema, int depth) {
        struct DepthGuard {
            int& d;
            explicit DepthGuard(int& v) : d(v) { ++d; }
            ~DepthGuard() { --d; }
        } guard(container_depth_);
        std::uint32_t min_items = 0;
        std::optional<std::uint32_t> max_items;
        if (schema.contains("minItems")) {
            min_items = parse_nonneg_u32(schema.at("minItems"), "minItems");
        }
        if (schema.contains("maxItems")) {
            max_items = parse_nonneg_u32(schema.at("maxItems"), "maxItems");
        }
        if (max_items && *max_items < min_items) {
            throw std::invalid_argument("JSON schema maxItems < minItems");
        }

        std::uint32_t item_id = kNodeAnyJson;
        if (schema.contains("items")) {
            const auto& items = schema.at("items");
            if (items.is_boolean()) {
                if (items.get<bool>()) {
                    item_id = kNodeAnyJson;
                } else {
                    // items: false -> no items beyond prefixItems!
                    std::uint32_t prefix_count = 0;
                    if (schema.contains("prefixItems") && schema.at("prefixItems").is_array()) {
                        prefix_count = static_cast<std::uint32_t>(schema.at("prefixItems").size());
                    }
                    if (min_items > prefix_count) {
                        throw std::invalid_argument("JSON schema items=false conflicts with minItems");
                    }
                    max_items = max_items ? std::min(*max_items, prefix_count) : prefix_count;
                }
            } else if (items.is_object()) {
                item_id = compile_node(items, depth + 1);
            } else {
                throw std::invalid_argument("JSON schema 'items' must be an object or boolean");
            }
        }

        std::vector<std::uint32_t> prefix_ids;
        if (schema.contains("prefixItems")) {
            const auto& pi = schema.at("prefixItems");
            if (!pi.is_array()) {
                throw std::invalid_argument("JSON schema 'prefixItems' must be an array");
            }
            prefix_ids.reserve(pi.size());
            for (const auto& entry : pi) {
                prefix_ids.push_back(compile_node(entry, depth + 1));
            }
        }

        const std::uint32_t id            = alloc_node();
        nodes_[id].kind                   = CompiledSchema::NodeKind::Array;
        nodes_[id].item_schema_id         = item_id;
        nodes_[id].prefix_item_schema_ids = std::move(prefix_ids);
        nodes_[id].min_items              = min_items;
        nodes_[id].max_items              = max_items;
        return id;
    }

    std::uint32_t compile_object(const OrderedJson& schema, int depth) {
        struct DepthGuard {
            int& d;
            explicit DepthGuard(int& v) : d(v) { ++d; }
            ~DepthGuard() { --d; }
        } guard(container_depth_);
        std::uint32_t min_props = 0;
        std::optional<std::uint32_t> max_props;
        if (schema.contains("minProperties")) {
            min_props = parse_nonneg_u32(schema.at("minProperties"), "minProperties");
        }
        if (schema.contains("maxProperties")) {
            max_props = parse_nonneg_u32(schema.at("maxProperties"), "maxProperties");
        }
        if (max_props && *max_props < min_props) {
            throw std::invalid_argument("JSON schema maxProperties < minProperties");
        }

        bool allow_additional       = true;
        std::uint32_t additional_id = kNodeAnyJson;
        if (schema.contains("additionalProperties")) {
            const auto& ap = schema.at("additionalProperties");
            if (ap.is_boolean()) {
                allow_additional = ap.get<bool>();
                additional_id    = kNodeAnyJson;
            } else if (ap.is_object()) {
                allow_additional = true;
                additional_id    = compile_node(ap, depth + 1);
            } else {
                throw std::invalid_argument(
                    "JSON schema 'additionalProperties' must be a boolean or object");
            }
        }

        std::unordered_set<std::string> required_set;
        std::vector<std::string> required_order;
        if (schema.contains("required")) {
            const auto& req = schema.at("required");
            if (!req.is_array()) {
                throw std::invalid_argument("JSON schema 'required' must be an array");
            }
            for (const auto& item : req) {
                if (!item.is_string()) {
                    throw std::invalid_argument("JSON schema 'required' entries must be strings");
                }
                const std::string k = item.get<std::string>();
                if (required_set.insert(k).second) required_order.push_back(k);
            }
        }

        std::vector<CompiledSchema::Property> props;
        std::unordered_set<std::string> declared_names;
        if (schema.contains("properties")) {
            const auto& ps = schema.at("properties");
            if (!ps.is_object()) {
                throw std::invalid_argument("JSON schema 'properties' must be an object");
            }
            props.reserve(ps.size());
            for (const auto& [name, prop_schema] : ps.items()) {
                CompiledSchema::Property prop;
                prop.name      = name;
                prop.json_key  = canonical_json_literal(OrderedJson(name));
                prop.schema_id = compile_node(prop_schema, depth + 1);
                prop.required  = required_set.count(name) > 0;
                declared_names.insert(name);
                props.push_back(std::move(prop));
            }
        }

        // Check required keys missing from properties.
        for (const auto& req_name : required_order) {
            if (declared_names.count(req_name) > 0) continue;
            if (!allow_additional) {
                throw std::invalid_argument("JSON schema required property '" + req_name +
                                            "' is absent from properties while "
                                            "additionalProperties=false");
            }
            CompiledSchema::Property prop;
            prop.name      = req_name;
            prop.json_key  = canonical_json_literal(OrderedJson(req_name));
            prop.schema_id = additional_id;
            prop.required  = true;
            props.push_back(std::move(prop));
        }

        if (max_props && required_order.size() > *max_props) {
            throw std::invalid_argument("JSON schema required count exceeds maxProperties");
        }
        if (!allow_additional && props.size() < min_props) {
            throw std::invalid_argument(
                "JSON schema minProperties exceeds declared properties with "
                "additionalProperties=false");
        }

        const std::uint32_t id          = alloc_node();
        nodes_[id].kind                 = CompiledSchema::NodeKind::Object;
        nodes_[id].properties           = std::move(props);
        nodes_[id].allow_additional     = allow_additional;
        nodes_[id].additional_schema_id = additional_id;
        nodes_[id].min_properties       = min_props;
        nodes_[id].max_properties       = max_props;
        return id;
    }

    const OrderedJson& root_;
    std::vector<CompiledSchema::Node> nodes_;
    std::unordered_map<std::string, std::uint32_t> ref_ids_;
    std::unordered_map<std::string, int> active_ref_container_depth_;
    int container_depth_ = 0;
};

// -----------------------------------------------------------------------------------------------
// ParserThread byte-level PDA transitions

using Frame = StructuredOutputMatcher::Frame;
using Thread = StructuredOutputMatcher::Thread;

bool frame_can_accept_eos(const Frame& f, const CompiledSchema& schema) noexcept {
    if (f.kind == Frame::Kind::RootDone) return true;
    if (f.kind == Frame::Kind::NumberBody) {
        const auto ns = static_cast<Frame::NumState>(f.sub_state);
        const bool acc = (ns == Frame::NumState::Zero || ns == Frame::NumState::IntDigits ||
                          ns == Frame::NumState::FracDigits || ns == Frame::NumState::ExpDigits);
        if (!acc) return false;
        const auto& node = schema.node(f.schema_id);
        if (node.kind == CompiledSchema::NodeKind::Integer && (node.min_int || node.max_int)) {
            return int_value_in_range(std::string_view(f.num_buf.data(), f.num_len), node.min_int,
                                      node.max_int);
        }
        return true;
    }
    if (f.kind == Frame::Kind::LiteralBody && !f.flag) {
        const auto& lits = schema.node(f.schema_id).literals;
        return f.prop_idx < f.hi_idx && f.count == lits[f.prop_idx].size();
    }
    return false;
}

bool thread_can_accept_eos(const Thread& th, const CompiledSchema& schema) noexcept {
    if (th.stack.empty()) return false;
    if (th.stack.size() == 1) return th.stack[0].kind == Frame::Kind::RootDone;
    if (th.stack.size() == 2 && th.stack[0].kind == Frame::Kind::RootDone) {
        return frame_can_accept_eos(th.stack[1], schema);
    }
    return false;
}

// Compute allowed declared property index upper bound [prop_idx .. max_pick] and whether
// closing '}' or additionalProperties are allowed at ObjectStart / ObjectAfterComma / ObjectAfterValue.
struct ObjectChoices {
    std::uint32_t first_req      = 0;
    std::uint32_t max_pick       = 0;  // exclusive! eligible declared props are [prop_idx, max_pick)
    bool can_close               = false;
    bool can_take_additional     = false;
    bool can_emit_any_prop       = false;
};

ObjectChoices object_choices(const CompiledSchema::Node& obj, std::uint32_t prop_idx,
                             std::uint32_t emitted) noexcept {
    ObjectChoices c;
    const auto n = static_cast<std::uint32_t>(obj.properties.size());
    c.first_req  = n;
    for (std::uint32_t i = prop_idx; i < n; ++i) {
        if (obj.properties[i].required) {
            c.first_req = i;
            break;
        }
    }
    const bool at_max = obj.max_properties.has_value() && emitted >= *obj.max_properties;
    c.can_close       = (c.first_req == n) && (emitted >= obj.min_properties);
    if (at_max) {
        c.max_pick            = prop_idx;
        c.can_take_additional = false;
        c.can_emit_any_prop   = false;
        return c;
    }
    const std::uint32_t still_needed =
        (emitted < obj.min_properties) ? (obj.min_properties - emitted) : 0u;
    if (!obj.allow_additional) {
        if (prop_idx >= n || (n - prop_idx) < still_needed) {
            c.max_pick = prop_idx;
        } else {
            const std::uint32_t max_by_min = (still_needed > 0) ? (n - still_needed) : (n - 1u);
            const std::uint32_t max_incl   = std::min(c.first_req, max_by_min);
            c.max_pick                     = std::min(n, max_incl + 1u);
        }
        c.can_take_additional = false;
    } else {
        // Must emit required declared properties before entering additionalProperties.
        if (c.first_req < n) {
            c.max_pick            = c.first_req + 1u;
            c.can_take_additional = false;
        } else {
            c.max_pick            = n;
            c.can_take_additional = true;
        }
    }
    c.can_emit_any_prop = (c.max_pick > prop_idx) || c.can_take_additional;
    return c;
}

void push_unique_thread(std::vector<Thread>& out, Thread th) {
    if (out.size() >= kMaxActiveThreads) return;
    for (const auto& existing : out) {
        if (existing == th) return;
    }
    out.push_back(std::move(th));
}

void step_byte_thread(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth = 0);

void step_number_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth) {
    const Frame& f        = th.stack.back();
    const auto& node      = schema.node(f.schema_id);
    const bool is_integer = (node.kind == CompiledSchema::NodeKind::Integer);
    const auto ns         = static_cast<Frame::NumState>(f.sub_state);

    auto emit_num = [&](Frame::NumState next_ns, bool append_buf) {
        Thread nt  = th;
        Frame& nf  = nt.stack.back();
        nf.sub_state = static_cast<std::uint8_t>(next_ns);
        if (append_buf) {
            if (nf.num_len >= nf.num_buf.size()) return;
            nf.num_buf[nf.num_len++] = static_cast<char>(b);
            if (is_integer && (node.min_int || node.max_int)) {
                if (!int_prefix_can_reach(std::string_view(nf.num_buf.data(), nf.num_len),
                                          node.min_int, node.max_int)) {
                    return;
                }
            }
        }
        push_unique_thread(out, std::move(nt));
    };

    auto try_terminate = [&] {
        if (!frame_can_accept_eos(f, schema)) return;
        Thread nt = th;
        nt.stack.pop_back();
        if (!nt.stack.empty()) {
            step_byte_thread(nt, b, schema, out, depth + 1);
        }
    };

    switch (ns) {
    case Frame::NumState::Start:
        if (b == '-') {
            if (!is_integer && node.disallow_negative) return;
            emit_num(Frame::NumState::AfterMinus, true);
        } else if (b == '0') {
            emit_num(Frame::NumState::Zero, true);
        } else if (b >= '1' && b <= '9') {
            emit_num(Frame::NumState::IntDigits, true);
        }
        return;
    case Frame::NumState::AfterMinus:
        if (b == '0') {
            emit_num(Frame::NumState::Zero, true);
        } else if (b >= '1' && b <= '9') {
            emit_num(Frame::NumState::IntDigits, true);
        }
        return;
    case Frame::NumState::Zero:
        if (!is_integer && b == '.') {
            Thread nt        = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterDot);
            nt.stack.back().count     = 0;
            push_unique_thread(out, std::move(nt));
        } else if (!is_integer && (b == 'e' || b == 'E')) {
            Thread nt        = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterExp);
            nt.stack.back().count     = 0;
            push_unique_thread(out, std::move(nt));
        } else {
            try_terminate();
        }
        return;
    case Frame::NumState::IntDigits:
        if (is_digit(b)) {
            if (f.num_len < kMaxIntDigits) emit_num(Frame::NumState::IntDigits, true);
        } else if (!is_integer && b == '.') {
            Thread nt        = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterDot);
            nt.stack.back().count     = 0;
            push_unique_thread(out, std::move(nt));
        } else if (!is_integer && (b == 'e' || b == 'E')) {
            Thread nt        = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterExp);
            nt.stack.back().count     = 0;
            push_unique_thread(out, std::move(nt));
        } else {
            try_terminate();
        }
        return;
    case Frame::NumState::AfterDot:
        if (is_digit(b)) {
            Thread nt                 = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::FracDigits);
            nt.stack.back().count     = 1;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case Frame::NumState::FracDigits:
        if (is_digit(b)) {
            if (f.count < kMaxFracDigits) {
                Thread nt = th;
                ++nt.stack.back().count;
                push_unique_thread(out, std::move(nt));
            }
        } else if (b == 'e' || b == 'E') {
            Thread nt                 = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterExp);
            nt.stack.back().count     = 0;
            push_unique_thread(out, std::move(nt));
        } else {
            try_terminate();
        }
        return;
    case Frame::NumState::AfterExp:
        if (b == '+' || b == '-') {
            Thread nt                 = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::AfterExpSign);
            push_unique_thread(out, std::move(nt));
        } else if (is_digit(b)) {
            Thread nt                 = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::ExpDigits);
            nt.stack.back().count     = 1;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case Frame::NumState::AfterExpSign:
        if (is_digit(b)) {
            Thread nt                 = th;
            nt.stack.back().sub_state = static_cast<std::uint8_t>(Frame::NumState::ExpDigits);
            nt.stack.back().count     = 1;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case Frame::NumState::ExpDigits:
        if (is_digit(b)) {
            if (f.count < kMaxExpDigits) {
                Thread nt = th;
                ++nt.stack.back().count;
                push_unique_thread(out, std::move(nt));
            }
        } else {
            try_terminate();
        }
        return;
    }
}

void step_literal_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                       std::vector<Thread>& out, int depth) {
    const Frame& f = th.stack.back();
    if (f.flag) {
        // Declared object property key literal (schema.node(f.schema_id).properties[f.prop_idx].json_key)
        const std::string& key = schema.node(f.schema_id).properties[f.prop_idx].json_key;
        if (f.count < key.size() && static_cast<unsigned char>(key[f.count]) == b) {
            Thread nt = th;
            ++nt.stack.back().count;
            if (nt.stack.back().count == key.size()) {
                nt.stack.pop_back();  // reveals ObjectAfterKey
            }
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    const auto& lits       = schema.node(f.schema_id).literals;
    const std::uint32_t pos = f.count;
    const std::uint32_t lo  = f.prop_idx;
    const std::uint32_t hi  = f.hi_idx;

    // 1. Check if the shortest literal in [lo, hi) already completed at `pos`: can pop and re-dispatch!
    if (lo < hi && lits[lo].size() == pos) {
        Thread nt = th;
        nt.stack.pop_back();
        if (!nt.stack.empty()) {
            step_byte_thread(nt, b, schema, out, depth + 1);
        }
    }

    // 2. Narrow [lo, hi) to literals matching `b` at index `pos`.
    std::uint32_t new_lo = hi;
    std::uint32_t new_hi = lo;
    for (std::uint32_t i = lo; i < hi; ++i) {
        if (pos < lits[i].size() && static_cast<unsigned char>(lits[i][pos]) == b) {
            if (new_lo == hi) new_lo = i;
            new_hi = i + 1;
        }
    }
    if (new_lo < new_hi) {
        Thread nt            = th;
        Frame& nf            = nt.stack.back();
        nf.prop_idx          = new_lo;
        nf.hi_idx            = new_hi;
        nf.count             = pos + 1;
        if (new_lo + 1 == new_hi && nf.count == lits[new_lo].size()) {
            nt.stack.pop_back();
        }
        push_unique_thread(out, std::move(nt));
    }
}

void step_string_byte(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out) {
    if (b < 0x20) return;  // unescaped control chars are strictly illegal in RFC 8259
    const Frame& f        = th.stack.back();
    const bool is_obj_key = f.flag;
    const auto& node      = schema.node(f.schema_id);

    const std::uint32_t min_len = is_obj_key ? 0u : node.min_length;
    const std::optional<std::uint32_t> max_len = is_obj_key ? std::optional<std::uint32_t>(512u) : node.max_length;

    // Track whether this additionalProperties key still matches any declared property in `node`.
    auto update_forbidden_key_match = [&](Frame& nf, unsigned char ch) -> bool {
        if (!is_obj_key || node.kind != CompiledSchema::NodeKind::Object || node.properties.empty()) {
            return true;
        }
        const std::size_t key_pos = nf.hi_idx;  // raw byte index inside json_key (starts at 1 after '"')
        if (nf.num_len > 0 && key_pos < nf.num_buf.size()) {
            nf.num_buf[key_pos] = static_cast<char>(ch);
        }
        nf.hi_idx = static_cast<std::uint32_t>(key_pos + 1);
        return true;
    };

    if (f.utf8_rem > 0) {
        if (b < f.utf8_min || b > f.utf8_max) return;
        Thread nt  = th;
        Frame& nf  = nt.stack.back();
        --nf.utf8_rem;
        nf.utf8_min = 0x80;
        nf.utf8_max = 0xBF;
        update_forbidden_key_match(nf, b);
        push_unique_thread(out, std::move(nt));
        return;
    }

    const auto mode = static_cast<Frame::StringMode>(f.sub_state);
    if (mode == Frame::StringMode::Escape) {
        if (is_simple_escape(b)) {
            Thread nt    = th;
            Frame& nf    = nt.stack.back();
            nf.sub_state = static_cast<std::uint8_t>(Frame::StringMode::Normal);
            update_forbidden_key_match(nf, b);
            push_unique_thread(out, std::move(nt));
        } else if (b == 'u') {
            Thread nt    = th;
            Frame& nf    = nt.stack.back();
            nf.sub_state = static_cast<std::uint8_t>(Frame::StringMode::UnicodeHex);
            nf.hex_rem   = 4;
            update_forbidden_key_match(nf, b);
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    if (mode == Frame::StringMode::UnicodeHex) {
        if (!is_hex(b)) return;
        Thread nt = th;
        Frame& nf = nt.stack.back();
        if (--nf.hex_rem == 0) {
            nf.sub_state = static_cast<std::uint8_t>(Frame::StringMode::Normal);
        }
        update_forbidden_key_match(nf, b);
        push_unique_thread(out, std::move(nt));
        return;
    }

    // StringMode::Normal, utf8_rem == 0
    if (b == '"') {
        if (f.count < min_len) return;
        // If this is an additionalProperties key on an Object that also has declared properties,
        // disallow exact collision with any declared property key (those use the typed property thread).
        if (is_obj_key && node.kind == CompiledSchema::NodeKind::Object && !node.properties.empty() &&
            f.num_len > 0 && f.hi_idx < f.num_buf.size()) {
            std::string full_key;
            full_key.reserve(f.hi_idx + 1);
            full_key.push_back('"');
            full_key.append(f.num_buf.data() + 1, f.hi_idx - 1);
            full_key.push_back('"');
            for (const auto& p : node.properties) {
                if (p.json_key == full_key) return;
            }
        }
        Thread nt = th;
        nt.stack.pop_back();
        push_unique_thread(out, std::move(nt));
        return;
    }

    if (max_len && f.count >= *max_len) return;

    if (b == '\\') {
        Thread nt    = th;
        Frame& nf    = nt.stack.back();
        nf.sub_state = static_cast<std::uint8_t>(Frame::StringMode::Escape);
        ++nf.count;
        update_forbidden_key_match(nf, b);
        push_unique_thread(out, std::move(nt));
        return;
    }

    if (b < 0x80) {
        Thread nt = th;
        Frame& nf = nt.stack.back();
        ++nf.count;
        update_forbidden_key_match(nf, b);
        push_unique_thread(out, std::move(nt));
        return;
    }

    std::uint8_t rem = 0, min1 = 0x80, max1 = 0xBF;
    if (!utf8_lead_info(b, rem, min1, max1)) return;
    Thread nt   = th;
    Frame& nf   = nt.stack.back();
    nf.utf8_rem = rem;
    nf.utf8_min = min1;
    nf.utf8_max = max1;
    ++nf.count;
    update_forbidden_key_match(nf, b);
    push_unique_thread(out, std::move(nt));
}

void step_expect_value_node(const Thread& th, std::uint32_t node_id, unsigned char b,
                            const CompiledSchema& schema, std::vector<Thread>& out, int depth) {
    if (depth > 32 || th.stack.size() > kMaxStackDepth) return;
    const auto& node = schema.node(node_id);

    switch (node.kind) {
    case CompiledSchema::NodeKind::AnyOf:
        for (std::uint32_t branch : node.branches) {
            step_expect_value_node(th, branch, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::AnyJson:
        if (b == '{') {
            if (th.stack.size() < kMaxStackDepth) {
                step_expect_value_node(th, kNodeOpenObject, b, schema, out, depth + 1);
            }
        } else if (b == '[') {
            if (th.stack.size() < kMaxStackDepth) {
                step_expect_value_node(th, kNodeAnyArray, b, schema, out, depth + 1);
            }
        } else if (b == '"') {
            step_expect_value_node(th, kNodeAnyString, b, schema, out, depth + 1);
        } else if (b == '-' || is_digit(b)) {
            step_expect_value_node(th, kNodeAnyNumber, b, schema, out, depth + 1);
        } else if (b == 't' || b == 'f') {
            step_expect_value_node(th, kNodeBoolean, b, schema, out, depth + 1);
        } else if (b == 'n') {
            step_expect_value_node(th, kNodeNull, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::Object:
        if (b == '{') {
            if (th.stack.size() >= kMaxStackDepth) return;
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::ObjectStart;
            nf.schema_id          = node_id;
            nf.prop_idx           = 0;
            nf.count              = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::Array:
        if (b == '[') {
            if (th.stack.size() >= kMaxStackDepth) return;
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::ArrayStart;
            nf.schema_id          = node_id;
            nf.count              = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::String:
        if (b == '"') {
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::StringBody;
            nf.schema_id          = node_id;
            nf.flag               = false;
            push_unique_thread(out, std::move(nt));
        }
        return;
    case CompiledSchema::NodeKind::Integer:
    case CompiledSchema::NodeKind::Number:
        if (b == '-' || is_digit(b)) {
            Thread nt             = th;
            Frame& nf             = nt.stack.back();
            nf                    = Frame{};
            nf.kind               = Frame::Kind::NumberBody;
            nf.schema_id          = node_id;
            nf.sub_state          = static_cast<std::uint8_t>(Frame::NumState::Start);
            step_number_byte(nt, b, schema, out, depth + 1);
        }
        return;
    case CompiledSchema::NodeKind::LiteralSet: {
        Thread nt             = th;
        Frame& nf             = nt.stack.back();
        nf                    = Frame{};
        nf.kind               = Frame::Kind::LiteralBody;
        nf.schema_id          = node_id;
        nf.prop_idx           = 0;
        nf.hi_idx             = static_cast<std::uint32_t>(node.literals.size());
        nf.count              = 0;
        nf.flag               = false;
        step_literal_byte(nt, b, schema, out, depth + 1);
        return;
    }
    }
}

void step_object_key_open(const Thread& th, const CompiledSchema& schema, std::vector<Thread>& out) {
    const Frame& f   = th.stack.back();
    const auto& obj  = schema.node(f.schema_id);
    const auto ch    = object_choices(obj, f.prop_idx, f.count);

    // 1. Eligible declared properties in [f.prop_idx .. ch.max_pick)
    for (std::uint32_t k = f.prop_idx; k < ch.max_pick; ++k) {
        Thread nt        = th;
        Frame& parent    = nt.stack.back();
        parent.kind      = Frame::Kind::ObjectAfterKey;
        parent.prop_idx  = k + 1;
        parent.aux_schema_id = obj.properties[k].schema_id;
        parent.count     = f.count + 1;
        parent.ws_count  = 0;

        Frame key_f{};
        key_f.kind      = Frame::Kind::LiteralBody;
        key_f.schema_id = f.schema_id;
        key_f.prop_idx  = k;
        key_f.count     = 1;  // consumed opening '"'
        key_f.flag      = true;
        nt.stack.push_back(key_f);
        push_unique_thread(out, std::move(nt));
    }

    // 2. Additional property (any JSON string not colliding with declared properties)
    if (ch.can_take_additional) {
        Thread nt            = th;
        Frame& parent        = nt.stack.back();
        parent.kind          = Frame::Kind::ObjectAfterKey;
        parent.prop_idx      = static_cast<std::uint32_t>(obj.properties.size());
        parent.aux_schema_id = obj.additional_schema_id;
        parent.count         = f.count + 1;
        parent.ws_count      = 0;

        Frame key_f{};
        key_f.kind      = Frame::Kind::StringBody;
        key_f.schema_id = f.schema_id;
        key_f.flag      = true;  // is_object_key
        key_f.hi_idx    = 1;     // raw byte offset after '"'
        key_f.num_len   = obj.properties.empty() ? 0u : 1u;
        nt.stack.push_back(key_f);
        push_unique_thread(out, std::move(nt));
    }
}

void step_byte_thread(const Thread& th, unsigned char b, const CompiledSchema& schema,
                      std::vector<Thread>& out, int depth) {
    if (th.stack.empty() || depth > 32) return;
    const Frame& f = th.stack.back();

    switch (f.kind) {
    case Frame::Kind::RootDone:
        // Allow trailing JSON whitespace ONLY within the same closing token (before advance_token
        // sets f.flag = true); after that, only EOS is allowed.
        if (!f.flag && is_json_ws(b) && f.ws_count < kMaxWsBytes) {
            Thread nt = th;
            ++nt.stack.back().ws_count;
            push_unique_thread(out, std::move(nt));
        }
        return;

    case Frame::Kind::ExpectValue:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        step_expect_value_node(th, f.schema_id, b, schema, out, depth + 1);
        return;

    case Frame::Kind::ObjectStart:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '}') {
            const auto& obj = schema.node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close) {
                Thread nt = th;
                nt.stack.pop_back();
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '"') {
            step_object_key_open(th, schema, out);
        }
        return;

    case Frame::Kind::ObjectAfterKey:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == ':') {
            Thread nt             = th;
            Frame& obj_f          = nt.stack.back();
            const std::uint32_t v = obj_f.aux_schema_id;
            obj_f.kind            = Frame::Kind::ObjectAfterValue;
            obj_f.ws_count        = 0;

            Frame val_f{};
            val_f.kind      = Frame::Kind::ExpectValue;
            val_f.schema_id = v;
            nt.stack.push_back(val_f);
            push_unique_thread(out, std::move(nt));
        }
        return;

    case Frame::Kind::ObjectAfterValue: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& obj = schema.node(f.schema_id);
        const auto ch   = object_choices(obj, f.prop_idx, f.count);
        if (b == '}' && ch.can_close) {
            Thread nt = th;
            nt.stack.pop_back();
            push_unique_thread(out, std::move(nt));
        } else if (b == ',' && ch.can_emit_any_prop) {
            Thread nt            = th;
            nt.stack.back().kind = Frame::Kind::ObjectAfterComma;
            nt.stack.back().ws_count = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    case Frame::Kind::ObjectAfterComma:
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (b == '"') {
            step_object_key_open(th, schema, out);
        }
        return;

    case Frame::Kind::ArrayStart: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        if (b == ']') {
            if (f.count >= arr.min_items) {
                Thread nt = th;
                nt.stack.pop_back();
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        if (!arr.max_items || f.count < *arr.max_items) {
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            Thread nt                = th;
            Frame& af                = nt.stack.back();
            af.kind                  = Frame::Kind::ArrayAfterItem;
            af.count                 = f.count + 1;
            af.ws_count              = 0;
            Frame val_f{};
            val_f.kind      = Frame::Kind::ExpectValue;
            val_f.schema_id = item_schema;
            nt.stack.push_back(val_f);
            step_byte_thread(nt, b, schema, out, depth + 1);
        }
        return;
    }

    case Frame::Kind::ArrayAfterItem: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        if (b == ']' && f.count >= arr.min_items) {
            Thread nt = th;
            nt.stack.pop_back();
            push_unique_thread(out, std::move(nt));
        } else if (b == ',' && (!arr.max_items || f.count < *arr.max_items)) {
            Thread nt                = th;
            nt.stack.back().kind     = Frame::Kind::ArrayAfterComma;
            nt.stack.back().ws_count = 0;
            push_unique_thread(out, std::move(nt));
        }
        return;
    }

    case Frame::Kind::ArrayAfterComma: {
        if (is_json_ws(b)) {
            if (f.ws_count < kMaxWsBytes) {
                Thread nt = th;
                ++nt.stack.back().ws_count;
                push_unique_thread(out, std::move(nt));
            }
            return;
        }
        const auto& arr = schema.node(f.schema_id);
        const std::uint32_t item_schema =
            (f.count < arr.prefix_item_schema_ids.size())
                ? arr.prefix_item_schema_ids[f.count]
                : arr.item_schema_id;
        Thread nt                = th;
        Frame& af                = nt.stack.back();
        af.kind                  = Frame::Kind::ArrayAfterItem;
        af.count                 = f.count + 1;
        af.ws_count              = 0;
        Frame val_f{};
        val_f.kind      = Frame::Kind::ExpectValue;
        val_f.schema_id = item_schema;
        nt.stack.push_back(val_f);
        step_byte_thread(nt, b, schema, out, depth + 1);
        return;
    }

    case Frame::Kind::StringBody:
        step_string_byte(th, b, schema, out);
        return;

    case Frame::Kind::NumberBody:
        step_number_byte(th, b, schema, out, depth + 1);
        return;

    case Frame::Kind::LiteralBody:
        step_literal_byte(th, b, schema, out, depth + 1);
        return;

    case Frame::Kind::ObjectKeyChoice:
        return;
    }
}

// Collect the set of allowed first non-WS bytes for an ExpectValue(node_id) state so we can index
// straight into VocabIndex's tiny structural / keyword / number buckets.
struct ExpectedStarts {
    bool brace   = false;  // '{'
    bool bracket = false;  // '['
    bool quote   = false;  // '"'
    bool kw_true = false;
    bool kw_false = false;
    bool kw_null = false;
    bool number  = false;
    bool other_bytes[256]{};
    bool has_other = false;
};

void collect_expected_starts(std::uint32_t node_id, const CompiledSchema& schema,
                             ExpectedStarts& es, int depth = 0) {
    if (depth > 32) return;
    const auto& node = schema.node(node_id);
    switch (node.kind) {
    case CompiledSchema::NodeKind::AnyJson:
        es.brace = es.bracket = es.quote = es.kw_true = es.kw_false = es.kw_null = es.number = true;
        return;
    case CompiledSchema::NodeKind::Object:
        es.brace = true;
        return;
    case CompiledSchema::NodeKind::Array:
        es.bracket = true;
        return;
    case CompiledSchema::NodeKind::String:
        es.quote = true;
        return;
    case CompiledSchema::NodeKind::Integer:
    case CompiledSchema::NodeKind::Number:
        es.number = true;
        return;
    case CompiledSchema::NodeKind::LiteralSet:
        for (const auto& lit : node.literals) {
            if (lit.empty()) continue;
            const auto c = static_cast<unsigned char>(lit[0]);
            if (c == '"') es.quote = true;
            else if (c == '{') es.brace = true;
            else if (c == '[') es.bracket = true;
            else if (lit == "true") es.kw_true = true;
            else if (lit == "false") es.kw_false = true;
            else if (lit == "null") es.kw_null = true;
            else if (c == '-' || is_digit(c)) es.number = true;
            else {
                es.other_bytes[c] = true;
                es.has_other      = true;
            }
        }
        return;
    case CompiledSchema::NodeKind::AnyOf:
        for (std::uint32_t b : node.branches) {
            collect_expected_starts(b, schema, es, depth + 1);
        }
        return;
    }
}

}  // namespace

// -----------------------------------------------------------------------------------------------
// VocabIndex

std::shared_ptr<const VocabIndex>
VocabIndex::build(std::shared_ptr<const Tokenizer> tokenizer,
                  std::span<const TokenId> eos_token_ids) {
    auto idx        = std::make_shared<VocabIndex>();
    idx->tokenizer_ = std::move(tokenizer);
    idx->vocab_size_ = idx->tokenizer_->vocab_size();
    idx->mask_words_ = (idx->vocab_size_ + 31u) / 32u;
    idx->eos_token_ids_.assign(eos_token_ids.begin(), eos_token_ids.end());

    idx->mask_string_stay_.assign(idx->mask_words_, 0u);
    idx->mask_string_stay_and_close_.assign(idx->mask_words_, 0u);
    for (auto& m : idx->mask_string_stay_upto_cp_) m.assign(idx->mask_words_, 0u);
    idx->mask_after_bs_stay_.assign(idx->mask_words_, 0u);
    for (auto& m : idx->mask_hex_stay_) m.assign(idx->mask_words_, 0u);

    idx->sorted_tokens_.reserve(idx->vocab_size_);

    using Mode = StructuredOutputMatcher::Frame::StringMode;
    using NS   = StructuredOutputMatcher::Frame::NumState;

    for (std::size_t raw_id = 0; raw_id < idx->vocab_size_; ++raw_id) {
        const auto id = static_cast<TokenId>(raw_id);
        if (!idx->tokenizer_->is_valid_token(id)) continue;
        const DecodedTokenView tok = idx->tokenizer_->decoded_token(id);
        if (tok.bytes == kThinkClose) {
            if (idx->think_close_token_id_ < 0 || tok.special) {
                idx->think_close_token_id_ = id;
            }
        }
        if (tok.special || tok.bytes.empty()) continue;

        const std::string_view b = tok.bytes;
        idx->sorted_tokens_.push_back(SortedToken{b, id});

        // 1. Leading whitespace & first non-WS classification
        std::size_t first_non_ws = 0;
        while (first_non_ws < b.size() && is_json_ws(static_cast<unsigned char>(b[first_non_ws]))) {
            ++first_non_ws;
        }
        if (first_non_ws == b.size()) {
            idx->ws_only_.push_back(id);
        } else {
            const auto ch         = static_cast<unsigned char>(b[first_non_ws]);
            const auto tail       = b.substr(first_non_ws);
            if (ch == '{' || ch == '}' || ch == '[' || ch == ']' || ch == ':' || ch == ',' ||
                ch == '"') {
                idx->by_first_non_ws_[ch].push_back(id);
            } else if (ch == 't') {
                if (matches_keyword_token(tail, "true")) idx->true_tokens_.push_back(id);
            } else if (ch == 'f') {
                if (matches_keyword_token(tail, "false")) idx->false_tokens_.push_back(id);
            } else if (ch == 'n') {
                if (matches_keyword_token(tail, "null")) idx->null_tokens_.push_back(id);
            } else if (ch == '-' || is_digit(ch)) {
                if (number_dfa_can_consume(tail, NS::Start)) {
                    idx->number_start_tokens_.push_back(id);
                }
            }
        }

        // 2. Number continuation tokens (no leading whitespace; first byte in [0-9.eE+-])
        {
            const auto b0 = static_cast<unsigned char>(b[0]);
            if (is_digit(b0) || b0 == '.' || b0 == 'e' || b0 == 'E' || b0 == '+' || b0 == '-') {
                constexpr NS kMidStates[] = {NS::AfterMinus, NS::Zero,       NS::IntDigits,
                                             NS::AfterDot,   NS::FracDigits, NS::AfterExp,
                                             NS::AfterExpSign, NS::ExpDigits};
                for (NS st : kMidStates) {
                    if (number_dfa_can_consume(b, st)) {
                        idx->number_cont_tokens_.push_back(id);
                        break;
                    }
                }
            }
        }

        // 3. String body & escape & partial UTF-8 classification.
        // Note: simulate_string_from rejects unescaped control chars (< 0x20) BEFORE '"',
        // while properly allowing post-quote JSON whitespace like '",\n  "' as CloseSuffix!
        const auto b0 = static_cast<unsigned char>(b[0]);
        if (b0 >= 0x80 && b0 <= 0xBF) {
            // Starts with UTF-8 continuation byte: valid iff no control char appears before '"'.
            bool ctrl_before_quote = false;
            for (char ch : b) {
                if (ch == '"') break;
                if (static_cast<unsigned char>(ch) < 0x20) {
                    ctrl_before_quote = true;
                    break;
                }
            }
            if (!ctrl_before_quote) idx->str_partial_utf8_cont_.push_back(id);
        } else {
            const StrTokenAnalysis a = simulate_string_from(b, Mode::Normal, 0);
            switch (a.outcome) {
            case StrTokenOutcome::StayNormal:
            case StrTokenOutcome::EndEscape:
            case StrTokenOutcome::EndUtf8:
                set_bit(idx->mask_string_stay_.data(), raw_id);
                set_bit(idx->mask_string_stay_and_close_.data(), raw_id);
                if (a.cp_len > idx->max_stay_cp_) idx->max_stay_cp_ = a.cp_len;
                if (a.cp_len <= kMaxFastCpLen) {
                    for (std::size_t k = a.cp_len; k <= kMaxFastCpLen; ++k) {
                        set_bit(idx->mask_string_stay_upto_cp_[k].data(), raw_id);
                    }
                } else {
                    idx->str_stay_long_.push_back(TokenWithCp{id, a.cp_len});
                }
                if (a.outcome == StrTokenOutcome::EndEscape) {
                    idx->str_end_esc_.push_back(TokenWithCp{id, a.cp_len});
                } else if (a.outcome == StrTokenOutcome::EndUtf8) {
                    idx->str_partial_utf8_lead_.push_back(id);
                }
                break;
            case StrTokenOutcome::CloseOnly:
                set_bit(idx->mask_string_stay_and_close_.data(), raw_id);
                idx->str_close_only_.push_back(TokenWithCp{id, a.cp_len});
                break;
            case StrTokenOutcome::CloseSuffix:
                idx->str_close_suffix_.push_back(id);
                break;
            case StrTokenOutcome::Invalid:
                break;
            }
        }

        // 4. After-backslash ('\') classification
        if (is_simple_escape(b0) || b0 == 'u') {
            const StrTokenAnalysis a = simulate_string_from(b, Mode::Escape, 0);
            if (a.outcome == StrTokenOutcome::StayNormal) {
                set_bit(idx->mask_after_bs_stay_.data(), raw_id);
                idx->after_bs_stay_list_.push_back(TokenWithCp{id, a.cp_len});
            } else if (a.outcome != StrTokenOutcome::Invalid) {
                idx->after_bs_special_.push_back(id);
            }
        }

        // 5. After-\u hex classification (hex_rem in 1..4)
        if (is_hex(b0)) {
            for (std::uint8_t rem = 1; rem <= 4; ++rem) {
                const StrTokenAnalysis a = simulate_string_from(b, Mode::UnicodeHex, rem);
                if (a.outcome == StrTokenOutcome::StayNormal) {
                    set_bit(idx->mask_hex_stay_[rem].data(), raw_id);
                    idx->hex_stay_list_[rem].push_back(TokenWithCp{id, a.cp_len});
                } else if (a.outcome != StrTokenOutcome::Invalid) {
                    idx->hex_special_[rem].push_back(id);
                }
            }
        }
    }

    std::sort(idx->sorted_tokens_.begin(), idx->sorted_tokens_.end(),
              [](const SortedToken& a, const SortedToken& b) {
                  if (a.bytes != b.bytes) return a.bytes < b.bytes;
                  return a.id < b.id;
              });

    return idx;
}

// -----------------------------------------------------------------------------------------------
// CompiledSchema

std::shared_ptr<const CompiledSchema> CompiledSchema::from_json_object() {
    auto cs = std::make_shared<CompiledSchema>();
    OrderedJson empty_obj = OrderedJson::object();
    SchemaCompiler compiler(empty_obj);
    cs->root_id_ = kNodeOpenObject;
    cs->nodes_   = compiler.take_nodes();
    return cs;
}

std::shared_ptr<const CompiledSchema> CompiledSchema::from_json_schema(std::string_view schema_json) {
    if (schema_json.empty()) {
        throw std::invalid_argument("JSON schema must not be empty");
    }
    OrderedJson parsed;
    try {
        parsed = OrderedJson::parse(schema_json);
    } catch (const nlohmann::json::exception& e) {
        throw std::invalid_argument(std::string("malformed JSON schema: ") + e.what());
    }
    if (!parsed.is_object()) {
        throw std::invalid_argument("JSON schema root must be a JSON object");
    }
    SchemaCompiler compiler(parsed);
    auto cs      = std::make_shared<CompiledSchema>();
    cs->root_id_ = compiler.compile(parsed);
    cs->nodes_   = compiler.take_nodes();
    return cs;
}

std::shared_ptr<const CompiledSchema>
CompiledSchema::from_response_format(const ResponseFormat& format) {
    switch (format.type) {
    case ResponseFormatType::Text:
        return nullptr;
    case ResponseFormatType::JsonObject:
        return from_json_object();
    case ResponseFormatType::JsonSchema:
        return from_json_schema(format.schema_json);
    }
    throw std::invalid_argument("unsupported response_format type");
}

void CompiledSchema::validate_response_format(const ResponseFormat& format) {
    if (!format.is_constrained()) return;
    (void)from_response_format(format);
}

// -----------------------------------------------------------------------------------------------
// StructuredOutputMatcher

bool StructuredOutputMatcher::Frame::operator==(const Frame& o) const noexcept {
    if (kind != o.kind || schema_id != o.schema_id || aux_schema_id != o.aux_schema_id ||
        count != o.count || prop_idx != o.prop_idx || hi_idx != o.hi_idx ||
        ws_count != o.ws_count || sub_state != o.sub_state || hex_rem != o.hex_rem ||
        utf8_rem != o.utf8_rem || utf8_min != o.utf8_min || utf8_max != o.utf8_max ||
        flag != o.flag || num_len != o.num_len) {
        return false;
    }
    if (kind == Kind::NumberBody && num_len > 0) {
        return std::memcmp(num_buf.data(), o.num_buf.data(), num_len) == 0;
    }
    if (kind == Kind::StringBody && flag && num_len > 0 && hi_idx > 1) {
        const std::size_t n = std::min<std::size_t>(hi_idx, num_buf.size());
        return std::memcmp(num_buf.data() + 1, o.num_buf.data() + 1, n - 1) == 0;
    }
    return true;
}

StructuredOutputMatcher::StructuredOutputMatcher(std::shared_ptr<const VocabIndex> vocab,
                                                 std::shared_ptr<const CompiledSchema> schema,
                                                 bool starts_in_reasoning)
    : vocab_(std::move(vocab)),
      schema_(std::move(schema)),
      phase_(starts_in_reasoning ? Phase::WaitingForThinkClose : Phase::Active) {
    if (phase_ == Phase::Active && schema_ != nullptr) {
        init_active();
    }
}

void StructuredOutputMatcher::init_active() {
    threads_.clear();
    Thread init;
    Frame root{};
    root.kind = Frame::Kind::RootDone;
    init.stack.push_back(root);
    Frame top{};
    top.kind      = Frame::Kind::ExpectValue;
    top.schema_id = schema_->root_id();
    init.stack.push_back(top);
    threads_.push_back(std::move(init));
}

bool StructuredOutputMatcher::is_accepting() const noexcept {
    if (phase_ == Phase::Finished) return true;
    if (phase_ != Phase::Active || schema_ == nullptr) return false;
    for (const auto& th : threads_) {
        if (thread_can_accept_eos(th, *schema_)) return true;
    }
    return false;
}

bool StructuredOutputMatcher::is_root_done() const noexcept {
    if (phase_ != Phase::Active || threads_.empty()) return false;
    for (const auto& th : threads_) {
        if (th.stack.size() != 1 || th.stack[0].kind != Frame::Kind::RootDone || !th.stack[0].flag) {
            return false;
        }
    }
    return true;
}

bool StructuredOutputMatcher::step_bytes(std::vector<Thread>& threads,
                                         std::string_view bytes) const {
    if (bytes.empty()) return !threads.empty();
    std::vector<Thread> cur = std::move(threads);
    std::vector<Thread> next;
    next.reserve(cur.size() * 2 + 4);
    for (char ch : bytes) {
        next.clear();
        const auto b = static_cast<unsigned char>(ch);
        for (const auto& th : cur) {
            step_byte_thread(th, b, *schema_, next);
        }
        if (next.empty()) return false;
        cur.swap(next);
    }
    threads = std::move(cur);
    return true;
}

bool StructuredOutputMatcher::token_closes_thinking(TokenId token_id) const {
    if (phase_ != Phase::WaitingForThinkClose || vocab_ == nullptr) return false;
    if (token_id == vocab_->think_close_token_id()) return true;
    if (!vocab_->tokenizer().is_valid_token(token_id)) return false;
    const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);
    if (tok.bytes.empty()) return false;
    std::string combined = think_close_pending_;
    combined.append(tok.bytes);
    return combined.find(kThinkClose) != std::string::npos;
}

bool StructuredOutputMatcher::advance_token(TokenId token_id) {
    if (!valid()) return false;
    if (phase_ == Phase::Finished) return false;
    if (!vocab_->tokenizer().is_valid_token(token_id)) return false;
    const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);

    if (phase_ == Phase::WaitingForThinkClose) {
        if (token_id == vocab_->think_close_token_id()) {
            think_close_pending_.clear();
            phase_ = Phase::Active;
            init_active();
            return true;
        }
        think_close_pending_.append(tok.bytes);
        const std::size_t pos = think_close_pending_.find(kThinkClose);
        if (pos != std::string::npos) {
            const std::string trailing = think_close_pending_.substr(pos + kThinkClose.size());
            think_close_pending_.clear();
            phase_ = Phase::Active;
            init_active();
            if (!trailing.empty()) {
                std::vector<Thread> cand = threads_;
                if (step_bytes(cand, trailing)) {
                    threads_ = std::move(cand);
                    for (auto& th : threads_) {
                        if (th.stack.size() == 1 && th.stack[0].kind == Frame::Kind::RootDone) {
                            th.stack[0].flag = true;
                        }
                    }
                }
            }
            return true;
        }
        // Keep only longest proper suffix of think_close_pending_ that is a prefix of "</think>".
        const std::size_t max_k = std::min(think_close_pending_.size(), kThinkClose.size() - 1);
        std::size_t hold        = 0;
        for (std::size_t k = max_k; k > 0; --k) {
            if (think_close_pending_.substr(think_close_pending_.size() - k) ==
                kThinkClose.substr(0, k)) {
                hold = k;
                break;
            }
        }
        think_close_pending_.erase(0, think_close_pending_.size() - hold);
        return true;
    }

    // Phase::Active
    const auto eos = vocab_->eos_token_ids();
    if (std::find(eos.begin(), eos.end(), token_id) != eos.end()) {
        if (!is_accepting()) return false;
        phase_ = Phase::Finished;
        return true;
    }
    if (tok.special || tok.bytes.empty()) return false;

    std::vector<Thread> next_threads = threads_;
    if (!step_bytes(next_threads, tok.bytes)) return false;

    // Mark any thread now at [RootDone] as finished_prev_token so next step forces EOS.
    for (auto& th : next_threads) {
        if (th.stack.size() == 1 && th.stack[0].kind == Frame::Kind::RootDone) {
            th.stack[0].flag = true;
        }
    }
    threads_ = std::move(next_threads);
    return true;
}

bool StructuredOutputMatcher::test_token_on_threads(TokenId /*id*/, std::string_view bytes,
                                                    bool is_eos) const {
    if (is_eos) return is_accepting();
    if (bytes.empty()) return false;
    std::vector<Thread> scratch = threads_;
    return step_bytes(scratch, bytes);
}

bool StructuredOutputMatcher::is_token_allowed(TokenId token_id) const {
    if (!valid()) return true;
    if (phase_ == Phase::WaitingForThinkClose) return true;
    if (phase_ == Phase::Finished) return false;
    if (!vocab_->tokenizer().is_valid_token(token_id)) return false;

    const auto eos = vocab_->eos_token_ids();
    if (std::find(eos.begin(), eos.end(), token_id) != eos.end()) {
        return is_accepting();
    }
    const DecodedTokenView tok = vocab_->tokenizer().decoded_token(token_id);
    if (tok.special || tok.bytes.empty()) return false;
    return test_token_on_threads(token_id, tok.bytes, false);
}

void StructuredOutputMatcher::add_literal_candidates(std::string_view remaining,
                                                     std::vector<TokenId>& out) const {
    const auto sorted = vocab_->sorted_tokens();
    if (sorted.empty() || remaining.empty()) return;

    // 1. Tokens whose bytes are a proper prefix of `remaining` (lengths 1 .. remaining.size() - 1).
    for (std::size_t len = 1; len < remaining.size(); ++len) {
        const std::string_view pref = remaining.substr(0, len);
        auto it = std::lower_bound(
            sorted.begin(), sorted.end(), pref,
            [](const VocabIndex::SortedToken& entry, std::string_view key) {
                return entry.bytes < key;
            });
        while (it != sorted.end() && it->bytes == pref) {
            out.push_back(it->id);
            ++it;
        }
    }

    // 2. Tokens whose bytes start with `remaining` (complete the literal + optional suffix).
    auto it = std::lower_bound(
        sorted.begin(), sorted.end(), remaining,
        [](const VocabIndex::SortedToken& entry, std::string_view key) {
            return entry.bytes < key;
        });
    while (it != sorted.end() && it->bytes.starts_with(remaining)) {
        out.push_back(it->id);
        ++it;
    }
}

std::size_t StructuredOutputMatcher::fill_token_mask(std::uint32_t* mask_out,
                                                     std::size_t mask_words) const {
    if (!valid() || mask_words < vocab_->mask_words()) {
        throw std::invalid_argument("fill_token_mask: invalid vocab or output buffer size");
    }
    std::memset(mask_out, 0, mask_words * sizeof(std::uint32_t));
    if (phase_ != Phase::Active || threads_.empty()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        return count_mask_bits(mask_out, mask_words);
    }

    // Fast path: all threads already finished at RootDone -> ONLY EOS tokens are allowed!
    if (is_root_done()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        return count_mask_bits(mask_out, mask_words);
    }

    if (is_accepting()) {
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
    }

    std::vector<TokenId> candidates;
    candidates.reserve(2048);

    bool need_ws              = false;
    bool need_non_ws[256]     = {};
    bool need_true            = false;
    bool need_false           = false;
    bool need_null            = false;
    bool need_num_start       = false;
    bool need_num_cont        = false;
    bool need_str_close_sfx   = false;
    bool need_str_utf8_lead   = false;
    bool need_str_utf8_cont   = false;
    bool need_after_bs_spec   = false;
    bool need_hex_spec[5]     = {};
    bool need_fallback_full   = false;

    const std::size_t mw = vocab_->mask_words();

    // Helper: add candidate tokens for a structural/delimiter parent frame (after popping a leaf
    // like NumberBody or completed LiteralBody).
    auto add_structural_for_frame = [&](const Frame& pf) {
        switch (pf.kind) {
        case Frame::Kind::RootDone:
            if (!pf.flag && pf.ws_count < kMaxWsBytes) need_ws = true;
            break;
        case Frame::Kind::ObjectAfterKey:
            if (pf.ws_count < kMaxWsBytes) need_ws = true;
            need_non_ws[':'] = true;
            break;
        case Frame::Kind::ObjectAfterValue: {
            if (pf.ws_count < kMaxWsBytes) need_ws = true;
            const auto ch = object_choices(schema_->node(pf.schema_id), pf.prop_idx, pf.count);
            if (ch.can_close) need_non_ws['}'] = true;
            if (ch.can_emit_any_prop) need_non_ws[','] = true;
            break;
        }
        case Frame::Kind::ArrayAfterItem: {
            if (pf.ws_count < kMaxWsBytes) need_ws = true;
            const auto& arr = schema_->node(pf.schema_id);
            if (pf.count >= arr.min_items) need_non_ws[']'] = true;
            if (!arr.max_items || pf.count < *arr.max_items) need_non_ws[','] = true;
            break;
        }
        default:
            break;
        }
    };

    for (const auto& th : threads_) {
        if (th.stack.empty()) continue;
        const Frame& f = th.stack.back();

        switch (f.kind) {
        case Frame::Kind::RootDone:
            if (!f.flag && f.ws_count < kMaxWsBytes) need_ws = true;
            break;

        case Frame::Kind::ExpectValue: {
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            ExpectedStarts es{};
            collect_expected_starts(f.schema_id, *schema_, es);
            if (es.brace) need_non_ws['{'] = true;
            if (es.bracket) need_non_ws['['] = true;
            if (es.quote) need_non_ws['"'] = true;
            if (es.kw_true) need_true = true;
            if (es.kw_false) need_false = true;
            if (es.kw_null) need_null = true;
            if (es.number) need_num_start = true;
            if (es.has_other) need_fallback_full = true;
            break;
        }

        case Frame::Kind::ObjectStart: {
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            const auto ch = object_choices(schema_->node(f.schema_id), f.prop_idx, f.count);
            if (ch.can_close) need_non_ws['}'] = true;
            if (ch.can_emit_any_prop) need_non_ws['"'] = true;
            break;
        }

        case Frame::Kind::ObjectAfterKey:
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            need_non_ws[':'] = true;
            break;

        case Frame::Kind::ObjectAfterValue:
            add_structural_for_frame(f);
            break;

        case Frame::Kind::ObjectAfterComma:
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            need_non_ws['"'] = true;
            break;

        case Frame::Kind::ArrayStart: {
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            const auto& arr = schema_->node(f.schema_id);
            if (f.count >= arr.min_items) need_non_ws[']'] = true;
            if (!arr.max_items || f.count < *arr.max_items) {
                const std::uint32_t item_schema =
                    (f.count < arr.prefix_item_schema_ids.size())
                        ? arr.prefix_item_schema_ids[f.count]
                        : arr.item_schema_id;
                ExpectedStarts es{};
                collect_expected_starts(item_schema, *schema_, es);
                if (es.brace) need_non_ws['{'] = true;
                if (es.bracket) need_non_ws['['] = true;
                if (es.quote) need_non_ws['"'] = true;
                if (es.kw_true) need_true = true;
                if (es.kw_false) need_false = true;
                if (es.kw_null) need_null = true;
                if (es.number) need_num_start = true;
                if (es.has_other) need_fallback_full = true;
            }
            break;
        }

        case Frame::Kind::ArrayAfterItem:
            add_structural_for_frame(f);
            break;

        case Frame::Kind::ArrayAfterComma: {
            if (f.ws_count < kMaxWsBytes) need_ws = true;
            const auto& arr = schema_->node(f.schema_id);
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            ExpectedStarts es{};
            collect_expected_starts(item_schema, *schema_, es);
            if (es.brace) need_non_ws['{'] = true;
            if (es.bracket) need_non_ws['['] = true;
            if (es.quote) need_non_ws['"'] = true;
            if (es.kw_true) need_true = true;
            if (es.kw_false) need_false = true;
            if (es.kw_null) need_null = true;
            if (es.number) need_num_start = true;
            if (es.has_other) need_fallback_full = true;
            break;
        }

        case Frame::Kind::StringBody: {
            const bool is_obj_key       = f.flag;
            const auto& node            = schema_->node(f.schema_id);
            const std::uint32_t min_len = is_obj_key ? 0u : node.min_length;
            const std::optional<std::uint32_t> max_len =
                is_obj_key ? std::optional<std::uint32_t>(512u) : node.max_length;
            const bool has_key_collision_guard =
                is_obj_key && node.kind == CompiledSchema::NodeKind::Object &&
                !node.properties.empty() && f.num_len > 0;

            if (f.utf8_rem > 0) {
                need_str_utf8_cont = true;
                break;
            }

            const auto mode = static_cast<Frame::StringMode>(f.sub_state);
            if (mode == Frame::StringMode::Escape) {
                const bool unbounded_body =
                    !max_len || (*max_len >= f.count && (*max_len - f.count) >= vocab_->max_stay_cp());
                if (unbounded_body) {
                    or_masks(mask_out, vocab_->mask_after_bs_stay().data(), mw);
                } else {
                    const std::uint32_t rem = (*max_len >= f.count) ? (*max_len - f.count) : 0u;
                    for (const auto& t : vocab_->after_bs_stay_list()) {
                        if (t.cp <= rem) set_bit(mask_out, static_cast<std::size_t>(t.id));
                    }
                }
                need_after_bs_spec = true;
                break;
            }

            if (mode == Frame::StringMode::UnicodeHex) {
                const std::size_t hrem = f.hex_rem;
                const bool unbounded_body =
                    !max_len || (*max_len >= f.count && (*max_len - f.count) >= vocab_->max_stay_cp());
                if (unbounded_body) {
                    or_masks(mask_out, vocab_->mask_hex_stay(hrem).data(), mw);
                } else {
                    const std::uint32_t rem = (*max_len >= f.count) ? (*max_len - f.count) : 0u;
                    for (const auto& t : vocab_->hex_stay_list(hrem)) {
                        if (t.cp <= rem) set_bit(mask_out, static_cast<std::size_t>(t.id));
                    }
                }
                need_hex_spec[hrem] = true;
                break;
            }

            // StringMode::Normal, utf8_rem == 0
            const bool can_close_now  = (f.count >= min_len);
            const std::uint32_t rem_cp =
                max_len ? ((*max_len >= f.count) ? (*max_len - f.count) : 0u)
                        : std::numeric_limits<std::uint32_t>::max();

            if (rem_cp == 0u) {
                // Must close immediately: only tokens starting with '"' can succeed.
                need_non_ws['"'] = true;
                break;
            }

            // Bulk-enable stay-in-string tokens in ~1.5 us via precomputed 31 KiB bitsets!
            if (rem_cp >= vocab_->max_stay_cp()) {
                if (can_close_now && !has_key_collision_guard) {
                    or_masks(mask_out, vocab_->mask_string_stay_and_close().data(), mw);
                } else {
                    or_masks(mask_out, vocab_->mask_string_stay().data(), mw);
                    for (const auto& t : vocab_->str_close_only()) {
                        if (f.count + t.cp >= min_len) {
                            if (has_key_collision_guard) {
                                candidates.push_back(t.id);
                            } else {
                                set_bit(mask_out, static_cast<std::size_t>(t.id));
                            }
                        }
                    }
                }
            } else if (rem_cp <= VocabIndex::kMaxFastCpLen) {
                or_masks(mask_out, vocab_->mask_string_stay_upto_cp(rem_cp).data(), mw);
                for (const auto& t : vocab_->str_close_only()) {
                    if (t.cp <= rem_cp && f.count + t.cp >= min_len) {
                        if (has_key_collision_guard) {
                            candidates.push_back(t.id);
                        } else {
                            set_bit(mask_out, static_cast<std::size_t>(t.id));
                        }
                    }
                }
            } else {
                or_masks(mask_out, vocab_->mask_string_stay_upto_cp(VocabIndex::kMaxFastCpLen).data(), mw);
                for (const auto& t : vocab_->str_stay_long()) {
                    if (t.cp <= rem_cp) set_bit(mask_out, static_cast<std::size_t>(t.id));
                }
                for (const auto& t : vocab_->str_close_only()) {
                    if (t.cp <= rem_cp && f.count + t.cp >= min_len) {
                        if (has_key_collision_guard) {
                            candidates.push_back(t.id);
                        } else {
                            set_bit(mask_out, static_cast<std::size_t>(t.id));
                        }
                    }
                }
            }

            // StayNormal + EndEscape + EndUtf8 are already folded into mask_string_stay_* above!
            need_str_close_sfx = true;
            break;
        }

        case Frame::Kind::NumberBody: {
            const auto ns = static_cast<Frame::NumState>(f.sub_state);
            if (ns == Frame::NumState::Start) {
                need_num_start = true;
            } else {
                need_num_cont = true;
                if (frame_can_accept_eos(f, *schema_) && th.stack.size() >= 2) {
                    add_structural_for_frame(th.stack[th.stack.size() - 2]);
                }
            }
            break;
        }

        case Frame::Kind::LiteralBody: {
            if (f.flag) {
                const std::string& key = schema_->node(f.schema_id).properties[f.prop_idx].json_key;
                if (f.count < key.size()) {
                    add_literal_candidates(std::string_view(key).substr(f.count), candidates);
                }
            } else {
                const auto& lits = schema_->node(f.schema_id).literals;
                if (f.prop_idx < f.hi_idx && lits[f.prop_idx].size() == f.count &&
                    th.stack.size() >= 2) {
                    add_structural_for_frame(th.stack[th.stack.size() - 2]);
                }
                for (std::uint32_t i = f.prop_idx; i < f.hi_idx; ++i) {
                    if (f.count < lits[i].size()) {
                        add_literal_candidates(std::string_view(lits[i]).substr(f.count), candidates);
                    }
                }
            }
            break;
        }

        case Frame::Kind::ObjectKeyChoice:
            break;
        }
    }

    if (need_fallback_full) {
        return fill_token_mask_bruteforce(mask_out, mask_words);
    }

    std::vector<Thread> scratch_cur;
    std::vector<Thread> scratch_next;
    scratch_cur.reserve(16);
    scratch_next.reserve(16);
    auto test_bytes_fast = [&](std::string_view bytes) -> bool {
        if (bytes.empty()) return false;
        scratch_cur.assign(threads_.begin(), threads_.end());
        for (char ch : bytes) {
            scratch_next.clear();
            const auto b = static_cast<unsigned char>(ch);
            for (const auto& th : scratch_cur) {
                step_byte_thread(th, b, *schema_, scratch_next);
            }
            if (scratch_next.empty()) return false;
            scratch_cur.swap(scratch_next);
        }
        return true;
    };

    auto test_span = [&](std::span<const TokenId> span) {
        const auto& tok = vocab_->tokenizer();
        for (TokenId id : span) {
            const auto uid = static_cast<std::size_t>(id);
            if ((mask_out[uid >> 5] & (1u << (uid & 31u))) != 0u) continue;
            if (test_bytes_fast(tok.decoded_token(id).bytes)) {
                set_bit(mask_out, uid);
            }
        }
    };

    if (need_ws) test_span(vocab_->ws_only());
    for (unsigned char ch : {'{', '}', '[', ']', ':', ',', '"'}) {
        if (need_non_ws[ch]) test_span(vocab_->first_non_ws(ch));
    }
    if (need_true) test_span(vocab_->true_tokens());
    if (need_false) test_span(vocab_->false_tokens());
    if (need_null) test_span(vocab_->null_tokens());
    if (need_num_start) test_span(vocab_->number_start_tokens());
    if (need_num_cont) test_span(vocab_->number_cont_tokens());
    if (need_str_close_sfx) test_span(vocab_->str_close_suffix());
    if (need_str_utf8_lead) test_span(vocab_->str_partial_utf8_lead());
    if (need_str_utf8_cont) test_span(vocab_->str_partial_utf8_cont());
    if (need_after_bs_spec) test_span(vocab_->after_bs_special());
    for (std::size_t h = 1; h <= 4; ++h) {
        if (need_hex_spec[h]) test_span(vocab_->hex_special(h));
    }
    if (!candidates.empty()) test_span(candidates);

    std::size_t count = count_mask_bits(mask_out, mask_words);
    if (count == 0) {
        // Defensive fallback: never leave an all-zero mask on GPU.
        for (TokenId eos : vocab_->eos_token_ids()) {
            if (eos >= 0 && static_cast<std::size_t>(eos) < vocab_->vocab_size()) {
                set_bit(mask_out, static_cast<std::size_t>(eos));
            }
        }
        count = count_mask_bits(mask_out, mask_words);
    }
    return count;
}

std::size_t StructuredOutputMatcher::fill_token_mask_bruteforce(std::uint32_t* mask_out,
                                                                std::size_t mask_words) const {
    if (!valid() || mask_words < vocab_->mask_words()) {
        throw std::invalid_argument("fill_token_mask_bruteforce: invalid buffer");
    }
    std::memset(mask_out, 0, mask_words * sizeof(std::uint32_t));
    if (phase_ != Phase::Active || threads_.empty()) return 0;

    const auto& tok = vocab_->tokenizer();
    const auto eos  = vocab_->eos_token_ids();
    const bool acc  = is_accepting();
    for (std::size_t raw_id = 0; raw_id < vocab_->vocab_size(); ++raw_id) {
        const auto id = static_cast<TokenId>(raw_id);
        if (!tok.is_valid_token(id)) continue;
        if (std::find(eos.begin(), eos.end(), id) != eos.end()) {
            if (acc) set_bit(mask_out, raw_id);
            continue;
        }
        const DecodedTokenView dv = tok.decoded_token(id);
        if (dv.special || dv.bytes.empty()) continue;
        if (test_token_on_threads(id, dv.bytes, false)) {
            set_bit(mask_out, raw_id);
        }
    }
    return count_mask_bits(mask_out, mask_words);
}

std::vector<TokenId>
StructuredOutputMatcher::compute_forced_tokens(std::size_t max_tokens) const {
    std::vector<TokenId> out;
    if (!valid() || phase_ != Phase::Active || max_tokens == 0 || threads_.empty()) return out;

    // Case 1: Root finished -> deterministically force primary EOS token.
    if (is_root_done()) {
        if (!vocab_->eos_token_ids().empty()) {
            out.push_back(vocab_->eos_token_ids().front());
        }
        return out;
    }

    // Case 2: Single active thread -> greedily collect the longest uniquely forced structural /
    // literal byte prefix (e.g. '{"first_key":"', ',"next_key":', const/enum prefixes, '}}').
    if (threads_.size() != 1) return out;

    constexpr std::size_t kMaxForcedBytes = 64;
    std::string forced_bytes;
    forced_bytes.reserve(kMaxForcedBytes);

    Thread cur = threads_[0];
    std::vector<Thread> next_threads;
    auto advance_forced_byte = [&](unsigned char b) -> bool {
        next_threads.clear();
        step_byte_thread(cur, b, *schema_, next_threads);
        if (next_threads.size() != 1) return false;
        forced_bytes.push_back(static_cast<char>(b));
        cur = std::move(next_threads[0]);
        return true;
    };
    auto advance_forced_span = [&](std::string_view sv) -> bool {
        for (char ch : sv) {
            if (forced_bytes.size() >= kMaxForcedBytes) return false;
            if (!advance_forced_byte(static_cast<unsigned char>(ch))) return false;
        }
        return true;
    };
    auto try_expect_value = [&](std::uint32_t schema_id) -> bool {
        const auto& node = schema_->node(schema_id);
        switch (node.kind) {
        case CompiledSchema::NodeKind::Object:
            return advance_forced_byte('{');
        case CompiledSchema::NodeKind::Array:
            return advance_forced_byte('[');
        case CompiledSchema::NodeKind::String:
            return advance_forced_byte('"');
        case CompiledSchema::NodeKind::LiteralSet: {
            if (node.literals.empty()) return false;
            const std::string& a  = node.literals.front();
            const std::string& b  = node.literals.back();
            std::size_t lcp       = 0;
            const std::size_t lim = std::min(a.size(), b.size());
            while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
            if (lcp == 0) return false;
            const std::size_t take = std::min(lcp, kMaxForcedBytes - forced_bytes.size());
            return take > 0 && advance_forced_span(std::string_view(a).substr(0, take));
        }
        default:
            return false;
        }
    };

    for (int iter = 0; iter < 64 && forced_bytes.size() < kMaxForcedBytes; ++iter) {
        if (cur.stack.empty()) break;
        const Frame f = cur.stack.back();
        bool progressed = false;

        switch (f.kind) {
        case Frame::Kind::RootDone:
            break;

        case Frame::Kind::ExpectValue:
            progressed = try_expect_value(f.schema_id);
            break;

        case Frame::Kind::ObjectStart: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close && !ch.can_emit_any_prop) {
                progressed = advance_forced_byte('}');
            } else if (!ch.can_close && !ch.can_take_additional &&
                       ch.max_pick == f.prop_idx + 1u && f.prop_idx < obj.properties.size()) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::ObjectAfterKey:
            progressed = advance_forced_byte(':');
            break;

        case Frame::Kind::ObjectAfterValue: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (ch.can_close && !ch.can_emit_any_prop) {
                progressed = advance_forced_byte('}');
            } else if (!ch.can_close && ch.can_emit_any_prop) {
                progressed = advance_forced_byte(',');
            }
            break;
        }

        case Frame::Kind::ObjectAfterComma: {
            const auto& obj = schema_->node(f.schema_id);
            const auto ch   = object_choices(obj, f.prop_idx, f.count);
            if (!ch.can_take_additional && ch.max_pick == f.prop_idx + 1u &&
                f.prop_idx < obj.properties.size()) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::ArrayStart: {
            const auto& arr = schema_->node(f.schema_id);
            if (arr.max_items && f.count >= *arr.max_items && f.count >= arr.min_items) {
                progressed = advance_forced_byte(']');
            } else if (f.count < arr.min_items) {
                const std::uint32_t item_schema =
                    (f.count < arr.prefix_item_schema_ids.size())
                        ? arr.prefix_item_schema_ids[f.count]
                        : arr.item_schema_id;
                progressed = try_expect_value(item_schema);
            }
            break;
        }

        case Frame::Kind::ArrayAfterItem: {
            const auto& arr = schema_->node(f.schema_id);
            if (arr.max_items && f.count >= *arr.max_items && f.count >= arr.min_items) {
                progressed = advance_forced_byte(']');
            } else if (f.count < arr.min_items) {
                progressed = advance_forced_byte(',');
            }
            break;
        }

        case Frame::Kind::ArrayAfterComma: {
            const auto& arr = schema_->node(f.schema_id);
            const std::uint32_t item_schema =
                (f.count < arr.prefix_item_schema_ids.size())
                    ? arr.prefix_item_schema_ids[f.count]
                    : arr.item_schema_id;
            progressed = try_expect_value(item_schema);
            break;
        }

        case Frame::Kind::LiteralBody: {
            if (f.flag) {
                const std::string& key = schema_->node(f.schema_id).properties[f.prop_idx].json_key;
                if (f.count < key.size()) {
                    const std::size_t rem  = key.size() - f.count;
                    const std::size_t take = std::min(rem, kMaxForcedBytes - forced_bytes.size());
                    progressed = take > 0 && advance_forced_span(std::string_view(key).substr(f.count, take));
                }
            } else {
                const auto& lits = schema_->node(f.schema_id).literals;
                if (f.prop_idx < f.hi_idx && lits[f.prop_idx].size() > f.count) {
                    const std::string& a  = lits[f.prop_idx];
                    const std::string& b  = lits[f.hi_idx - 1];
                    std::size_t lcp       = f.count;
                    const std::size_t lim = std::min(a.size(), b.size());
                    while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
                    if (lcp > f.count) {
                        const std::size_t take =
                            std::min(lcp - f.count, kMaxForcedBytes - forced_bytes.size());
                        progressed = take > 0 && advance_forced_span(std::string_view(a).substr(f.count, take));
                    }
                }
            }
            break;
        }

        case Frame::Kind::StringBody: {
            const auto& node = schema_->node(f.schema_id);
            const bool is_obj_key = f.flag;
            const std::optional<std::uint32_t> max_len =
                is_obj_key ? std::nullopt : node.max_length;
            if (max_len && f.count >= *max_len && f.utf8_rem == 0 &&
                static_cast<Frame::StringMode>(f.sub_state) == Frame::StringMode::Normal) {
                progressed = advance_forced_byte('"');
            }
            break;
        }

        case Frame::Kind::NumberBody:
        case Frame::Kind::ObjectKeyChoice:
            break;
        }

        if (!progressed) break;
    }

    if (forced_bytes.empty()) return out;

    const std::vector<int> encoded =
        vocab_->tokenizer().encode(forced_bytes, EncodeOptions{.parse_added_tokens = false});
    if (encoded.empty()) return out;

    // Validate every forced token on a scratch copy of the matcher.
    StructuredOutputMatcher scratch = *this;
    out.reserve(std::min(encoded.size(), max_tokens));
    for (int raw_id : encoded) {
        if (out.size() >= max_tokens) break;
        const auto tid = static_cast<TokenId>(raw_id);
        if (!scratch.advance_token(tid)) break;
        out.push_back(tid);
        if (scratch.is_root_done()) break;
    }
    return out;
}

// -----------------------------------------------------------------------------------------------
// CompactBitmask (TP=2 Rank 0 -> Rank 1 wire encoding)

CompactBitmask CompactBitmask::encode_shard(const std::uint32_t* full_mask,
                                            std::size_t vocab_offset, std::size_t v_local) {
    CompactBitmask cb;
    if (full_mask == nullptr || v_local == 0) {
        cb.mode = Mode::Unconstrained;
        return cb;
    }

    const std::size_t local_words = (v_local + 31u) / 32u;
    std::vector<std::uint32_t> shard(local_words, 0u);
    if ((vocab_offset & 31u) == 0u) {
        const std::size_t word_off = vocab_offset >> 5;
        std::memcpy(shard.data(), full_mask + word_off, local_words * sizeof(std::uint32_t));
    } else {
        for (std::size_t i = 0; i < v_local; ++i) {
            const std::size_t g = vocab_offset + i;
            if ((full_mask[g >> 5] & (1u << (g & 31u))) != 0u) {
                shard[i >> 5] |= (1u << (i & 31u));
            }
        }
    }
    const std::size_t tail_bits = v_local & 31u;
    if (tail_bits != 0u) {
        shard.back() &= ((1u << tail_bits) - 1u);
    }

    const std::size_t allowed    = count_mask_bits(shard.data(), local_words);
    const std::size_t disallowed = v_local - allowed;
    // Choose whichever representation uses the fewest uint32_t words.
    if (allowed < local_words && allowed <= disallowed) {
        cb.mode = Mode::AllowList;
        cb.data.reserve(allowed);
        for (std::size_t w = 0; w < local_words; ++w) {
            std::uint32_t bits = shard[w];
            while (bits != 0u) {
                const auto tz = static_cast<std::size_t>(std::countr_zero(bits));
                cb.data.push_back(static_cast<std::uint32_t>((w << 5) + tz));
                bits &= (bits - 1u);
            }
        }
    } else if (disallowed < local_words) {
        cb.mode = Mode::DenyList;
        cb.data.reserve(disallowed);
        for (std::size_t w = 0; w < local_words; ++w) {
            std::uint32_t inv = ~shard[w];
            if (w + 1 == local_words && tail_bits != 0u) {
                inv &= ((1u << tail_bits) - 1u);
            }
            while (inv != 0u) {
                const auto tz = static_cast<std::size_t>(std::countr_zero(inv));
                cb.data.push_back(static_cast<std::uint32_t>((w << 5) + tz));
                inv &= (inv - 1u);
            }
        }
    } else {
        cb.mode = Mode::RawBitset;
        cb.data = std::move(shard);
    }
    return cb;
}

void CompactBitmask::decode_into(std::uint32_t* local_mask_out, std::size_t v_local) const {
    const std::size_t local_words = (v_local + 31u) / 32u;
    switch (mode) {
    case Mode::Unconstrained:
        std::memset(local_mask_out, 0xFF, local_words * sizeof(std::uint32_t));
        break;
    case Mode::AllowList:
        std::memset(local_mask_out, 0, local_words * sizeof(std::uint32_t));
        for (std::uint32_t idx : data) {
            if (idx < v_local) set_bit(local_mask_out, idx);
        }
        break;
    case Mode::DenyList:
        std::memset(local_mask_out, 0xFF, local_words * sizeof(std::uint32_t));
        for (std::uint32_t idx : data) {
            if (idx < v_local) local_mask_out[idx >> 5] &= ~(1u << (idx & 31u));
        }
        break;
    case Mode::RawBitset: {
        const std::size_t n = std::min(local_words, data.size());
        if (n > 0) std::memcpy(local_mask_out, data.data(), n * sizeof(std::uint32_t));
        if (n < local_words) {
            std::memset(local_mask_out + n, 0, (local_words - n) * sizeof(std::uint32_t));
        }
        break;
    }
    }
    const std::size_t tail_bits = v_local & 31u;
    if (tail_bits != 0u && local_words > 0) {
        local_mask_out[local_words - 1] &= ((1u << tail_bits) - 1u);
    }
}

}  // namespace qwengine::text
