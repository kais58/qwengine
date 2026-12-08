// Comprehensive host unit tests & differential oracle for native thinking-safe JSON Object /
// JSON Schema constrained decoding, deterministic fast-forward, CompactBitmask TP=2 wire encoding,
// HTTP response_format / thinking_budget validation, compact thinking-budget soft-landing, and
// hardened multi-tool XML parsing.
#include "qwengine/types.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/request_json.h"
#include "serve/request_validation.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/structured_output.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using Json = nlohmann::json;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

std::string utf8_from_cp(std::uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

// Builds a self-contained GPT-2 byte-level Tokenizer with all 256 raw byte tokens, common JSON
// merged BPE tokens, and Qwen4 special tokens (<|im_end|>, <|endoftext|>, <think>, </think>).
std::shared_ptr<const text::Tokenizer> make_synthetic_tokenizer() {
    std::array<std::string, 256> b2u;
    std::uint32_t next_cp = 256;
    for (std::uint32_t b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        b2u[b] = utf8_from_cp(direct ? b : next_cp++);
    }
    auto to_tok = [&](std::string_view raw) {
        std::string out;
        for (unsigned char c : raw) out += b2u[c];
        return out;
    };

    Json vocab = Json::object();
    int next_id = 0;
    for (std::uint32_t b = 0; b < 256; ++b) {
        vocab[b2u[b]] = next_id++;
    }

    // Add realistic merged JSON & word tokens (with corresponding BPE merge pairs).
    Json merges = Json::array();
    auto add_merge = [&](std::string_view a, std::string_view b) {
        const std::string sa = to_tok(a);
        const std::string sb = to_tok(b);
        const std::string ab = sa + sb;
        if (!vocab.contains(ab)) {
            vocab[ab] = next_id++;
            merges.push_back(sa + " " + sb);
        }
    };
    add_merge("{", "\"");
    add_merge("\"", ":");
    add_merge("\":", "\"");
    add_merge("\"", ",");
    add_merge("\",", "\"");
    add_merge("\"", "}");
    add_merge("\"", "]");
    add_merge("}", ",");
    add_merge("]", "}");
    add_merge("}", "}");
    add_merge(":", "\"");
    add_merge(",", "\"");
    add_merge(" ", "\"");
    add_merge("t", "r");
    add_merge("tr", "u");
    add_merge("tru", "e");
    add_merge("f", "a");
    add_merge("fa", "l");
    add_merge("fal", "s");
    add_merge("fals", "e");
    add_merge("n", "u");
    add_merge("nu", "l");
    add_merge("nul", "l");
    add_merge("n", "a");
    add_merge("na", "m");
    add_merge("nam", "e");
    add_merge("a", "g");
    add_merge("ag", "e");
    add_merge("c", "i");
    add_merge("ci", "t");
    add_merge("cit", "y");
    add_merge("i", "d");
    add_merge("\\", "n");
    add_merge("\\", "\"");
    add_merge("\\", "u");
    add_merge("\"", "\n");
    add_merge("\",", "\n");

    const int eos_im_end   = next_id++;
    const int eos_eot      = next_id++;
    const int tok_think_o  = next_id++;
    const int tok_think_c  = next_id++;

    auto make_added = [](int id, const char* content) {
        return Json{{"id", id},
                    {"content", content},
                    {"single_word", false},
                    {"lstrip", false},
                    {"rstrip", false},
                    {"normalized", false},
                    {"special", true}};
    };
    Json added = Json::array({
        make_added(eos_im_end, "<|im_end|>"),
        make_added(eos_eot, "<|endoftext|>"),
        make_added(tok_think_o, "<think>"),
        make_added(tok_think_c, "</think>"),
    });

    Json tok_json = {
        {"version", "1.0"},
        {"added_tokens", added},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}},
    };
    auto make_decoder_entry = [](const char* content) {
        return Json{{"content", content},
                    {"single_word", false},
                    {"lstrip", false},
                    {"rstrip", false},
                    {"normalized", false},
                    {"special", true}};
    };
    Json tok_cfg = {
        {"eos_token", "<|im_end|>"},
        {"added_tokens_decoder",
         {
             {std::to_string(eos_im_end), make_decoder_entry("<|im_end|>")},
             {std::to_string(eos_eot), make_decoder_entry("<|endoftext|>")},
             {std::to_string(tok_think_o), make_decoder_entry("<think>")},
             {std::to_string(tok_think_c), make_decoder_entry("</think>")},
         }},
    };
    Json gen_cfg = {{"eos_token_id", Json::array({eos_im_end, eos_eot})}};

    const std::string s_tok = tok_json.dump();
    const std::string s_cfg = tok_cfg.dump();
    const std::string s_gen = gen_cfg.dump();
    return std::make_shared<text::Tokenizer>(text::TokenizerResources{
        .tokenizer_json         = s_tok,
        .tokenizer_config_json  = s_cfg,
        .generation_config_json = s_gen,
    });
}

void assert_mask_matches_bruteforce(const text::StructuredOutputMatcher& matcher,
                                    const text::VocabIndex& vocab, const std::string& label) {
    if (!matcher.is_active()) return;
    const std::size_t mw = vocab.mask_words();
    std::vector<std::uint32_t> fast(mw, 0u);
    std::vector<std::uint32_t> ref(mw, 0u);
    const std::size_t c_fast = matcher.fill_token_mask(fast.data(), mw);
    const std::size_t c_ref  = matcher.fill_token_mask_bruteforce(ref.data(), mw);
    if (c_fast != c_ref || fast != ref) {
        std::cerr << "MASK MISMATCH at " << label << ": fast=" << c_fast << " ref=" << c_ref
                  << "\n";
        int shown = 0;
        for (std::size_t id = 0; id < vocab.vocab_size() && shown < 10; ++id) {
            const bool bf = (fast[id >> 5] & (1u << (id & 31u))) != 0u;
            const bool br = (ref[id >> 5] & (1u << (id & 31u))) != 0u;
            if (bf != br) {
                const auto dv = vocab.tokenizer().decoded_token(static_cast<int>(id));
                std::cerr << "  tok " << id << " fast=" << bf << " ref=" << br << " bytes='"
                          << dv.bytes << "'\n";
                ++shown;
            }
        }
        std::exit(1);
    }
}

bool accepts_json_text(const std::shared_ptr<const text::VocabIndex>& vocab,
                       const std::shared_ptr<const text::CompiledSchema>& schema,
                       std::string_view json_text, bool check_oracle = false,
                       const std::string& label = "") {
    text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/false);
    const auto ids = vocab->tokenizer().encode(json_text, text::EncodeOptions{.parse_added_tokens = false});
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (check_oracle) {
            assert_mask_matches_bruteforce(m, *vocab, label + " step " + std::to_string(i));
        }
        if (!m.is_token_allowed(ids[i])) return false;
        if (!m.advance_token(ids[i])) return false;
    }
    if (check_oracle) {
        assert_mask_matches_bruteforce(m, *vocab, label + " end");
    }
    const TokenId eos = vocab->eos_token_ids().front();
    return m.is_accepting() && m.is_token_allowed(eos) && m.advance_token(eos) &&
           m.phase() == text::StructuredOutputMatcher::Phase::Finished;
}

void test_22_schemas(const std::shared_ptr<const text::VocabIndex>& vocab) {
    // 1. json_object
    {
        auto s = text::CompiledSchema::from_json_object();
        require(accepts_json_text(vocab, s, R"({})", true, "s1_empty"), "s1 empty object");
        require(accepts_json_text(vocab, s, R"({"a":1,"b":[true,null,"hi"]})", true, "s1_nested"),
                "s1 nested json_object");
        require(!accepts_json_text(vocab, s, R"([1,2,3])"), "s1 rejects top-level array");
        require(!accepts_json_text(vocab, s, R"("hello")"), "s1 rejects top-level string");
        require(!accepts_json_text(vocab, s, R"({"a":1,)"), "s1 rejects trailing comma");
    }

    // 2. Strict flat object (required + additionalProperties: false)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"name":"Alice","age":30})", true, "s2_ok"),
                "s2 valid");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice"})"), "s2 missing required age");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice","age":30,"extra":1})"),
                "s2 rejects additional");
        require(!accepts_json_text(vocab, s, R"({"name":"Alice","age":30.5})"),
                "s2 rejects float for integer");
    }

    // 3. Mixed required + optional properties
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "a": {"type": "string"},
                "b": {"type": "integer"},
                "c": {"type": "boolean"}
            },
            "required": ["b"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"b":7})", true, "s3_req_only"), "s3 req only");
        require(accepts_json_text(vocab, s, R"({"a":"x","b":7,"c":true})", true, "s3_all"),
                "s3 all");
        require(accepts_json_text(vocab, s, R"({"b":7,"c":false})"), "s3 b+c");
        require(!accepts_json_text(vocab, s, R"({"a":"x","c":true})"), "s3 missing req b");
    }

    // 4. Typed additionalProperties + key collision guard
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": {"type": "integer"}
        })");
        require(accepts_json_text(vocab, s, R"({"id":"u1","score":42,"rank":3})", true, "s4_ok"),
                "s4 typed additional");
        require(!accepts_json_text(vocab, s, R"({"id":"u1","score":"bad"})"),
                "s4 rejects string in int additionalProperties");
        require(!accepts_json_text(vocab, s, R"({"id":"u1","id":5})"),
                "s4 rejects duplicate declared key as additional");
    }

    // 5. Deeply nested objects (3 levels)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "profile": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}},
                            "required": ["city", "zip"],
                            "additionalProperties": false
                        }
                    },
                    "required": ["profile"],
                    "additionalProperties": false
                }
            },
            "required": ["user"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"user":{"profile":{"city":"Berlin","zip":10115}}})",
                                  true, "s5_nested"),
                "s5 3-level nested");
    }

    // 6. Arrays with minItems / maxItems
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 3
        })");
        require(!accepts_json_text(vocab, s, R"([1])"), "s6 minItems=2 rejects len 1");
        require(accepts_json_text(vocab, s, R"([1,2])", true, "s6_len2"), "s6 len 2");
        require(accepts_json_text(vocab, s, R"([1,2,3])", true, "s6_len3"), "s6 len 3");
        require(!accepts_json_text(vocab, s, R"([1,2,3,4])"), "s6 maxItems=3 rejects len 4");
    }

    // 7. Tuple arrays (prefixItems + items: false)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}],
            "minItems": 3,
            "items": false
        })");
        require(accepts_json_text(vocab, s, R"(["ok",42,true])", true, "s7_tuple"), "s7 tuple");
        require(!accepts_json_text(vocab, s, R"(["ok",42,true,99])"), "s7 rejects 4th item");
        require(!accepts_json_text(vocab, s, R"([42,"ok",true])"), "s7 rejects wrong order");
    }

    // 8. Strings with minLength / maxLength, UTF-8 multibyte, and JSON escapes
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "string",
            "minLength": 2,
            "maxLength": 4
        })");
        require(!accepts_json_text(vocab, s, R"("a")"), "s8 minLength=2 rejects 1");
        require(accepts_json_text(vocab, s, R"("ab")", true, "s8_len2"), "s8 len 2");
        require(accepts_json_text(vocab, s, R"("a\"b\n")", true, "s8_esc"), "s8 escapes len 4");
        require(accepts_json_text(vocab, s, R"("\u0041\u0042")", true, "s8_uhex"), "s8 unicode hex");
        // 3 UTF-8 codepoints ("ü€😀" = 9 bytes, 3 codepoints -> within [2,4])
        require(accepts_json_text(vocab, s, "\"\xC3\xBC\xE2\x82\xAC\xF0\x9F\x98\x80\"", true,
                                  "s8_utf8"),
                "s8 utf8 codepoints");
        require(!accepts_json_text(vocab, s, R"("abcde")"), "s8 maxLength=4 rejects 5");
        require(!accepts_json_text(vocab, s, "\"a\nb\""), "s8 rejects raw unescaped newline");
    }

    // 9. String enum & const
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "version": {"const": "v2"},
                "direction": {"enum": ["north_east", "north_west", "south"]}
            },
            "required": ["version", "direction"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"version":"v2","direction":"north_east"})", true,
                                  "s9_ok"),
                "s9 const+enum");
        require(!accepts_json_text(vocab, s, R"({"version":"v1","direction":"south"})"),
                "s9 rejects wrong const");
        require(!accepts_json_text(vocab, s, R"({"version":"v2","direction":"east"})"),
                "s9 rejects invalid enum");
    }

    // 10. Integer with exact range bounds (minimum / maximum / exclusiveMinimum / exclusiveMaximum)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "integer",
            "minimum": -15,
            "exclusiveMaximum": 25
        })");
        require(accepts_json_text(vocab, s, R"(-15)", true, "s10_min"), "s10 -15");
        require(accepts_json_text(vocab, s, R"(0)", true, "s10_zero"), "s10 0");
        require(accepts_json_text(vocab, s, R"(24)", true, "s10_max"), "s10 24");
        require(!accepts_json_text(vocab, s, R"(25)"), "s10 rejects exclusiveMaximum 25");
        require(!accepts_json_text(vocab, s, R"(-16)"), "s10 rejects -16");
        require(!accepts_json_text(vocab, s, R"(01)"), "s10 rejects leading zero");
    }

    // 11. Number (float, scientific, non-negative guard)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {
                "temp": {"type": "number"},
                "prob": {"type": "number", "minimum": 0}
            },
            "required": ["temp", "prob"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"temp":-12.5e-2,"prob":0.95})", true, "s11_ok"),
                "s11 valid numbers");
        require(!accepts_json_text(vocab, s, R"({"temp":1.0,"prob":-0.1})"),
                "s11 rejects negative prob");
    }

    // 12. Boolean & Null
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "err": {"type": "null"}},
            "required": ["ok", "err"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"ok":false,"err":null})", true, "s12_ok"),
                "s12 bool+null");
        require(!accepts_json_text(vocab, s, R"({"ok":true,"err":"none"})"),
                "s12 rejects non-null");
    }

    // 13. Multi-type nullable ["string", "null"]
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {"note": {"type": ["string", "null"]}},
            "required": ["note"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"note":"hi"})", true, "s13_str"), "s13 str");
        require(accepts_json_text(vocab, s, R"({"note":null})", true, "s13_null"), "s13 null");
        require(!accepts_json_text(vocab, s, R"({"note":123})"), "s13 rejects int");
    }

    // 14. anyOf discriminated object union
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"kind": {"const": "text"}, "body": {"type": "string"}},
                    "required": ["kind", "body"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {"kind": {"const": "num"}, "val": {"type": "integer"}},
                    "required": ["kind", "val"],
                    "additionalProperties": false
                }
            ]
        })");
        require(accepts_json_text(vocab, s, R"({"kind":"text","body":"hello"})", true, "s14_a"),
                "s14 branch A");
        require(accepts_json_text(vocab, s, R"({"kind":"num","val":99})", true, "s14_b"),
                "s14 branch B");
        require(!accepts_json_text(vocab, s, R"({"kind":"text","val":99})"),
                "s14 rejects mixed branches");
    }

    // 15. oneOf
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "oneOf": [{"type": "integer"}, {"type": "boolean"}]
        })");
        require(accepts_json_text(vocab, s, R"(42)", true, "s15_int"), "s15 int");
        require(accepts_json_text(vocab, s, R"(true)", true, "s15_bool"), "s15 bool");
        require(!accepts_json_text(vocab, s, R"("no")"), "s15 rejects str");
    }

    // 16. allOf merging properties & required
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "allOf": [
                {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
                {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": false}
            ]
        })");
        require(accepts_json_text(vocab, s, R"({"id":1,"name":"ok"})", true, "s16_ok"),
                "s16 allOf merge");
        require(!accepts_json_text(vocab, s, R"({"id":1})"), "s16 missing merged req");
    }

    // 17. $defs + $ref shared definition
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "$defs": {
                "Point": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {"start": {"$ref": "#/$defs/Point"}, "end": {"$ref": "#/$defs/Point"}},
            "required": ["start", "end"],
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({"start":{"x":0,"y":1},"end":{"x":2.5,"y":-3}})",
                                  true, "s17_ref"),
                "s17 $defs/$ref");
    }

    // 18. Recursive $defs/$ref tree schema (depth 3!)
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}
                    },
                    "required": ["val", "children"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        })");
        require(accepts_json_text(
                    vocab, s,
                    R"({"val":1,"children":[{"val":2,"children":[{"val":3,"children":[]}]}]})",
                    true, "s18_rec"),
                "s18 recursive tree");
        require(!accepts_json_text(vocab, s, R"({"val":1,"children":[{"val":"bad","children":[]}]})"),
                "s18 rejects bad nested type");
    }

    // 19. minProperties / maxProperties
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "minProperties": 1,
            "maxProperties": 2,
            "additionalProperties": {"type": "string"}
        })");
        require(!accepts_json_text(vocab, s, R"({})"), "s19 minProperties=1 rejects empty");
        require(accepts_json_text(vocab, s, R"({"a":"1"})", true, "s19_1"), "s19 1 prop");
        require(accepts_json_text(vocab, s, R"({"a":"1","b":"2"})", true, "s19_2"), "s19 2 props");
        require(!accepts_json_text(vocab, s, R"({"a":"1","b":"2","c":"3"})"),
                "s19 maxProperties=2 rejects 3");
    }

    // 20. Mixed-type enum
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "enum": ["auto", 0, 1, true, null]
        })");
        require(accepts_json_text(vocab, s, R"("auto")", true, "s20_str"), "s20 str");
        require(accepts_json_text(vocab, s, R"(0)", true, "s20_0"), "s20 0");
        require(accepts_json_text(vocab, s, R"(true)"), "s20 true");
        require(accepts_json_text(vocab, s, R"(null)"), "s20 null");
        require(!accepts_json_text(vocab, s, R"(2)"), "s20 rejects 2");
    }

    // 21. Empty strict object
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        })");
        require(accepts_json_text(vocab, s, R"({})", true, "s21_empty"), "s21 empty");
        require(!accepts_json_text(vocab, s, R"({"a":1})"), "s21 rejects prop");
    }

    // 22. Top-level array of structured records
    {
        auto s = text::CompiledSchema::from_json_schema(R"({
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "ok": {"type": "boolean"}},
                "required": ["id", "ok"],
                "additionalProperties": false
            }
        })");
        require(accepts_json_text(vocab, s, R"([{"id":1,"ok":true},{"id":2,"ok":false}])", true,
                                  "s22_arr_obj"),
                "s22 array of objects");
    }

    std::cout << "  22 complex schemas + differential oracle ok\n";
}

void test_thinking_and_fast_forward(const std::shared_ptr<const text::VocabIndex>& vocab) {
    auto schema = text::CompiledSchema::from_json_schema(R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tag": {"const": "v1"}
        },
        "required": ["name", "age", "tag"],
        "additionalProperties": false
    })");

    // 1. Thinking-safe: WaitingForThinkClose accepts arbitrary thinking text, transitions on </think>.
    {
        text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/true);
        require(m.is_waiting_for_think_close(), "starts in WaitingForThinkClose");
        const auto think_ids = vocab->tokenizer().encode("Let me think: {broken json! \"unclosed");
        for (TokenId id : think_ids) {
            require(!m.token_closes_thinking(id), "normal think token does not close thinking");
            require(m.advance_token(id), "advance think token");
            require(m.is_waiting_for_think_close(), "still waiting for think close");
        }
        const TokenId think_close = vocab->think_close_token_id();
        require(think_close >= 0, "synthetic tokenizer has </think>");
        require(m.token_closes_thinking(think_close), "detects </think> token");
        require(m.advance_token(think_close), "advance </think>");
        require(m.is_active(), "became Active right after </think>");

        // Deterministic fast-forward should now produce '{"name":"' tokens!
        const auto forced = m.compute_forced_tokens(7);
        require(!forced.empty(), "forced tokens non-empty for strict object start");
        std::string forced_text = vocab->tokenizer().decode(forced);
        require(forced_text == "{\"name\":\"",
                "expected forced '{\"name\":\"', got '" + forced_text + "'");
        for (TokenId id : forced) {
            require(m.is_token_allowed(id) && m.advance_token(id), "advance forced prefix");
        }
        // Inside StringBody for name: no forced tokens (free string value!).
        require(m.compute_forced_tokens(7).empty(), "no forced tokens inside free string value");

        // Feed value closing quote -> should fast-forward ',"age":'
        const auto val_ids =
            vocab->tokenizer().encode("Ada\"", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : val_ids) require(m.advance_token(id), "advance name value");
        const auto forced2 = m.compute_forced_tokens(7);
        const std::string forced2_text = vocab->tokenizer().decode(forced2);
        require(forced2_text == ",\"age\":",
                "expected forced ',\"age\":', got '" + forced2_text + "'");
        for (TokenId id : forced2) require(m.advance_token(id), "advance forced age key");

        // Feed integer + comma -> should fast-forward '"tag":"v1"}' all the way to RootDone!
        const auto age_ids =
            vocab->tokenizer().encode("36,", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : age_ids) require(m.advance_token(id), "advance age+comma");
        const auto forced3 = m.compute_forced_tokens(7);
        const std::string forced3_text = vocab->tokenizer().decode(forced3);
        require(forced3_text == "\"tag\":\"v1\"}",
                "expected forced '\"tag\":\"v1\"}', got '" + forced3_text + "'");
        for (TokenId id : forced3) require(m.advance_token(id), "advance forced tail");
        require(m.is_root_done(), "reached RootDone after forced closing brace");

        // RootDone forces primary EOS!
        const auto eos_forced = m.compute_forced_tokens(7);
        require(eos_forced.size() == 1 && eos_forced[0] == vocab->eos_token_ids().front(),
                "RootDone forces primary EOS");
        require(m.advance_token(eos_forced[0]), "advance EOS");
        require(m.phase() == text::StructuredOutputMatcher::Phase::Finished, "Finished after EOS");
    }

    // 2. Split </think> across non-special text tokens (fallback path).
    {
        text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/true);
        const auto t1 = vocab->tokenizer().encode("</thi", text::EncodeOptions{.parse_added_tokens = false});
        const auto t2 = vocab->tokenizer().encode("nk>", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : t1) {
            require(!m.token_closes_thinking(id), "partial </thi does not close");
            require(m.advance_token(id), "advance partial");
        }
        bool closed = false;
        for (TokenId id : t2) {
            if (m.token_closes_thinking(id)) closed = true;
            require(m.advance_token(id), "advance remainder");
        }
        require(closed && m.is_active(), "split </think> transitions to Active");
    }

    // 3. CompactBitmask round-trip across all modes.
    {
        const std::size_t v_total = 4096;
        const std::size_t v_local = 2048;
        const std::size_t words   = v_total / 32;
        std::vector<std::uint32_t> full(words, 0u);
        std::vector<std::uint32_t> decoded(v_local / 32, 0u);

        // Sparse -> AllowList
        full[64] = 0x00010005u;
        auto cm1 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm1.mode == text::CompactBitmask::Mode::AllowList && cm1.data.size() == 3,
                "AllowList encoding");
        cm1.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "AllowList round-trip");

        // Dense -> DenyList
        std::fill(full.begin(), full.end(), 0xFFFFFFFFu);
        full[65] &= ~(1u << 7);
        auto cm2 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm2.mode == text::CompactBitmask::Mode::DenyList && cm2.data.size() == 1,
                "DenyList encoding");
        cm2.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "DenyList round-trip");

        // 50/50 -> RawBitset
        for (std::size_t i = 0; i < words; ++i) full[i] = 0x55555555u;
        auto cm3 = text::CompactBitmask::encode_shard(full.data(), v_local, v_local);
        require(cm3.mode == text::CompactBitmask::Mode::RawBitset && cm3.data.size() == v_local / 32,
                "RawBitset encoding");
        cm3.decode_into(decoded.data(), v_local);
        require(std::equal(decoded.begin(), decoded.end(), full.begin() + 64),
                "RawBitset round-trip");
    }

    std::cout << "  thinking-safe + deterministic fast-forward + CompactBitmask ok\n";
}

void test_http_request_validation() {
    const serve::RequestLimits limits{};
    auto parse = [&](const std::string& body_str) {
        return serve::parse_chat_completion_request(serve::RequestJson::parse(body_str), limits);
    };
    auto expect_400 = [&](const std::string& body_str, const std::string& expected_code,
                          const std::string& label) {
        try {
            (void)parse(body_str);
            require(false, label + ": expected 400 ApiException");
        } catch (const serve::ApiException& ex) {
            require(ex.error().status == 400,
                    label + ": expected HTTP 400, got " + std::to_string(ex.error().status));
            if (!expected_code.empty()) {
                require(ex.error().code == expected_code,
                        label + ": expected code '" + expected_code + "', got '" + ex.error().code +
                            "'");
            }
        }
    };

    // Valid response_format variants + thinking_budget
    {
        auto r_text = parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}})");
        require(r_text.generation.response_format.type == ResponseFormatType::Text, "text format");

        auto r_obj = parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"},"thinking_budget":128})");
        require(r_obj.generation.response_format.type == ResponseFormatType::JsonObject, "json_object");
        require(r_obj.generation.thinking_budget == 128u, "top-level thinking_budget");

        auto r_schema = parse(R"({
            "model":"m",
            "messages":[{"role":"user","content":"hi"}],
            "chat_template_kwargs":{"thinking_budget":64},
            "response_format":{
                "type":"json_schema",
                "json_schema":{"name":"person","strict":true,"schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}
            }
        })");
        require(r_schema.generation.response_format.type == ResponseFormatType::JsonSchema,
                "json_schema type");
        require(r_schema.generation.response_format.name == "person", "json_schema name");
        require(r_schema.generation.thinking_budget == 64u, "chat_template_kwargs thinking_budget");
    }

    // Invalid response_format & schema errors -> 400 Bad Request
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}})",
               "response_format_not_supported", "unknown response_format type");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x"}}})",
               "invalid_json_schema", "missing schema");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"bogus"}}}})",
               "invalid_json_schema", "bogus type");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"#/$defs/Missing"}}}})",
               "invalid_json_schema", "unresolvable $ref");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}}}})",
               "invalid_json_schema", "unguarded mutual $ref cycle");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"string","minLength":5,"maxLength":2}}}})",
               "invalid_json_schema", "minLength > maxLength");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"integer","minimum":10,"maximum":5}}}})",
               "invalid_json_schema", "minimum > maximum");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"enum":[]}}}})",
               "invalid_json_schema", "empty enum");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"thinking_budget":0})",
               "", "thinking_budget 0");
    expect_400(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"thinking_budget":64,"chat_template_kwargs":{"thinking_budget":32}})",
               "", "conflicting thinking_budget");

    std::cout << "  HTTP response_format & thinking_budget validation ok\n";
}

void test_tool_call_parser_hardening() {
    const std::vector<std::string> tools = {
        R"({
            "type": "function",
            "function": {
                "name": "run_code",
                "parameters": {
                    "$defs": {"Mode": {"type": "string", "enum": ["fast", "safe"]}},
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "timeout": {"type": ["integer", "null"]},
                        "retries": {"type": ["integer", "string"]},
                        "flags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object"},
                        "dry_run": {"type": "boolean"},
                        "mode": {"$ref": "#/$defs/Mode"}
                    },
                    "required": ["code"]
                }
            }
        })",
        R"({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"]
                }
            }
        })",
    };
    auto contract = text::build_tool_call_output_contract(tools, true);

    // 1. Parallel multi-tool calls + escaped quotes/newlines + unbalanced <parameter=x> in string + union/null/$ref types
    {
        const std::string output =
            "Calling tools now.\n"
            "<tool_call>\n"
            "<function=run_code>\n"
            "<parameter=code>\n"
            "def f(x):\n"
            "    s = \"<parameter=fake> \\\"quoted\\\"\"\n"
            "    return s\n"
            "</parameter>\n"
            "<parameter=timeout>\nNone\n</parameter>\n"
            "<parameter=retries>\n3\n</parameter>\n"
            "<parameter=flags>\n[\"--strict\", \"-O2\"]\n</parameter>\n"
            "<parameter=meta>\n{\"env\": \"prod\", \"n\": 2}\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=mode>\nsafe\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>\nZurich\n</parameter>\n"
            "<parameter=days>\n5\n</parameter>\n"
            "</function>\n"
            "</tool_call>";

        auto parsed = text::parse_qwen_tool_call_output(output, 128, *contract);
        require(parsed.is_tool_call_response, "parallel tool calls recognized");
        require(parsed.tool_calls.size() == 2, "2 parallel tool calls");
        require(parsed.tool_calls[0].name == "run_code", "call 0 name");
        const Json a0 = Json::parse(parsed.tool_calls[0].arguments_json);
        require(a0.at("code").get<std::string>().find("<parameter=fake>") != std::string::npos,
                "unbalanced <parameter=fake> preserved inside code");
        require(a0.at("timeout").is_null(), "None normalized to null for [integer, null]");
        require(a0.at("retries").is_number_integer() && a0.at("retries") == 3, "union integer");
        require(a0.at("flags").is_array() && a0.at("flags").size() == 2, "array arg");
        require(a0.at("meta").is_object() && a0.at("meta").at("n") == 2, "object arg");
        require(a0.at("dry_run").is_boolean() && a0.at("dry_run") == true, "bool arg");
        require(a0.at("mode") == "safe", "$ref string arg");

        require(parsed.tool_calls[1].name == "get_weather", "call 1 name");
        const Json a1 = Json::parse(parsed.tool_calls[1].arguments_json);
        require(a1.at("city") == "Zurich" && a1.at("days") == 5, "call 1 args");
    }

    // 2. Multiple <function=...> inside ONE <tool_call>...</tool_call>
    {
        const std::string output =
            "<tool_call>\n"
            "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
            "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n"
            "</tool_call>";
        auto parsed = text::parse_qwen_tool_call_output(output, 128, *contract);
        require(parsed.is_tool_call_response && parsed.tool_calls.size() == 2,
                "multi-function inside single tool_call");
        require(Json::parse(parsed.tool_calls[0].arguments_json).at("city") == "Paris", "fn 0");
        require(Json::parse(parsed.tool_calls[1].arguments_json).at("city") == "Tokyo", "fn 1");
    }

    // 3. Prose <tool_call> mention before a real tool call + 1-byte streaming boundary test!
    {
        const std::string output =
            "Note: use <tool_call> tags to invoke tools.\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n</function>\n</tool_call>";
        text::ToolCallOutputDecoder dec(contract, 128);
        std::string streamed;
        for (char ch : output) {
            streamed += dec.feed(std::string_view(&ch, 1));
        }
        auto term = dec.finish();
        streamed += term.content;
        require(term.tool_calls.size() == 1, "1-byte streaming parsed tool call after prose mention");
        require(term.tool_calls[0].name == "get_weather", "streamed tool name");
        require(Json::parse(term.tool_calls[0].arguments_json).at("city") == "London",
                "streamed city");
        require(streamed.find("Note: use <tool_call> tags") != std::string::npos,
                "prose preserved before real tool call");
    }

    std::cout << "  hardened multi-tool XML parser + 1-byte streaming ok\n";
}

void test_compact_thinking_soft_landing_on_frontend(const text::Frontend& fe) {
    PromptInput in;
    in.messages.push_back({ChatRole::User, "Solve 2+2."});
    auto prompt = fe.prepare(in);
    require(prompt.starts_in_reasoning, "default prompt starts in reasoning");

    const auto compact_ctrl = fe.thinking_close_compact_tokens();
    require(!compact_ctrl.empty() && compact_ctrl.size() <= 4,
            "compact thinking close <= 4 tokens");

    ThinkingControlOptions think_opts;
    think_opts.budget = 5;
    text::OutputSession sess =
        fe.make_output_session(prompt, fe.default_stop_policy(), OutputOptions{}, think_opts);
    // Tight budget: max_tokens=10 with thinking_budget=5 MUST succeed with compact close (needs 5+3+1=9 <= 10)!
    sess.validate_generation_capacity(10);

    const auto think_ids = fe.tokenize_text("one two three four five six");
    require(think_ids.size() >= 5, "enough thinking tokens");
    std::string reasoning, content;
    std::uint32_t rem = 10;
    for (int i = 0; i < 5; ++i) {
        const TokenId tid = think_ids[static_cast<std::size_t>(i)];
        auto dec =
            sess.preview_model(std::span<const TokenId>(&tid, 1), rem, FinishReason::OutputLimit);
        for (const auto& d : sess.commit_preview()) {
            (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
        }
        --rem;
        if (i < 4) {
            require(dec.continuation == text::ContinuationAction::Decode, "continue thinking");
        } else {
            require(dec.continuation == text::ContinuationAction::ApplyTargetControl,
                    "trigger soft-landing at budget=5");
        }
    }
    const auto ctrl = sess.pending_control_tokens();
    require(ctrl.size() == compact_ctrl.size(), "pending control span matches compact");
    auto cdec = sess.preview_control(ctrl, rem);
    for (const auto& d : sess.commit_preview()) {
        (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
    }
    rem -= cdec.accepted_tokens;
    require(sess.thinking_stats().applied && sess.thinking_stats().injected_tokens == ctrl.size(),
            "thinking stats recorded soft-landing");

    const auto ans_ids = fe.tokenize_text(R"({"ok":true})");
    for (TokenId tid : ans_ids) {
        if (rem == 0) break;
        auto dec =
            sess.preview_model(std::span<const TokenId>(&tid, 1), rem, FinishReason::OutputLimit);
        for (const auto& d : sess.commit_preview()) {
            (d.channel == OutputChannel::Reasoning ? reasoning : content) += d.text;
        }
        --rem;
        if (dec.finished()) break;
    }
    require(!reasoning.empty(), "captured reasoning");
    require(content.find('{') != std::string::npos, "emitted JSON content after soft-landing");
    std::cout << "  compact thinking-budget soft-landing ok\n";
}

void test_random_walk_fuzz(const std::shared_ptr<const text::VocabIndex>& vocab) {
    // Stress-test random valid token sampling from fill_token_mask across 8 diverse schemas
    // (verifying every finished output parses via nlohmann::json and never deadlocks or crashes).
    const std::vector<std::string> schemas = {
        R"({"type":"object","properties":{"a":{"type":"string","minLength":1,"maxLength":8},"b":{"type":"integer","minimum":-20,"maximum":20},"c":{"type":"boolean"}},"required":["a","b","c"],"additionalProperties":false})",
        R"({"type":"object","properties":{"arr":{"type":"array","items":{"enum":["x","y","z"]},"minItems":1,"maxItems":3},"n":{"type":["number","null"]}},"required":["arr","n"],"additionalProperties":false})",
        R"({"anyOf":[{"type":"object","properties":{"t":{"const":"a"},"v":{"type":"integer","minimum":0,"maximum":9}},"required":["t","v"],"additionalProperties":false},{"type":"object","properties":{"t":{"const":"b"},"s":{"type":"string","maxLength":5}},"required":["t","s"],"additionalProperties":false}]})",
        R"({"$defs":{"N":{"type":"object","properties":{"v":{"type":"integer","minimum":0,"maximum":5},"kids":{"type":"array","items":{"$ref":"#/$defs/N"},"maxItems":2}},"required":["v","kids"],"additionalProperties":false}},"$ref":"#/$defs/N"})",
    };

    std::mt19937 rng(0xC0FFEE42u);
    std::vector<std::uint32_t> mask(vocab->mask_words(), 0u);
    std::vector<TokenId> allowed;
    const TokenId primary_eos = vocab->eos_token_ids().front();
    int finished_ok = 0;

    for (std::size_t si = 0; si < schemas.size(); ++si) {
        auto compiled = text::CompiledSchema::from_json_schema(schemas[si]);
        for (int trial = 0; trial < 15; ++trial) {
            text::StructuredOutputMatcher m(vocab, compiled, false);
            std::vector<TokenId> gen;
            for (int step = 0; step < 128 && m.is_active(); ++step) {
                const auto forced = m.compute_forced_tokens(4);
                if (!forced.empty() && (trial % 2 == 0)) {
                    for (TokenId ft : forced) {
                        require(m.is_token_allowed(ft), "fuzz forced token must be allowed");
                        require(m.advance_token(ft), "fuzz advance forced");
                        if (m.phase() == text::StructuredOutputMatcher::Phase::Finished) break;
                        gen.push_back(ft);
                    }
                    continue;
                }
                const std::size_t cnt = m.fill_token_mask(mask.data(), mask.size());
                require(cnt > 0, "fuzz non-empty mask");
                allowed.clear();
                for (std::size_t id = 0; id < vocab->vocab_size(); ++id) {
                    if ((mask[id >> 5] & (1u << (id & 31u))) != 0u) {
                        allowed.push_back(static_cast<TokenId>(id));
                    }
                }
                require(allowed.size() == cnt, "fuzz mask popcount matches");
                // Prefer EOS when accepting after step 20 so random walks always terminate cleanly.
                TokenId pick = allowed[rng() % allowed.size()];
                if (step > 20 && m.is_accepting() && m.is_token_allowed(primary_eos)) {
                    pick = primary_eos;
                } else if (step > 30) {
                    // Prefer structural closing tokens to finish deep recursion quickly.
                    for (TokenId cand : allowed) {
                        const auto dv = vocab->tokenizer().decoded_token(cand);
                        if (!dv.bytes.empty() && (dv.bytes[0] == '"' || dv.bytes[0] == '}' ||
                                                  dv.bytes[0] == ']' || dv.bytes[0] == ',')) {
                            pick = cand;
                            break;
                        }
                    }
                }
                require(m.advance_token(pick), "fuzz advance picked allowed token");
                if (m.phase() != text::StructuredOutputMatcher::Phase::Finished) {
                    gen.push_back(pick);
                }
            }
            if (m.phase() == text::StructuredOutputMatcher::Phase::Finished) {
                const std::string text = vocab->tokenizer().decode(gen);
                try {
                    const Json parsed = Json::parse(text);
                    require(!parsed.is_discarded(), "fuzz output must parse as valid JSON");
                } catch (const Json::out_of_range&) {
                    // Valid RFC 8259 syntax whose random exponent (e.g. 9e999) exceeds IEEE-754 double.
                }
                ++finished_ok;
            }
        }
    }
    require(finished_ok >= 40, "fuzz finished walks count: " + std::to_string(finished_ok));
    std::cout << "  random-walk constrained fuzzing ok (" << finished_ok << "/60 valid JSON)\n";
}

void test_real_qwen4_vocab_oracle_and_perf() {
    const char* configured = std::getenv("QWENGINE_TEST_TOKENIZER");
    std::filesystem::path tok_dir;
    if (configured != nullptr && std::string_view(configured) == "skip") {
        std::cout << "  real 248K Qwen4 vocab oracle skipped (requested)\n";
        return;
    } else if (configured != nullptr && configured[0] != '\0') {
        tok_dir = configured;
    } else if (const char* model_dir = std::getenv("QWENGINE_MODEL_DIR");
               model_dir != nullptr && model_dir[0] != '\0' &&
               std::filesystem::exists(std::filesystem::path(model_dir) / "tokenizer-compat" /
                                       "tokenizer.json")) {
        tok_dir = std::filesystem::path(model_dir) / "tokenizer-compat";
    } else {
        std::cout << "  real 248K Qwen4 vocab oracle skipped (set QWENGINE_TEST_TOKENIZER or QWENGINE_MODEL_DIR)\n";
        return;
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    auto fe            = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});
    const auto t_load1 = std::chrono::steady_clock::now();

    // Measure standalone VocabIndex::build latency.
    const auto t_idx0 = std::chrono::steady_clock::now();
    auto vocab        = text::VocabIndex::build(fe.shared_tokenizer(),
                                                fe.default_stop_policy().token_ids);
    const auto t_idx1 = std::chrono::steady_clock::now();
    const double idx_ms =
        std::chrono::duration<double, std::milli>(t_idx1 - t_idx0).count();
    const double load_ms =
        std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "  real Qwen4 vocab_size=" << vocab->vocab_size()
              << " mask_words=" << vocab->mask_words() << " VocabIndex::build=" << idx_ms
              << " ms (Frontend::load=" << load_ms << " ms)"
              << " buckets(ws=" << vocab->ws_only().size()
              << " num_s=" << vocab->number_start_tokens().size()
              << " num_c=" << vocab->number_cont_tokens().size()
              << " cls_sfx=" << vocab->str_close_suffix().size() << ")\n";
    require(vocab->vocab_size() > 240000, "real Qwen4 vocab loaded");
    require(vocab->think_close_token_id() == 248069, "Qwen4 </think> token id == 248069");
    require(fe.thinking_close_compact_tokens().size() <= 4,
            "Qwen4 compact thinking close <= 4 tokens");
    test_compact_thinking_soft_landing_on_frontend(fe);
#if !defined(__SANITIZE_ADDRESS__)
    require(idx_ms < 500.0, "VocabIndex::build must be fast");
#endif

    // Complex real-world schema exercising EVERY FSM state on Qwen4's full 248,077-token vocab!
    auto schema = text::CompiledSchema::from_json_schema(R"({
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "minLength": 2, "maxLength": 6},
                    "qty": {"type": "integer", "minimum": -5, "maximum": 100},
                    "price": {"type": "number", "minimum": 0},
                    "status": {"enum": ["pending", "shipped", "cancelled"]}
                },
                "required": ["code", "qty", "price", "status"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}, "minItems": 1, "maxItems": 3},
            "note": {"type": ["string", "null"]},
            "verified": {"type": "boolean"}
        },
        "required": ["order_id", "items", "note", "verified"],
        "additionalProperties": false
    })");

    const std::string sample_json =
        R"({"order_id":"ORD-\"99\"\u0041","items":[{"code":"AB1","qty":12,"price":4.5,"status":"shipped"}],"note":"ok","verified":true})";
    const auto ids =
        vocab->tokenizer().encode(sample_json, text::EncodeOptions{.parse_added_tokens = false});
    require(!ids.empty(), "encoded sample_json");

    text::StructuredOutputMatcher m(vocab, schema, /*starts_in_reasoning=*/false);
    std::vector<std::uint32_t> mask(vocab->mask_words(), 0u);
    std::vector<double> step_us;
    step_us.reserve(ids.size() + 1);

    for (std::size_t step = 0; step <= ids.size(); ++step) {
        // 1. Differential bit-for-bit oracle against brute-force over all 248,077 tokens!
        assert_mask_matches_bruteforce(m, *vocab, "qwen4_step_" + std::to_string(step));

        // 2. Measure hot-path CPU fill_token_mask latency (best of 5 warm runs).
        double best_us = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)m.fill_token_mask(mask.data(), mask.size());
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            if (us < best_us) best_us = us;
        }
        step_us.push_back(best_us);

        if (step < ids.size()) {
            require(m.advance_token(ids[step]), "qwen4 advance step " + std::to_string(step));
        }
    }
    require(m.is_root_done(), "qwen4 matcher reached RootDone");

    std::sort(step_us.begin(), step_us.end());
    double sum_us = 0.0;
    for (double u : step_us) sum_us += u;
    const double mean_us = sum_us / static_cast<double>(step_us.size());
    const double p50_us  = step_us[step_us.size() / 2];
    const double p95_us  = step_us[(step_us.size() * 95) / 100];
    const double max_us  = step_us.back();
    std::cout << "  real Qwen4 248K bit-for-bit oracle PASS (" << step_us.size()
              << " steps): mask latency mean=" << mean_us << " us p50=" << p50_us
              << " us p95=" << p95_us << " us max=" << max_us << " us\n"
              << std::flush;

    // Also test differential oracle on an open-string Escape / UnicodeHex / split UTF-8 state on real 248K vocab!
    {
        auto s_str = text::CompiledSchema::from_json_schema(R"({"type":"string"})");
        text::StructuredOutputMatcher ms(vocab, s_str, false);
        for (std::string_view piece : {"\"", "hello\\", "u00", "41"}) {
            const auto pids = vocab->tokenizer().encode(
                piece, text::EncodeOptions{.parse_added_tokens = false});
            for (TokenId id : pids) {
                assert_mask_matches_bruteforce(ms, *vocab, std::string("qwen4_str_") + std::string(piece));
                require(ms.advance_token(id), "qwen4 str advance");
            }
        }
        // Pick a real partial-UTF-8 lead token and complete it with a matching continuation token!
        if (!vocab->str_partial_utf8_lead().empty()) {
            const TokenId lead_id = vocab->str_partial_utf8_lead().front();
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_before_utf8_lead");
            require(ms.advance_token(lead_id), "qwen4 advance partial utf8 lead");
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_after_utf8_lead");
            bool completed = false;
            for (TokenId cid : vocab->str_partial_utf8_cont()) {
                if (ms.is_token_allowed(cid)) {
                    require(ms.advance_token(cid), "qwen4 advance partial utf8 cont");
                    completed = true;
                    break;
                }
            }
            require(completed, "qwen4 completed partial utf8 sequence");
            assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_after_utf8_cont");
        }
        const auto close_ids =
            vocab->tokenizer().encode("\"", text::EncodeOptions{.parse_added_tokens = false});
        for (TokenId id : close_ids) require(ms.advance_token(id), "qwen4 str close");
        assert_mask_matches_bruteforce(ms, *vocab, "qwen4_str_end");
    }
    std::cout << "  real Qwen4 escape/hex/utf8 differential oracle PASS\n" << std::flush;
}

}  // namespace

int main() {
    std::cout << "[test_structured_output]\n";
    auto tok   = make_synthetic_tokenizer();
    auto vocab = text::VocabIndex::build(tok, tok->default_stop_token_ids());
    test_22_schemas(vocab);
    test_thinking_and_fast_forward(vocab);
    test_http_request_validation();
    test_tool_call_parser_hardening();
    test_random_walk_fuzz(vocab);
    test_real_qwen4_vocab_oracle_and_perf();
    std::cout << "PASS\n";
    return 0;
}
