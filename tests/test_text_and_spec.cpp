// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/openai_chat.h"
#include "serve/serve_options.h"
#include "serve/translate.h"
#include "text/frontend.h"
#include "text/image_processor.h"

#include <cstdlib>
#include "text/output_session.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");

    // Loop CLI flags + --loop-xhigh-only validation.
    {
        EngineOptions lo;
        const char* largv[] = {"--model-dir", "/tmp/fake", "--loop", "/tmp/adapter",
                               "--loop-depth", "3", "--loop-cd-omega", "0.15",
                               "--loop-cd-ref", "prev", "--loop-xhigh-only"};
        int j = 0;
        while (j < 11) {
            std::string_view arg = largv[j++];
            auto val = [&](const char*) { return largv[j++]; };
            require(serve::parse_engine_flag(arg, val, lo), "parse loop flags");
        }
        serve::validate_engine_options(lo);
        require(lo.loop_dir == "/tmp/adapter" && lo.loop_depth == 3 &&
                    lo.loop_cd_omega.has_value() && *lo.loop_cd_omega == 0.15F &&
                    lo.loop_cd_ref_first.has_value() && !*lo.loop_cd_ref_first &&
                    lo.loop_xhigh_only,
                "parsed loop EngineOptions");

        // Reject --loop-xhigh-only without --loop.
        EngineOptions bad_no_loop = opts;
        bad_no_loop.loop_xhigh_only = true;
        bool threw = false;
        try {
            serve::validate_engine_options(bad_no_loop);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "--loop-xhigh-only without --loop must throw");

        // Reject --loop-xhigh-only with --loop-depth 1.
        EngineOptions bad_d1 = lo;
        bad_d1.loop_depth = 1;
        threw = false;
        try {
            serve::validate_engine_options(bad_d1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "--loop-xhigh-only with --loop-depth 1 must throw");
    }

    // OpenAI Chat request per-request loop_depth / loop_cd_omega / loop_cd_ref & xhigh routing.
    {
        serve::ServeOptions srv;
        srv.engine.model_dir       = "/tmp/fake";
        srv.engine.loop_dir        = "/tmp/adapter";
        srv.engine.loop_xhigh_only = true;

        serve::RequestLimits lim;
        const auto base_msg = serve::RequestJson::parse(
            R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}]})");

        // Default (high) under --loop-xhigh-only => explicitly forced to depth 1.
        {
            auto req = serve::parse_chat_completion_request(base_msg, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth.has_value() && *opt.execution.loop.depth == 1,
                    "default effort under --loop-xhigh-only must force depth=1");
        }
        // reasoning_effort=xhigh under --loop-xhigh-only => unset depth (uses adapter default).
        {
            auto j = base_msg;
            j["reasoning_effort"] = "xhigh";
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(!opt.execution.loop.depth.has_value(),
                    "xhigh under --loop-xhigh-only must use adapter default depth");
        }
        // Explicit loop_depth + loop_cd_omega + loop_cd_ref overrides xhigh-only gating.
        {
            auto j = base_msg;
            j["reasoning_effort"] = "low";
            j["loop_depth"]       = 2;
            j["loop_cd_omega"]    = 0.25;
            j["loop_cd_ref"]      = "prev";
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth == 2 &&
                        opt.execution.loop.cd_omega == 0.25F &&
                        opt.execution.loop.cd_ref_first == false,
                    "explicit per-request loop fields must override xhigh-only");
        }
        // Explicit loop_depth=1 overrides xhigh effort.
        {
            auto j = base_msg;
            j["reasoning_effort"] = "xhigh";
            j["loop_depth"]       = 1;
            auto req = serve::parse_chat_completion_request(j, lim);
            auto sem = serve::resolve_prompt_semantics(req.generation, srv);
            auto opt = serve::to_request_options(req.generation, srv, sem);
            require(opt.execution.loop.depth == 1, "explicit loop_depth=1 must win over xhigh");
        }
        // Reject invalid loop_depth / loop_cd_omega / loop_cd_ref.
        for (const char* bad_field_json : {
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_depth":0})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_depth":9})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_omega":-0.1})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_omega":2.5})",
                 R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"loop_cd_ref":"middle"})",
             }) {
            bool rejected = false;
            try {
                (void)serve::parse_chat_completion_request(serve::RequestJson::parse(bad_field_json),
                                                           lim);
            } catch (const serve::ApiException&) {
                rejected = true;
            }
            require(rejected, "invalid loop request field must throw ApiException");
        }
    }
    std::cout << "  reasoning_effort, cli_common & per-request loop routing ok\n";
}

void test_image_input() {
    // One RGB pixel in binary PPM format.
    const std::string url = "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQr/AAA=";
    std::jthread concurrent_decode([&] {
        for (int i = 0; i < 8; ++i) require(text::process_image_url(url).num_tokens() > 0, "parallel decode");
    });
    const auto image = text::process_image_url(url);
    require(image.num_tokens() > 0 && !image.patches_bf16.empty(), "valid image produced patches");
    for (auto invalid : {url + "x", url + "=="}) {
        try {
            (void)text::process_image_url(invalid);
        } catch (const std::invalid_argument&) {
            continue;
        }
        require(false, "invalid image padding accepted");
    }
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    std::cout << "  speculation_controller ok\n";
}

void test_qwen4_frontend_if_present() {
    const char* configured = std::getenv("QWENGINE_TEST_TOKENIZER");
    const std::filesystem::path tok_dir = configured ? configured : "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        require(!configured, "requested tokenizer fixture is missing");
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_image_input();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
