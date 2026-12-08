// Modified for qwengine from cinference:apps/serve/main.cpp @ 383e5db. See NOTICE.
// qwengine changes: spdlog lines instead of the operational log; StartupError → exit code 2.
#include "qwengine/engine.h"
#include "serve/app_support.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/serve_options.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop_requested{false};
static_assert(decltype(g_stop_requested)::is_always_lock_free);

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

} // namespace

int main(int argc, char** argv) {
    qwengine::serve::ServeOptions options;
    try {
        options = qwengine::serve::parse_serve_options(argc, argv);
    } catch (const std::exception& exception) {
        std::cerr << "qwengine-serve: " << exception.what() << '\n';
        std::cerr << qwengine::serve::serve_usage_text(argv[0]);
        return 1;
    }
    if (options.help_requested) {
        std::cout << qwengine::serve::serve_usage_text(argv[0]);
        return 0;
    }
    const auto logger = qwengine::serve::make_logger("qwengine-serve", options.log_level);

    try {
        constexpr double kGiB = double(1ull << 30);
        if (options.engine.tp_size > 1 && options.engine.tp_rank > 0) {
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);
            logger->info("starting TP={} rank {} worker (master {}:{})", options.engine.tp_size,
                         options.engine.tp_rank, options.engine.tp_master_addr,
                         options.engine.tp_master_port);
            qwengine::Engine engine(options.engine);
            const qwengine::LoadSummary load     = engine.load_summary();
            const qwengine::MemorySummary memory = engine.memory_summary();
            logger->info(
                "worker rank {} ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                options.engine.tp_rank, load.model_name, load.load_seconds,
                double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                double(memory.state_bytes + memory.workspace_bytes) / kGiB);
            while (!g_stop_requested.load(std::memory_order_relaxed) && engine.is_available()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            logger->info("worker rank {} stopped", options.engine.tp_rank);
            return 0;
        }

        qwengine::serve::HttpServer server(options, logger);
        if (!server.bind()) {
            logger->error("cannot bind {}:{}", options.host, options.port);
            return 1;
        }

        qwengine::serve::GenerationService service(options);
        const qwengine::LoadSummary load     = service.load_summary();
        const qwengine::MemorySummary memory = service.memory_summary();
        logger->info("engine ready: {} ({:.1f} s), VRAM {:.2f} GiB weights + {:.2f} GiB state/ws",
                     load.model_name, load.load_seconds,
                     double(memory.dense_weight_bytes + memory.expert_weight_bytes) / kGiB,
                     double(memory.state_bytes + memory.workspace_bytes) / kGiB);

        using Clock          = std::chrono::steady_clock;
        const auto warmup_t0 = Clock::now();
        service.warmup();
        logger->info("warmup {:.2f} s",
                     std::chrono::duration<double>(Clock::now() - warmup_t0).count());
        server.attach(service);

        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        if (!options.api_key.empty()) logger->info("bearer API key required");

        std::jthread monitor([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                if (g_stop_requested.load(std::memory_order_relaxed)) {
                    server.stop();
                    return;
                }
                if (!service.is_available()) {
                    // Give probes a bounded window to observe 503 before the supervisor restarts us.
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    server.stop();
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        });
        const bool ok = server.listen();
        if (!service.is_available()) {
            logger->error("engine stopped while serving");
            return 1;
        }
        if (!ok) {
            logger->error("listen failed on {}:{}", options.host, options.port);
            return 1;
        }
        logger->info("server stopped");
        return 0;
    } catch (const qwengine::StartupError& error) {
        logger->critical("startup failed: {}", error.what());
        return error.exit_code();
    } catch (const std::exception& exception) {
        logger->critical("{}", exception.what());
        return 1;
    }
}
