#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace qwengine::comm {

// Only the rank 0 engine thread ticks this, after an uninterrupted idle wait.
// Rank 1 reads a zero-length plan frame and replies on the otherwise unused
// reverse byte stream. At most one reply is outstanding across active steps.
class IdleHeartbeat {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr auto interval = std::chrono::seconds(3);
    static constexpr auto timeout = std::chrono::seconds(9);

    void tick(int fd, Clock::time_point now);
    static void reply(int fd);

private:
    std::optional<Clock::time_point> sent_;
};

} // namespace qwengine::comm
