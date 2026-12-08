#include "comm/idle_heartbeat.h"

#include <sys/socket.h>

#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace qwengine::comm {
namespace {
constexpr std::uint8_t kAck = 0xa5;

void send_idle(int fd, const void* data, std::size_t size) {
    ssize_t written;
    do {
        written = ::send(fd, data, size, MSG_NOSIGNAL | MSG_DONTWAIT);
    } while (written < 0 && errno == EINTR);
    if (written < 0) throw std::system_error(errno, std::generic_category(), "TP idle heartbeat send");
    if (static_cast<std::size_t>(written) != size) {
        throw std::runtime_error("incomplete TP idle heartbeat frame");
    }
}
} // namespace

void IdleHeartbeat::tick(int fd, Clock::time_point now) {
    if (sent_) {
        std::uint8_t ack{};
        ssize_t n;
        do {
            n = ::recv(fd, &ack, sizeof(ack), MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (now - *sent_ >= timeout) throw std::runtime_error("rank 1 idle heartbeat timed out");
            return;
        }
        if (n < 0) throw std::system_error(errno, std::generic_category(), "rank 1 idle heartbeat");
        if (n == 0) throw std::runtime_error("rank 1 closed the idle heartbeat connection");
        if (ack != kAck) throw std::runtime_error("invalid rank 1 idle heartbeat acknowledgement");
    }
    const std::uint64_t empty_frame = 0;
    send_idle(fd, &empty_frame, sizeof(empty_frame));
    sent_ = now;
}

void IdleHeartbeat::reply(int fd) {
    send_idle(fd, &kAck, sizeof(kAck));
}
} // namespace qwengine::comm
