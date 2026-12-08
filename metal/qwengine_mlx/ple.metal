// Qwen4 PLE bigram/trigram addressing, ported from src/io/ple_store.cpp.
// Each MLX head owns its table, so row indices are relative to the head.
// history contains two cached tokens followed by the new sequence.
uint head = thread_position_in_grid.x;
uint pos = thread_position_in_grid.y;
uint batch = thread_position_in_grid.z;
uint stride = history_shape[1];
uint start = batch * stride + pos;
ulong current = history[start + 2];
ulong previous = history[start + 1];
ulong hash = (current * ulong(mults[0])) ^ (previous * ulong(mults[1]));
if (head >= HEADS_PER_ORDER) {
    ulong older = previous == EOS ? EOS : history[start];
    hash ^= older * ulong(mults[2]);
}
rows[(batch * (stride - 2) + pos) * (2 * HEADS_PER_ORDER) + head] =
    uint(hash % ulong(sizes[head]));
