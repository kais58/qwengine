// Stream reduction in qwengine's gr_up_mix_a8_kernel. MLX supplies the
// projected gates from its quantized matmul. One lane owns one output.
uint col = thread_position_in_grid.x;
uint token = thread_position_in_grid.y;
float total = 0.0f;
for (uint stream = 0; stream < STREAMS; ++stream) {
    uint i = (token * STREAMS + stream) * WIDTH + col;
    float x = float(logits[i]);
    float e = exp(-abs(x));
    T gate = T((x >= 0.0f ? 1.0f : e) / (1.0f + e));
    total += float(T(float(gate) * float(normed[i])));
}
out[token * WIDTH + col] = T(total / STREAMS);
