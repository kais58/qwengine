from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx import nn
from mlx_lm import load
from mlx_lm.models.qwen4_exp.layers import _keep_last

from .mapped import MappedTables

DEFAULT_CONTEXT = 131072
MODEL = "mlx-community/Qwen4-35B-A3B-4bit-text"
REVISION = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"


@lru_cache(maxsize=2)
def _kernel(name, inputs, output):
    return mx.fast.metal_kernel(
        name=f"qwengine_{name}",
        input_names=list(inputs),
        output_names=[output],
        source=files(__package__).joinpath(f"{name}.metal").read_text(),
    )


def row_ids(history, multipliers, sizes, eos):
    batch, stride = history.shape
    heads = sizes.size
    return _kernel("ple", ("history", "mults", "sizes"), "rows")(
        inputs=[history.astype(mx.uint32), multipliers, sizes],
        template=[("EOS", eos), ("HEADS_PER_ORDER", heads // 2)],
        grid=(heads, stride - 2, batch),
        threadgroup=(heads, 1, 1),
        output_shapes=[(batch, stride - 2, heads)],
        output_dtypes=[mx.uint32],
    )[0]


class MetalNGramEmbedding(nn.Module):
    """Reuse the checkpoint's quantized tables and MLX-LM's cache layout."""

    def __init__(self, embedding, mapped=None):
        super().__init__()
        if embedding.ngram_size != 3:
            raise ValueError("The Metal kernel requires Qwen4 bigram/trigram tables")
        self._mapped = mapped
        self.ngram_embedding = embedding.ngram_embedding if mapped is None else []
        self._mults = embedding._mults
        self._sizes = embedding._sizes
        self.eos_token_id = embedding.eos_token_id

    def __call__(self, ids, cache=None):
        eos = self.eos_token_id
        # MLX-LM zero-fills the cached history for newly admitted batch rows.
        prev = (
            cache[3] ^ eos
            if cache is not None and cache[3] is not None
            else mx.full((ids.shape[0], 2), eos, ids.dtype)
        )
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = _keep_last(history, n=2, lengths=cache.lengths) ^ eos
        rows = row_ids(history, self._mults, self._sizes, eos)
        if self._mapped is not None:
            return self._mapped(rows)
        return mx.concatenate(
            [table(rows[..., i]) for i, table in enumerate(self.ngram_embedding)],
            axis=-1,
        )


def stream_mix(logits, normed, streams):
    width = normed.shape[-1] // streams
    return _kernel("mix", ("logits", "normed"), "out")(
        inputs=[logits, normed],
        template=[("T", normed.dtype), ("STREAMS", streams), ("WIDTH", width)],
        grid=(width, normed.size // (streams * width), 1),
        threadgroup=(min(256, width), 1, 1),
        output_shapes=[(*normed.shape[:-1], width)],
        output_dtypes=[normed.dtype],
    )[0]


class MetalGatedResidual(nn.Module):
    """Run the quantized projections in MLX and fuse the stream reduction on Metal."""

    def __init__(self, mixer):
        super().__init__()
        self.hc_norm = mixer.hc_norm
        self.input_mix_weight_down = mixer.input_mix_weight_down
        self.input_mix_weight_up = mixer.input_mix_weight_up
        self.lowrank = mixer.lowrank
        self.hc = mixer.hc
        self.use_combine = mixer.use_combine

    def __call__(self, hyper):
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        logits = self.input_mix_weight_up(nn.silu(down[..., : self.lowrank] / self.hc))
        mixed = stream_mix(logits, normed, self.hc)
        if self.use_combine:
            return mixed, 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed


def load_engine(model_dir=None, ple="mmap"):
    if not mx.metal.is_available():
        raise RuntimeError("qwengine-mlx needs an Apple Silicon Mac with Metal")
    mx.set_default_device(mx.gpu)
    if model_dir is None:
        path = snapshot_download(MODEL, revision=REVISION)
    else:
        path = Path(model_dir).expanduser().resolve(strict=True)
    model, tokenizer, config = load(str(path), return_config=True, lazy=True)
    if config["model_type"] != "qwen4_moe":
        raise ValueError("Expected a Qwen4 MoE checkpoint in MLX format")
    for layer_index, layer in enumerate(model.layers):
        # Qwen4 computes routing logits in float32. Promote the BF16 router
        # once so each decode step reuses the same FP32 weights.
        router = layer.mlp.gate
        if isinstance(router, nn.Linear):
            router.weight = router.weight.astype(mx.float32)
            mx.eval(router.weight)
        layer.attn_hyper_connection = MetalGatedResidual(layer.attn_hyper_connection)
        layer.mlp_hyper_connection = MetalGatedResidual(layer.mlp_hyper_connection)
        if layer.ple is not None:
            embedding = layer.ple.ple_embedding
            mapped = (
                MappedTables(path, layer_index, embedding) if ple == "mmap" else None
            )
            layer.ple.ple_embedding = MetalNGramEmbedding(embedding, mapped)
    model.model.hyper_connection_mixer = MetalGatedResidual(
        model.model.hyper_connection_mixer
    )
    return model, tokenizer, config["text_config"]["max_position_embeddings"]
