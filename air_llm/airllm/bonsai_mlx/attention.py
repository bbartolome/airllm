"""Gated full-attention layer of the Bonsai pack: head dim 256, q/k RMSNorm, partial RoPE, sigmoid output gate (B3, B4, B6, N3)."""

import mlx.core as mx
from mlx import nn

from airllm.bonsai_mlx.config import BonsaiConfig
from airllm.bonsai_mlx.hadamard import make_linear
from airllm.bonsai_mlx.rope import apply_partial_rope, rope_inv_freq


class BonsaiAttention(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        p = f"model.layers.{layer_idx}.self_attn"

        def mk(name, i, o):
            return make_linear(config.packed_blocks, f"{p}.{name}", i, o)

        self.q_proj = mk("q_proj", hidden, self.n_heads * self.head_dim * 2)
        self.k_proj = mk("k_proj", hidden, self.n_kv * self.head_dim)
        self.v_proj = mk("v_proj", hidden, self.n_kv * self.head_dim)
        self.o_proj = mk("o_proj", self.n_heads * self.head_dim, hidden)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.scale = self.head_dim ** -0.5
        self._inv_freq = rope_inv_freq(config.rotary_dim, config.rope_theta)

    def __call__(self, x, state, offset: int):
        B, L, _ = x.shape
        if state is not None and L != 1:
            raise ValueError(f"a filled attention state takes one token, found L={L}")
        q_out, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, gate = mx.split(q_out.reshape(B, L, self.n_heads, 2 * self.head_dim), 2, axis=-1)
        gate = gate.reshape(B, L, self.n_heads * self.head_dim)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        queries = apply_partial_rope(queries, offset, self._inv_freq)
        keys = apply_partial_rope(keys, offset, self._inv_freq)
        if state is not None:
            keys = mx.concatenate([state[0], keys], axis=2)
            values = mx.concatenate([state[1], values], axis=2)
        mask = "causal" if state is None and L > 1 else None
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out * mx.sigmoid(gate)), (keys, values)
