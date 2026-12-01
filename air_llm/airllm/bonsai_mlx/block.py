"""Packed SwiGLU MLP and the decoder layer of the Bonsai pack (interface I6; B2)."""

from mlx import nn

from airllm.bonsai_mlx.attention import BonsaiAttention
from airllm.bonsai_mlx.config import BonsaiConfig
from airllm.bonsai_mlx.gdn import BonsaiGatedDeltaNet
from airllm.bonsai_mlx.hadamard import make_linear


class BonsaiMLP(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        p = f"model.layers.{layer_idx}.mlp"
        pb = config.packed_blocks
        hidden, inter = config.hidden_size, config.intermediate_size
        self.gate_proj = make_linear(pb, f"{p}.gate_proj", hidden, inter)
        self.up_proj = make_linear(pb, f"{p}.up_proj", hidden, inter)
        self.down_proj = make_linear(pb, f"{p}.down_proj", inter, hidden)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class BonsaiDecoderLayer(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        self.is_linear = config.is_linear_layer(layer_idx)
        if self.is_linear:
            self.linear_attn = BonsaiGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = BonsaiAttention(config, layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = BonsaiMLP(config, layer_idx)

    def __call__(self, x, state, offset: int):
        if self.is_linear:
            r, new_state = self.linear_attn(self.input_layernorm(x), state)
        else:
            r, new_state = self.self_attn(self.input_layernorm(x), state, offset)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h)), new_state
