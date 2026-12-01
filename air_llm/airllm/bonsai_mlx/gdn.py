import mlx.core as mx
from mlx import nn

from airllm.bonsai_mlx.gated_delta import gated_delta_update
from airllm.bonsai_mlx.hadamard import make_linear


class BonsaiGatedRMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x, gate):
        n = mx.fast.rms_norm(x, self.weight, self.eps)
        return (nn.silu(gate.astype(mx.float32)) * n.astype(mx.float32)).astype(x.dtype)


def _normalize_qk(q, k):
    dk = k.shape[-1]
    eps = 1e-6 / dk
    q = (1.0 / dk) * mx.fast.rms_norm(q, None, eps)
    k = dk ** -0.5 * mx.fast.rms_norm(k, None, eps)
    return q, k


class BonsaiGatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        p = f"model.layers.{layer_idx}.linear_attn"
        hidden = config.hidden_size
        self.Hk = config.linear_num_key_heads
        self.Hv = config.linear_num_value_heads
        self.Dk = config.linear_key_head_dim
        self.Dv = config.linear_value_head_dim
        self.K = config.linear_conv_kernel_dim
        self.key_dim, self.value_dim, self.conv_dim = config.key_dim, config.value_dim, config.conv_dim
        pb = config.packed_blocks
        self.in_proj_qkv = make_linear(pb, f"{p}.in_proj_qkv", hidden, self.conv_dim)
        self.in_proj_z = make_linear(pb, f"{p}.in_proj_z", hidden, self.value_dim)
        self.out_proj = make_linear(pb, f"{p}.out_proj", self.value_dim, hidden)
        self.in_proj_b = make_linear(pb, f"{p}.in_proj_b", hidden, self.Hv)
        self.in_proj_a = make_linear(pb, f"{p}.in_proj_a", hidden, self.Hv)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.K, groups=self.conv_dim, bias=False, padding=0)
        self.dt_bias = mx.ones((self.Hv,))
        self.A_log = mx.zeros((self.Hv,))
        self.norm = BonsaiGatedRMSNorm(self.Dv, eps=config.rms_norm_eps)

    def __call__(self, x, state):
        B, S, _ = x.shape
        if state is not None and S != 1:
            raise ValueError(f"a filled GDN state takes one token per call, got S={S}")
        mixed = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.Hv, self.Dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        window = state[0] if state is not None else mx.zeros((B, self.K - 1, self.conv_dim), dtype=mixed.dtype)
        conv_in = mx.concatenate([window, mixed], axis=1)
        new_window = conv_in[:, -(self.K - 1):]
        conv_out = nn.silu(self.conv1d(conv_in))
        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.Hk, self.Dk)
        k = k.reshape(B, S, self.Hk, self.Dk)
        v = v.reshape(B, S, self.Hv, self.Dv)
        q, k = _normalize_qk(q, k)
        out, rec = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias,
                                      state=None if state is None else state[1])
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, self.value_dim)), (new_window, rec)
