"""Hadamard-rotated packed linears and embedding of the Bonsai pack (interface I5)."""

import math

import mlx.core as mx
from mlx import nn


def hadamard_transform(x, block: int, signs, *, inverse: bool = False):
    shape, dtype = x.shape, x.dtype
    x = x.astype(mx.float32)  # the pack was calibrated with float32 rotations (prism.py line 14)
    if not inverse:
        x = x * signs
    x = mx.hadamard_transform(x.reshape(-1, block), scale=1 / math.sqrt(block)).reshape(shape)
    if inverse:
        x = x * signs
    return x.astype(dtype)


class HadamardQuantizedLinear(nn.Module):
    def __init__(self, input_dims: int, output_dims: int, block: int, *, bits: int = 2, group_size: int = 128):
        super().__init__()
        if input_dims % group_size:
            raise ValueError(f"input_dims={input_dims} is not a multiple of group_size={group_size}")
        if block not in (0, 512, 1024, 2048, 4096) or (block and input_dims % block):
            raise ValueError(f"block={block} is not valid for input_dims={input_dims}")
        self.block, self.bits, self.group_size = block, bits, group_size
        self.weight = mx.zeros((output_dims, input_dims // (32 // bits)), dtype=mx.uint32)
        self.scales = mx.zeros((output_dims, input_dims // group_size), dtype=mx.float16)
        self.biases = mx.zeros((output_dims, input_dims // group_size), dtype=mx.float16)
        if block:
            self.signs = mx.ones((input_dims,), dtype=mx.float32)
        self.freeze()

    def __call__(self, x):
        if self.block:
            x = hadamard_transform(x, self.block, self.signs)
        return mx.quantized_matmul(
            x, self.weight, self.scales, self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits,
        )


def make_linear(packed_blocks, path: str, input_dims: int, output_dims: int):
    if path in packed_blocks:
        return HadamardQuantizedLinear(input_dims, output_dims, packed_blocks[path])
    return nn.Linear(input_dims, output_dims, bias=False)


class HadamardQuantizedEmbedding(HadamardQuantizedLinear):
    """Dequantize the selected rows, then undo the rotation: the Hadamard transform, then signs (N2)."""

    def __call__(self, indices):
        shape = indices.shape
        indices = indices.reshape(-1)
        out = (
            mx.dequantize(
                self.weight[indices], self.scales[indices], self.biases[indices],
                group_size=self.group_size, bits=self.bits,
            )
            .reshape(*shape, -1)
            .astype(mx.float16)
        )
        if self.block:
            out = hadamard_transform(out, self.block, self.signs, inverse=True)
        return out

    def as_linear(self, x):
        return super().__call__(x)
