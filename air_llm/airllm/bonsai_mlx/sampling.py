"""Sampler and generation defaults for the Bonsai pack (interface I7)."""
import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

DEFAULT_EOS_TOKEN_ID = 248046  # mlx-vlm qwen3_5/config.py line 8 (QWEN_CHAT_EOS_TOKEN_ID)


@dataclass(frozen=True)
class GenerationDefaults:
    eos_token_ids: tuple
    do_sample: bool      # data from the file; never a default of sample_next (OP1)
    temperature: float
    top_k: int
    top_p: float


def _as_ids(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def load_generation_defaults(pack_dir, config_eos_token_id=None):
    path = Path(pack_dir) / "generation_config.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    eos = _as_ids(raw.get("eos_token_id"))
    if not eos:  # missing or empty in the file (OP-C)
        eos = _as_ids(config_eos_token_id)
        if DEFAULT_EOS_TOKEN_ID not in eos:
            eos.append(DEFAULT_EOS_TOKEN_ID)
    return GenerationDefaults(
        eos_token_ids=tuple(eos),
        do_sample=bool(raw.get("do_sample", False)),
        temperature=float(raw.get("temperature", 1.0)),
        top_k=int(raw.get("top_k", 0)),
        top_p=float(raw.get("top_p", 1.0)),
    )


def _check(temperature, top_k, top_p):
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if not (0 < top_p <= 1):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")


def sample_next(logits, *, temperature=0.0, top_k=0, top_p=1.0):
    _check(temperature, top_k, top_p)  # validated before the greedy branch (OP-B)
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    x = logits.astype(mx.float32) / temperature
    vocab = x.shape[-1]
    if 0 < top_k < vocab:
        kth = mx.sort(x, axis=-1)[..., vocab - top_k]  # k-th largest
        x = mx.where(x < kth[..., None], -mx.inf, x)  # ties at the boundary are kept (OP-E)
    if top_p < 1:
        order = mx.argsort(-x, axis=-1)  # descending
        sorted_x = mx.take_along_axis(x, order, axis=-1)
        probs = mx.softmax(sorted_x, axis=-1)
        before = mx.cumsum(probs, axis=-1) - probs  # exclusive: mass before each token
        drop_sorted = before >= top_p  # the first token has before == 0 < top_p, so it is kept
        inv = mx.argsort(order, axis=-1)  # inverse permutation
        x = mx.where(mx.take_along_axis(drop_sorted, inv, axis=-1), -mx.inf, x)
    return mx.random.categorical(x)  # shape (1,)
