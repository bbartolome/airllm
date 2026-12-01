"""Synthetic Bonsai-shaped packs for the tests (interface I3 of modules/bonsai-mlx.md).

Imports only the standard library, numpy, safetensors and tokenizers. Never imports mlx or airllm.
"""

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

EOS_IDS = (248046, 248044)
TINY_TEXT_CONFIG = {   # the text_config of the tiny pack; CHECKED to run in the reference (V10)
    "model_type": "qwen3_5_text", "hidden_size": 512, "intermediate_size": 1024,
    "num_hidden_layers": 8, "full_attention_interval": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
    "linear_num_key_heads": 2, "linear_num_value_heads": 6,
    "linear_key_head_dim": 64, "linear_value_head_dim": 256, "linear_conv_kernel_dim": 4,
    "vocab_size": 248320, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096,
    "attention_bias": False, "tie_word_embeddings": False, "eos_token_id": 248044,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [6, 5, 5],   # sums to the 16 rotary pairs
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
}
TINY_BLOCK = 512

_LM = "language_model."
H = 512
INTER = 1024
V = 248320
CONV = 1792
VALUE = 1536
HV = 6
DV = 256
DK = 64
K = 4
HEAD = 128
NH = 4
NKV = 2


def _packed(spec, path, n_in, n_out):  # P = language_model.<path>
    base = _LM + path + "."
    spec[base + "weight"] = ((n_out, n_in // 16), "uint32", "codes")
    spec[base + "scales"] = ((n_out, n_in // 128), "float16", "scale")
    spec[base + "biases"] = ((n_out, n_in // 128), "float16", "scale")
    spec[base + "signs"] = ((n_in,), "float32", "signs")


def _dense(spec, key, shape, kind):  # every dense tensor is float32
    spec[_LM + key] = (shape, "float32", kind)


def _spec(num_hidden_layers, with_vision_decoys=True):
    spec = {}
    _packed(spec, "model.embed_tokens", H, V)
    for i in range(num_hidden_layers):
        L = f"model.layers.{i}."
        if (i + 1) % 4 != 0:  # GDN layer
            _packed(spec, L + "linear_attn.in_proj_qkv", H, CONV)
            _packed(spec, L + "linear_attn.in_proj_z", H, VALUE)
            _packed(spec, L + "linear_attn.out_proj", VALUE, H)
            _dense(spec, L + "linear_attn.in_proj_a.weight", (HV, H), "small")
            _dense(spec, L + "linear_attn.in_proj_b.weight", (HV, H), "small")
            _dense(spec, L + "linear_attn.conv1d.weight", (CONV, K, 1), "small")
            _dense(spec, L + "linear_attn.A_log", (HV,), "A_log")
            _dense(spec, L + "linear_attn.dt_bias", (HV,), "dt_bias")
            _dense(spec, L + "linear_attn.norm.weight", (DV,), "norm")
        else:  # attention layer
            _packed(spec, L + "self_attn.q_proj", H, 2 * NH * HEAD)
            _packed(spec, L + "self_attn.k_proj", H, NKV * HEAD)
            _packed(spec, L + "self_attn.v_proj", H, NKV * HEAD)
            _packed(spec, L + "self_attn.o_proj", NH * HEAD, H)
            _dense(spec, L + "self_attn.q_norm.weight", (HEAD,), "norm")
            _dense(spec, L + "self_attn.k_norm.weight", (HEAD,), "norm")
        _packed(spec, L + "mlp.gate_proj", H, INTER)
        _packed(spec, L + "mlp.up_proj", H, INTER)
        _packed(spec, L + "mlp.down_proj", INTER, H)
        _dense(spec, L + "input_layernorm.weight", (H,), "norm")
        _dense(spec, L + "post_attention_layernorm.weight", (H,), "norm")
    _packed(spec, "lm_head", H, V)
    _dense(spec, "model.norm.weight", (H,), "norm")
    if with_vision_decoys:
        spec["vision_tower.blocks.0.attn.qkv.weight"] = ((8, 8), "float16", "decoy")
        spec["vision_tower.pos_embed.weight"] = ((4, 8), "float16", "decoy")
    return spec


def _draw(rng, kind, shape, dtype):
    size = shape
    if kind == "codes":
        return rng.integers(0, 2**32, size, dtype=np.uint32)
    if kind == "scale" or kind == "decoy":
        return (rng.standard_normal(size) * 0.02).astype(np.float16)
    if kind == "signs":
        return rng.choice([-1.0, 1.0], size).astype(np.float32)
    if kind == "norm":
        return (1 + 0.1 * rng.standard_normal(size)).astype(np.float32)
    if kind == "small":
        return (rng.standard_normal(size) * 0.1).astype(np.float32)
    if kind == "A_log":
        return rng.uniform(-1, 1, size).astype(np.float32)
    if kind == "dt_bias":
        return rng.uniform(0, 1, size).astype(np.float32)
    raise ValueError(kind)


def build_tiny_pack(dst, *, seed=0, num_hidden_layers=8, with_tokenizer=True, with_vision_decoys=True) -> Path:
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    spec = _spec(num_hidden_layers, with_vision_decoys)
    rng = np.random.default_rng(seed)
    tensors = {}
    for key in sorted(spec):
        shape, dtype, kind = spec[key]
        tensors[key] = _draw(rng, kind, shape, dtype)
    save_file(tensors, str(dst / "model.safetensors"), metadata={"format": "mlx"})

    # packed module records: path relative to language_model.
    modules = []
    for key in sorted(spec):
        if key.endswith(".scales") and key.startswith(_LM):
            path = key[len(_LM):-len(".scales")]
            modules.append({"path": path, "block": TINY_BLOCK,
                            "embedding": path == "model.embed_tokens", "dtype": "float16"})

    text_config = copy.deepcopy(TINY_TEXT_CONFIG)
    text_config["num_hidden_layers"] = num_hidden_layers
    text_config["layer_types"] = [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_hidden_layers)
    ]
    config = {
        "schema_version": 2,
        "model_type": "prism_hadamard_qwen35",
        "base_model_type": "qwen3_5",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "components": {"text": True, "vision": True, "mtp": False},
        "tie_word_embeddings": False,
        "text_config": text_config,
        "modules": modules,
    }
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    generation_config = {
        "bos_token_id": 248044,
        "do_sample": True,
        "eos_token_id": [248046, 248044],
        "pad_token_id": 248044,
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
    }
    (dst / "generation_config.json").write_text(json.dumps(generation_config, indent=2) + "\n")

    if with_tokenizer:
        from tokenizers import Tokenizer, models, pre_tokenizers

        vocab = {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5,
                 "<|endoftext|>": 248044, "<|im_end|>": 248046}
        tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(dst / "tokenizer.json"))
        tokenizer_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "unk_token": "<unk>",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        }
        (dst / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n")
    return dst


def swap_lm_head_rows(src_pack, dst_pack, a: int, b: int) -> Path:
    src, dst = Path(src_pack), Path(dst_pack)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():  # every file; there are no subdirectories
        if f.is_file() and f.name != "model.safetensors":
            shutil.copyfile(f, dst / f.name)
    with safe_open(str(src / "model.safetensors"), framework="numpy") as h:
        metadata = h.metadata()
        tensors = {k: h.get_tensor(k) for k in h.keys()}
    for name in ("language_model.lm_head.weight", "language_model.lm_head.scales",
                 "language_model.lm_head.biases"):
        t = tensors[name].copy()
        t[[a, b]] = tensors[name][[b, a]]
        tensors[name] = t
    save_file(tensors, str(dst / "model.safetensors"), metadata=metadata)
    return dst


def dequantize_np(weight_u32, scales, biases, *, group_size=128, bits=2) -> "np.ndarray":
    w = np.asarray(weight_u32, dtype=np.uint32)
    shifts = np.arange(32 // bits, dtype=np.uint32) * np.uint32(bits)
    codes = (w[..., None] >> shifts) & np.uint32((1 << bits) - 1)  # (out, in // 16, 16)
    codes = codes.reshape(w.shape[0], -1).astype(np.float32)  # (out, in)
    s = np.repeat(np.asarray(scales, dtype=np.float32), group_size, axis=1)
    b = np.repeat(np.asarray(biases, dtype=np.float32), group_size, axis=1)
    return codes * s + b


def real_pack_dir() -> Optional[Path]:
    env = os.environ.get("BONSAI_PACK_DIR")
    path = Path(env) if env else Path(__file__).resolve().parents[2] / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit"
    return path if path.is_dir() else None
