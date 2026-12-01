"""Tiny random Llama checkpoint for the MLX class tests (interface J1 of modules/llama-mlx.md).

The checkpoint is written to a temporary directory. The MLX persister is selected
by patching the module global through `use_mlx_persister`; mlx is imported only there.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

TINY_LLAMA_CONFIG = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
    "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "max_position_embeddings": 256,
    "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2,
}

_VOCAB = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5}


def build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None) -> Path:
    """Write config.json, model.safetensors, tokenizer.json and tokenizer_config.json into dst."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = {**TINY_LLAMA_CONFIG, **(config_overrides or {})}
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))

    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = hidden // heads

    torch.manual_seed(seed)

    def mat(*shape):
        return torch.randn(*shape) * 0.05

    def norm(*shape):
        return 1 + 0.05 * torch.randn(*shape)

    tensors = {"model.embed_tokens.weight": mat(vocab, hidden)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        tensors[p + "self_attn.q_proj.weight"] = mat(heads * head_dim, hidden)
        tensors[p + "self_attn.k_proj.weight"] = mat(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.v_proj.weight"] = mat(kv_heads * head_dim, hidden)
        tensors[p + "self_attn.o_proj.weight"] = mat(hidden, heads * head_dim)
        tensors[p + "mlp.gate_proj.weight"] = mat(inter, hidden)
        tensors[p + "mlp.up_proj.weight"] = mat(inter, hidden)
        tensors[p + "mlp.down_proj.weight"] = mat(hidden, inter)
        tensors[p + "input_layernorm.weight"] = norm(hidden)
        tensors[p + "post_attention_layernorm.weight"] = norm(hidden)
    tensors["model.norm.weight"] = norm(hidden)
    tensors["lm_head.weight"] = mat(vocab, hidden)

    tensors.update(extra_tensors or {})
    save_file(
        {k: v.float().contiguous() for k, v in tensors.items()},
        str(dst / "model.safetensors"),
    )

    tokenizer = Tokenizer(models.WordLevel(_VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(dst / "tokenizer.json"))
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": "<unk>",
        "bos_token": "<s>",
        "eos_token": "</s>",
    }
    (dst / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2))
    return dst


def use_mlx_persister(monkeypatch) -> None:
    """Select MlxModelPersister for the test; monkeypatch restores the previous value."""
    from ..airllm.persist import model_persister as persist_module
    from ..airllm.persist.mlx_model_persister import MlxModelPersister

    monkeypatch.setattr(persist_module, "model_persister", MlxModelPersister())
