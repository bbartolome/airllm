"""MLX runtime for the Ternary-Bonsai pack (model_type prism_hadamard_qwen35)."""

_EXPORTS = {
    # config.py (BMX-01)
    "BONSAI_MODEL_TYPE": "config",
    "BonsaiConfig": "config",
    "read_raw_config": "config",
    "is_bonsai_config": "config",
    "load_bonsai_config": "config",
    # keymap.py (BMX-03)
    "component_names": "keymap",
    "component_prefix": "keymap",
    "BonsaiKeyIndex": "keymap",
    # loader.py (BMX-04)
    "BonsaiWeights": "loader",
    # hadamard.py (BMX-05, BMX-06)
    "hadamard_transform": "hadamard",
    "HadamardQuantizedLinear": "hadamard",
    "make_linear": "hadamard",
    "HadamardQuantizedEmbedding": "hadamard",
    # rope.py (BMX-07)
    "rope_inv_freq": "rope",
    "apply_partial_rope": "rope",
    # attention.py (BMX-08)
    "BonsaiAttention": "attention",
    # gated_delta.py (BMX-09)
    "compute_g_beta": "gated_delta",
    "gated_delta_step": "gated_delta",
    "gated_delta_sequential": "gated_delta",
    "gated_delta_chunked": "gated_delta",
    "gated_delta_update": "gated_delta",
    # gdn.py (BMX-10)
    "BonsaiGatedRMSNorm": "gdn",
    "BonsaiGatedDeltaNet": "gdn",
    # block.py and cache.py (BMX-11)
    "BonsaiMLP": "block",
    "BonsaiDecoderLayer": "block",
    "BonsaiCache": "cache",
    "make_cache": "cache",
    # sampling.py (BMX-12)
    "GenerationDefaults": "sampling",
    "load_generation_defaults": "sampling",
    "sample_next": "sampling",
    # source.py (BMX-13, BMX-17)
    "resolve_pack_dir": "source",
    # model.py (BMX-13, BMX-14, BMX-15)
    "AirLLMBonsaiMlx": "model",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module("." + _EXPORTS[name], __name__)
    return getattr(module, name)  # not stored in the module: D6


def __dir__():
    return list(__all__)
