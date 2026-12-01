## Llama MLX

This module corrects the existing MLX class for Llama and Mistral checkpoints, `AirLLMLlamaMlx` in `air_llm/airllm/airllm_llama_mlx.py`, and the single-file path of the split in `air_llm/airllm/utils.py`. It implements L1 to L12, P9 and P14 of `docs/apple-silicon-limitations.md`. One file of this module is changed by another module afterwards: MTC-09 adds one statement to the constructor in `airllm_llama_mlx.py`, after LMX-06. It is independent of the Bonsai MLX module: no file is shared with it, no BMX unit depends on an LMX unit, and nothing here is on the critical path to the Bonsai demo (OP2, decided in `plans/DECISIONS.md`: the module stays, in the waves of `units/README.md`).

### Ordering

LMX-01 comes first: it builds a tiny random Llama checkpoint and runs it through the MLX class on Linux, so every later fix has a test that calls `generate`. LMX-02 (L1) needs only the existing config test, so it starts in parallel with LMX-01. LMX-02 to LMX-06 all change `airllm_llama_mlx.py` and therefore form one chain. LMX-07 and LMX-08 change only `utils.py` and run beside the chain.

### Dependency graph

```
"MLX platform conftest (MXP-01)"
 ├─ LMX-01 tiny Llama fixture, generate through the MLX class on Linux (P9)   ══> phase:llama-harness
 └─ LMX-02 rope_theta from rope_parameters, no silent 10000 (L1)
      └─ LMX-03 llama3 rope_scaling (L12)  (needs 01, 02)
           └─ LMX-04 attention_bias and mlp_bias (L2)
                └─ LMX-05 mask dtype, 1-D input, max_new_tokens default (L3, L4, L11)
                     └─ LMX-06 constructor checks and cleanup (L8, L9, L10, P14)   ══> phase:llama-fixes
LMX-07 single-file checkpoints: read each layer's keys only (L5, F13)
 └─ LMX-08 safetensors index first, wider ignore list (L6, L7)                     ══> phase:split
```

### Parallelism

- LMX-01 and LMX-02 in parallel; LMX-07 in parallel with everything in the chain.
- No parallel work inside LMX-02 … LMX-06: one file.

### Shared interfaces

#### J1 — Tiny Llama checkpoint (LMX-01)

`tests/mlx_llama_fixtures.py`:

```python
TINY_LLAMA_CONFIG = {
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
    "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "max_position_embeddings": 256,
    "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2,
}
def build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None) -> Path
    # writes config.json, model.safetensors (torch float32 tensors with Hugging Face Llama names),
    # tokenizer.json and tokenizer_config.json (WordLevel, as in V12)
def use_mlx_persister(monkeypatch) -> None
    # sets airllm.persist.model_persister.model_persister to MlxModelPersister() for the test
```

Hugging Face names: `model.embed_tokens.weight`, `model.layers.<i>.self_attn.{q,k,v,o}_proj.weight`, `model.layers.<i>.mlp.{gate,up,down}_proj.weight`, `model.layers.<i>.input_layernorm.weight`, `model.layers.<i>.post_attention_layernorm.weight`, `model.norm.weight`, `lm_head.weight`. `config_overrides` and `extra_tensors` let later units add `rope_scaling`, `attention_bias` and bias tensors.

### Cross-cutting decisions

- **The persister is chosen by platform** (CHECKED: `air_llm/airllm/persist/model_persister.py` lines 11 to 30, with the module global at line 4). On Linux the tests select the MLX persister by patching that global through `use_mlx_persister`. No unit changes how the persister is chosen.
- **The mock path must keep working.** `tests/test_mlx_rope_theta.py` runs against a mocked `mlx` when the real one is absent. The mock provides only `mx.array`, `mx.ones`, `nn.Module`, `nn.Linear` and `nn.RoPE` (lines 30 to 45). So no unit may use any other `mlx` attribute at import time or in `get_model_args_from_config` and `sanitize_config`. Each LMX unit that changes `airllm_llama_mlx.py` proves this with `T tests/test_mlx_rope_theta.py --noconftest`.
- **Behaviour changes are limited to the listed IDs.** Decoding stays greedy; `temperature` stays unused; no EOS stop is added (doc section 5.3 lists these as reduced behaviour without a change ID).
- **`nn.RoPE(freqs=...)` takes wavelengths**, not inverse frequencies (CHECKED, V18). LMX-03 inverts the llama3 inverse frequencies before it passes them.
- **Weights stay float16** in the MLX persister (line 79). L3 is solved by building the mask in the dtype of the loaded embedding, not by changing the persister.

### Testing principles

- Every fix has a test that fails before the change and passes after it. Tests that call `generate` use `build_tiny_llama` and `use_mlx_persister`.
- A fix that changes numerics (L1, L12, L2) compares the MLX output with a NumPy or Hugging Face reference computed in the test from the same weights.
- No network. No test writes inside the repository.

### Out of scope

- Sliding-window attention, `temperature`, EOS stop, batch size above 1, a KV cache per key/value head (doc sections 5.1, 5.3 and 5.4 without a change ID).
- Mistral checkpoints with an explicit head dimension (F5, P15): documented as unsupported by MXP-08; the failure point is DAM-06.
- `delete_original` on plain files (doc section 5.2, no change ID).
